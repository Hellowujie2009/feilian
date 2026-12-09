# SPDX-License-Identifier: Apache-2.0
"""Regression tests for hash-only KV prefetch and distributed completion."""

from contextlib import nullcontext
from threading import Lock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.v1.kv_cache_interface import FullAttentionSpec, UniformTypeKVCacheSpecs
from vllm.v1.worker import kv_connector_model_runner_mixin as runner

from vllm_ascend.core.agent_hint.session_aware_pooling_manager import SessionAwarePoolingManager, SessionKeyTracker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.config_data import AscendStoreKVConnectorWorkerMetadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVCacheStoreRecvingThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker


class TestPrefetch(TestCase):
    def setUp(self):
        self.hashes = [i.to_bytes(32, "big") for i in range(8)]
        self.cache = Mock(max_model_len=128, enable_kv_cache_events=False)
        self.cache.get_computed_blocks.return_value = (Mock(), 64, 0)
        self.cache.get_block_ids.return_value = (list(range(1, 9)),)
        self.pool = KVPoolScheduler.__new__(KVPoolScheduler)
        self.pool._prefetch_req_metas = []
        self.pool._prefetch_rank_results = {}
        self.pool._finished_prefetch = {}
        self.pool._block_pool = None
        self.pool.tp_size = 2
        self.pool.hash_block_size = 16
        self.pool.kv_cache_group_ids = [0]
        self.pool.supports_hint_prefetch = Mock(return_value=True)
        self.pool.lookup_prefetch = Mock(return_value=128)
        self.spm = SessionAwarePoolingManager(
            self.cache, lambda _session, _hashes: True, SimpleNamespace(connector_scheduler=self.pool), 16
        )

    def queue_transfer(self):
        self.assertTrue(self.spm.on_context_management_prefetch("session", self.hashes))
        self.assertEqual(self.spm.process_prefetch_req(0), [])
        self.cache.cache_blocks.assert_not_called()
        self.cache.free.assert_not_called()
        self.assertTrue(self.cache.allocate_slots.call_args.kwargs["delay_cache_blocks"])
        self.assertEqual(self.cache.allocate_slots.call_args.kwargs["num_external_computed_tokens"], 64)
        return self.pool._prefetch_req_metas.pop()

    def worker_read(self, req, rank, result):
        worker = KVPoolWorker.__new__(KVPoolWorker)
        worker.tp_rank = rank
        worker.use_layerwise = worker.use_mamba = False
        # Exercise both the sync worker and the native async receiver.
        worker.load_async = rank == 1
        worker._invalid_block_ids_lock = Lock()
        if worker.load_async:
            recv = KVCacheStoreRecvingThread.__new__(KVCacheStoreRecvingThread)
            recv.read_hint_prefetch = worker._read_hint_prefetch
            recv.request_queue = Mock()
            worker.kv_recv_thread = Mock()
            worker.kv_recv_thread.add_request.side_effect = recv._handle_request
        worker.group_uses_align_state = [False]
        worker.grouped_block_size = [16]
        worker.cache_transfer_granularity = 16
        worker._prefetch_results = {}
        worker.m_store = Mock()
        worker.m_store.get.return_value = result
        db = worker.token_database = Mock()
        db.process_token_key_strings_with_block_ids.return_value = [
            (i * 16, (i + 1) * 16, f"key{i}", self.hashes[i], i + 1) for i in range(4, 8)
        ]
        db.prepare_value.side_effect = lambda start, end, ids, kv_cache_group_id, block_id: ([1], [16], block_id)
        worker.start_load_kv(SimpleNamespace(requests=[req]))
        cutoff, _, _, start = db.process_token_key_strings_with_block_ids.call_args.args
        self.assertEqual((start, cutoff), (64, 128))
        worker.m_store.get.assert_called_once()
        return worker.build_connector_worker_meta()

    def deliver(self, meta):
        self.pool.update_connector_output(SimpleNamespace(kv_connector_worker_meta=meta))
        return self.spm.process_prefetch_req(0)

    def test_partial_hit_uses_absolute_end_and_waits_for_both_ranks(self):
        req = self.queue_transfer()
        rank0 = self.worker_read(req, 0, [0] * 4)
        rank1 = self.worker_read(req, 1, [0] * 4)
        self.assertEqual(self.deliver(rank0), [])
        self.assertEqual(self.deliver(rank0), [])
        self.cache.free.assert_not_called()
        self.cache.cache_blocks.assert_not_called()
        self.assertEqual(self.deliver(rank1), [("session", self.hashes)])
        self.cache.cache_blocks.assert_called_once()
        self.cache.free.assert_called_once()
        self.assertFalse(self.spm.prefetch_inflight)

    def test_failed_rank_releases_without_publishing(self):
        req = self.queue_transfer()
        result = self.worker_read(req, 0, [0] * 4).aggregate(self.worker_read(req, 1, [0, -1, 0, 0]))
        self.assertEqual(self.deliver(result), [])
        self.cache.cache_blocks.assert_not_called()
        self.cache.free.assert_called_once()

    def test_cancel_waits_for_writer(self):
        req = self.queue_transfer()
        self.spm.on_cancel_session_prefetch("session")
        self.cache.free.assert_not_called()
        result = AscendStoreKVConnectorWorkerMetadata(prefetch_results={req.req_id: {0: True, 1: True}})
        self.assertEqual(self.deliver(result), [])
        self.cache.cache_blocks.assert_not_called()
        self.cache.free.assert_called_once()

    def test_full_local_hit_does_not_allocate(self):
        local_blocks = Mock()
        self.cache.get_computed_blocks.return_value = (local_blocks, 128, 0)
        self.assertTrue(self.spm.on_context_management_prefetch("session", self.hashes))
        self.assertEqual(self.spm.process_prefetch_req(0), [("session", self.hashes)])
        request = self.cache.get_computed_blocks.call_args.args[0]
        self.assertEqual(request.agent_hint["session_id"], "session")
        self.cache.record_local_cache_hit.assert_called_once_with(request, local_blocks)
        self.pool.lookup_prefetch.assert_not_called()
        self.cache.allocate_slots.assert_not_called()

    def test_queue_admission_and_capacity_failure(self):
        self.spm.config.prefetch_max_queue_size = 1
        self.assertTrue(self.spm.on_context_management_prefetch("session", self.hashes))
        self.assertFalse(self.spm.on_context_management_prefetch("session", self.hashes))
        self.cache.allocate_slots.return_value = None
        self.assertEqual(self.spm.process_prefetch_req(0), [])
        self.assertFalse(self.spm.prefetch_inflight)
        self.assertFalse(self.pool._prefetch_req_metas)
        self.pool.supports_hint_prefetch.return_value = False
        self.assertFalse(self.spm.on_context_management_prefetch("session", self.hashes))

    def test_expiry_removes_only_matching_hashes(self):
        keys = SessionKeyTracker()
        keys.add_hashes("session", self.hashes)
        self.assertEqual(keys.remove_hashes("session", [self.hashes[2], b"unknown"]), 1)
        self.assertEqual(keys.get_dicts()["session"], self.hashes[:2] + self.hashes[3:])

    def test_missing_or_incomplete_backend_status(self):
        req = self.queue_transfer()
        for status in (None, [], [0] * 3):
            with self.subTest(status=status):
                result = self.worker_read(req, 0, status)
                self.assertEqual(result.prefetch_results, {req.req_id: {0: False}})

    def test_dense_uniform_group_and_hash_granularity(self):
        layer = FullAttentionSpec(block_size=16, num_kv_heads=4, head_size=8, dtype=None)
        spec = UniformTypeKVCacheSpecs(block_size=16, kv_cache_specs={"layer": layer})
        group = SimpleNamespace(kv_cache_spec=spec)
        pool = self.pool
        pool.kv_cache_config = SimpleNamespace(kv_cache_groups=[group])
        pool.vllm_config = SimpleNamespace(ec_transfer_config=None)
        pool.use_layerwise = pool.use_compress = pool.use_eagle = pool.tp_mismatch = False
        pool.kv_role = "kv_both"
        pool.pp_size = pool.pcp_size = pool.dcp_size = pool.tp_size = 1
        pool.cache_transfer_granularity = 16
        self.assertTrue(KVPoolScheduler.supports_hint_prefetch(pool, 16))
        pool.hash_block_size = 8
        self.assertFalse(KVPoolScheduler.supports_hint_prefetch(pool, 16))
        pool.hash_block_size = 16
        pool.vllm_config.ec_transfer_config = SimpleNamespace(is_ec_consumer=False)
        self.assertFalse(KVPoolScheduler.supports_hint_prefetch(pool, 16))

    def test_zero_token_connector_step_preserves_worker_metadata(self):
        request = self.queue_transfer()
        self.pool._prefetch_req_metas.append(request)
        self.pool.kv_role = "kv_both"
        self.pool._unfinished_requests = {}
        self.pool._unfinished_request_ids = self.pool._loading_req_ids = self.pool._delayed_free_req_ids = set()
        no_tokens = SimpleNamespace(
            finished_req_ids=set(),
            preempted_req_ids=set(),
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
            total_num_scheduled_tokens=0,
        )
        no_tokens.kv_connector_metadata = self.pool.build_connector_meta(no_tokens)
        self.assertEqual(no_tokens.kv_connector_metadata.requests, [request])
        outputs = []
        for rank in (0, 1):
            connector = Mock(spec=runner.KVConnectorBase)
            connector.start_load_kv.side_effect = lambda _context, connector=connector, rank=rank: setattr(
                connector, "read_result", self.worker_read(no_tokens.kv_connector_metadata.requests[0], rank, [0] * 4)
            )
            connector.get_finished.return_value = (set(), set())
            connector.get_block_ids_with_load_errors.return_value = set()
            connector.get_kv_connector_stats.return_value = connector.get_kv_connector_kv_cache_events.return_value = (
                None
            )
            connector.build_connector_worker_meta.side_effect = lambda connector=connector: connector.read_result
            with (
                patch.object(runner, "get_kv_transfer_group", return_value=connector),
                patch.object(runner, "set_forward_context", return_value=nullcontext()),
                patch.object(runner, "get_forward_context", return_value=None),
            ):
                outputs.append(runner.KVConnectorModelRunnerMixin.kv_connector_no_forward(no_tokens, Mock()))
            connector.wait_for_save.assert_not_called()
        merged = KVOutputAggregator(expected_finished_count=2).aggregate(outputs)
        self.pool.update_connector_output(merged.kv_connector_output)
        self.assertEqual(self.spm.process_prefetch_req(0), [("session", self.hashes)])
