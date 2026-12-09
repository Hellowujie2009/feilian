# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id

from vllm_ascend.core.agent_hint.backend import ASCEND_AGENT_HINT_BACKEND
from vllm_ascend.core.agent_hint.manager import AscendAgentHintManager
from vllm_ascend.core.agent_hint.params import ContextManagementEditsParams, ContextManagementParams
from vllm_ascend.core.agent_hint.session_aware_manager import SessionAwareManager


def setup_manager():
    with patch("vllm.v1.core.agent_hint_manager.get_agent_hint_backend", return_value=ASCEND_AGENT_HINT_BACKEND):
        pool = BlockPool(num_gpu_blocks=5, enable_caching=True, hash_block_size=16)
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.block_pool = pool
    manager.enable_caching = True
    manager.num_kv_cache_groups = 1
    manager.coordinator = SimpleNamespace(single_type_managers=[SimpleNamespace(block_size=32)])
    sam = SessionAwareManager(manager)
    manager.register_session_event_callbacks(sam.on_blocks_allocated_for_request, sam.on_block_cache_hit_for_request)
    return manager, sam


def request(sid, hashes):
    return SimpleNamespace(request_id=sid, agent_hint={"session_id": sid}, num_output_tokens=0, block_hashes=hashes)


def test_deferred_commit_and_copy_on_write_preserve_all_physical_copies():
    manager, sam = setup_manager()
    pool = manager.block_pool
    first, second, private = pool.get_new_blocks(3)
    h = BlockHash(b"shared")
    key = make_block_hash_with_group_id(h, 0)
    hashes = [BlockHash(b"prefix"), h]
    req = request("a", hashes)
    sam.register_session_block_hash("a", hashes)
    sam.register_session_block_hash("b", hashes)
    for block in (first, second):
        pool._insert_block_hash(key, block, num_tokens=32)
    # Remote completion and async decode publish via KVCacheManager.cache_blocks.
    manager.coordinator.cache_blocks = Mock(return_value=(([first, second],), (0,)))
    manager.cache_blocks(req, 32)
    sam.on_block_cache_hit_for_request(request("b", hashes), KVCacheBlocks(([first],)))
    state = sam._hash_state[h]
    assert set(state.snapshot_block_ids()) == {first.block_id, second.block_id}

    pool.move_block_hashes(first, private)
    assert not first.sessions and private.sessions == {"a", "b"}
    assert set(state.snapshot_block_ids()) == {second.block_id, private.block_id}
    pool.evict_blocks({second.block_id})
    assert not second.sessions and state.snapshot_block_ids() == [private.block_id]
    state.remove_ref("a")
    sam.apply_evict_kvblock("a", [(state, state.snapshot_block_ids())], True)
    assert private.sessions == {"b"} and private.ref_cnt == 1
    pool.free_blocks([first, second, private])
    assert pool.reset_prefix_cache()
    assert not state.snapshot_block_ids() and not private.sessions


def test_eviction_checks_identity_after_slot_reuse():
    manager, sam = setup_manager()
    pool = manager.block_pool
    old, new = BlockHash(b"old"), BlockHash(b"new")
    req = request("a", [old, new])
    sam.register_session_block_hash("a", req.block_hashes)
    # Fill the pool so the next allocation must reuse the released block.
    block, *held = pool.get_new_blocks(4)
    pool.cache_partial_block(req, block, 16, 0, 32)
    state = sam._hash_state[old]
    snapshot = state.snapshot_block_ids()
    assert snapshot == [block.block_id]
    pool.free_blocks([block])
    assert pool.get_new_blocks(1) == [block]
    assert not state.snapshot_block_ids() and not block.sessions
    pool._insert_block_hash(make_block_hash_with_group_id(new, 0), block, num_tokens=32)
    sam.on_blocks_allocated_for_request(req, KVCacheBlocks(([block],)))
    state.remove_ref("a")
    sam.apply_evict_kvblock("a", [(state, snapshot)], False)
    assert block.sessions == {"a"}
    pool.free_blocks([block, *held])


def test_releasing_partial_alias_preserves_remaining_owner_and_ttl():
    manager, sam = setup_manager()
    pool = manager.block_pool
    short, full = BlockHash(b"partial"), BlockHash(b"full")
    req = request("a", [short, full])
    sam.register_session_block_hash("a", req.block_hashes)
    (block,) = pool.get_new_blocks(1)
    pool._insert_block_hash(make_block_hash_with_group_id(full, 0), block, num_tokens=32)
    sam.on_blocks_allocated_for_request(req, KVCacheBlocks(([block],)))
    pool.cache_partial_block(req, block, 16, 0, 32)
    sam._ttl_manager.register([], "a", time.monotonic() + 30, [short, full])

    short_state, full_state = sam._session_hashes["a"]
    short_state.remove_ref("a")
    sam.apply_evict_kvblock("a", [(short_state, short_state.snapshot_block_ids())], False)
    assert block.sessions == {"a"}
    assert sam._ttl_manager._entries[0, "a"].block_hashes == [full]
    full_state.remove_ref("a")
    sam.apply_evict_kvblock("a", [(full_state, full_state.snapshot_block_ids())], True)
    assert not block.sessions and (0, "a") not in sam._ttl_manager._entries


def close_task(sam, sid):
    command = ContextManagementParams(True, [ContextManagementEditsParams(type="close_task", target="session")])
    return sam.register_agent_hint("control", sid, command)[0]


def test_close_reclaims_recent_task_before_older_resumable_task():
    manager, sam = setup_manager()
    pool = manager.block_pool
    older, recent, *held = pool.get_new_blocks(4)
    for sid, block in (("agent-2", older), ("agent-1", recent)):
        end = BlockHash(sid.encode())
        req = request(sid, [BlockHash(b"role:" + end), end])
        sam.register_session_block_hash(sid, req.block_hashes)
        pool._insert_block_hash(make_block_hash_with_group_id(end, 0), block, num_tokens=32)
        sam.on_blocks_allocated_for_request(req, KVCacheBlocks(([block],)))
        pool.free_blocks([block])

    assert close_task(sam, "agent-1").actual_op_block_num == 2
    assert recent.block_hash is None
    repeat = close_task(sam, "agent-1")
    assert repeat.op_status and repeat.actual_op_block_num == 0
    assert close_task(sam, "unknown").op_status
    assert pool.get_new_blocks(1) == [recent]  # agent-3's allocation
    assert pool.get_cached_block(BlockHash(b"agent-2"), [0]) == [older]
    pool.free_blocks([recent, *held])


def test_close_fences_existing_requests_but_allows_new_admissions():
    manager, sam = setup_manager()
    hints = AscendAgentHintManager.__new__(AscendAgentHintManager)
    hints._session_manager = sam
    listener = Mock()
    sam.add_event_listener(listener)
    pool = manager.block_pool
    (block,) = pool.get_new_blocks(1)
    hashes = [BlockHash(b"prefix"), BlockHash(b"shared")]
    old = request("task", list(hashes))
    old.request_id = "busy"
    old.agent_hint["context_management"] = {"edits": [{"type": "evict", "target": "session"}]}
    waiter = request("task", list(hashes))
    waiter.request_id = "waiting"
    for req in (old, waiter):
        hints.on_request_added(req)
    hints.on_request_scheduled(old)
    sam.register_session_block_hash("other", hashes)
    pool._insert_block_hash(make_block_hash_with_group_id(hashes[-1], 0), block, num_tokens=32)
    sam.on_blocks_allocated_for_request(old, KVCacheBlocks(([block],)))
    sam.on_block_cache_hit_for_request(request("other", hashes), KVCacheBlocks(([block],)))
    result = close_task(sam, "task")
    assert result.op_status and result.actual_op_block_num == len(hashes)
    assert block.sessions == {"other"} and block.ref_cnt == 1
    assert pool.get_cached_block(hashes[-1], [0]) == [block]
    listener.on_cancel_session_prefetch.assert_called_once_with(session_id="task")
    listener.on_context_management_evict.assert_not_called()

    fresh = request("task", list(hashes))
    fresh.request_id = "fresh"
    hints.on_request_added(fresh)
    hints.on_request_scheduled(fresh)
    old.block_hashes.append(BlockHash(b"later decode"))
    for req in (old, waiter):
        hints.on_request_scheduled(req)
        sam.on_block_cache_hit_for_request(req, KVCacheBlocks(([block],)))
        sam.on_blocks_allocated_for_request(req, KVCacheBlocks(([block],)))
        hints.on_request_finished(req)
        sam.on_block_cache_hit_for_request(req, KVCacheBlocks(([block],)))
    assert block.sessions == {"other"} and not sam._closed_requests
    assert sam.is_current_prefix("task", hashes)
    assert not sam.is_current_prefix("task", old.block_hashes)
    sam.on_block_cache_hit_for_request(fresh, KVCacheBlocks(([block],)))
    assert block.sessions == {"other", "task"}


def test_close_preserves_free_copy_with_alias_owned_by_another_task():
    manager, sam = setup_manager()
    pool = manager.block_pool
    short, full = BlockHash(b"partial"), BlockHash(b"full")
    req = request("a", [short, full])
    sam.register_session_block_hash("a", req.block_hashes)
    sam.register_session_block_hash("b", [short])
    (block,) = pool.get_new_blocks(1)
    pool._insert_block_hash(make_block_hash_with_group_id(full, 0), block, num_tokens=32)
    sam.on_blocks_allocated_for_request(req, KVCacheBlocks(([block],)))
    pool.cache_partial_block(req, block, 16, 0, 32)
    pool.free_blocks([block])
    # b owns the hash logically but has not touched this particular slot.
    assert block.sessions == {"a"}
    assert close_task(sam, "a").op_status
    assert pool.get_cached_block(short, [0]) == [block]
    assert sam._hash_state[short].ref_sessions == {"b"}
