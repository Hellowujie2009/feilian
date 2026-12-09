# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.core.agent_hint.params import (
    CacheControlParams,
    ContextManagementEditsParams,
    ContextManagementParams,
)
from vllm_ascend.core.agent_hint.session_aware_manager import (
    SessionAwareManager,
    TTLManager,
    compute_ephemeral_range,
)


def session_manager():
    # Logical-policy tests don't require any resident pages.
    return SessionAwareManager(
        SimpleNamespace(
            num_kv_cache_groups=1,
            block_pool=SimpleNamespace(hash_block_size=16, blocks=[], evict_blocks=Mock()),
            coordinator=SimpleNamespace(single_type_managers=[SimpleNamespace(block_size=16)]),
        )
    )


def manage(manager, sid, edit):
    return manager.register_agent_hint("control", sid, ContextManagementParams(manage_request=True, edits=[edit]))[0]


def test_request_liveness_includes_parallel_and_identical_turns():
    manager = session_manager()
    state = manager._session_state_manager
    for req in ("first", "second"):
        manager.register_agent_hint(req, "agent", None)
        manager.register_session_block_hash("agent", [b"prefix"])
    manager.on_request_completed("first", "agent")
    assert state._is_session_active("agent")
    manager.on_request_completed("second", "agent")
    assert not state._is_session_active("agent")
    manager.register_agent_hint("next", "agent", None)
    manager.register_session_block_hash("agent", [b"prefix"])
    assert state._is_session_active("agent")


def test_evict_detaches_only_the_requesting_owner_of_a_shared_hash():
    manager = session_manager()
    for sid in ("a", "b"):
        manager.register_agent_hint(sid, sid, None)
        manager.register_session_block_hash(sid, [b"shared", sid.encode()])
    listener = Mock()
    manager.add_event_listener(listener)
    result = manage(manager, "a", ContextManagementEditsParams("evict", target="session"))
    assert result.op_status and result.actual_op_block_num == 2
    assert "a" not in manager._session_hashes
    assert manager._hash_state[b"shared"].ref_sessions == {"b"}
    listener.on_context_management_evict.assert_called_once_with(block_hashes=[b"a"])


def test_prefetch_ack_is_queue_acceptance_and_rejects_a_hole():
    manager = session_manager()
    hashes = [b"head", b"middle", b"tail"]
    manager.register_session_block_hash("agent", hashes)
    prefix = ContextManagementEditsParams("prefetch", target="session")
    assert not manage(manager, "agent", prefix).op_status
    listener = Mock()
    manager.add_event_listener(listener)
    listener.on_context_management_prefetch.return_value = False
    assert not manage(manager, "agent", prefix).op_status
    listener.on_context_management_prefetch.return_value = True
    result = manage(manager, "agent", prefix)
    assert result.op_status and result.queued_op_block_num == 3
    assert result.actual_op_block_num == 0
    # Inclusive wire offsets must be reusable without drifting on retries.
    edit = ContextManagementEditsParams("evict", block_start=1, block_end=1)
    assert manage(manager, "agent", edit).actual_op_block_num == 1
    assert edit.block_end == 1
    assert manage(manager, "agent", edit).actual_op_block_num == 0
    assert b"tail" in manager._hash_state
    assert not manage(manager, "agent", prefix).op_status
    assert manager.is_current_prefix("agent", [b"head"])
    manager.register_session_block_hash("agent", hashes)
    assert manage(manager, "agent", prefix).queued_op_block_num == 3


def test_timer_survives_wraparound_idle_and_refresh():
    notify = Mock()
    manager = TTLManager(Mock(), notify)
    manager.tick(1)
    manager.register([], "agent", 3605.5, [b"prefix"])
    manager.tick(7)
    manager.register([], "agent", 7205.5, [b"prefix", b"tail"])
    manager.tick(3606)
    manager.tick(7205)
    assert (0, "agent") in manager._entries
    manager.tick(18001)
    assert not manager._entries
    assert notify.call_args.args == ("session_ttl_expired",)
    assert notify.call_args.kwargs["block_hashes"] == [b"prefix", b"tail"]


def test_offload_advances_logical_phase_without_traversing_physical_copies():
    manager = session_manager()
    manager.register_session_block_hash("agent", [b"history"])
    state = manager._hash_state[b"history"]
    state.snapshot_block_ids = Mock(side_effect=AssertionError("offload does not need physical slots"))
    listener = Mock()
    manager.add_event_listener(listener)
    for phase in (1, 2):
        result = manage(manager, "agent", ContextManagementEditsParams("offload", target="session"))
        assert result.op_status and result.actual_op_block_num == 1
        assert state.offload_count == phase
    listener.on_context_management_offload.assert_called_once_with(block_hashes=[b"history"])
    assert state.ref_sessions == {"agent"}


def test_session_limit_reclaims_one_idle_task_per_step_and_keeps_remote_copies():
    manager = session_manager()
    manager._session_state_manager._lru.max_sessions = 2
    listener = Mock()
    manager.add_event_listener(listener)
    manager.register_agent_hint("active-request", "active", None)
    for sid in ("active", "oldest-idle"):
        manager.register_session_block_hash(sid, [sid.encode()])
    manager.tick(0)
    assert set(manager._session_hashes) == {"active", "oldest-idle"}
    for sid in ("next-idle", "last"):
        manager.register_session_block_hash(sid, [sid.encode()])
    manager.tick(1)
    assert set(manager._session_hashes) == {"active", "next-idle", "last"}
    manager.tick(2)
    assert set(manager._session_hashes) == {"active", "last"}
    listener.on_context_management_evict.assert_not_called()


@pytest.mark.parametrize("ttl", [float("inf"), float("nan"), "invalid", -1])
def test_malformed_ttl_cannot_break_scheduler_tick(ttl):
    assert compute_ephemeral_range(CacheControlParams(ttl=ttl)) is None
