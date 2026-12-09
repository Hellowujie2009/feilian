# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, G004
from __future__ import annotations

import os
import time
from collections import OrderedDict
from collections.abc import Callable, Set
from dataclasses import dataclass, field
from math import ceil, isfinite, lcm
from typing import Any

from vllm.logger import logger
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
)
from vllm.v1.request import Request

from vllm_ascend.core.agent_hint.params import (
    AgentHintParams,
    CacheControlParams,
    ContextManagementEditsParams,
    ContextManagementParams,
    get_agent_hint_params,
)
from vllm_ascend.core.agent_hint.session_event_listener import SessionEventListener

# Env var switch: when enabled, offload registers a 1h TTL protection on
# the affected blocks. Disabled by default (no TTL registered on offload).
_ENABLE_OFFLOAD_TTL_PROTECT = os.getenv("VLLM_ASCEND_OFFLOAD_TTL_PROTECT",
                                          "false").lower() in ("true", "1")


@dataclass
class EphemeralRange:
    """Ephemeral 保护范围"""

    block_offset: int  # ephemeral 保护的起始 block index
    ttl: float  # TTL 时长（秒）


@dataclass
class EditResponse:
    """session controller针对单个edit返回结构体"""

    session_id: str  # session id
    type: str  # op类型
    op_status: bool  # 执行状态
    expected_op_block_num: int = 0  # 预期编辑block数
    actual_op_block_num: int = 0  # 实际编辑block数
    fail_reason: str = ""  # （可选）执行失败原因
    queued_op_block_num: int = 0


class SessionAwareManager:
    """Session-Aware Manager — HBM 物理资源 + TTL 的权威维护者。

    数据结构（设计 §2.2.3）：两张权威表 + block 字段。

    - ``_session_hashes: dict[sid, list[BlockHashState]]`` — session → 按
      hash_block_size 粒度保序的 BlockHashState 列表。与 SSM 共享同一份
      dict 引用：SAM 只读 / 切片（register 时由 SSM 写入初始 list，
      evict 时由 SSM trim / pop）。
    - ``_hash_state: dict[BlockHash, BlockHashState]`` — 基础 hash 全局反查。
      与 SSM 共享同一份 dict 引用：SAM 只读（allocate/hit 时填
      ``block_ids_per_group``），SSM 负责增删 entry 与字段维护。
    - ``block.sessions: set[str]`` — block → session 反向索引（替代原
      ``_block_sessions`` 3D 表），由本类在 allocate / cache-hit 路径写入，
      在 evict / hash 复用清理时 discard / clear。

    不再维护：``_sessions``（父子表，父子语义由上层维护）、
    ``_session_blocks`` / ``_block_sessions``（双向索引表）、
    ``_session_block_hash``（原始 hash 列表表）。
    """

    def __init__(self, kv_cache_manager: KVCacheManager):
        logger.info(
            "SAM: __init__ enter num_kv_cache_groups=%s block_size=%s hash_block_size=%s",
            kv_cache_manager.num_kv_cache_groups,
            tuple(sprc.block_size for sprc in kv_cache_manager.coordinator.single_type_managers),
            kv_cache_manager.block_pool.hash_block_size,
        )
        self.kv_cache_manager = kv_cache_manager
        self.num_kv_cache_groups = kv_cache_manager.num_kv_cache_groups
        self.block_size = tuple(
            manager.block_size * getattr(manager, "compress_ratio", 1)
            for manager in kv_cache_manager.coordinator.single_type_managers
        )
        self.hash_block_size = self.kv_cache_manager.block_pool.hash_block_size

        # 两张权威表（与 SSM 共享同一份 dict 引用）
        self._session_hashes: dict[str, list[BlockHashState]] = {}
        self._hash_state: dict[BlockHash, BlockHashState] = {}
        self._closed_requests: set[str] = set()
        kv_cache_manager.block_pool.on_block_hashes_removed = self.on_block_hashes_removed
        kv_cache_manager.block_pool.on_partial_block_cached = self.on_partial_block_cached

        # TTL 管理器（定时轮）
        self._ttl_manager = TTLManager(on_expired=self._on_ttl_expired, notify_func=self._notify_event)

        # 事件监听器列表
        self._event_listeners: list[SessionEventListener] = []

        self._session_state_manager = SessionStateManager(
            max_sessions=100,
            session_hash_state=self._session_hashes,
            hash_state=self._hash_state,
            apply_evict_kvblock_fn=self.apply_evict_kvblock,
        )

        # Session 控制器（三层编排：SAM 切片 → SSM 分类+改 state → SAM apply + SPM 远端）
        self._session_controller = SessionController(
            get_hash_states_for_range=self.get_session_hash_states_for_range,
            get_session_length=lambda sid: len(self._session_hashes.get(sid, ())),
            get_block_hashes_by_session=self._get_session_block_hash,
            execute_prefetch=self._execute_prefetch,
            close_task=self.close_task,
            apply_offload_kvblock=self.apply_offload_kvblock,
            apply_evict_kvblock=self.apply_evict_kvblock,
            ssm_classify_offload=self._session_state_manager.classify_offload_work,
            ssm_classify_evict=self._session_state_manager.classify_evict_work,
            spm_notify=self._notify_event,
        )
        logger.debug("SAM: __init__ done ttl_manager=%s ssm=%s controller=%s",
                     self._ttl_manager is not None,
                     self._session_state_manager is not None,
                     self._session_controller is not None)

    def request_owner_hint(self, request: Request) -> AgentHintParams | None:
        hint = get_agent_hint_params(request)
        if hint is not None and request.request_id in self._closed_requests:
            # Fence callbacks holding this Request object even after the
            # scheduler releases it and drops its request_id from the set.
            request._agent_hint_params = None
            return None
        return hint

    def on_blocks_allocated_for_request(
        self, request: Request, blocks: KVCacheBlocks, cached_blocks_len_before: tuple[int, ...] | None = None
    ) -> None:
        hint = self.request_owner_hint(request)
        if not hint or hint.session_id is None:
            return
        is_prefill = request.num_output_tokens == 0

        self._register_blocks_to_session(
            session_id=hint.session_id,
            blocks=blocks,
            ephemeral_range=compute_ephemeral_range(hint.cache_control),
            cached_blocks_len_before=cached_blocks_len_before,
            is_prefill=is_prefill,
            is_cache_hit=False,
        )

    def on_block_cache_hit_for_request(self, request: Request, blocks: KVCacheBlocks) -> None:
        hint = self.request_owner_hint(request)
        if hint is None or hint.session_id is None:
            logger.debug("SAM: on_block_cache_hit_for_request no hint/session, request=%s skipped", request.request_id)
            return

        self._register_blocks_to_session(
            session_id=hint.session_id,
            blocks=blocks,
            ephemeral_range=compute_ephemeral_range(hint.cache_control),
            cached_blocks_len_before=None,
            is_prefill=False,
            is_cache_hit=True,
        )

    def on_partial_block_cached(self, request: Request, block: KVCacheBlock, group_id: int, index: int) -> None:
        hint = self.request_owner_hint(request)
        if not hint or hint.session_id is None:
            return
        groups = tuple((block,) if gid == group_id else () for gid in range(self.num_kv_cache_groups))
        starts = tuple(index if gid == group_id else 0 for gid in range(self.num_kv_cache_groups))
        self._register_blocks_to_session(
            hint.session_id, KVCacheBlocks(groups), compute_ephemeral_range(hint.cache_control),
            starts, request.num_output_tokens == 0, False,
        )

    def _register_blocks_to_session(
        self,
        session_id: str,
        blocks: KVCacheBlocks,
        ephemeral_range: EphemeralRange | None,
        cached_blocks_len_before: tuple[int, ...] | None,
        is_prefill: bool,
        is_cache_hit: bool,
    ) -> None:
        """Bind committed entries, including partial aliases, to their session."""
        deadline = time.monotonic() + ephemeral_range.ttl if ephemeral_range and ephemeral_range.ttl > 0 else 0.0
        protected = False
        pool = self.kv_cache_manager.block_pool
        for group_id, group in enumerate(blocks.blocks):
            start = cached_blocks_len_before[group_id] if cached_blocks_len_before else 0
            scale = self.block_size[group_id] // self.hash_block_size
            for index, block in enumerate(group, start):
                if block.is_null or block.block_hash is None:
                    continue
                state = self._hash_state.get(get_block_hash(block.block_hash))
                bound = state is not None and session_id in state.ref_sessions
                if state is not None and bound:
                    state.add_block_id(group_id, block.block_id)
                for alias in pool.cached_block_hashes_by_block.get(block.block_id, ()):
                    alias_state = self._hash_state.get(get_block_hash(alias))
                    if alias_state is not None and session_id in alias_state.ref_sessions:
                        alias_state.add_block_id(group_id, block.block_id)
                        bound = True
                if not bound:
                    continue
                new_owner = session_id not in block.sessions
                if new_owner:
                    block.sessions.add(session_id)
                protect = (
                    ephemeral_range is not None and deadline > 0
                    and (is_prefill or is_cache_hit)
                    and index * scale <= ephemeral_range.block_offset
                )
                if protect:
                    protected = True
                if new_owner or (protect and deadline > block.ttl_expire_at):
                    self._update_block_meta(block.block_id, max(deadline, block.ttl_expire_at) if protect else None)

        if protected and ephemeral_range is not None:
            scale = lcm(*self.block_size) // self.hash_block_size
            end = min(
                (ephemeral_range.block_offset // scale + 1) * scale,
                self._session_state_manager.valid_prefix_length(session_id),
            )
            hashes = [state.block_hash for state in self._session_hashes.get(session_id, ())[:end]]
            if hashes:
                self._ttl_manager.register([], session_id, deadline, hashes)

    def _on_ttl_expired(self, block_id: int, session_id: str) -> None:
        """ephemeral block TTL 到期回调"""
        logger.debug(
            "SAM: _on_ttl_expired block=%d session=%s — clearing block TTL (session refs preserved)",
            block_id, session_id,
        )

        # 统一接口：TTL 到期只清除 block 的 TTL，不动两个引用计数
        # （session 引用仍在，num_session_refs 保持为 block.sessions
        # 的投影）。这会导致 block 的 is_ephemeral() 返回 False，
        # FreeKVCacheBlockQueue.on_block_meta_changed 自动重评估分区，
        # 剩余引用使 block 落入 B 区。
        self._update_block_meta(
            block_id,
            ttl_expire_at=0.0,
        )

    def on_block_hashes_removed(
        self, block: KVCacheBlock, keys: list[BlockHashWithGroupId], replacement: KVCacheBlock | None
    ) -> None:
        """Detach this slot before APC drops its identity, or transfer it on CoW."""
        for key in keys:
            state = self._hash_state.get(get_block_hash(key))
            if state is not None and state.remove_block_id(get_group_id(key), block.block_id):
                if replacement is not None:
                    state.add_block_id(get_group_id(key), replacement.block_id)
        if not block.num_session_refs and not block.ttl_expire_at:
            return
        if replacement is not None:
            replacement.sessions.update(block.sessions)
            self._update_block_meta(replacement.block_id, block.ttl_expire_at)
        if block.num_session_refs:
            block.sessions.clear()
        self._update_block_meta(block.block_id, 0.0)

    def get_session_hash_states_for_range(
        self,
        session_id: str,
        block_start: int,
        block_end: int,
    ) -> tuple[list[BlockHashState], int, int]:
        """expand + 切片 ``_session_hashes[sid]`` 返回 ``list[BlockHashState]``。

        返回 (states, expanded_start, expanded_end)：切片后的 state 列表及
        扩展后的区间（hash_block_size 粒度、左闭右开）。扩展后的区间供
        SSM ``classify_evict_work`` 做对应的 trim，保证 trim 范围与物理
        block 边界对齐（设计 §4.4 / §5）。
        """
        states = self._session_hashes.get(session_id)
        if not states:
            logger.debug(
                "SAM: get_session_hash_states_for_range session=%s no states, returning empty",
                session_id,
            )
            return [], 0, 0

        total = len(states)
        if block_end == -1:
            block_end = total
        block_end = min(block_end, total)

        if block_start >= block_end:
            logger.debug(
                "SAM: get_session_hash_states_for_range session=%s invalid range [%d,%d) (total=%d), empty",
                session_id, block_start, block_end, total,
            )
            return [], block_start, block_end

        expanded_start, expanded_end = self._expand_session_block_range(session_id, block_start, block_end)
        sliced = [
            state for state in states[expanded_start:expanded_end]
            if session_id in state.ref_sessions
        ]
        logger.debug(
            "SAM: get_session_hash_states_for_range session=%s req=[%d,%d) expanded=[%d,%d) total=%d returned=%d",
            session_id, block_start, block_end, expanded_start, expanded_end, total, len(sliced),
        )
        return sliced, expanded_start, expanded_end


    def _execute_prefetch(self, session_id: str, block_hashes: list[BlockHash]) -> int:
        """通知 SPM 创建远端预取任务。"""
        if not self.is_current_prefix(session_id, block_hashes):
            return 0
        logger.debug(
            "SAM: _execute_prefetch session=%s block_hashes=%d",
            session_id, len(block_hashes),
        )
        accepted = self._notify_event(
            "context_management_prefetch",
            session_id=session_id,
            block_hashes=block_hashes,
        )
        return len(block_hashes) if accepted is True else 0

    def is_current_prefix(self, session_id: str, hashes: list[BlockHash]) -> bool:
        states = self._session_hashes.get(session_id)
        return bool(
            hashes and states
            and len(hashes) <= self._session_state_manager.valid_prefix_length(session_id)
            and all(h == states[i].block_hash for i, h in enumerate(hashes))
        )

    def apply_evict_kvblock(
        self, session_id: str, work: list[tuple[BlockHashState, list[int]]], is_session_op: bool
    ) -> list[BlockHash]:
        """Detach the owner's matching resident copies. The allocator owns the pin count."""
        pool = self.kv_cache_manager.block_pool
        freed_hashes = []
        for state, block_ids in work:
            if state.ref_count == 0:
                freed_hashes.append(state.block_hash)
            for bid in block_ids:
                block = pool.blocks[bid]
                if not block.num_session_refs or session_id not in block.sessions or block.block_hash is None:
                    continue
                # A stale snapshot must never release a reused slot belonging to
                # another prefix of the same session. Partial aliases can still
                # keep this slot live for the owner after a range edit.
                keys = (block.block_hash, *pool.cached_block_hashes_by_block.get(bid, ()))
                if not any(get_block_hash(key) == state.block_hash for key in keys):
                    continue
                if any(
                    (remaining := self._hash_state.get(get_block_hash(key))) is not None
                    and session_id in remaining.ref_sessions
                    for key in keys
                ):
                    continue
                block.sessions.discard(session_id)
                self._update_block_meta(bid, 0.0 if not block.num_session_refs else None)

        entry = self._ttl_manager._entries.get((0, session_id))
        if entry is not None:
            released = {state.block_hash for state, _ in work}
            keep = [h for h in entry.block_hashes if h not in released]
            if not keep:
                self._ttl_manager.remove(block_id=0, session_id=session_id)
            elif len(keep) != len(entry.block_hashes):
                removed = [h for h in entry.block_hashes if h in released]
                entry.block_hashes = keep
                self._notify_event("session_ttl_expired", session_id=session_id, block_hashes=removed)
        return freed_hashes

    def _get_session_global_block_ids(
        self,
        session_id: str,
        block_start: int,
        block_end: int,
    ) -> tuple[tuple[list[int], ...], list[BlockHash]]:
        """将基础 hash block 范围映射为各 KV cache group 的物理 block id（设计 §4.7，改写）。

        从 ``_session_hashes[sid]`` 切片 BlockHashState，取
        ``state.block_ids_per_group``；同一物理 block_id 可能被多个 state
        共享（group 的 block_size > hash_block_size），per-group 去重保序。

        返回 (per-group block id tuple, union hash list)。
        """
        result: tuple[list[int], ...] = tuple([] for _ in range(self.num_kv_cache_groups))

        states = self._session_hashes.get(session_id)
        if not states:
            logger.warning(f"SAM: _get_session_global_block_ids no hash for session_id:{session_id}.")
            return result, []

        total = len(states)
        if block_end == -1:
            block_end = total
        block_end = min(block_end, total)

        # 防止负数下标被 Python 当成从末尾索引。
        if block_start < 0 or block_end < 0 or block_start >= block_end:
            logger.warning(
                "SAM: _get_session_global_block_ids invalid range for session %s: [%s, %s)",
                session_id, block_start, block_end,
            )
            return result, []

        # —— 用 _expand_session_block_range 扩展边界对齐物理 block ——
        expanded_start, expanded_end = self._expand_session_block_range(session_id, block_start, block_end)
        union_states = states[expanded_start:expanded_end]
        union_hashes = [s.block_hash for s in union_states]

        # per-group block_ids（去重，同一物理 block_id 可能被多个 state 共享）
        for state in union_states:
            for gid, bid in state.iter_block_ids():
                if bid not in result[gid]:
                    result[gid].append(bid)

        logger.debug(
            "SAM: _get_session_global_block_ids session=%s range=[%d,%d) expanded=[%d,%d) "
            "per_group_counts=%s union_hashes=%d",
            session_id, block_start, block_end, expanded_start, expanded_end,
            [len(g) for g in result], len(union_hashes),
        )
        return result, union_hashes

    def _get_session_block_hash(self, session_id: str, block_start: int, block_end: int) -> list[BlockHash]:
        """``_session_hashes[sid]`` 直接取，返回 ``[s.block_hash for s in states[start:end]]``。"""
        states = self._session_hashes.get(session_id)
        if not states:
            logger.debug("SAM: _get_session_block_hash session=%s no states, returning []", session_id)
            return []
        if block_end == -1:
            block_end = len(states)
        result = [s.block_hash for s in states[block_start:block_end]]
        logger.debug(
            "SAM: _get_session_block_hash session=%s range=[%d,%d) total=%d returned=%d",
            session_id, block_start, block_end, len(states), len(result),
        )
        return result

    def add_event_listener(self, listener: SessionEventListener):
        """注册事件监听器（SPM 调用）"""
        logger.debug("SAM: add_event_listener %r (total=%d)", listener, len(self._event_listeners) + 1)
        self._event_listeners.append(listener)

    def process_prefetch_req(self, num_unfinished_requests: int) -> None:
        """统一 prefetch 入口：调 SPM 处理预取，然后更新 SSM hash 位置为 HBM。"""
        logger.debug(
            "SAM: process_prefetch_req enter unfinished=%d listeners=%d",
            num_unfinished_requests, len(self._event_listeners),
        )
        for listener in tuple(self._event_listeners):
            handler = getattr(listener, "process_prefetch_req", None)
            if handler is not None:
                results = handler(num_unfinished_requests)
                n_results = len(results) if results else 0
                if n_results > 0:
                    logger.debug(
                        "SAM: process_prefetch_req listener=%r returned %d prefetch results",
                        listener, n_results,
                    )
                else:
                    logger.debug(
                        "SAM: process_prefetch_req listener=%r returned 0 prefetch results (no-op)",
                        listener,
                    )
                for session_id, block_hashes in results:
                    self._session_state_manager.process_prefetch_hashes(session_id, block_hashes)
                break
        else:
            logger.debug("SAM: process_prefetch_req no listener with process_prefetch_req handler")

    def _notify_event(self, event_type: str, **kwargs):
        """通知所有监听器"""
        ret = 0
        handler_count = 0
        for listener in tuple(self._event_listeners):
            handler = getattr(listener, f"on_{event_type}", None)
            if handler is None:
                continue
            handler_count += 1

            try:
                ret = handler(**kwargs)
            except Exception:
                logger.exception(
                    "SAM: _notify_event listener %r failed while handling %s kwargs=%s",
                    listener, event_type, list(kwargs.keys()),
                )
        logger.debug(
            "SAM: _notify_event type=%s listeners=%d handlers_invoked=%d",
            event_type, len(self._event_listeners), handler_count,
        )
        return ret

    def close_task(self, session_id: str) -> int:
        """Release locally retained history and fence requests already admitted."""
        requests = self._session_state_manager.take_active_requests(session_id)
        self._closed_requests.update(requests)
        self._session_controller.cancel_pending_edits(requests)
        self._notify_event("cancel_session_prefetch", session_id=session_id)

        states = self._session_hashes.get(session_id, [])
        work = self._session_state_manager.classify_evict_work(session_id, states, is_session_op=True)
        exclusive = work["hbm_and_remote_work"]
        detached = work["hbm_only_work"] + exclusive
        self.apply_evict_kvblock(session_id, detached, True)
        # A lease may also cover hashes from an older revision of the task.
        if (0, session_id) in self._ttl_manager._entries:
            self._ttl_manager.remove(0, session_id)
        # Only retire unpinned slots whose native lookup keys have no surviving
        # logical owners. An alias may be shared with a different local copy.
        pool = self.kv_cache_manager.block_pool
        evict_ids = set()
        for state, ids in exclusive:
            for bid in ids:
                block = pool.blocks[bid]
                if block.ref_cnt or block.num_session_refs or block.block_hash is None:
                    continue
                keys = (block.block_hash, *pool.cached_block_hashes_by_block.get(bid, ()))
                hashes = [get_block_hash(key) for key in keys]
                if state.block_hash in hashes and not any(h in self._hash_state for h in hashes):
                    evict_ids.add(bid)
        pool.evict_blocks(evict_ids)
        return len(detached)

    def on_request_completed(self, request_id: str, session_id: str | None) -> None:
        """请求完成回调 — 处理挂起 edits 并通知 SSM 会话不再活跃"""
        logger.debug(
            "SAM: on_request_completed request=%s session=%s",
            request_id, session_id,
        )
        if request_id in self._closed_requests:
            self._closed_requests.remove(request_id)
            return
        self._session_controller.on_request_completed(request_id)
        if session_id:
            self._session_state_manager.finish_request(session_id, request_id)
        else:
            logger.debug("SAM: on_request_completed request=%s no session_id, skip SSM inactive", request_id)

    def tick(self, now: float | None = None) -> None:
        """推进 TTL timer wheel，并在 LRU 满时尝试淘汰 session。由 scheduler 统一调用。"""
        logger.debug("SAM: tick enter now=%s", now)
        expired_before = len(self._ttl_manager._entries)
        self._ttl_manager.tick(now)
        expired_after = len(self._ttl_manager._entries)
        if expired_before != expired_after:
            logger.debug("SAM: tick expired %d TTL entries (now=%s)",
                        expired_before - expired_after, now)
        victim = self._session_state_manager.next_overflow_victim()
        if victim is not None:
            # The local metadata limit conveys no ownership over remote copies.
            self.close_task(victim)

    def register_agent_hint(
        self,
        request_id: str,
        session_id: str | None,
        context_management: ContextManagementParams | None,
    ) -> list[Any] | None:
        """register context management to session controller"""
        has_edits = context_management is not None and context_management.edits is not None
        edit_count = len(context_management.edits) if has_edits else 0
        logger.debug(
            "SAM: register_agent_hint request=%s session=%s has_edits=%s edit_count=%d",
            request_id, session_id, has_edits, edit_count,
        )
        if session_id and not (context_management and context_management.manage_request):
            self._session_state_manager.start_request(session_id, request_id)
        return self._session_controller.process_request_edits(request_id, session_id, context_management)

    def register_session_block_hash(self, session_id: str, block_hashes: list[BlockHash]) -> None:
        """register session block hash to session aware manager and session state manager.

        SSM 侧做 diff 注册（更新 _hash_state 的 ref_count/ref_sessions 并
        写入共享的 _session_hashes[sid]）；被移除 hash 的 state 层引用
        （减 ref / 归零删 entry）也由 SSM diff 完成。复用或移动时同步更新物理绑定。
        block_ids_per_group 在 on_blocks_allocated / on_block_cache_hit
        回调中按物理 block 填入。

        快速路径：
          - 长度相等且首尾匹配 → 完全 no-op（decode 多步常见）
          - append-only（new > prev 且前缀尾部匹配）→ 仅注册尾部新增
          - 其他（长度减少 / 前缀变化 / 首次注册）→ 走原全量 diff
        """
        # Rebuild original offsets from a complete request after a range release.
        if self._session_state_manager.clear_prefix_limit(session_id):
            self._session_state_manager.set_session_block_hashes(session_id, block_hashes)
            return
        prev_states = self._session_hashes.get(session_id, [])
        prev_count = len(prev_states)
        new_count = len(block_hashes)

        # 快速路径 1: 长度相等且首尾匹配 → 完全 no-op
        if new_count == prev_count and prev_count > 0:
            if (prev_states[0].block_hash == block_hashes[0]
                    and prev_states[-1].block_hash == block_hashes[-1]):
                logger.debug(
                    "SAM: register_session_block_hash session=%s no-op short-circuit (len=%d)",
                    session_id, new_count,
                )
                self._session_state_manager._lru.touch(session_id)
                return

        # 快速路径 2: append-only（前缀尾部匹配）→ 仅处理 tail
        if new_count > prev_count and prev_count > 0:
            if prev_states[-1].block_hash == block_hashes[prev_count - 1]:
                tail = block_hashes[prev_count:]
                logger.debug(
                    "SAM: register_session_block_hash session=%s append-only prev=%d new=%d tail=%d",
                    session_id, prev_count, new_count, len(tail),
                )
                self._session_state_manager.append_session_block_hashes(session_id, tail)
                return

        self._session_state_manager.set_session_block_hashes(session_id, block_hashes)

    def _update_block_meta(
        self,
        block_id: int,
        ttl_expire_at: float | None = None,
    ) -> None:
        """Update block TTL metadata and re-evaluate the free queue zone.

        session 引用计数不再单独维护：``block.num_session_refs`` 由
        ``len(block.sessions)`` 实时派生（设计 §7.1 决策），调用方在
        改完 ``block.sessions`` 后调本方法触发分区重评估；B 区驻留
        完全由 sessions 非空决定（offload 不动 sessions，替代旧
        ``is_offload_block`` / 双计数机制）。``ttl_expire_at`` 为 None
        表示不覆盖现有 TTL。
        """
        block_pool = self.kv_cache_manager.block_pool
        block = block_pool.blocks[block_id]
        if ttl_expire_at is not None:
            block.set_session_state(ttl_expire_at=ttl_expire_at)
        if block.ref_cnt == 0 and not block.is_null and block.prev_free_block is not None:
            block_pool.free_block_queue.on_block_meta_changed(block)
            logger.debug(
                "SAM: _update_block_meta block=%d ttl=%s ref_cnt=0 → re-evaluated free queue zone",
                block_id, ttl_expire_at,
            )

    def _expand_session_block_range(
        self,
        session_id: str,
        block_start: int,
        block_end: int,
    ) -> tuple[int, int]:
        """扩展左闭右开区间，使其包含所有 group 涉及的完整 block（保留，设计 §8.1）。

        处理 group 的 block_size > hash_block_size 时逻辑范围与物理 block
        边界对齐的问题：states[start:end] 是 hash_block_size 粒度切片，
        但物理 block_id 跨多个基础 hash 共享，扩展范围保证切片覆盖完整
        物理 block。

        输入和输出均为 hash_block_size 粒度，区间语义均为
        [block_start, block_end)。
        """
        assert block_start >= 0
        assert block_end >= block_start

        # 空区间没有涉及任何物理 block。
        if block_start == block_end:
            logger.debug(
                "SAM: _expand_session_block_range session=%s empty range [%d,%d), no-op",
                session_id, block_start, block_end,
            )
            return block_start, block_end

        states = self._session_hashes.get(session_id)
        if not states:
            logger.warning(f"SAM: _expand_session_block_range no hash for session_id:{session_id}.")
            return 0, 0

        base_block_count = len(states)

        alignment = lcm(*self.block_size) // self.hash_block_size
        expanded_start = block_start // alignment * alignment
        expanded_end = min((block_end + alignment - 1) // alignment * alignment, base_block_count)

        logger.debug(
            "SAM: _expand_session_block_range session=%s req=[%d,%d) → expanded=[%d,%d) (total=%d)",
            session_id, block_start, block_end, expanded_start, expanded_end, base_block_count,
        )
        return expanded_start, expanded_end

    def apply_offload_kvblock(
        self,
        session_id: str,
        hbm_work: list[BlockHash],
    ) -> None:
        """SAM 侧 HBM apply for offload（设计 §4.3，实现说明见 §8.7 决议）。

        offload 不动 ``block.sessions`` / ``ref_cnt`` / ``ref_count``：
        session 仍逻辑持有 block，只是数据下沉。block 何时真正释放回
        free queue 仍由 vLLM 原生 ``block.ref_cnt`` 决定；由于
        ``len(block.sessions) > 0``，block 在 free queue 中自然留在 B 区
        （``is_offload_block`` 及其后的双计数方案均已由 sessions 集合
        取代：B 区驻留完全由 sessions 非空派生，无独立标记位）。

        因此 HBM 侧唯一动作是：若启用 ``_ENABLE_OFFLOAD_TTL_PROTECT``，
        注册 offload TTL 保护（1h hash 维度免疫期）。offload TTL 与
        ephemeral TTL 独立：前者保护 hash 维度，后者保护 block 维度。
        """
        logger.info(
            "SAM: apply_offload_kvblock enter session=%s hbm_work=%d ttl_protect=%s",
            session_id, len(hbm_work), _ENABLE_OFFLOAD_TTL_PROTECT,
        )
        if not hbm_work:
            logger.info("SAM: apply_offload_kvblock session=%s empty hbm_work, no-op", session_id)
            return
        if _ENABLE_OFFLOAD_TTL_PROTECT:
            self._ttl_manager.register(
                block_infos=[],
                session_id=session_id,
                expire_at=time.monotonic() + 3600,
                protected_block_hashes=hbm_work,
            )
        logger.info(
            "SAM: apply_offload_kvblock [%s] first-offload states=%d (ttl_protect=%s)",
            session_id, len(hbm_work), _ENABLE_OFFLOAD_TTL_PROTECT,
        )


@dataclass
class TTLBlockEntry:
    block_id: int
    session_id: str
    ttl_expire_at: float
    block_hashes: list[BlockHash]
    update_SPM_only: bool = False


class TTLTimerWheel:
    """Best-effort timer wheel for TTL-protected free KV cache blocks.

    This class does not mutate the free-block queue. It only tracks when a
    block may become eligible for promotion out of zone C. Callers should
    validate that returned blocks are still in the free queue, then call
    FreeKVCacheBlockQueue.promote_to_zone_a/b() as appropriate.
    """

    def __init__(self, tick_count: int = 60):
        """Initialize the timer wheel.

        Parameters
        ----------
        tick_count : int
            Number of slots in the wheel. Each slot corresponds to one
            time unit (second). A block whose TTL expires at time T is
            placed in slot ``ceil(T) % tick_count``. Entries keep their
            absolute deadlines across rotations.
        """
        self.slots: list[list[TTLBlockEntry]] = [[] for _ in range(tick_count)]
        self.next_tick = 0
        self.tick_count = tick_count

        logger.info(f"Initialized TTLTimerWheel with {tick_count} slots.")

    def insert(self, block: TTLBlockEntry, expire_at: float) -> None:
        """Insert a block into the wheel at the slot corresponding to
        its expiration time.

        Parameters
        ----------
        block : TTLBlockEntry
            The block entry to track.
        expire_at : float
            Absolute timestamp (e.g. time.monotonic()) at which the
            block's TTL expires. The block is placed in slot
            ``ceil(expire_at) % tick_count``.
        """
        tick_index = ceil(expire_at) % self.tick_count
        self.slots[tick_index].append(block)

        logger.debug(
            f"Inserting block {block.block_id} into TTLTimerWheel, "
            f"block.session_id={block.session_id},"
            f"block.ttl_expire_at={block.ttl_expire_at:.2f}, "
        )

    def remove(self, block: TTLBlockEntry) -> None:
        """Remove a block from the wheel.

        Uses the block's ``ttl_expire_at`` to locate its slot.
        If the block has already been collected by ``advance()``
        (i.e. its TTL already expired), it won't be found in the
        wheel and a warning is logged instead of raising an error.

        Parameters
        ----------
        block : TTLBlockEntry
            The block entry to remove. Must be the same object that
            was passed to ``insert()`` (uses list.remove identity
            check).
        """
        tick_index = ceil(block.ttl_expire_at) % self.tick_count
        slot = self.slots[tick_index]
        try:
            slot.remove(block)
        except ValueError:
            logger.warning(
                "Block %d not found in slot %d (expire_at=%.2f), may have already expired.",
                block.block_id,
                tick_index,
                block.ttl_expire_at,
            )
            return

        logger.debug(
            "Removed block %d from TTLTimerWheel slot %d, session_id=%s, expire_at=%.2f.",
            block.block_id,
            tick_index,
            block.session_id,
            block.ttl_expire_at,
        )

    def advance(self, now: float) -> list[TTLBlockEntry]:
        """Inspect each elapsed slot at most once, even after a long idle period."""
        last_tick = int(now)
        first_tick = max(self.next_tick, last_tick - self.tick_count + 1)
        expired = []
        for tick in range(first_tick, last_tick + 1):
            slot = self.slots[tick % self.tick_count]
            if slot:
                expired.extend(entry for entry in slot if entry.ttl_expire_at <= now)
                slot[:] = [entry for entry in slot if entry.ttl_expire_at > now]
        self.next_tick = max(self.next_tick, last_tick + 1)
        return expired

class TTLManager:
    """Session block 的 TTL 管理器。

    为 session 中受 TTL 保护的 block 提供过期跟踪。每个 block 以
    ``(block_id, session_id)`` 为键，绑定一个绝对过期时间
    ``ttl_expire_at``。内部使用 TTLTimerWheel 做 best-effort 的
    过期发现，配合 ``_entries`` 字典做精确校验。

    核心流程：
      1. **register** — 将 block 注册到 timer wheel，同时通知 SPM
         该 block 处于 TTL 保护状态（"session_blocks_protected"）。
         若同一 key 已存在且新过期时间更晚，则更新；否则保留旧值。
      2. **tick** — 推进 timer wheel，收集已过期 entry。timer wheel
         按 slot 收集，同一 slot 内可能包含尚未真正过期的 entry
         （best-effort），因此 ``tick`` 会二次校验
         ``now >= entry.ttl_expire_at``，仅对确认过期的 entry 执行
         清理并回调 ``on_expired(block_id, session_id)``。
      3. **remove** — 显式移除某个 block 的 TTL 跟踪（如 session
         被主动释放），同时通知 SPM TTL 已失效
         （"session_ttl_expired"）。

    与 SPM 的交互：
      - register 时通过 ``_spm_notify_func("session_blocks_protected", ...)``
        通知 SPM block 处于 TTL 保护，避免 SPM 过早回收。
      - 过期或 remove 时通过 ``_spm_notify_func("session_ttl_expired", ...)``
        通知 SPM TTL 已失效，SPM 可据此决定是否回收该 session 的 block。
    """

    def __init__(
        self,
        on_expired: Callable[[int, str], None],
        notify_func: Callable[..., None],
    ):
        """
        Parameters
        ----------
        on_expired : Callable[[int, str], None]
            Block 过期时的回调，签名为 ``on_expired(block_id, session_id)``。
            调用方在此回调里执行实际的 block 释放 / zone 转换。
        notify_func : Callable[..., None]
            SPM 通知函数，用于向 SessionAwarePoolingManager 发送事件。
            register 时发送 "session_blocks_protected"，过期/remove 时
            发送 "session_ttl_expired"，使 SPM 感知 block 的 TTL 状态变化。
        """
        self._on_expired = on_expired
        self._spm_notify_func = notify_func
        self._entries: dict[tuple[int, str], TTLBlockEntry] = {}
        self._timer_wheel = TTLTimerWheel(tick_count=3600)

        logger.info("TTLManager initialized with on_expired=%s", getattr(on_expired, "__name__", repr(on_expired)))

    def register(
        self,
        block_infos: list[tuple(int, list[BlockHash])],
        session_id: str,
        expire_at: float,
        protected_block_hashes: list[BlockHash] = None,
    ) -> None:
        """注册或更新一个 block 的 TTL。

        如果 ``(block_id, session_id)`` 已存在：
          - 当新的 ``expire_at`` 比旧的更晚时，先从 timer wheel 移除旧
            entry，更新 expire_at 后重新插入；
          - 否则忽略（保留更晚的过期时间）。
        如果不存在：创建新的 TTLBlockEntry 并插入 timer wheel。
        """
        protected_hash_len = 0
        if protected_block_hashes is not None and len(protected_block_hashes) > 0:
            block_infos.append((0, protected_block_hashes))
            protected_hash_len = len(protected_block_hashes)
        else:
            return

        logger.debug(f"TTL Manager: working to register {len(block_infos)} blocks into timer wheel")
        for block_info in block_infos:
            key = (block_info[0], session_id)
            if key in self._entries:
                old_entry = self._entries[key]
                if expire_at > old_entry.ttl_expire_at:
                    self._timer_wheel.remove(old_entry)
                    old_entry.ttl_expire_at = expire_at
                    old_entry.block_hashes = block_info[1]
                    self._timer_wheel.insert(old_entry, expire_at)

            else:
                entry = TTLBlockEntry(
                    block_id=block_info[0], session_id=session_id, ttl_expire_at=expire_at, block_hashes=block_info[1]
                )
                self._entries[key] = entry
                self._timer_wheel.insert(entry, expire_at)
        logger.info(
            f"Register session id {session_id} with ttl {expire_at} and protected hash length {protected_hash_len} in TTL Manager"
        )

        protected_key = (0, session_id)
        if protected_key in self._entries:
            entry = self._entries[protected_key]
            self._spm_notify_func("session_blocks_protected", session_id=session_id, block_hashes=entry.block_hashes)

    def remove(self, block_id: int, session_id: str, is_notify_spm: bool = True) -> None:
        """显式移除一个 block 的 TTL 跟踪。

        同时从 ``_entries`` 和 timer wheel 中删除。如果不存在则静默忽略。
        """
        key = (block_id, session_id)
        if key in self._entries:
            entry = self._entries.pop(key)
            self._timer_wheel.remove(entry)
            if block_id == 0 and is_notify_spm:
                self._spm_notify_func("session_ttl_expired", session_id=session_id, block_hashes=entry.block_hashes)
        else:
            logger.warning(f"Could not find block_id {block_id} and session id {session_id} in TTL Manager")

    def tick(self, now: float | None = None) -> None:
        """推进 timer wheel，处理所有已过期的 entry。

        对每个由 timer wheel 收集到的过期 entry，先校验 ``now >= expire_at``
        （timer wheel 是 best-effort，slot 里可能含尚未真正过期的 entry），
        然后从 ``_entries`` 移除并调用 ``on_expired`` 回调。

        Parameters
        ----------
        now : float, optional
            当前时间戳，默认 ``time.monotonic()``。
        """
        now = now if now is not None else time.monotonic()
        expired_entries = self._timer_wheel.advance(now)
        for entry in expired_entries:
            if now >= entry.ttl_expire_at:
                self._entries.pop((entry.block_id, entry.session_id), None)
                if entry.block_id == 0:
                    self._spm_notify_func(
                        "session_ttl_expired", session_id=entry.session_id, block_hashes=entry.block_hashes
                    )
                else:
                    self._on_expired(entry.block_id, entry.session_id)


def example_expired_callback(block_id: int, session_id: str) -> None:
    logger.info(f"block_id {block_id} and session_id {session_id} is processing on TTL expiration")


class SessionController:
    """Executor for ``context_management.edits`` — 三层编排者（设计 §3.3 / §7.3）。

    Processes the ``context_management.edits`` carried by a request,
    executing them immediately or deferring them until the request
    finishes based on the ``manage_request`` flag.

    Controller 只做编排，不做分类、不改 state、不直接改 block：
      1. 调 SAM 切片（expand + 切 ``_session_hashes``）拿 ``list[BlockHashState]``；
      2. 把 states 传给 SSM 分类 + 改 state（ref_count / ref_sessions /
         offload_count / 增删 _hash_state / trim _session_hashes）；
      3. 拿 SSM 返回的 work items 分发：HBM work 给 SAM（apply block+TTL），
         远端 work 给 SPM（通过事件通知）。

    Callbacks（构造时注册）:
    ----------------------------------------------------------------------
    SAM-side:
      ``get_hash_states_for_range``  (session_id, block_start, block_end)
          -> (list[BlockHashState], expanded_start, expanded_end)
      ``execute_prefetch``           (session_id, block_hashes) -> int
      ``apply_offload_kvblock``      (session_id, hbm_work) -> None
      ``apply_evict_kvblock``        (session_id, work, is_session_op) -> list[BlockHash]
          返回 freed_hashes（ref_count 归 0 的独占 hash），Controller 据此
          通知 SPM 删除远端数据。
    SSM-side:
      ``ssm_classify_offload``  (session_id, states) -> OffloadWork dict
      ``ssm_classify_evict``    (session_id, states, is_session_op, start, end) -> EvictWork dict
    Query:
      ``get_block_hashes_by_session`` (session_id, block_start, block_end) -> list[BlockHash]
          用于 block 范围合法性校验（total length）与 prefetch hash 解析。
    Event:
      ``spm_notify`` (event_type, **kwargs) -> None
          SAM 的事件分发入口（监听者为 SPM），用于 offload / evict 的远端动作。
    """

    def __init__(
        self,
        *,
        get_hash_states_for_range: Callable[..., tuple[list[BlockHashState], int, int]],
        get_session_length: Callable[[str], int],
        get_block_hashes_by_session: Callable[[str, int, int], list[BlockHash]],
        execute_prefetch: Callable[..., int],
        close_task: Callable[[str], int],
        apply_offload_kvblock: Callable[..., None],
        apply_evict_kvblock: Callable[..., list[BlockHash]],
        ssm_classify_offload: Callable[..., dict],
        ssm_classify_evict: Callable[..., dict],
        spm_notify: Callable[..., None],
    ):
        self._get_hash_states_for_range = get_hash_states_for_range
        self._get_session_length = get_session_length
        self._get_block_hashes_by_session = get_block_hashes_by_session
        self._execute_prefetch = execute_prefetch
        self._close_task = close_task
        self._apply_offload_kvblock = apply_offload_kvblock
        self._apply_evict_kvblock = apply_evict_kvblock
        self._ssm_classify_offload = ssm_classify_offload
        self._ssm_classify_evict = ssm_classify_evict
        self._spm_notify = spm_notify

        # request_id → [(edit, session_id), ...]
        self._pending_edits: dict[str, list[tuple[ContextManagementEditsParams, str]]] = {}

        logger.info("SessionController initialized.")

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def process_request_edits(
        self,
        request_id: str,
        session_id: str | None,
        context_management: ContextManagementParams | None,
    ) -> list[EditResponse] | None:
        """处理请求携带的 context_management edits。

        Parameters
        ----------
        request_id : str
            请求唯一标识。
        session_id : str | None
            请求所属的 session。为 None 时直接忽略 edits。
        context_management : ContextManagementParams | None
            请求中的 context_management 字段。
        """
        if context_management is None or context_management.edits is None:
            return

        if session_id is None:
            logger.warning("request %s has context_management.edits but no session_id, skipping.", request_id)
            return

        if context_management.manage_request:
            # 管理请求：不执行请求本身，直接执行所有 edits
            logger.info(
                "Processing manage_request edits for request %s, session %s, %d edits.",
                request_id,
                session_id,
                len(context_management.edits),
            )
            edit_results = []
            for edit in context_management.edits:
                edit_results.append(self._execute_single_edit(edit, session_id))
                if edit_results[-1].op_status:
                    logger.info(
                        f"Context management result: session {session_id} type {edit.type} "
                        f"status {edit_results[-1].op_status} "
                        f"block start {edit.block_start} block end (not included) {edit.block_end} "
                        f"actual_op_block_num {edit_results[-1].actual_op_block_num}"
                    )
                else:
                    logger.info(
                        f"Context management result: session {session_id} type {edit.type} "
                        f"status {edit_results[-1].op_status} "
                        f"block start {edit.block_start} block end (not included) {edit.block_end} "
                        f"reason {edit_results[-1].fail_reason}"
                    )
            return edit_results
        else:
            # 普通请求：记录 edits，在请求完成后执行
            logger.info(
                "Deferring %d edits for request %s, session %s. Prefetch will not be performed after request finish",
                len(context_management.edits),
                request_id,
                session_id,
            )
            self._pending_edits[request_id] = [
                (edit, session_id) for edit in context_management.edits if edit.type not in ("prefetch", "close_task")
            ]

    def cancel_pending_edits(self, requests: set[str]) -> None:
        for request_id in requests:
            self._pending_edits.pop(request_id, None)

    def on_request_completed(self, request_id: str) -> None:
        """请求完成后执行其挂起的 edits。"""
        pending = self._pending_edits.pop(request_id, None)
        if pending is None:
            return

        logger.info("Executing %d deferred edits for completed request %s.", len(pending), request_id)
        for edit, session_id in pending:
            result = self._execute_single_edit(edit, session_id)
            if result.op_status:
                logger.info(
                    f"Context management result: session {session_id} type {edit.type} "
                    f"status {result.op_status} "
                    f"block start {edit.block_start} block end (not included) {edit.block_end} "
                    f"actual_op_block_num {result.actual_op_block_num}"
                )
            else:
                logger.info(
                    f"Context management result: session {session_id} type {edit.type} "
                    f"status {result.op_status} "
                    f"block start {edit.block_start} block end (not included) {edit.block_end} "
                    f"reason {result.fail_reason}"
                )

    # ------------------------------------------------------------------
    #  Internal
    # ------------------------------------------------------------------
    def _execute_single_edit(
        self,
        edit: ContextManagementEditsParams,
        session_id: str,
    ) -> EditResponse:
        """Translate inclusive wire offsets once, keeping request parameters immutable."""
        result = EditResponse(session_id=session_id, type=edit.type, op_status=False)
        if edit.type == "close_task":
            if edit.target != "session" or edit.block_start is not None or edit.block_end is not None:
                result.fail_reason = "close_task requires target=session without block offsets"
                return result
            result.expected_op_block_num = self._get_session_length(session_id)
            result.actual_op_block_num = self._close_task(session_id)
            result.op_status = True
            return result
        if edit.type not in ("offload", "prefetch", "evict"):
            result.fail_reason = f"unsupported edit type {edit.type}"
            return result

        if edit.target not in ("session", "messages", "tools"):
            result.fail_reason = f"unsupported edit target {edit.target}"
            return result
        whole_session = edit.target == "session"
        length = self._get_session_length(session_id)
        if whole_session:
            if edit.block_start not in (None, 0) or edit.block_end not in (None, length - 1):
                result.fail_reason = "session edits must cover the whole session"
                return result
            start, end = 0, length
        else:
            if type(edit.block_start) is not int or type(edit.block_end) is not int:
                result.fail_reason = "range edits require integer block_start and block_end"
                return result
            start, end = edit.block_start, edit.block_end + 1
        if length == 0 or not 0 <= start < end <= length:
            result.fail_reason = f"invalid block range [{start}, {end}) for session length {length}"
            return result

        result.expected_op_block_num = end - start
        if edit.type == "prefetch":
            if start:
                result.fail_reason = "prefetch requires a prefix starting at block zero"
                return result
            hashes = self._get_block_hashes_by_session(session_id, start, end)
            if not self._execute_prefetch(session_id, hashes):
                result.fail_reason = "prefetch was not accepted by the cache backend"
                return result
            result.op_status = True
            result.queued_op_block_num = len(hashes)
            return result

        self._spm_notify("cancel_session_prefetch", session_id=session_id)
        states, start, end = self._get_hash_states_for_range(session_id, start, end)
        if edit.type == "offload":
            work = self._ssm_classify_offload(session_id, states)
            self._apply_offload_kvblock(session_id, work["hbm_work"])
            if work["remote_work"]:
                self._spm_notify("context_management_offload", block_hashes=work["remote_work"])
        else:
            work = self._ssm_classify_evict(session_id, states, whole_session, start, end)
            freed = self._apply_evict_kvblock(
                session_id, work["hbm_only_work"] + work["hbm_and_remote_work"], whole_session
            )
            if freed:
                self._spm_notify("session_blocks_removed", session_id=session_id, block_hashes=freed)
                self._spm_notify("context_management_evict", block_hashes=freed)
        result.op_status = True
        result.actual_op_block_num = len(states) - len(work["skipped"])
        return result

def compute_ephemeral_range(
    cache_control: CacheControlParams,
) -> EphemeralRange | None:
    if cache_control is None or cache_control.type != "ephemeral":
        return None
    ttl = cache_control.ttl
    offset = cache_control.block_offset if cache_control.block_offset is not None else 0
    if type(offset) is not int or offset < 0 or type(ttl) not in (float, int):
        return None
    if not 0 < ttl <= 3600 or not isfinite(ttl):
        return None
    return EphemeralRange(block_offset=offset, ttl=ttl)

@dataclass
class BlockHashState:
    """Complete state of a single block hash — reference tracking + offload phase counter.

    SSM is agnostic about the concrete cache location of a hash; it only
    maintains an offload phase counter:
    - 0: not offloaded (HBM)
    - 1: offloaded one level
    - 2: sunk to bottom, reached the cap, cannot offload further (entering
      this phase triggers SPM notification to release remote data)

    Each group stores one resident block ID inline. A set is allocated only
    when APC holds multiple copies of the same content in the same group.
    Partial aliases may bind multiple content keys to one physical slot.
    """
    block_hash: BlockHash
    ref_count: int = 0
    ref_sessions: set[str] = field(default_factory=set)
    offload_count: int = 0
    max_offload_count: int = 2
    # Indexed by cache group. None means no resident copy.
    block_ids_per_group: list[int | set[int] | None] = field(default_factory=list)

    def add_ref(self, session_id: str) -> bool:
        """Add a session reference. Returns whether offload_count was reset."""
        if session_id in self.ref_sessions:
            return False
        self.ref_count += 1
        self.ref_sessions.add(session_id)
        if self.offload_count != 0:
            self.offload_count = 0
            return True  # was reset from offloaded state back to HBM
        return False  # already in HBM (offload_count == 0)

    def remove_ref(self, session_id: str) -> bool:
        """Remove a session reference. Returns True when fully released (ref_count hit 0)."""
        self.ref_sessions.remove(session_id)
        self.ref_count -= 1
        return self.ref_count == 0

    def offload_once(self) -> bool:
        """Advance one offload phase. Returns whether SPM must be notified
        (transition 1 -> 2).

        0 -> 1: internal state advance only, no SPM notification
                (data may still be in local cache).
        1 -> 2: sunk to bottom; SPM must be notified to actually release
                the remote data.
        Already at 2 (>= max): cannot offload further, returns False.
        """
        if self.offload_count >= self.max_offload_count:
            return False
        self.offload_count += 1
        return self.offload_count == self.max_offload_count

    def is_shared_with_active_session(self, requesting_session: str, is_active_fn) -> bool:
        """Check whether the hash is shared by another active session
        (multi-session protection check).
        """
        if self.ref_count <= 1:
            return False
        return any(sid != requesting_session and is_active_fn(sid) for sid in self.ref_sessions)

    def add_block_id(self, group_id: int, block_id: int) -> None:
        groups = self.block_ids_per_group
        if group_id >= len(groups):
            groups.extend([None] * (group_id + 1 - len(groups)))
        current = groups[group_id]
        if current is None:
            groups[group_id] = block_id
        elif isinstance(current, set):
            current.add(block_id)
        elif current != block_id:
            groups[group_id] = {current, block_id}

    def remove_block_id(self, group_id: int, block_id: int) -> bool:
        if group_id >= len(self.block_ids_per_group):
            return False
        current = self.block_ids_per_group[group_id]
        if isinstance(current, set):
            if block_id not in current:
                return False
            current.remove(block_id)
            if len(current) == 1:
                self.block_ids_per_group[group_id] = next(iter(current))
        elif current == block_id:
            self.block_ids_per_group[group_id] = None
        else:
            return False
        return True

    def iter_block_ids(self):
        for group_id, ids in enumerate(self.block_ids_per_group):
            if isinstance(ids, set):
                for block_id in ids:
                    yield group_id, block_id
            elif ids is not None:
                yield group_id, ids

    def snapshot_block_ids(self) -> list[int]:
        return [bid for _, bid in self.iter_block_ids()]

    def clear_block_ids(self) -> None:
        self.block_ids_per_group.clear()


class SessionLRU:
    """Session LRU container — pure data structure, unaware of hash-level state.

    Maintains two indexes:
      - ``_lru``: OrderedDict[sid -> last_touch_ts], iteration order is the LRU
        order (older entries first)
      - ``_session_hash_count``: sid -> hash count, used as the evict-candidate
        ordering key (fewer hashes evicted first)

    Candidate selection rule: exclude active sessions -> sort by hash_count
    ascending -> ties keep LRU order.
    """

    def __init__(self, max_sessions: int = 1000):
        self._lru: OrderedDict[str, float] = OrderedDict()
        self._session_hash_count: dict[str, int] = {}
        self.max_sessions = max_sessions

    def touch(self, session_id: str) -> None:
        """Move session to the end (most recently used)."""
        if session_id in self._lru:
            self._lru.move_to_end(session_id)
        else:
            self._lru[session_id] = time.monotonic()

    def remove(self, session_id: str) -> None:
        """Drop session from both LRU and hash-count index."""
        self._lru.pop(session_id, None)
        self._session_hash_count.pop(session_id, None)

    def set_hash_count(self, session_id: str, count: int) -> None:
        """Update hash count used as evict ordering key."""
        self._session_hash_count[session_id] = count

    def is_managed(self, session_id: str) -> bool:
        return session_id in self._lru

    def get_evict_candidates(
        self,
        count: int = 1,
        active_session_ids: Set[str] | None = None,
    ) -> list[str]:
        """Return up to ``count`` inactive sessions, least-hash-count first.

        Ties on hash_count preserve LRU order (stable sort keeps older
        entries first).
        """
        active = active_session_ids or set()
        if count == 1:
            oldest = min((sid for sid in self._lru if sid not in active),
                         key=lambda sid: self._session_hash_count.get(sid, 0), default=None)
            return [oldest] if oldest is not None else []
        candidates = [sid for sid in self._lru if sid not in active]
        candidates.sort(key=lambda sid: self._session_hash_count.get(sid, 0))
        return candidates[:count]

    def __len__(self) -> int:
        return len(self._lru)

    def __contains__(self, session_id: str) -> bool:
        return session_id in self._lru


class SessionStateManager:
    """Session state manager — hash 维度状态权威 + LRU 驱逐自编排。

    SSM 共享 SAM 的两张表（构造时传入同一份 dict 引用）：
      - ``_session_hash_state: dict[sid, list[BlockHashState]]``：session →
        BlockHashState 列表（保序）。SAM 写入初始 list，SSM 负责
        trim / pop（evict / LRU 驱逐时）。
      - ``_hash_state: dict[BlockHash, BlockHashState]``：hash → state
        全局反查。SAM 创建 entry（register 时），SSM 负责增删 entry
        + 改字段（ref_count / ref_sessions / offload_count）。

    SSM 是 state 的权威维护者：分类时读 state 字段做分类，同时改
    state（ref_count / ref_sessions / offload_count / 增删 _hash_state /
    trim / pop _session_hash_state）。SSM 不直接改 HBM block
    （``block.sessions`` / ``set_session_state``），HBM apply 通过
    callback 调 SAM 完成。

    SSM 不感知父子 session —— 只处理传入的单个 ``session_id``。LRU
    驱逐也只处理单个 top-level session，children 由上层维护。
    """

    def __init__(
        self,
        max_sessions: int = 1000,
        session_hash_state: dict[str, list[BlockHashState]] | None = None,
        hash_state: dict[BlockHash, BlockHashState] | None = None,
        apply_evict_kvblock_fn: Callable[[str, list[tuple[BlockHashState, list[int]]], bool], list[BlockHash]] | None = None,
    ):
        logger.info(
            "SSM: __init__ max_sessions=%d shared_session_hash_state=%s shared_hash_state=%s "
            "has_evict_kvblock_cb=%s",
            max_sessions,
            session_hash_state is not None,
            hash_state is not None,
            apply_evict_kvblock_fn is not None,
        )
        self._session_hash_state: dict[str, list[BlockHashState]] = (
            session_hash_state if session_hash_state is not None else {}
        )
        self._hash_state: dict[BlockHash, BlockHashState] = (
            hash_state if hash_state is not None else {}
        )
        self._lru = SessionLRU(max_sessions=max_sessions)
        self._active_requests: dict[str, set[str]] = {}
        self._prefix_limits: dict[str, int] = {}

        self._apply_evict_kvblock_fn = apply_evict_kvblock_fn
        logger.debug(
            "SSM: __init__ done active_session_ids=%s lru_len=%d total_hash_state=%d",
            self._active_requests.keys(),
            len(self._lru),
            len(self._hash_state),
        )

    # ════════════════════════════════════════════════════════════════
    # Active session tracking
    # ════════════════════════════════════════════════════════════════

    def start_request(self, session_id: str, request_id: str) -> None:
        self._active_requests.setdefault(session_id, set()).add(request_id)

    def take_active_requests(self, session_id: str) -> set[str]:
        return self._active_requests.pop(session_id, set())

    def finish_request(self, session_id: str, request_id: str) -> None:
        requests = self._active_requests.get(session_id)
        if requests is not None:
            requests.discard(request_id)
            if not requests:
                del self._active_requests[session_id]

    def _is_session_active(self, session_id: str) -> bool:
        return session_id in self._active_requests

    def valid_prefix_length(self, session_id: str) -> int:
        return self._prefix_limits.get(session_id, len(self._session_hash_state.get(session_id, ())))

    def clear_prefix_limit(self, session_id: str) -> bool:
        return self._prefix_limits.pop(session_id, None) is not None

    def set_session_block_hashes(
        self, session_id: str, new_hashes: list[BlockHash],
    ) -> None:
        """Diff-register hashes: update BlockHashState ref_count/ref_sessions
        and rewrite the shared ``_session_hash_state[session_id]`` list.

        Diff strategy (only handle added/removed, leave common alone):
          - removed (old - new): decrement ref_count; if 0, del _hash_state.
          - added   (new - old): create state or add_ref (resets offload_count).
          - common  (old & new): untouched — avoids resetting offload_count
            of a long-held hash or triggering state delete-then-recreate.

        调用时点：scheduler 在 on_request_scheduled 中对本轮请求的全部
        hash 调用（先于 allocate/cache-hit 回调），因此
        ``BlockHashState.block_ids_per_group`` 此时尚未填充（全 None），
        由 SAM 在后续回调中填入实际 block_id。
        """
        old_states = [
            state for state in self._session_hash_state.get(session_id, ())
            if session_id in state.ref_sessions
        ]
        old_hashes = {s.block_hash for s in old_states}
        new_set = set(new_hashes)

        removed = [s for s in old_states if s.block_hash not in new_set]
        added = [h for h in new_hashes if h not in old_hashes]
        logger.debug(
            "SSM: set_session_block_hashes enter [%s] old=%d new=%d added=%d removed=%d common=%d",
            session_id, len(old_states), len(new_hashes), len(added), len(removed),
            len(old_hashes & new_set),
        )
        if removed or added:
            logger.debug("SSM: set_session_block_hashes [%s] %d -> %d hashes (added=%d, removed=%d)",
                         session_id, len(old_states), len(new_hashes), len(added), len(removed))
        else:
            logger.debug("SSM: set_session_block_hashes [%s] no diff, common=%d", session_id, len(old_hashes))

        detached = []
        for state in removed:
            detached.append((state, state.snapshot_block_ids()))
            if state.remove_ref(session_id):
                del self._hash_state[state.block_hash]
        if detached and self._apply_evict_kvblock_fn is not None:
            self._apply_evict_kvblock_fn(session_id, detached, False)

        new_count = 0
        reset_count = 0
        new_state_list: list[BlockHashState] = []
        for h in new_hashes:
            state = self._hash_state.get(h)
            if h in old_hashes:
                # common：沿用旧 state 对象（同一份引用，block_ids 保留）
                assert state is not None
            elif state is not None:
                # added 且全局已存在（其他 session 引用过）：add_ref
                if state.add_ref(session_id):
                    reset_count += 1
            else:
                state = BlockHashState(
                    block_hash=h, ref_count=1, ref_sessions={session_id},
                    offload_count=0,
                )
                self._hash_state[h] = state
                new_count += 1
            new_state_list.append(state)

        # SAM 侧写 _session_hashes：SSM 是共享表的权威维护者（设计 §3.1），
        # list 保序 = hash_block_size 粒度的位置顺序。
        self._session_hash_state[session_id] = new_state_list

        if new_count or reset_count:
            logger.debug("SSM: set_session_block_hashes [%s] %d new global entries, %d reset to HBM, total managed hashes=%d",
                         session_id, new_count, reset_count, len(self._hash_state))
        self._lru.set_hash_count(session_id, len(new_hashes))
        self._lru.touch(session_id)

    def append_session_block_hashes(
        self, session_id: str, tail_hashes: list[BlockHash],
    ) -> None:
        """Append-only fast path: register only the tail hashes that were
        added since the last registration.

        Caller (SAM.register_session_block_hash) guarantees:
          - tail_hashes is the suffix beyond the previously registered count
          - the previously registered prefix is unchanged

        Complexity: O(len(tail_hashes)) instead of O(n) full diff.
        """
        state_list = self._session_hash_state.get(session_id)
        if state_list is None:
            # Should not happen if caller checked prev_count > 0, but fall
            # back safely to full registration.
            logger.debug(
                "SSM: append_session_block_hashes [%s] no existing list, fall back to full set",
                session_id,
            )
            self.set_session_block_hashes(session_id, tail_hashes)
            return

        new_count = 0
        reset_count = 0
        for h in tail_hashes:
            state = self._hash_state.get(h)
            if state is not None:
                if state.add_ref(session_id):
                    reset_count += 1
            else:
                state = BlockHashState(
                    block_hash=h, ref_count=1, ref_sessions={session_id},
                    offload_count=0,
                )
                self._hash_state[h] = state
                new_count += 1
            state_list.append(state)

        if new_count or reset_count:
            logger.debug(
                "SSM: append_session_block_hashes [%s] tail=%d new_global=%d reset=%d total=%d",
                session_id, len(tail_hashes), new_count, reset_count, len(state_list),
            )
        self._lru.set_hash_count(session_id, len(state_list))
        self._lru.touch(session_id)

    # ════════════════════════════════════════════════════════════════
    # Classify offload work — Controller 调用
    # ════════════════════════════════════════════════════════════════

    def classify_offload_work(
        self, session_id: str, states: list[BlockHashState],
    ) -> dict[str, list]:
        """Classify states for offload + advance offload_count at classify time.

        State attributes are updated here (SSM owns them): ``offload_count``
        is advanced via ``offload_once()`. ``block_ids_per_group`` 仅做快照
        不清空 —— offload 不动 block.sessions，HBM 物理绑定仍然有效。

        Returns OffloadWork dict:
          - ``hbm_work``:   [state.block_hash for state in first_offload_states]
                            offload_count 0→1, Controller → sam.apply_offload_kvblock
          - ``remote_work``: [state.block_hash for state in second_offload_states]
                            offload_count 1→2, Controller → spm.on_context_management_offload
          - ``skipped``:    [state for state in active_shared_or_max_reached]
                            no change
        """
        logger.debug(
            "SSM: classify_offload_work enter [%s] states=%d active_sessions=%s",
            session_id, len(states), self._active_requests.keys(),
        )
        hbm_work: list[BlockHash] = []
        remote_work: list[BlockHash] = []
        skipped: list[BlockHashState] = []
        skip_reasons: dict[str, int] = {}
        for state in states:
            if state.is_shared_with_active_session(session_id, self._is_session_active):
                skipped.append(state)
                skip_reasons["active_share"] = skip_reasons.get("active_share", 0) + 1
                continue
            if state.offload_count >= state.max_offload_count:
                skipped.append(state)
                skip_reasons["max_reached"] = skip_reasons.get("max_reached", 0) + 1
                continue
            reached_bottom = state.offload_once()
            if reached_bottom:
                remote_work.append(state.block_hash)
            else:
                hbm_work.append(state.block_hash)

        logger.info("SSM: classify_offload_work [%s] hbm=%d remote=%d skipped=%d",
                     session_id, len(hbm_work), len(remote_work), len(skipped))
        if skip_reasons:
            logger.debug("SSM: classify_offload_work [%s] skip_breakdown=%s", session_id, skip_reasons)
        self._lru.touch(session_id)
        return {"hbm_work": hbm_work, "remote_work": remote_work, "skipped": skipped}

    # ════════════════════════════════════════════════════════════════
    # Classify evict work — Controller 调用
    # ════════════════════════════════════════════════════════════════

    def classify_evict_work(
        self,
        session_id: str,
        states: list[BlockHashState],
        is_session_op: bool | None = None,
        start: int | None = None,
        end: int | None = None,
    ) -> dict[str, list[tuple[BlockHashState, list[int]]]]:
        """Detach this owner even when other owners still have active requests."""
        shared = []
        exclusive = []
        for state in states:
            if session_id not in state.ref_sessions:
                continue
            ids = state.snapshot_block_ids()
            if state.remove_ref(session_id):
                state.clear_block_ids()
                del self._hash_state[state.block_hash]
                exclusive.append((state, ids))
            else:
                shared.append((state, ids))

        history = self._session_hash_state.get(session_id, [])
        if is_session_op or (start == 0 and end == len(history)):
            self._session_hash_state.pop(session_id, None)
            self._prefix_limits.pop(session_id, None)
            self._lru.remove(session_id)
        else:
            assert start is not None and end is not None
            self._prefix_limits[session_id] = min(start, self.valid_prefix_length(session_id))
            # Leave positions intact for subsequent harness edits against this
            # revision. Released entries have no reference from this session.
            self._lru.touch(session_id)
        return {"hbm_only_work": shared, "hbm_and_remote_work": exclusive, "skipped": []}

    def process_prefetch_hashes(
        self, session_id: str, block_hashes: list[BlockHash],
    ) -> None:
        """Reset offload_count of the input hashes back to 0 (HBM)."""
        logger.debug(
            "SSM: process_prefetch_hashes enter [%s] block_hashes=%d hash_state_size=%d lru_managed=%s",
            session_id, len(block_hashes), len(self._hash_state),
            self._lru.is_managed(session_id),
        )
        if not block_hashes:
            logger.debug("SSM: process_prefetch_hashes [%s] empty input, no-op", session_id)
            return
        reset_count = 0
        not_found_count = 0
        for h in block_hashes:
            state = self._hash_state.get(h)
            if state is None:
                not_found_count += 1
                continue
            if state.offload_count != 0:
                state.offload_count = 0
                reset_count += 1
        logger.info("SSM: process_prefetch_hashes [%s] reset %d / %d hashes to HBM",
                     session_id, reset_count, len(block_hashes))
        if not_found_count:
            logger.debug("SSM: process_prefetch_hashes [%s] %d hashes not found in _hash_state",
                         session_id, not_found_count)
        if self._lru.is_managed(session_id):
            self._lru.touch(session_id)

    def next_overflow_victim(self) -> str | None:
        """Limit metadata cleanup to one idle task per scheduler step."""
        if len(self._lru) <= self._lru.max_sessions:
            return None
        candidates = self._lru.get_evict_candidates(1, self._active_requests.keys())
        return candidates[0] if candidates else None
