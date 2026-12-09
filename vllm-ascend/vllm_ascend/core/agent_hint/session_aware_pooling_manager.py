# ruff: noqa: E501, G004
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.logger import logger
from vllm.sampling_params import SamplingParams
from vllm.v1.core.agent_hint_manager import AgentHintManagerContext
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.request import Request

from vllm_ascend.core.agent_hint.session_event_listener import SessionEventListener


@dataclass
class SPMConfig:
    """SPM 配置"""

    # Keep-Alive 配置
    enable_keep_alive: bool = True  # 是否启用 Keep-Alive
    keep_alive_interval: int = 60  # Keep-Alive 刷新间隔（秒）
    max_keys_per_cycle: int = 1024  # 每轮最多刷新的 key 数

    # 预取配置
    enable_prefetch: bool = True  # 是否启用主动预取
    prefetch_max_queue_size: int = 16  # 预取队列最大长度
    prefetch_block_reserve: int = 8  # 预取分配后仍为前台请求留出的空闲块


@dataclass
class PrefetchRequest:
    """预取请求描述"""

    session_id: str
    request_id: str  # 关联的请求 ID
    block_hashes: list[BlockHash]  # 需要预取的 block hash 列表
    token_len: int  # 需要预取的 token 数量
    request: Request | None = None
    cancelled: bool = False


class _HashOnlyPrefetchRequest(Request):
    """A ledger for dense block allocation, never submitted for model execution."""

    def __init__(self, transfer: PrefetchRequest) -> None:
        super().__init__(
            request_id=transfer.request_id,
            prompt_token_ids=[],
            sampling_params=SamplingParams.from_optional(max_tokens=1),
            pooling_params=None,
            is_prefetch_req=True,
            agent_hint={"session_id": transfer.session_id},
        )
        self.block_hashes = transfer.block_hashes
        # Prefix lookup reserves the last position for sampling on real
        # requests. Add one virtual position so the entire prefix is probed.
        self.num_prompt_tokens = transfer.token_len + 1

    @property
    def num_tokens(self) -> int:
        return self.num_prompt_tokens


class PoolingCacheController:
    """控制远端offload和evict"""
    def __init__(
        self,
        connector: KVConnectorBase_V1,
        block_size: int = 0,
    ):
        self.connector = connector
        self.block_size = block_size

    def remove(
        self,
        block_hashes: list[BlockHash],
        lazy: bool = False,
    ) -> None:
        if not block_hashes:
            return
        token_len = self.block_size * len(block_hashes)
        logger.warning(f"SPM.PoolingCacheController: token_len: {token_len}, block_hashes-len:{len(block_hashes)}")
        self.connector.remove(token_len, block_hashes, lazy)


class SessionKeyTracker:
    """跟踪每个 session 写入远端存储的 PoolKey"""

    def __init__(self):
        self._session_hashes: dict[str, list[BlockHash]] = {}
        self._lock = threading.Lock()

    def get_dicts(self) -> dict[str, list[BlockHash]]:
        with self._lock:
            return dict(self._session_hashes)

    def add_hashes(
        self,
        session_id: str,
        block_hashes: list[BlockHash],
    ) -> None:
        if block_hashes is None or len(block_hashes) == 0:
            logger.warning(f"SessionKeyTracker.add_hashes: invalid block_hashes: {block_hashes}")
            return
        with self._lock:
            self._session_hashes[session_id] = block_hashes
            logger.debug("Tracked %d protected hashes for session %s", len(block_hashes), session_id)

    def remove_hashes(
        self,
        session_id,
        block_hashes: list[BlockHash],
    ) -> int:
        if not session_id or not block_hashes:
            return 0
        expired = set(block_hashes)
        with self._lock:
            tracked = self._session_hashes.get(session_id, [])
            remaining = [h for h in tracked if h not in expired]
            if remaining:
                self._session_hashes[session_id] = remaining
            else:
                self._session_hashes.pop(session_id, None)
            return len(tracked) - len(remaining)


class KVCacheKeepAliveThread(threading.Thread):
    """周期性刷新活跃 session 的远端 KV cache LRU 位置"""

    def __init__(
        self,
        connector: KVConnectorBase_V1,
        session_key_tracker: SessionKeyTracker,
        interval: int = 60,  # 刷新间隔（秒）
        block_size: int = 0,
    ):
        super().__init__(daemon=True, name="KVCacheKeepAliveThread")
        self.connector = connector
        self.tracker = session_key_tracker
        self.interval = interval
        self._stopped = threading.Event()
        self.block_size = block_size

    def run(self):
        # TODO: max keys改为chunk发送
        while not self._stopped.wait(self.interval):
            try:
                dict_hashes = self.tracker.get_dicts()
                if not dict_hashes:
                    continue
                hints_block_nums = 0
                all_block_nums = 0
                for session_id, hashes in dict_hashes.items():
                    nums = len(hashes)
                    all_block_nums = all_block_nums + nums
                    token_len = self.block_size * nums
                    res = self.connector.look_up_keys(token_len, hashes)
                    hints_block_nums = hints_block_nums + res // self.block_size
                logger.info(
                    f"KVCacheKeepAliveThread: all blockes numbers: {all_block_nums}, hints block numbers: {hints_block_nums}"
                )
            except Exception as e:
                logger.error("Keep-alive thread error: %s", e)

    def stop(self):
        self._stopped.set()


class SessionAwarePoolingManager(SessionEventListener):
    """Session-Aware Pooling Manager — 池化场景下的 session 感知管理

    实现 SessionEventListener 协议，注册为 SAM 的事件监听器。
    持有 SessionKeyTracker 和 KVCacheKeepAliveThread。
    """

    # TODO：获取block hash，及其他meta信息计算 pool key
    # TODO：SAM定期向SPM写入需要保护的hash，暴露增加、删除
    # TODO：检查ttl接口是否正确
    def __init__(
        self,
        kv_cache_manager: KVCacheManager,
        is_current_prefix: Callable[[str, list[BlockHash]], bool],
        connector: KVConnectorBase_V1 | None = None,
        hash_block_size: int = 0,
        config: SPMConfig | None = None,
    ):
        self.kv_cache_manager = kv_cache_manager
        self.is_current_prefix = is_current_prefix
        self.connector = connector
        self.config = config or SPMConfig()

        # SessionKeyTracker — PoolKey 跟踪
        self.key_tracker = SessionKeyTracker()

        # Keep-Alive 线程
        self.keep_alive_thread: KVCacheKeepAliveThread | None = None

        # 预取队列
        self.prefetch_waiting_queue: list[PrefetchRequest] = []

        # 进行预取中的队列
        self.prefetch_inflight: dict[str, PrefetchRequest] = {}

        self.block_size = hash_block_size

    def start(self) -> None:
        """初始化PoolingCacheController模块, 启动 Keep-Alive 线程"""
        if self.config.enable_keep_alive and self.connector is not None:
            # TODO: 修改线程入口
            self.keep_alive_thread = KVCacheKeepAliveThread(
                connector=self.connector,
                session_key_tracker=self.key_tracker,
                interval=self.config.keep_alive_interval,
                block_size=self.block_size,
            )
            self.keep_alive_thread.start()
            logger.info("Keep-alive thread start.")
            # 初始化PoolingCacheController

    def stop(self) -> None:
        """停止 Keep-Alive 线程"""
        if self.keep_alive_thread is not None:
            self.keep_alive_thread.stop()
            logger.info("Keep-alive thread stop.")

    # --- SessionEventListener 实现 ---

    # 可以通过ascend的pool_worker的回调函数来调用key_tracker.add_keys
    def on_session_blocks_protected(
        self,
        session_id,
        block_hashes: list[BlockHash],
    ) -> None:
        """block 保护"""
        self.key_tracker.add_hashes(session_id, block_hashes)

    def on_session_blocks_removed(
        self,
        session_id,
        block_hashes: list[BlockHash],
    ) -> int:
        """block 移除"""
        return self.key_tracker.remove_hashes(session_id, block_hashes)

    def on_session_ttl_expired(
        self,
        session_id: str | None = None,
        block_hashes: list[BlockHash] | None = None,
    ) -> int:
        return self.on_session_blocks_removed(session_id, block_hashes)

    def on_context_management_prefetch(
        self,
        session_id: str | None = None,
        block_hashes: list[BlockHash] = None,
    ) -> bool:
        """Acknowledge queue admission. The worker confirms residency separately."""
        if self.connector is None or not self.config.enable_prefetch or not session_id or not block_hashes:
            return False
        if not self.connector.connector_scheduler.supports_hint_prefetch(self.block_size):
            return False
        if self.kv_cache_manager.enable_kv_cache_events:
            # This control-plane request only has hashes, not event token IDs.
            return False
        token_len = len(block_hashes) * self.block_size
        if token_len > self.kv_cache_manager.max_model_len:
            return False
        if len(self.prefetch_waiting_queue) + len(self.prefetch_inflight) >= self.config.prefetch_max_queue_size:
            return False

        self.prefetch_waiting_queue.append(
            PrefetchRequest(session_id, f"__prefetch_{uuid4().hex}", list(block_hashes), token_len)
        )
        return True

    def on_cancel_session_prefetch(self, session_id: str) -> None:
        self.prefetch_waiting_queue = [p for p in self.prefetch_waiting_queue if p.session_id != session_id]
        # A worker may still be writing. Keep the allocation until its fence.
        for transfer in self.prefetch_inflight.values():
            if transfer.session_id == session_id:
                transfer.cancelled = True

    def on_context_management_evict(
            self,
            block_hashes: list[BlockHash] = None,
    ):
        pass

    def on_context_management_offload(
            self,
            block_hashes: list[BlockHash] = None,
    ):
        pass

    def process_prefetch_req(self, num_unfinished_requests: int) -> list[tuple[str, list[BlockHash]]]:
        """Publish successfully received prefixes and start at most one transfer."""
        if not self.prefetch_inflight and not self.prefetch_waiting_queue:
            return []
        pool = self.connector.connector_scheduler
        ready: list[tuple[str, list[BlockHash]]] = []
        for transfer_id, success in pool.take_prefetch_results().items():
            transfer = self.prefetch_inflight.pop(transfer_id)
            request = transfer.request
            assert request is not None
            try:
                if success and not transfer.cancelled and self.is_current_prefix(transfer.session_id, transfer.block_hashes):
                    self.kv_cache_manager.cache_blocks(request, transfer.token_len)
                    ready.append((transfer.session_id, transfer.block_hashes))
            finally:
                self.kv_cache_manager.free(request)

        if not self.prefetch_waiting_queue:
            return ready
        transfer = self.prefetch_waiting_queue.pop(0)
        if not self.is_current_prefix(transfer.session_id, transfer.block_hashes):
            return ready
        request = _HashOnlyPrefetchRequest(transfer)
        local_blocks, local_tokens, _ = self.kv_cache_manager.get_computed_blocks(request)
        if local_tokens == transfer.token_len:
            self.kv_cache_manager.record_local_cache_hit(request, local_blocks)
            return ready + [(transfer.session_id, transfer.block_hashes)]
        try:
            matched = pool.lookup_prefetch(transfer.token_len, transfer.block_hashes, local_tokens)
        except Exception:
            logger.exception("KV prefetch lookup failed for %s", transfer.request_id)
            return ready
        if matched <= local_tokens or matched > transfer.token_len or matched % self.block_size:
            return ready

        # Both extents are absolute prefix positions. The allocation API takes
        # their difference. Destination blocks stay private until every rank ACKs.
        blocks = self.kv_cache_manager.allocate_slots(
            request,
            num_new_tokens=0,
            num_external_computed_tokens=matched - local_tokens,
            num_new_computed_tokens=local_tokens,
            new_computed_blocks=local_blocks,
            delay_cache_blocks=True,
            reserved_blocks=self.config.prefetch_block_reserve,
        )
        if blocks is None:
            return ready
        try:
            ids = self.kv_cache_manager.get_block_ids(request.request_id)
            pool.add_prefetch_request(request.request_id, transfer.block_hashes, ids, local_tokens, matched)
        except Exception:
            self.kv_cache_manager.free(request)
            logger.exception("KV prefetch admission failed for %s", transfer.request_id)
            return ready
        transfer.token_len = matched
        transfer.block_hashes = transfer.block_hashes[:matched // self.block_size]
        transfer.request = request
        self.prefetch_inflight[request.request_id] = transfer
        return ready


class MemcacheSessionAwarePoolingManager(SessionAwarePoolingManager):
    """Session-aware pooling manager for the Memcache backend."""

    def __init__(self,
        kv_cache_manager: KVCacheManager,
        is_current_prefix: Callable[[str, list[BlockHash]], bool],
        connector: KVConnectorBase_V1 | None = None,
        hash_block_size: int | None = None,
        config: SPMConfig | None = None,):
        super().__init__(kv_cache_manager, is_current_prefix, connector, hash_block_size, config)
        self.pooling_cache_controller = PoolingCacheController(
            connector=self.connector,
            block_size=self.block_size,
        )
        self.num_cache_levels = int(os.environ.get("NUM_CACHE_LEVELS", 2))

    def on_context_management_evict(
        self,
        block_hashes: list[BlockHash] = None,
    ):
        if self.num_cache_levels == 2:
            self.on_context_management_offload(block_hashes)
        elif self.num_cache_levels == 3:
            self.pooling_cache_controller.remove(
                block_hashes,
                lazy=False
            )
        else:
            logger.warning(f"Unsupported num_cache_levels={self.num_cache_levels}")

    def on_context_management_offload(
        self,
        block_hashes: list[BlockHash] = None,
    ):
        self.pooling_cache_controller.remove(
            block_hashes,
            lazy=True
        )

def create_session_aware_pooling_manager(
    context: AgentHintManagerContext,
    is_current_prefix: Callable[[str, list[BlockHash]], bool],
) -> SessionAwarePoolingManager:
    """Create the spm for the mem pool backend."""
    transfer_config = context.vllm_config.kv_transfer_config
    if transfer_config is None:
        raise ValueError("Agent Hint remote cache management requires kv_transfer_config.")
    extra_config = transfer_config.kv_connector_extra_config
    if extra_config.get("use_layerwise", False):
        raise ValueError("Agent Hint remote cache management requires AscendStoreConnector with use_layerwise=false.")
    backend = extra_config.get("backend")
    if backend == "mooncake":
        logger.info(f"Init session aware pooling manager for pooling backend {backend}")
        return SessionAwarePoolingManager(context.kv_cache_manager, is_current_prefix, context.connector, context.hash_block_size)
    elif backend == "memcache":
        logger.info(f"Init session aware pooling manager for pooling backend {backend}")
        return MemcacheSessionAwarePoolingManager(context.kv_cache_manager, is_current_prefix, context.connector, context.hash_block_size)
    else:
        raise ValueError(
            "Agent Hint remote cache management requires kv_connector_extra_config['backend'] "
            f"to be 'mooncake' or 'memcache'; got {backend!r}."
        )
