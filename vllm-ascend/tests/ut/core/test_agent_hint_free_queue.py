# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from unittest.mock import patch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id

from vllm_ascend.core.agent_hint.backend import ASCEND_AGENT_HINT_BACKEND
from vllm_ascend.core.agent_hint.free_kv_cache_block_queue import (
    AgentHintFreeKVCacheBlockQueue,
    AgentHintKVCacheBlock,
)


def test_block_pool_reuses_hashless_block_before_session_kv():
    with patch("vllm.v1.core.agent_hint_manager.get_agent_hint_backend", return_value=ASCEND_AGENT_HINT_BACKEND):
        pool = BlockPool(num_gpu_blocks=3, enable_caching=True, hash_block_size=16)
    empty, retained = pool.get_new_blocks(2)
    retained.sessions.add("agent-2")
    retained_hash = make_block_hash_with_group_id(BlockHash(b"agent-2-prefix"), 0)
    pool._insert_block_hash(retained_hash, retained, num_tokens=16)

    pool.free_blocks([retained, empty])
    assert pool.get_new_blocks(1)[0] is empty
    assert pool.cached_block_hash_to_block.get_one_block(retained_hash) is retained


def test_prepend_maintains_zone_boundaries_with_protected_blocks():
    blocks = [AgentHintKVCacheBlock(i) for i in range(6)]
    queue = AgentHintFreeKVCacheBlockQueue(blocks)
    first, second, third, owned, protected, another_owner = queue.popleft_n(len(blocks))
    protected.set_session_state(ttl_expire_at=time.monotonic() + 3600)
    owned.sessions.add("agent-1")
    another_owner.sessions.add("agent-2")
    queue.append_n([protected, owned])

    # Hashless slots can still carry their previous owners until returned.
    second.sessions.add("previous")
    second.set_session_state(ttl_expire_at=time.monotonic() + 3600)
    queue.prepend_n([first, second])
    queue.prepend_n([])
    queue.prepend_n([third])
    assert queue.zone1_end is second
    assert second.num_session_refs == 0
    assert second.ttl_expire_at == 0

    queue.remove(second)
    assert queue.zone1_end is first
    queue.append(another_owner)
    assert queue.popleft_n(4) == [third, first, owned, another_owner]
    assert queue.num_free_blocks == 1
    assert queue.zone1_end is None and queue.zone2_end is None
    assert queue.zone_c_end is protected


def test_unused_blocks_allocate_owner_sets_lazily():
    block = AgentHintKVCacheBlock(1)
    assert block.num_session_refs == 0
    block.reset_session_state()
    assert block._sessions is None
    owners = block.sessions
    owners.add("agent-1")
    assert block.num_session_refs == 1
    block.reset_session_state()
    assert block.sessions is owners
    assert not owners


def test_clearing_free_block_ttl_preserves_heap_order():
    blocks = [AgentHintKVCacheBlock(i) for i in range(6)]
    queue = AgentHintFreeKVCacheBlockQueue(blocks)
    queue.popleft_n(len(blocks))
    now = time.monotonic()
    for block, seconds in zip(blocks, (10, 100, 20, 110, 120, 30)):
        block.set_session_state(ttl_expire_at=now + seconds)
        queue.append(block)

    blocks[3].set_session_state(ttl_expire_at=0)
    queue.on_block_meta_changed(blocks[3])
    assert queue.popleft() is blocks[3]
    assert queue.zone_c_heap[1] is blocks[5]
    assert blocks[5].heap_index == 1
