# 飞廉 Agent Hint 与任务级 KV Cache 管理

**评审结论。** 建议让任务生命周期决定哪些历史 KV 优先让出 HBM，让内容与模型状态决定哪些 KV 可以参与下一轮计算。第一步保留 vLLM 的自动前缀缓存（APC），修复飞廉的回收队列、物理块归属和预取完成语义。第二步为连续追加、长上下文的任务引入版本化的续写句柄。只有在实测表明跨任务共享价值很低、全量历史的哈希或查表确实占了调度预算，而且 harness 能提供可信的增量输入时，才值得让部分任务绕过通用内容索引。

本评审对应飞廉仓库提交 `4de888e`，覆盖仓内 vLLM V1 和 Ascend 插件。下文用“任务”表示 harness 能显式结束的工作单元，用 `session_id` 表示当前协议字段。仓内代码不能证明二者一一对应，也不能给出线上跨任务共享率。文中的行为验证来自 CPU 上的隔离用例，性能数字仅针对一个 Python 操作。昇腾端到端吞吐、命中收益和传输时序需要在目标部署验证。[版本来源](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/README.md)

## 本次实现与接入

以下第 1–5 节保留对 `4de888e` 的原始评审和实验计划，源码引用固定到该版本。本次提交落地了现有 APC 上的任务回收、正确的物理块归属和预取完成确认。任务私有前缀索引、只传新增输入的续写协议和跨引擎迁移仍属于后续对照实验。

每次任务运行由 harness 生成唯一的 `session_id`，在该任务的各轮推理和控制请求中使用它。在已设置 `VLLM_ASCEND_ENABLE_AGENT_HINT=1` 并启用前缀缓存的 Ascend 服务中，下面是结束任务时加入 Chat Completions 请求体的字段。普通聊天请求仍须提供服务要求的模型与消息。使用内建多副本负载均衡时，所有轮次都传 `routing: "session"`，或固定发送到同一个 DP rank。显式指定 rank 的优先级更高。哈希亲和要求参与引擎集合和顺序在任务期间稳定。

```json
{
  "agent_hint": {
    "session_id": "run-794e6d",
    "routing": "session",
    "context_management": {
      "manage_request": true,
      "edits": [{"type": "close_task", "target": "session"}]
    }
  }
}
```

- **关闭的作用域是接收指令的引擎。** `close_task` 解除本任务的本地保留，取消预取和已入场请求的延迟编辑。独占、未被读写引用且无共享别名的块可撤销 APC 索引并优先覆盖。共享块和在途写入遵循已有的引用与完成协议。关闭本地任务不删除远端公共对象。重复关闭一个已清空的任务返回成功，逻辑解绑数为零。相同 ID 的后续新请求可以创建新历史，因此跨次运行复用相同 ID 会让迟到命令产生歧义。
- **旧 `evict` 仍可单独使用。** `target=session` 降低整条历史的保留优先级。`target=messages/tools` 使用当前历史的包含端点的块下标，驱逐区间留下原位置，下一条 edit 可以继续按原坐标操作。后续新推理提交的完整历史会重建这一视图。关闭和驱逐的 `actual_op_block_num` 都统计处理的逻辑 hash 数。
- **主动预取先返回受理结果。** 已受理时 `queued_op_block_num` 表示入队数量，`actual_op_block_num` 为零。队满、缺少后端或配置不支持时，edit 返回失败。目标页在所有参与 rank 确认读取成功前保持不可命中。实际支持从第零块开始、同粒度的单组密集注意力前缀。混合或稀疏布局、缺乏完成反馈的并行配置等会拒绝主动预取。正常推理仍使用其原有的缓存加载路径。没有启用 hint 后端的管理请求返回 `unsupported`。
- **本次验证覆盖 CPU 控制流。** 回归用例涵盖三任务分配次序、并发关闭、同内容多副本、部分块别名、CoW、槽复用、跨圈 TTL、分区队列、预取失败和跨 rank 确认。需要在目标昇腾配置上运行完整测试和第 5 节的轨迹回放，再判断是否替换通用索引。当前实现可从[任务回收逻辑](../vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py)、[主动预取](../vllm-ascend/vllm_ascend/core/agent_hint/session_aware_pooling_manager.py)和[本地缓存回归用例](../vllm-ascend/tests/ut/core/test_agent_hint_block_lifecycle.py)进入。

引擎的本地任务目录达到 100 个任务时可以继续保留已有缓存。超过上限后，每个调度步最多清理一个没有在途请求的任务，优先选逻辑块较少的任务，同等大小按最近使用顺序选择。这条自动回收路径仅解除本地保留，远端对象由存储端继续管理。显式关闭仍在收到命令时处理整个任务。两条路径都需要遍历被选任务的逻辑块，单步处理一个超长任务的耗时仍需压测。

## 1. 先看任务 1、2、3 的实际结果

设 HBM 池有四个可复用的物理块。任务 2 先结束这一轮，留下两块较老的缓存，但还会继续。任务 1 随后留下两块较新的缓存，并结束整个任务。两个任务没有共享块，四块都没有在途请求引用，也没有 TTL。任务 3 需要两块。

| 队列接到的信号 | 分配前空闲块数 | 任务 3 取得的两块 | 对任务 2 下一轮的影响 |
| --- | ---: | --- | --- |
| 都只结束推理请求 | 4 | 任务 2 的两块 | 历史前缀被覆盖，需要重新计算或从远端加载 |
| harness 另发任务 1 的整 session `evict` | 4 | 任务 1 的两块 | 任务 2 的两块仍可命中 |

以上顺序已用本版本的 Ascend 队列和 session 管理方法复现。两个状态下的可分配容量相同。请求结束后，`ref_cnt == 0` 的缓存块已经在 free queue 里，可以同时保留内容哈希。整 session 驱逐移除块上的 session 归属，清理独占块的 TTL，把已空闲的块移到 A 区。后续分配取出物理块时，`BlockPool` 才移除旧的哈希映射。因而原机制在这一理想场景已经有价值。任务仍在执行、仍有共享 owner、绑定丢失或命令发到其他副本时，结果会不同。评估指标应是任务 2 下一轮少重算了多少 token，以及任务 1 的块多久成为首选 victim。单看设备显存分配量或 free block 数会错过这项收益。[HBM 驱逐](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L479) · [队列重排](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/free_kv_cache_block_queue.py#L800) · [物理块分配、引用和归还](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/block_pool.py#L647)

在当前启用 hint 的 Ascend MP 服务上，该操作对应下面这段 Chat Completions 请求体字段。省略范围表示针对整条已登记历史。这里用 `task-1` 作为 harness 和引擎约定的 session 标识。

```json
{
  "agent_hint": {
    "session_id": "task-1",
    "context_management": {
      "manage_request": true,
      "edits": [{"type": "evict", "target": "session"}]
    }
  }
}
```

## 2. 当前路径与成本

### 2.1 引擎怎样找回前缀

这个版本的“全局前缀树”实际是**每个引擎 BlockPool 的链式内容哈希表**。哈希输入含父块哈希、当前 token 和适用的 LoRA、多模态输入、prompt embedding、首块 cache salt。查物理块时再区分 KV group。同一哈希和 group 可以对应多个物理块。普通 full-attention 的完整块查找从头遍历，遇到第一个缺块即停。细粒度尾块和混合组另有探测与对齐规则。任务 3 的首块与其他任务都不同时，常规单组路径一次字典 miss 即可退出，无需遍历其他任务。相反，任务 2 跨多轮复用数千块长前缀时，需要对这些块做查找和引用登记。[内容键构造](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/kv_cache_utils.py#L578) · [同键多副本](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/block_pool.py#L33) · [完整块和尾块探测](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/single_type_kv_cache_manager.py#L710) · [上游 APC 设计说明](https://docs.vllm.ai/en/latest/design/prefix_caching/)

即使查表早停，携带完整历史的新 `Request` 仍从空的 `block_hashes` 开始，对已有完整 hash block 计算内容链。同一请求的 decode 则从已计算的边界增量追加。如果 harness 每轮重发全部消息，还要支付渲染、分词和输入传输成本。直接用任务 ID 查字典只能省掉其中一段。对全历史 API 宣称“续轮是 O(1)”会高估收益。[请求初始化与追加](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/request.py#L202) · [增量哈希起点](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/kv_cache_utils.py#L709)

### 2.2 一条 hint 怎样生效

| 阶段 | 当前行为 | 工程含义 |
| --- | --- | --- |
| 入站 | Chat Completions 接收 `agent_hint` 字典并透传，缺少有效 `session_id` 时清掉 hint。Ascend 按请求缓存解析结果。 | `parent_session_id`、`priority_control`、`latency_control` 虽可解析，在这条实现中没有直接改变分支归属或调度优先级。 |
| 后端与路由 | Ascend 开关默认关闭，启用时要求 APC。带 connector 只接受 AscendStoreConnector，远端池支持非 layerwise 的 Mooncake 或 Memcache。内建 DP 负载均衡按显式 rank 或排队负载选副本。 | 一次推理与其管理命令需要到达有对应状态的引擎。关闭 hint 后，默认 manager 不识别管理请求，调用方不能依赖它仍会短路推理。 |
| 命令时机 | MP EngineCore 在输入队列中同步拦截 `manage_request`，执行 edits 后，以一个 token 和 `LENGTH` 返回。普通推理随附的 offload/evict 挂起到请求完成回调，普通 prefetch 被滤掉。 | 命令已到达、已解绑、可覆盖、远端已完成是不同事件。请求完成仅意味着这一轮完成。connector 延迟释放以及引擎的写入 fence 也要计入时序。 |
| 调度与归属 | scheduler 在 running/waiting 路径调用注册钩子，按请求哈希数跳过不变的步骤。session 侧支持相同历史短路与尾部追加。命中回调绑定已复用的块，新缓存回调绑定新增完整块。 | 现有实现已经用 session 索引寻址，正常 append 无需逐步全量 diff。但注册逻辑依赖被选中的 scheduler 及实际提交路径。 |
| 空闲块与回收 | `_session_hashes[sid]` 存有序逻辑状态，`_hash_state[h]` 存逻辑 owners，每个物理块还有 `sessions` 反向索引。A 为普通空闲块，B 按 owner 数量分 10 桶、桶内 FIFO，C 维护 TTL 堆与链表。 | `ref_cnt` 保护推理中的物理数据。session、TTL 和 LRU 提供保留偏好。C 区是软保护，A/B 耗尽时仍可能取出未到期 C 块。 |
| 分层动作 | 对于符合条件的 hash，首次 offload 推进逻辑计数，可选注册一小时 hash TTL。再次 offload 触发远端事件。Mooncake 的该组 evict/offload 回调为空。Memcache 的 offload 是 lazy remove，两层配置的 evict 也是 lazy remove，三层配置的 evict 调非 lazy remove。 | 这些是 hint 路径的实际动作。普通 connector 有自己的存取数据路径。`offload_count` 和 `actual_op_block_num` 都无法证明数据已经从 HBM 成功写到另一层。 |

相关调用集中在以下入口。[HTTP 校验](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/entrypoints/openai/chat_completion/protocol.py#L992) · [字段解析](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/params.py#L61) · [后端约束](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/backend.py#L23) · [DP 选路](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/engine/core_client.py#L1413) · [管理请求短路](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/engine/core.py#L1375) · [延迟 edits](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L1238) · [请求与块的释放时序](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/sched/scheduler.py#L2259) · [注册快路径](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/manager.py#L78) · [offload 状态推进](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L1845) · [存储后端差异](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_pooling_manager.py#L452)

## 3. 优先修复的实现问题

### 3.1 队列里有空块也可能先覆盖有用历史

`BlockPool.free_blocks` 先对没有哈希的块调用 `prepend_n`，再对有哈希的块调用 `append_n`。Ascend 队列继承的 `prepend_n` 只更新链表和空闲数，不更新 A 区尾指针。当队列原为空时，先归还无哈希块 a，再归还有一个 owner 的缓存块 b，B 桶找不到 A 区尾部，就把 b 插到链表头。此时下一次 `popleft` 先取 b。原类隔离验证复现了这个顺序。这个错误直接影响任务 2 能否保留，修复成本远低于更换整个前缀索引。[归还顺序](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/block_pool.py#L719) · [继承的头插](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/kv_cache_utils.py#L349) · [B 桶插入点](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/free_kv_cache_block_queue.py#L160)

**在 Ascend 队列维护分区边界。** 覆盖所有批量插入和删除接口。上面的最小用例应始终先取得 a。对随机操作交错检查每个空闲块只在链表中出现一次、分区尾指针与实际末节点一致、C 堆索引双向一致、批量取块与逐个取块的 victim 次序相同。将“live TTL 块最后可被用作 victim”明确为软优先级。若要新增硬保留，须让 admission 使用真正可分配的数量，并设置租户配额。

### 3.2 用任务 ID 能找到历史，但未必找到正确的所有物理块

vLLM 允许 `(hash, group)` 有多个副本，也允许同一个物理块有多个哈希别名或在 CoW 时移动映射。飞廉 `BlockHashState.add_block_id` 每组仅存一个 ID，登记第二个副本就覆盖第一个。物理复用清理也不会从旧 state 移除这个 ID。执行 evict 时只检查 `session_id in block.sessions`。因此，同组多副本可能漏清旧 owner。同一任务再次以其他内容占用旧槽时，过期的 ID 还可能清掉新内容的 owner/TTL。普通异步远端接收完成后，引擎通过 `KVCacheManager.cache_blocks` 提交，它丢弃 coordinator 的返回值，绕过 `allocate_slots` 中的新增块通知。[副本覆盖](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L1533) · [逻辑状态与复用清理](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L363) · [别名和 CoW 映射转移](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/block_pool.py#L607) · [两种缓存提交入口](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/kv_cache_manager.py#L515) · [异步接收完成](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/sched/scheduler.py#L2580)

**由物理池维护绑定事件。** 在分配新槽、发布有效映射、移动映射、解绑、reset 时发出统一事件。句柄携带 `(pool_epoch, group, block_id, slot_generation)`，解绑时核验当前代、内容边界和 owner。区分逻辑内容、物理副本与任务对副本的实际保留。常见独占情况内联一个 owner/句柄，遇到真实共享或多副本才扩展集合。把物理页失效放在实际复用时执行，避免等到下次填满整块才清理。无 hint 请求、部分块、异步提交、稀疏保留和 CoW 都须经过相同事件。

### 3.3 “这一轮结束”与“整个任务结束”需要独立状态

当前每个 sid 只有一条可变的历史列表和一个 active 布尔标记。同 sid 的一个请求完成会清掉 active。下一轮若哈希与上一轮完全相同，快路径仅 touch LRU，也不会恢复 active。两个并行工具分支交替注册时还会互相改写这条历史。分支被替换时移除的是逻辑 hash 引用，旧块的物理 session 标记可能留到复用。整 session evict 遇到其他活跃 owner 会跳过该 state，保留待重试的本任务引用。range evict 则会拼接列表、压缩剩余下标。如果 harness 继续用原对话的 block offset，下条命令将指向另一段历史。[完成与重注册](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L680) · [分支变化的差量处理](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L1712) · [共享跳过与切片](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L1938)

**将任务、分支与请求分别计数。** 记录任务是否接受新工作、在途 request 数、分支版本和传输引用。关闭任务时解除它自己的 owner，其他 owner 与运行引用继续保护内容。range 指向不可变版本上的 token 半开区间，保留空洞或移交新版本，响应返回实际对齐范围。旧接口把显式 `block_end` 加一，应只在协议适配层做一次转换并校验非负、顺序和边界。远端 delete 需由对应存储命名空间确认最后一个 owner。单引擎的本地引用计数不能证明跨副本远端对象无人使用。[当前下标转换](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L1417)

### 3.4 主动预取可能少搬数据，还会提前发布命中

这里有两个独立的问题。设本地已命中 64 token，远端累计命中到 128，粒度为 16，需要加载 `[64,128)`。主动预取把差量 64 传给 `add_prefetch_request`，再填入 `LoadSpec.kvpool_cached_tokens`。普通 connector 路径给这个字段填的是累计终点。同步 worker 以该值为终点，并跳过本地已命中的 64。在 CPU 隔离用例中，用上述命中数驱动源码中的预取、元数据构造和 worker 加载方法，存储端替身观测到起点与终点均为 64，读取调用为 **0 次**，session 侧仍返回 **8 个 hash**。这条反例无需异步竞态就能成立。[预取计算差量](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_pooling_manager.py#L381) · [预取元数据](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L976) · [普通加载语义](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L627) · [worker 消费区间](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L907)

其次，主动预取构造临时请求，以 `num_new_tokens` 分配且未设置 `delay_cache_blocks`。分配路径会提交哈希，同一步把命中列表反馈给 session 状态，下一步直接 free 上一轮临时请求。这期间没有以这次传输的 worker 完成事件作为发布和释放条件。若有异步写入、部分失败或恰有真实请求到达，可能读到未就绪的数据或复用仍在写的槽。管理 API 的隔离用例也观察到了误报。没有 connector/listener 时请求预取两个已登记逻辑块，仍返回成功和处理数 2。队列满时 listener 返回的失败也没有传播。[主动分配与释放](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_pooling_manager.py#L332) · [立即返回逻辑数量](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L466) · [优先发布或延迟发布的分支](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/kv_cache_manager.py#L500)

**主动预取应复用加载完成协议。** 优先共用原生异步加载的“预留目标槽 → 等 worker → 仅发布有效块”路径。传输描述符明确携带累计 `local_end`、`remote_end`、各组目的句柄、任务版本和唯一 transfer ID。`delta = remote_end - local_end` 只用于计费和容量预算。完成前 pin 住源/目的并禁止命中。重复、迟到或失败的完成事件按 transfer ID 和代验证。任务关闭可取消排队传输，已提交的搬运等 fence 后回收。部分成功仅公布各必需 group 共同确认的有效前缀。以传输成功回执和下一次真实命中分别度量“搬进来”和“用得上”。[现有完成与失败分支](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/sched/scheduler.py#L2580)

### 3.5 热路径上还有可直接省掉的工作

| 路径 | 当前成本与触发条件 | 优先改动 |
| --- | --- | --- |
| 短 range edit | 为求总长度先切整段历史并生成 hash 列表，再取 `len`。即使只操作一块也先付一次 Θ(H)，H 为该 session 的基础哈希数。range evict 拼接数组另需 Θ(H)。 | 直接从 session 取长度。按所选区间迭代，用稳定位置或分段数组记录删除。 |
| 超过 session 数上限 | 构造时固定 100，`len >= max` 时每步可筛遍候选并按 hash 数排序，一次只取一个，反复进入循环。小任务优先，和 HBM 是否紧张、实际可回收字节没有直接联系。 | 分开限制主机元数据与设备字节。维护可回收任务队列和增量字节计数。保留高低水位差，每轮限制清理工作量。 |
| 命中与登记 | 每个物理块预建 owner set，每个逻辑哈希又有 state、owner set 和按组列表。长前缀命中逐块登记。多次取 block IDs、热路径 INFO 及 debug f-string 会增加遍历和对象构造。 | 单 owner 内联，真实共享再扩展。让回调直接消费新绑定和失效的区间，延迟日志格式化，对逐块日志采样。保留已有的 hash 数短路与追加快路径。 |
| TTL 与保活 | C 堆分配时可一次清理 k 个同时到期的块，额外 O(k log C)。hash 级 TTL 存 `(0,sid)`，显式驱逐却移除 `(-1,sid)`。时间轮清槽后未到期项未重插，跨整圈可能丢到期通知。keep-alive 逐 session 遍历哈希，定义的每轮 key 上限未在循环使用。 | 任务/区间级 lease 加版本，按绝对 deadline 管理，按实际 owner 合并/缩短 TTL，过期工作按批预算。优先修正键与跨圈逻辑，保活按后端能力、批量 key 数和带宽限额执行。 |
| 预取预算 | 列表最多 16 个请求，但一次可遍历整队，两个临时请求用零填 token 数组。预留块配置没有在该路径扣减。空闲时为驱动搬运还创建陪跑推理。 | 以字节和 worker 队列深度为预算，保留 decode 水位，仅预取下次可用前缀。已有本地全命中直接完成。由传输事件驱动进度。 |

对应的热路径见下列源码。[长度查询](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L1361) · [整段投影](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L610) · [候选排序](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L1606) · [逐次挑选](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L2042) · [逐块登记与 TTL 刷新](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L184) · [C 堆到期处理](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/free_kv_cache_block_queue.py#L331) · [时间轮](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L987) · [TTL 键的写入与删除](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L1094) · [保活及预取实现](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_pooling_manager.py#L123)

**隔离检查。** 在 Windows CPython 3.11.9 上从源码提取 Ascend 类，在内存中替代设备池、队列初始化或事件监听器，调用原有方法。除第 1 节及头插案例外，还观察到仅剩 C 时可取出未过期块。连续两次用相同完整哈希注册，中间完成一次请求，第二次注册后 active 为假。同组 hash 连续登记两个物理 ID，快照仅剩第二个。对 3,600 槽时间轮注册 deadline=3,605，从 1 逐秒 tick 至 3,607，字典仍有条目而轮中已无记录。它们覆盖的是 CPU 控制逻辑，异步 DMA 风险来自上述调用顺序的静态分析。

单独计时 `len(_get_session_block_hash(sid, 0, -1))`，对照已取出的 session 列表直接 `len`。关闭日志，构造状态后计时，11 组、每组 100 次，取每次耗时的组间中位数。H 为 256、4,096、16,384 时，当前路径分别约 **9、129、629 微秒**，直接读列表长度均约 **0.1 微秒**。该对照不含字典取 session 的固定成本，也不含 RPC、模型计算及真正的 edit 工作量。能支持的结论是“小范围操作有可消除的整段遍历”。

同环境下用 `sys.getsizeof` 检查预建物理槽。原 `KVCacheBlock` 对象为 88 B，Ascend 派生对象为 120 B，每个派生对象独立分配的空 owner set 为 216 B。即使 10 万个槽上全无 owner，仅这两项差额也约为 **23.65 MiB 主机内存**。这是一项按槽数增长的成本。它不包含哈希状态、分配器开销，也不能用来推算设备显存。改用空值或单个 owner 句柄后，应在部署环境同时核对进程 RSS、共享溢出集合的比例和登记 CPU 时间。[物理块字段](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/free_kv_cache_block_queue.py#L16)

## 4. 建议的任务级设计

### 4.1 把管理粒度和数据粒度分别选好

| 方案 | 适用工作量 | 成本与取舍 | 建议 |
| --- | --- | --- | --- |
| 原生 APC 加修正后的任务归属索引 | harness 继续发送完整历史。存在混合模型、共享模板或无 hint 流量 | 对内容和各组做原生匹配，每轮仍需哈希历史。能先解决任务关闭时的 victim 错选 | 默认起点，也是后续实验的对照组 |
| 任务私有快路径，加受控内容索引 | 稳定追加的长任务，harness 能引用已提交版本 | 一次定位 manifest，增量处理新增内容。按需向既有 block table 填槽、touch/pin 仍随块数增长。分叉、迁移和失配有 APC 回退 | 优先原型，仅对通过验证的模型配置启用 |
| 完全任务私有 | 工作集隔离强，跨任务/跨分支命中的 prefill 收益经测量可忽略 | 可省公共索引维护，任务仍需维护内容版本、物理映射和驻留状态。失去共享与无句柄恢复收益，并可能重复保存公共前缀 | 作为可选实验，与上一行做消融比较 |

可先用引擎可信侧派生的 task/tenant salt 测量“限制共享后实际损失多少”。它会从首块改变整条哈希链，保留原来的哈希、查表和调度开销，适合作共享收益对照。若将来要同时共享模板和隔离后缀，只能在真实相同的**起始前缀**、允许共享的命名空间及明确边界上共享。不同角色上下文之后相同的工具文本不能单独命中。还应将同租户不同任务、同任务不同分支和跨租户分开统计。[salt 的生效边界](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/kv_cache_utils.py#L582)

对单组完整块可用下面的成本模型判断是否投资快路径。设 H 为新请求携带的完整历史块数，P 为实际命中的物理块数，Δ 为新增块数。常规全历史续轮要为 H 块计算内容链，对约 P 个命中块查表并登记引用。任务清单能省去对长前缀逐块探测全局字典的常数成本。只有在引擎可直接信任所引用的不可变版本、收到真正的增量输入时，计算新哈希的工作才缩小到 Δ 块。按现有请求块表逐个验证有效性、收集 ID 或 touch 的 O(P) 成本仍要单列。若这一项最终主导，应评估只读共享页表段与段级 pin 的复杂度和内存代价。

### 4.2 建议的索引与不变量

| 对象 | 保存什么 | 用途 |
| --- | --- | --- |
| 任务目录 | `(tenant, task_id, epoch)`、所属引擎/副本、任务状态、在途请求与传输计数、各层独占可回收字节 | O(1) 期望时间定位任务并接受 close，支持重试、迁移和防止迟到命令 |
| 分支与版本 | `branch_id, revision, parent_revision`、已提交 token 边界和可信内容摘要、兼容域、各组逻辑区间到句柄的映射 | 子任务唯读共享父版本前缀，追加只登记新增区间。中间编辑、摘要压缩、重分词产生新版本 |
| 物理池 | 每槽 generation、内容标识、运行引用、传输引用、独占 owner 或共享 owners、当前队列位置 | 每个活跃或在传输的槽只被有效使用者占用，迟到回调不能触及复用后的新一代槽 |
| 分层副本 | 对每个区间分别记录 HBM ready、远端对象/租约及 ready 字节、在途传输及失败。一个区间可有多个有效副本 | 据真实副本状态决定重算、加载、降级或删除，避免用“offload 次数”推断位置 |

**续轮。** 首轮由引擎对实际 token、模型/权重与 KV 布局版本、LoRA、位置和多模态/embedding 等兼容条件建立 manifest，只颁发已提交边界的续写句柄。增量协议用“授权任务 + 基础版本 + 新 token/消息”定位不可变基线。若客户端发送整段历史，则由引擎验证其实际内容链，可以利用已经算出的边界哈希。首个版本先支持单组、完整块、纯追加。验证失败、发生分叉或缺页时，从最长可证实的边界用原生路径恢复。禁止只凭 `task_id`、历史长度、客户端自报 hash 或最后一个物理块 ID 跳过 prefill。同一任务经过上下文压缩后，这些值不能证明前缀 KV 仍然适用。

**模型边界。** 查到句柄后，合并各组有效覆盖范围，用现有 coordinator 决定本轮可跳过的 token，再建立请求引用。继续尊重 `skip_reading_prefix_cache`、留出获取 logits 所需的末 token、EAGLE 的回退、部分块的 CoW，以及 SWA/Mamba 对窗口或检查点的要求。Ascend 压缩 attention 按 `block_size × compress_ratio` 计算逻辑跨度。一种“第 i 个 hash 就是每组第 i 个物理块”的表无法表达这些配置。首版将复杂组交回现有协调器，逐组验证之后再扩面。[命中限制](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/kv_cache_manager.py#L227) · [混合组协调](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/kv_cache_coordinator.py#L697) · [Ascend 协调器](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/patch/platform/patch_kv_cache_coordinator.py#L267) · [压缩组跨度](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/single_type_kv_cache_manager.py#L183) · [部分块与 CoW](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/single_type_kv_cache_manager.py#L757)

这里也有一处现行修补点。session 管理器取各组 `manager.block_size` 后直接除以 `hash_block_size` 来判断 TTL 与扩展 edit 范围，压缩组提交时却使用乘过 `compress_ratio` 的逻辑跨度。将范围改为 token 边界，并复用对应 group manager 的逻辑跨度转换，能让原 hint 与未来任务清单共享同一个对齐规则。[当前范围扩展](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/agent_hint/session_aware_manager.py#L797) · [实际缓存提交粒度](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/single_type_kv_cache_manager.py#L203)

### 4.3 用任务选择 victim，用块或连续区间实际回收

1. **任务结束。** harness 发带 `epoch` 和幂等 `command_id` 的 `close_task`。引擎标记 closing，拒绝旧版本的新保留和预取，解除该任务对私有缓存的未来复用权。已入场请求仍可完成。将无运行引用、无 DMA、无其他 owner 的区间加入高优先回收队列。共享区间只摘当前 owner。在途块待最后一个引用/fence 结束后归入同一队列。按协议决定是否使内容索引立即不可命中，独立返回“可覆盖”和“已移除内容映射”。
2. **需求高峰。** 给关闭任务保留一条可直接取 victim 的队列，空白页和已关闭的独占页优先。若采用 O(1) 的逻辑 close 加后台清理，下一次分配必须先消费关闭任务的可回收区间，才能兑现任务 2 的保留承诺。物理解绑 m 个块仍有 Ω(m) 的触达成本。独占且已分段的整批可延迟逐块处理，每步限制块数/时间。普通请求不能越过这批 victim 直接驱逐活任务。
3. **等待工具调用。** 在途读写受硬引用保护。对等待中的任务，结合预计下轮时间、可恢复的有效前缀、远端有效副本、重算成本、可回收独占字节和最近使用时间选 victim。缺乏可信预测时退回空闲时间与水位。错误 hint 受配额限制。只回收满足本轮缺口的区间。全注意力优先取尾部，保留下一轮可直接命中的最长头部。窗口/状态模型让各组 manager 决定有效尾窗和检查点。
4. **换出与换入。** 若远端已有有效副本，可直接降 HBM 优先级。若需保留且尚无副本，按任务批量提交实际区间写入，收到确认才撤下最后一个可用副本。已结束且无需恢复的任务跳过写回。换入优先满足真实请求，对即将回来的任务只预取可用区间。以“可节省的 prefill 时间 × 复用概率”与排队、拷贝耗时及造成的其他任务 miss 成本比较。按字节限流，可将描述符聚合，零散 HBM 页只在后端支持时合并 DMA。

例如任务 3 缺两页而任务 2 有 100 页时，只要已关闭任务或低价值尾部能提供两页，就无需把任务 2 整体换出。反过来，任务 1 关闭后有 100 个独占空闲页，整任务一次指定的收益是让 harness 一条命令即可指定全部目标，引擎再分批处理 100 个物理页。

harness 崩溃或结束信号丢失时，让可续租的任务 lease 到期后解除保留偏好。用设备水位控制缓存生存，用独立的主机字节预算回收空清单。任务 ID 可复用，但每次重开分配新 epoch，并在命令重试窗口内保留关闭记录，避免迟到的 close 删除新任务。若同一任务的多个分支共享一段历史，先撤销分支引用，只有最后一个分支退出后才消除该任务对这段的保留。

### 4.4 让 harness 知道指令到底做到了哪一步

沿用旧 `evict/offload/prefetch` 作为兼容入口，新增可单独调用的管理 RPC。由可信入口绑定租户、task epoch 和允许使用的模型域，按任务目录路由。任务迁移时变更版本，对旧路由返回重新定位信息。多副本持有同一任务时需归集各持有方回执。DP/TP、进程重启和远端对象作用域须纳入测试。普通无 hint 请求继续走 APC 作为基线。

| 命令意图 | 回执应回答的问题 |
| --- | --- |
| `close_task` / 兼容的整 session 回收 | 任务版本是否关闭？解绑多少逻辑区间？多少独占 HBM 字节已可覆盖，多少仍被运行请求、DMA 或其他 owner 保留？ |
| `demote` / `prefetch` | 已接受、排队、部分完成、完成、失败、过期或后端不支持？各组实际覆盖哪个区间、搬了多少字节，剩余部分是否要重算？ |
| `release_range` | 针对哪个不可变版本？实际对齐到哪段？是否只释放本地，是否请求远端删除，谁确认了删除？ |

将控制操作从完整聊天渲染、分词、构造 `Request` 和伪生成 token 的流程中移出。支持能力由引擎显式返回。当前重复投递同一个 offload 可以将 phase 从 0 推到 2，触发不同动作。配置矩阵至少验证普通 MP、显式 DP rank、无后端、远端后端、in-process 入口和替代 scheduler。比如 profiling-chunk scheduler 自行实现调度循环，需分别验证相同的注册与 tick 事件能否到达。[进程内入口](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/engine/core_client.py#L297) · [替代调度循环](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/vllm_ascend/core/scheduler_profiling_chunk.py#L241)

## 5. 如何决定是否值得停用全局索引

**先测负载假设。** 在可信引擎侧采样匿名 task/branch 和前缀指纹，记录提交、释放、命中、真实引用、预取完成及再次读取的时间。把命中分为同分支续轮、同任务其他分支、允许共享的其他任务，并避免把多个可能 owner 的同一命中重复归因。对于“停用共享会损失多少”应以相同轨迹在禁跨任务共享的策略下重放为准。按命中 token、有效连续前缀、节省的 prefill 毫秒和重复驻留字节统计。只数“提问相同”的请求会漏掉系统模板和公共工具定义。[现有 APC 和 connector 指标](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/metrics/loggers.py#L584) · [块驻留采样](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/vllm/v1/core/kv_cache_metrics.py#L46)

**对照组。** 同一模型、token 化、调度配置、HBM 大小、DP 路由、后端带宽与到达轨迹，比较 A 原生 APC/hint 关，B 当前 APC/hint 开，C 修复队列和归属后的任务回收，D 在 C 上增加任务续写快路径并保留受控共享，E 在 D 上停用跨任务共享与通用索引的任务私有模式。另做“只加 task salt”和“有句柄但仍输入完整历史”两项消融，分别估计共享收益和省掉历史输入处理的收益。缓存冷启动和稳态、低水位和压力态分开，记录重复实验的波动。

| 工作负载 / 故障注入 | 必须同时观测的结果 |
| --- | --- |
| 第 1 节轨迹，改变 close 早晚、无哈希页、共享页、在途引用、任务 3 的大小 | victim ID/代、任务 2 下一轮有效命中 token 与 TTFT、关闭到首选可回收的时延、无用 HBM 字节·秒 |
| 不同首块的短任务、长任务多轮追加、相同模板、fork 后重试/压缩、并发同 sid、任务数跨 100 | 分来源命中率、每轮重算 token、hash/lookup/owner 维护各自 CPU 时间、主机元数据峰值、scheduler step p50/p99、TTFT/TPOT p50/p95/p99、输出 token/s |
| 0%/部分/全部本地命中，慢传输、失败/重试、close 与预取交错，跨副本误路由或重启 | 不发布未就绪页、不复用被写槽、幂等回执、无泄漏。实际读写/废弃字节、预取后被真实请求读取的比例、各组有效覆盖 |
| 同 hash 多物理副本、槽复用、跨组 block size、SWA/Mamba/压缩组、CoW、LoRA/多模态/租户 salt | 与冷重算对齐的确定性输出/约定数值容差、物理引用守恒、其他 owner 继续可用、过期命令不会命中新代页 |

**发布顺序与取舍。** 第一阶段先修队列及句柄、预取长度和完成确认，增加专门的回归测试。可独立合入长度查询、延迟日志等低风险改动。第二阶段在现有 APC 上引入 close、owner directory 和按字节的回收预算，用生产轨迹重放验证 C 对 B 的改善。第三阶段在单组长会话上影子计算 D 的命中，与原生查找逐请求比对，通过后小流量启用。只有 D/E 的对照表明去掉通用索引能进一步降低调度 CPU 或改善 p99，且跨任务预填损失、重复 KV 占用及吞吐均满足部署 SLO，才启用 E。若主要收益已经来自 C，保留原索引就是成本更低的结果。各阶段均应独立开关，回退到已确认的 APC 计算路径。[原生前缀测试](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/tests/v1/core/test_prefix_caching.py) · [部分块测试](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm/tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py) · [Ascend connector 调度测试](https://github.com/Hellowujie2009/feilian/blob/4de888e10fc72c68e11940f8c399242872b49617/vllm-ascend/tests/ut/distributed/ascend_store/test_pool_scheduler.py)
