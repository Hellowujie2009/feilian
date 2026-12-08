# 飞廉（Feilian）

飞廉的目标是在昇腾上实现速度最快的 Agent 推理引擎。初始基线由两个独立的 Git 仓库组成，均在 `feilian` 分支上。每个仓库的首个飞廉提交只包含对应的 MindAgent-Boost 补丁。

| 源码目录 | 上游标签 | 上游提交 | 飞廉基线提交 |
| --- | --- | --- | --- |
| [vllm](./vllm/) | `v0.26.0` | `568afb3a13806beb53bb2e6bd518269357b237c0` | `cebaf573eead6e674be68bf75bca72cd531190ee` |
| [vllm-ascend](./vllm-ascend/) | `v0.26.0rc1` | `f2f74a16c3c50a76f4349d807918e83edec1e35c` | `446032eaca08e947b6e6fa1bc8e5f46bdff28404` |

两份补丁来自 MindAgent-Boost 提交 `c606510f3c6daa62e9e24a07b8b9c24c05d721a1` 的 [EngineSDK/vllm/patches/0.26.0](../MindAgent-Boost/EngineSDK/vllm/patches/0.26.0/)。其中 `vllm_agent_hint.patch` 用于 vLLM，`vllm_ascend_agent_hint.patch` 用于 vLLM Ascend。Ascend 仓库已递归检出上游固定的 Catlass 和 GoogleTest 子模块。

在本目录运行以下命令可查看两份基线相对上游的改动。

```sh
git -C vllm diff --stat v0.26.0 cebaf573
git -C vllm-ascend diff --stat v0.26.0rc1 446032ea
```

已在两个上游标签上独立重放补丁并比对完整 Git 源码树，结果与上表的飞廉提交一致。共 34 个改动的 Python 文件通过语法检查。昇腾编译、模型推理和性能基准尚待实机验证。
