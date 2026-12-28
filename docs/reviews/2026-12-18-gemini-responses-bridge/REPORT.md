# 2026-12-18 Codex 用 Gemini（Responses→Chat 桥）与 grok 思考档位降级：AKS 发布

Author: Zeno Ren

## 结论

`lb.zeno.ink` 运行应用源码 `25c7a68`（PR #97，合并原 #96）。镜像 `zenoseaacr.azurecr.io/databricks-claude-lb@sha256:46e873dae660e234a0054e89d902b73a7b0231753beb86ed4282bae0fefb93f8`。发布 `lb-gemini-25c7a68` 一次 `succeeded`，`/version` 返回 `25c7a68` / `matched`。新增运行模块 `responses_chat_bridge.py`，协调器同步重建为 `lb-release-controller@sha256:2d812f38a3eecfdd4e483e3b93b883bc4e86f425b818b1bef725cc3d4d3615f1`。无新增依赖、无 DDL。

## 变更

- **Responses→Chat 桥**：GHCP 的 gemini-4-{carbon,hydrogen,neon} 只有 chat 入口，Codex 只说 Responses。名单内模型（`RESPONSES_CHAT_BRIDGE_MODELS`，默认这三个）在 `/v1/responses` 上翻译后走完整 chat 路由，响应带 `X-LB-Protocol-Bridge: responses-to-chat`。设计边界见 [流协议](../../STREAM_PROTOCOL.md#responses--chat-bridge)。
- **Codex 目录**：种子新增三个 Gemini 条目，上下文窗口与思考档位取上游 `/models` 真实值（carbon 264k/low–high，hydrogen 1M/low–xhigh，neon 265k/low–xhigh）。
- **思考档位降级**：grok-4.7 实测 minimal–max 可用，`ultra` 降到 `max`；Gemini 按各自上限降。

## 实施前实测（决定设计）

Gemini chat 入口：工具调用、并行工具调用、tool 结果里的图片、developer 角色、带 `__` 的工具名均可用；`reasoning_opaque` 缺失或伪造都 200（可安全跨账户回放）。抓取 Codex 0.154 真实请求体与 Codex App 0.179 会话记录：App 把 custom `exec` 放在名为 `functions` 的 namespace 里，回来的调用不带 namespace。

## 验证

- pytest 1929 passed、发布工具 151 passed、6 个 UI cjs 通过；流式单测基于生产实抓的 Gemini SSE。
- 本地网关接真实 GHCP + 真实 Codex CLI：多步工具任务、会话中途 gpt→gemini 切换保留上下文、多轮记忆、看图、截断为 incomplete、`previous_response_id` 400、中途断开 2 秒内释放 lease、发布探针解析器接受桥接流。
- 独立代码评审发现 3 项并已修复（补回归测试）：首帧前断开漏释放上游 lease（HIGH）；opaque 未进入 reasoning 的 `output_item.done`；未知 finish_reason 被当成功。
- 生产：业务探针含 `gemini-4-neon` 流式；三个 Gemini 流式 `response.completed`；Codex App 的 code-mode 工具表三个模型均正确调用 `exec`；grok `ultra` 200；messages / gpt-6.2-sol / gemini chat 回归 200；真实 Codex CLI 用 gemini-4-hydrogen 完成工具任务。

## 发布过程中的问题

协调器首次构建用了 `docker build -q`，PyPI 网络失败被吞，`set image` 拿到空 digest，新 Pod `InvalidImageName`（旧 Pod 一直在服务，未影响发布）。改用 `DEPENDENCY_STAGE=dependencies-offline`（`.release-wheelhouse`）重建后滚动成功。**协调器构建不要用 `-q`，push 后核对 digest 非空再 `set image`。**

## 未确认项

- 尚未在 Codex App 图形界面里实际选用 Gemini 跑一轮（CLI 与 App 工具表已验证）。
- `apply_patch` 未覆盖：当前 Codex 版本走 code mode，不发该工具。
- Gemini 4 仅 zenoren-icloud 一个账户服务，无冗余。

## 追加：`0ec8dd2` 修复 Codex Desktop 看不到任何网关模型（PR #99）

上线后用户反馈 Codex App 里没有 Gemini，原本能看到的 grok-4.7 也消失了。Codex Desktop（app-server 0.179）日志：`failed to decode models response: Data at line 1 column 689444`，位置正是 `gemini-4-carbon` 条目末尾。**解析失败时 App 丢弃整份目录、回落旧缓存**，所以所有网关新增模型一起消失；独立 CLI 0.154 能解析，因此 CLI 验收没有暴露。

根因是种子里为 Gemini 改的非安全字段（`apply_patch_tool_type: function` 等）。恢复模板值，并用测试钉住「Gemini 条目只改元数据类字段、键集合与模板一致」。用 App 自带的 codex 0.179 二进制本地 A/B 复现与验证；生产 `0ec8dd2`（镜像 `sha256:a0ec370205ce887354e3f473f9577bc5d0e43adcd9435aad8f3324b6f9bc1aa6`，发布 `lb-geminiseed-0ec8dd2` succeeded）再次用该二进制核验，14 个模型全部可见。

**教训：Codex 目录变更必须用 App 自带的 codex 二进制做解析验收，不能只用独立 CLI。**
