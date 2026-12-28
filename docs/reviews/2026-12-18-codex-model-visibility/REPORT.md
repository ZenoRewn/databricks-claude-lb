# 2026-12-18 Grok/Gemini 目录修正与 Codex 模型可见性：AKS 发布

Author: Zeno Ren

## 结论

`lb.zeno.ink` 运行应用源码 `c2e7c93`（PR #92、#93、#94）。镜像为 `zenoseaacr.azurecr.io/databricks-claude-lb@sha256:9b3d7081b15d75118cd1b60999f26102ec8c96e8a2f2d9ea2f237452d491e972`。发布 `lb-codexfix-c2e7c93` 终态 `succeeded`，`/version` 返回 `c2e7c93` / `matched`。协调器未改动（无新增运行模块），无新增依赖。MySQL 新表 `codex_model_visibility` 由 `CREATE TABLE IF NOT EXISTS` 惰性建立，无需迁移。

本次共三次提交、两个版本：

| release ID | 镜像源码 | 结果 |
|---|---|---|
| `lb-codexvis-25dca66` | `25dca66` | **回滚**：`drain_timeout`（60s 内在途请求未排空）。维护窗口内自动恢复旧镜像，与新代码无关 |
| `lb-codexvis-25dca66-r2` | `25dca66` | `succeeded`，7 条业务探针通过 |
| `lb-codexfix-c2e7c93` | `c2e7c93` | `succeeded`。修复 25dca66 上线核验发现的两个问题（见下） |

## 一、Grok / Gemini 支持核验（PR #92）

代码本来支持这两家（OpenAI 风格面、经 GHCP）。不可用的原因是上游变化与运维配置：

- **上游下线**：`grok-4.6`、`gemini-3.8-flash`、`gemini-4-argon` 两个入口都回 400 `model_deprecated`。已移出静态目录 `OPENAI_COMPAT_DEFAULT_MODELS`；价目表保留，用于给历史用量计价。
- **新增**：`gemini-4-carbon` / `hydrogen` / `neon` 仅 chat（`/v1/responses` 回 400 «does not support Responses API»，chat 200，含流式），已收录为 chat-only。
- **ZenoRewn 能力快照过期**：快照仍列 6 个 Gemini/Grok，上游实际只剩 `grok-4.7`，请求被路由过去拿 404。两个账户均已重新 `discover`。
- **icloud `allowed_models` 不含 Gemini 4**：它是唯一有 Gemini 4 的账户。已追加三个模型（运维变更，经 `PUT /admin/copilot/accounts/zenoren-icloud`）。

## 二、Codex 模型可见性（PR #93）

Codex App 只能选 `/models` 的 `models` 数组显式列出的条目，原先只由 `codex_models.json` 种子决定。新增「密钥与渠道 → Codex 模型」子页与 `GET/PUT/DELETE /admin/codex-models[/{model}]`：

- 种子内模型可隐藏；种子外的可路由模型须指定一个种子条目作**模板**才能显示，元数据（上下文窗口、reasoning 档位等）全部推断自模板，API 与界面标 `inferred_metadata`。
- config `codex_models:` 为基线、策略库为 overlay，写错拒绝启动；overlay 即时生效。
- 不扩大可路由集合：路由不了的、无 Responses 入口的、Claude 都进不去。原因是闭集，`build()` 由 `exclusion_reason()` 派生。

## 三、上线核验发现的缺陷（PR #94）

`25dca66` 上线后实测：

1. `PUT /admin/codex-models/gemini-4-neon`（带模板）返回 **200** 并落库 —— 这条规则永远不会生效（Codex 只走 Responses），面板却显示为已配置。该行已手动删除。
2. 图像模型 `gpt-image-2.5-flare` 与判定模型 `MAI-Decision-1.1` 被标成「仅 Chat」。判断本身正确（它们都没有 Responses 入口），措辞错误。

修复：原因改名 `no_responses_entry`；已核验入口无 `/v1/responses` 的模型，PUT 直接 400。先补失败测试再修。

## 线上验证（`c2e7c93`）

- `PUT` gemini-4-neon / gpt-image-2.5-flare / MAI-Decision-1.1 → 均 400；策略库只剩 1 条规则（grok-4.7）。
- 运维写入 `grok-4.7 → {shown: true, template: gpt-6.2-sol}`（overlay）。`/v1/models?client_version=0.176.0` 的 `models` 由 10 个变为 11 个，含 `grok-4.7`；不带 `client_version` 仍为 `[]`。
- grok-4.7 按 Codex 请求形状（流式、`reasoning.summary: auto`、`text.verbosity: low`、function tool、`include: reasoning.encrypted_content`）实测：effort `medium` / `high` / `xhigh` 均 `response.completed` 并正常返回 function call；`max` 也 completed。
- 回归：`/v1/messages` databricks-claude-opus-5-5、`/v1/responses` gpt-6.2-sol 与 grok-4.7、`/v1/chat/completions` gemini-4-neon 均 200。
- 本地：pytest 1888 passed，6 个 UI cjs 通过；本地真实网关 + Chrome 渲染核验子页。

## 未确认项

- **grok-4.7 的推断元数据有一处已知错配**：模板 gpt-6.2-sol 声明的 reasoning 档位含 `ultra`，grok-4.7 实测 `ultra` 回 400（Bad Request）。Codex 里若选 `ultra` 会失败；`low`–`max` 可用。上下文窗口 500k 同样来自模板，未核验 grok-4.7 实际值。
- 尚未在真实 Codex App 里选 grok-4.7 跑一轮，以上为 Codex 形状的 curl 请求。
- Gemini 4 仅 icloud 一个账户服务，无冗余。
- 第一次提交的 `drain_timeout` 未查明是哪条在途请求；当时 `/metrics` 的各端点 active_requests 已为 0。
