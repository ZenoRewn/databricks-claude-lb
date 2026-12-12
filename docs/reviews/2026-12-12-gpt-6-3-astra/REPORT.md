# 2026-12-12 GHCP gpt-6.3-astra 支持与 AKS 发布

Author: Zeno Ren

## 结论

`lb.zeno.ink` 运行应用源码 `9f5e86d`（PR #85），镜像 `zenoseaacr.azurecr.io/databricks-claude-lb@sha256:4c57b4794c2a17b418b23f1fc65b8bc5f799361046145dd89c7cc023c343ed8b`。发布 `lb-gpt63-9f5e86d-r2` 终态 `succeeded`，`/version` 为 `9f5e86d` / `matched`。发布协调器更新到 `51de19c`（PR #86，`lb-release-controller@sha256:1b6bb4e389800c55aab79f9a10e0bdb3e45d857576f617a660a2a04fc1112bd9`）。

## 不支持的四个原因与处理

| # | 原因 | 处理 |
|---|---|---|
| 1 | 只有 business seat `zenoren-icloud` 的 capability 含该模型，其 `allowed_models` 不含；`ZenoRewn` 上游没有 | `PUT /admin/copilot/accounts/zenoren-icloud` 加入（运行时 overlay，即时生效） |
| 2 | Codex 0.176.0-alpha.10 内置目录无该 slug，`codex_models.json` 种子无条目 | 由 `gpt-6.2-astra` 派生（仅改 slug / display_name）——**推定元数据**，官方目录收录后替换为原样条目 |
| 3 | GitHub 价格页去掉表上 `aria-labelledby`，12 月起每周刷新全部失败（`Missing or duplicate provider`），新模型计价未知 | provider 回落到紧邻 h2/h3 锚点；基线轮换到 `copilot-pricing-20261212.html`。详见 [GHCP 价格口径](../../COPILOT_PRICING.md) |
| 4 | 加入 `COPILOT_RESPONSES_ITEM_ID_MODELS` 需 `target_env`；首次发布 `lb-gpt63-9f5e86d` 在 preflight 因 workload identity webhook 追加的 `AZURE_*` env 判为漂移（生产未动） | 发布工具只容忍该精确后缀形状，见 [发布工具](../../RELEASE_TOOL.md) |

价格基线顺带变化：新增 `gpt-6.3-astra`（$8/$40，同 6.2 Astra）、`gemini-4-neon`；Gemini 4 Argon/Carbon 促销结束后 $4/$20；`claude-opus-4.8-fast` 下架回到未知。

## 线上验证

- `/v1/models`：`data` 含 `gpt-6.3-astra`（`supported_endpoints: ["/v1/responses"]`）；`?client_version=0.176.0` 的 `models` 含之，`prefer_websockets=false`。
- `/v1/responses` 流式 `completed`；`/chat/completions` 上游 400 `unsupported_api_for_model`（上游限制）。
- Claude：`/v1/messages` `databricks-claude-opus-5-5` 返回 `end_turn`。
- 计价 `get_pricing('gpt-6.3-astra')` = $8/$40，`checked_on 2026-12-12`；身份稳定化事件出现该模型。

## 未确认项

`data` 中 Claude 条目由上次的 21 变为 20（Databricks 12 个不变，GHCP 侧少 1）。推测是本次对两个账户重新 `discover` 后上游已下架的某个型号移出 capability，但无旧列表留存，**未确认**具体是哪一个。

## 新增 GHCP 模型的标准流程（本次实践）

1. `discover` 各账户，确认哪个 seat 有该模型；必要时更新 `allowed_models`。
2. 实测 `/v1/responses` 与 `/chat/completions`，写入 `OPENAI_COMPAT_DEFAULT_MODELS`。
3. 补 `codex_models.json`（优先官方原样条目；暂无时由同族派生并在回执注明）。
4. 计价：若官方页已列出，按新快照轮换基线（测试要求基线 = 解析结果，不手写数字）。
5. Responses 模型加入 `COPILOT_RESPONSES_ITEM_ID_MODELS`（随发布 `target_env`）。
6. 测试 → PR → CI → 发布工具上 AKS → 线上验证 → 写本类回执并更新索引。
