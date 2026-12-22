# 2026-12-22 Claude Opus/Sonnet 5.6 接入、ADB 改用 Entra 身份与 AKS 发布

Author: Zeno Ren

## 结论

`lb.zeno.ink` 运行源码 `a36a83c`（PR #105），镜像 `zenoseaacr.azurecr.io/databricks-claude-lb@sha256:4d96d9856a88c6a846019a15862e96826fc9a9723ef2b76281a0cb96ad5dbdaf`，1/1 Ready。发布 `lb-claude56-a36a83c` 终态 `succeeded`。`claude-opus-5.6` / `claude-sonnet-5.6` 经 GHCP 可用；九个 ADB 工作区改用 workload identity 后恢复。

## 根因

| # | 现象 | 原因 |
|---|---|---|
| 1 | 5.6 在网关不可用 | 只有 business seat `zenoren-icloud` 的 capability 含它们，`allowed_models` 未勾选 |
| 2 | 5.6 无法走 ADB | `serving-endpoints` 回 403 «newly launched model available only via Unity Gateway»；`/ai-gateway/anthropic/v1/messages` 上 `system.ai.claude-*-5-6` 当天 404 |
| 3 | 无 GHCP 优先规则的 Claude 模型 403（如 `claude-sonnet-5`、`databricks-claude-haiku-4-5`） | 九个 ADB PAT 同时 `Invalid access token`；403 是请求级错误，不触发跨 provider 转移 |
| 4 | 5.6 计价未知 | 内置基线为 12-12；周刷新最近一次 12-21 尚未包含 |

## 修复

- 运行时 overlay：icloud 的 `allowed_models` 加入两个 5.6；两条 per-model 规则 `providers: [copilot]`、`copilot_accounts: [zenoren-icloud]`，并同步写入 ConfigMap `model_routing` 基线。
- 代码：Databricks 端点新增 `auth: aad`，用 `DefaultAzureCredential` 取 Azure Databricks 资源（`2ff814a6-…/.default`）token；`auth` 写错拒绝启动。`claude-lb-id` 以 service principal（`workspace-access`）加入全部 10 个工作区。
- ConfigMap：九个 ADB 端点 `token: ${ADB_TOKEN_*}` → `auth: aad`。变更前用新镜像 + 候选配置 + 真实 Secret 跑校验 Pod：`load_config` 通过，九个端点 200。旧版备份于私有发布目录，旧 PAT 仍留在 Secret（已失效，仅作结构回滚）。
- 计价：基线轮换到 `copilot-pricing-20261222.html`，Opus 5.6 $4/$20、Sonnet 5.6 $2/$10（同 5.5）；下架 6 个型号回到未知。`mai-code-1.1-flash` 两账户 capability 与价目页均已消失，移出 `/models` 与 `target_env` 名单。

## 线上验证

- `/v1/messages`：`claude-sonnet-5`、`databricks-claude-haiku-4-5`（ADB）、`databricks-claude-opus-5-5`、`claude-opus-5.6`、`claude-sonnet-5.6` 均 `end_turn`；5.6 流式 `message_stop`。
- `/v1/chat/completions` `claude-opus-5.6` 200；`/v1/responses` 400（Claude 不走该入口，预期）。
- `/v1/models` 含两个 5.6，不含 `mai-code-1.1-flash`；Pod 内 `get_pricing` 5.6 = $4 / $2，`CHECKED_ON 2026-12-22`。

## 未确认项

- **待办（ADB 上线后）**：ADB 的 5.6 需等 Unity Gateway 上线 `system.ai.claude-*-5-6`，并由网关新增 Unity Gateway 接入方式后才能作为备用路径。
- 新建 ADB 工作区时须同样添加 `claude-lb-id`，否则该端点 401。

## 追加：构建身份补齐（`lb-attest-a36a83c`）

首发镜像用裸 `docker buildx build` 只传了 `SOURCE_REVISION`，`/version` 的 `verification` 为 `unknown`。同一源码 `a36a83c` 改用 `python -m operations.build_identity --build-tag … --platform linux/amd64 --dependency-stage dependencies-offline` 重建（带齐 manifest hash、dirty/out-of-tree 标志），镜像 `sha256:e554df50be65ea4b513fbec3b81b1497cfaa316e6166e795c5a357cbcf1a9afb`；发布 `lb-attest-a36a83c` 终态 `succeeded`，`/version` 为 `a36a83c` / `matched`。**应用镜像一律用 `build_identity` 构建，不要直接 `docker build`。**
