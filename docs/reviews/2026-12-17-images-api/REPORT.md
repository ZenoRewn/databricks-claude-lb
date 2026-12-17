# 2026-12-17 图像接口 `/v1/images/*`：接入与 AKS 发布

Author: Zeno Ren

## 结论

`lb.zeno.ink` 运行应用源码 `8f504cc`（PR #90）。镜像为 `zenoseaacr.azurecr.io/databricks-claude-lb@sha256:2c289b909d81e003484154268cecc7e9c560be2217dfd9112175ec91c0d7af6c`。发布 `lb-images-8f504cc` 的终态是 `succeeded`，`/version` 返回 `8f504cc` / `matched`。

`REQUEST_BODY_TIMEOUT_SECONDS=600` 和 `REQUEST_BODY_IDLE_SECONDS=60` 在发布后仍然保留。协调器没有改动，没有新增依赖。

GHCP `gpt-image-2.5-flare` 已经可以通过 `POST /v1/images/generations` 和 `/v1/images/edits` 使用。Azure 侧已能通过 `image_deployments` 接入，但目前没有声明任何部署。

## 背景与实测（2026-12-17）

- **GHCP（`zenoren-icloud`，business seat）**
  - 上游 `/models` 列出 `gpt-image-2.5-flare`，`capabilities.type: "image"`，`supported_endpoints` 为 `/v1/images/generations` 和 `/v1/images/edits`。
  - 网关原先的能力发现只保留 `type == "chat"` 的模型，图像模型被过滤掉，所以完全没有路由。
- **GHCP 直连实测**
  - generations：200，约 7 秒，返回 `b64_json` 和标准 `usage`（输入 12、输出 196 个 image tokens）。
  - edits：multipart 和 JSON（`images: [{image_url}]`）两种形状都返回 200。
  - `stream: true` 返回 400 "streaming image generation is not supported"。
  - 对话模型请求 images 入口返回 400 `model_not_supported`。
  - ZenoRewn（enterprise seat）没有这个模型。
- **Azure**
  - 四个 `auth: aad` 资源上，`gpt-image-2.5` 和 `gpt-image-2.6` 都返回 404 `DeploymentNotFound`。用的是 Pod 的 workload identity 和 Entra token。
  - 结论是还没有部署，或者部署名与模型名不同。
- **Entra ID**：已经支持（`auth: aad` → `DefaultAzureCredential` → bearer），线上四个 Azure 端点都已在使用，不受 `disableLocalAuth` 策略影响。

## 改动

1. **两个新入口**，形状与 OpenAI 一致，只改写 `model` 字段。
   - multipart 的文件部分按原字节转发。
   - 保留 `image[]` 多图的顺序。
   - 按 part 声明的 charset 解码文本字段。
   - 没有文件的 multipart 请求仍然以 multipart 转发。
2. **候选集与对话模型不相交**，判定集中在 `_copilot_support_reason`。
   - 图像模型请求对话入口：返回 400 `unsupported_api_for_model`。
   - 对话模型请求图像入口：返回 404。
   - GHCP 由核验表 `COPILOT_IMAGE_MODELS` 和已发现能力共同决定；Azure 由 `image_deployments` 决定。
3. **能力发现**改为收录 `type in ("chat", "image")`。
4. **路由**：顺序同 OpenAI 风格面，per-key allowlist 只做减法。
   - 只有在上游明确不支持该模型，或所有端点都不可用时，才 fallback 到下一个 provider。
   - 执行状态不明时不重放。
   - 不支持流式。
   - 上游返回 200 但没有 `data` 时判为失败。
5. **计价报未知**。GHCP 价目页为图像模型单列了三个单价：文本输入 $5、图像输入 $8、图像输出 $30 每 1M。账本只有 input/output 两列，无法拆分，所以不套用单价。
6. **独立审查后修了两处**：
   - Azure 路径在占用 lease 之后、`try` 之外编码请求体，出错时 lease 不会释放。
   - multipart 的 charset 处理、文件默认 content-type，以及只有文本字段时会被编码成 urlencoded 的问题。

验证：本地全量 pytest 1858 passed（含新增的 `tests/test_images_api.py`，30 个测试），两个 UI 测试通过，PR #90 的 CI 全部通过。镜像在本地用 OrbStack 离线构建（wheelhouse）。

## 运维操作

- 执行 `POST /admin/copilot/accounts/zenoren-icloud/discover`，共发现 39 个模型，其中包含 `gpt-image-2.5-flare`。
- icloud 账户配置了 `allowed_models` 白名单，新模型被 `excluded_by_allowed_models` 挡下，网关返回 404。
  - 在原有 9 个模型基础上追加 `gpt-image-2.5-flare`，原列表不变。

## 线上验证（经公网 ingress）

| 项目 | 结果 |
|---|---|
| `/v1/models` | `gpt-image-2.5-flare`，`supported_endpoints` 为两个 images 入口 |
| generations（JSON，1024x1024 low） | 200，6.1 秒，1 张图，`usage` 原样返回 |
| edits（multipart，上传上一步生成的图） | 200，11.9 秒，输入含 1024 个 image tokens |
| 图像模型请求 `/v1/responses` | 400 `unsupported_api_for_model` |
| 回归：`gpt-6.3-astra` `/v1/responses` | `completed` |
| 回归：Claude `/v1/messages` | 正常完成（`max_tokens`，探针只给了 20 token） |

## 未确认项

- Azure `gpt-image-2.5/2.6` 的部署名和所在资源。部署好后在对应端点加上 `image_deployments: {对外名: 部署名}`，改 ConfigMap 并滚动重启即可，不需要改代码。目前这条路径只有单元测试，没有线上验证。
- JSON 形状的 edits 只直连上游验证过，没有经过网关实测。
- 图像费用在面板里显示未知，没有估算。
- 图像请求只受账户级熔断保护，不进入按模型的路由熔断（`_route_circuit` 只覆盖两个对话入口）。
- 新增 GHCP 图像模型时要做两件事：补进 `COPILOT_IMAGE_MODELS`，并且如果账户配置了 `allowed_models`，也要把它加进去。
