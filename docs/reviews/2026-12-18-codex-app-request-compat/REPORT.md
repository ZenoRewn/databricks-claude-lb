# 2026-12-18 Codex App 0.179 请求兼容（grok 400 / Gemini additional_tools）：AKS 发布

Author: Zeno Ren

## 结论

`lb.zeno.ink` 运行应用源码 `2ee22f8`（PR #101）。镜像 `zenoseaacr.azurecr.io/databricks-claude-lb@sha256:1593540a2e723a246e46f6972e4463a6844378857d9e46332a1c9d4e7b77ddd1`，发布 `lb-appcompat-2ee22f8` 一次 `succeeded`，`/version` 为 `2ee22f8` / `matched`。新增运行模块 `codex_request_compat.py`，协调器同步重建为 `lb-release-controller@sha256:b26185a5f56a3575c5ac2e15038991c3045a471c1f536e51fc9fb8d00e327190`。无新增依赖、无 DDL。

## 现象

上一版（`0ec8dd2`）上线后，在 Codex App 中：

- Gemini 报 400 `unsupported_for_bridged_model`：`unsupported input item type: 'additional_tools'`。
- grok-4.7 报 `The model provider rejected the request`（上游 400）。

## 根因

Codex Desktop（app-server 0.179）发出的 Responses 请求带有 OpenAI 专属扩展。用真实 App 请求逐项二分，以下每一项 GHCP grok-4.7 都回 400，gpt-* 全部 200：

1. 工具表放在 `input` 里的 `additional_tools` 项（而非顶层 `tools`）—— 这也是 Gemini 桥报错的原因；
2. `namespace` 工具；
3. `custom`（freeform / grammar）工具，如 code mode 的 `exec`；
4. `agent_message` 输入项；
5. 无工具时仍带 `tool_choice`；
6. 图片 `detail: "original"`；
7. 回放上一轮 reasoning 时带 `content: null`（只在第二轮起出现，所以首轮能用、真实任务会失败）。

之前的验收用的是独立 CLI 0.154 与手拼请求，形状与 App 不同，因此没有暴露。

## 修复

新增 `codex_request_compat.py`，Gemini 桥与 `RESPONSES_COMPAT_MODELS`（默认 grok-4.7，原生 Responses）共用：把上述扩展降为普通 function 工具，响应（JSON 与 SSE）中的工具调用按请求自身的工具表精确还原为 App 认识的 custom / namespace 形状；无关 SSE 帧逐字节透传。gpt-* 不经过此层。另：Gemini 桥对没有对应调用的孤儿 tool 结果降为普通文本，并延后到当前 tool 批次之后。

独立代码评审发现 6 项并已修复补测：CRLF 分帧时工具调用不还原（中）、无 id 项误吞 delta、纯 function 工具不必改写流、工具去重、`allowed_tools` 名称展平、托管工具历史项丢弃范围、孤儿结果插入 tool 批次中间。

## 验证

- pytest 1953 passed、发布工具 151 passed、UI cjs 全部通过；fixture 来自本机 App 会话的真实形状（正文已脱敏）。
- 本地网关接真实 GHCP：回放失败的 App 会话与 60 项真实长历史（含全部 item 类型），grok 与三个 Gemini 均 `completed`。
- **生产，用 App 自带的 codex 0.179 二进制**：目录 14 个模型全部可见；grok-4.7、gemini-4-neon/hydrogen/carbon、gpt-6.2-sol 在 effort=ultra 下完成「统计行数并写文件」任务，结果正确；grok 与 gemini-4-neon 多轮 resume 记得上一轮的暗号与文件内容。发布前本地还验证了子代理任务（grok、gemini-4-hydrogen）。

## 未确认项

- 未在 App 图形界面里实测图片输入，只验证了请求里图片字段的转换。
- 生产未跑子代理任务（本地已验证）。
- Gemini 4 仍只有 zenoren-icloud 一个账户服务。

## 教训

Codex 相关的请求或目录变更，验收必须使用 App 自带的 codex 二进制（`/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex`），不能只用独立 CLI。

## 追加：`90d6616` 修复会话中途从 Gemini 切到 grok 时 400（PR #103）

`2ee22f8` 上线后，用户在 Codex App 中 grok-4.7 仍报 `Bad Request`（req `d15d1465…`）。该会话先用 gemini-4-carbon、再切到 grok-4.7：历史里的 reasoning 项带着 Gemini 桥写入的 `lbchat1:` encrypted_content，grok 原生 Responses 解不开即 400，gpt-* 静默忽略。原样回放复现：保留该字段 400、删除 200。

修复：原生兼容路径（`RESPONSES_COMPAT_MODELS`）剥离桥生成的 opaque，桥路径保留并照常解开。镜像 `sha256:f1c27ab7ead5c98f1fb649d179271908be195ba7e2ddbac764c8771ba5300351`，发布 `lb-grokreason-90d6616` 一次 succeeded，`/version` 为 `90d6616` / `matched`；协调器无需重建。

生产验证：失败会话原样回放 grok / gemini-4-neon / gpt-6.2-sol 均 200；用 App 自带 codex 0.179 先以 gemini-4-carbon 首轮、再 resume 切到 grok-4.7（effort=ultra），grok 正确记得暗号并执行工具。

另：本次发布前 Azure 登录过期（`az acr login` 失败），用户重新登录后切到 ACR 所在订阅继续。镜像推送后先核对 digest 再写 profile。
