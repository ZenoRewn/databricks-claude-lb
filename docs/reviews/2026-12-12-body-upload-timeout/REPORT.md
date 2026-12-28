# 2026-12-12 慢上传 408 与 zstd 请求体：修复与 AKS 发布

Author: Zeno Ren

## 结论

`lb.zeno.ink` 运行应用源码 `aa068ca`（PR #88），镜像 `zenoseaacr.azurecr.io/databricks-claude-lb@sha256:d52619e430fc91d7d30f32a6249c3c8d511e8bf529c35937f3b2a252761feab9`。发布 `lb-bodyup-aa068ca` 终态 `succeeded`，`/version` 为 `aa068ca` / `matched`。发布后另以 `kubectl set env` 设置 `REQUEST_BODY_TIMEOUT_SECONDS=600`、`REQUEST_BODY_IDLE_SECONDS=60` 并滚动（发布工具 `target_env` 只允许两个身份键，不能带这两项）。协调器未变（`51de19c`）。新增运行时依赖 `zstandard==0.25.0`（用户已确认）。

## 事件

Codex 报 `408 request_body_timeout`（`request_id=f49f9e2995cf8db9ce294b41a4178c0d`）。ingress 日志：该请求 13.7 MB、311.7 s，上游侧 300.010 s 后 408。

## 根因

不是网关或上游故障，是**上传带宽 × 请求体积**撞上**纯总时长**的 body 时限：

- 客户端上行约 45–55 KB/s；同一 `gpt-6.3-astra` 会话每轮重发完整上下文，请求体涨到 8–15 MB。
- 旧实现 `asyncio.timeout(REQUEST_BODY_TIMEOUT_SECONDS)`（线上 300）包住整个读取：字节一直在到也会被切断。
- 8 小时内 14 次 408（大多 9.8–14 MB，均在 300 s 截断）；同期 82 个 8–15 MB 请求成功，上传 200–298 s，贴着上限。
- 被拒请求 `upstream_sends: 0`，不重复计费、无副作用。

## 修复

1. **停滞 + 总上限两道闸**：每次等待新字节最多 `REQUEST_BODY_IDLE_SECONDS`（默认 60），总上限仍为 `REQUEST_BODY_TIMEOUT_SECONDS`（线上调到 600，与 ingress `proxy-read/send-timeout 600` 对齐）。
2. **接受 `Content-Encoding: zstd`**（Codex `enable_request_compression`）：解压后仍受 64 MiB 单请求上限与输入内存预算约束；损坏 400 `invalid_content_encoding`，其他编码 415。
3. 客户端：`~/.codex/config.toml` 的 `[features]` 加 `enable_request_compression = true`（备份 `config.toml.bak-20261212-compression`），`codex features list` 显示 `stable true`。

## 线上验证

- Pod 内 `admission.BODY_READ_TIMEOUT=600.0`、`BODY_IDLE_TIMEOUT=60.0`。
- zstd 请求体经**公网 ingress** `POST /v1/responses`（`gpt-6.3-astra`）→ `completed`；nginx 原样透传 `Content-Encoding`（`proxy-request-buffering off`）。
- Claude：`/v1/messages` `databricks-claude-opus-5-5` → `end_turn`。

## 未确认项

- Codex 真实大会话开启压缩后的实际压缩比未测；`encrypted_content` 等 base64 内容压缩率低，收益可能小于纯文本。
- 构建：本机 Docker 内访问 PyPI 出现 `SSLEOFError`，镜像改走 `--dependency-stage dependencies-offline`（本地 `.wheelhouse`）构建，依赖版本仍由 `requirements.lock` 锁定。
- 600 s 总上限下，极慢链路的单轮仍会等待数分钟；根治仍是会话 `/compact` 或改善上行。
