# 2026-12-01 HTTP/2 优雅 GOAWAY 断流修复与 AKS 发布

Author: Zeno Ren

## 结论

`lb.zeno.ink` 已运行应用源码 `7a9572a`（PR #79），镜像 `zenoseaacr.azurecr.io/databricks-claude-lb@sha256:e91bb16bb7bb0d5997c2065a46ed2f788f3279a34be6eb1954bc07cadd5f4507`。发布 `lb-h2drain-7a9572a-r2` 终态 `succeeded`，`/version` 为 `7a9572a` / `matched`。修复是否在真实 GOAWAY 下生效**尚未验证**：上线时四个 `h2_*` 计数器均为 0。

## 事件

Codex 请求 `gpt-6.2-sol`（Copilot 账户 ZenoRewn，约 1 MB、带图）报 `stream disconnected before completion`，`request_id=a6094de4e56b2823570ac57ae171f92a`。结构化日志：

| 字段 | 值 |
|---|---|
| `protocol_error_kind` | `http2_goaway` |
| `http2_error_code` | `0`（NO_ERROR） |
| `http2_last_stream_id` | `2147483647` |
| `upstream_headers_received` | `false` |
| 上游耗时 | 0.263s |
| `upstream_probe` | `ok`，dns 10ms，tcp 223ms |

72 小时内 `copilot_stream_network_error` 仅此 1 次。

## 根因

`last_stream_id = 2^31-1` 是 RFC 7540 §6.8 两阶段优雅关闭的第一阶段：不再开新流，已开的流仍会处理。本地用 h2 4.4.1 / httpcore 1.0.9（与线上 Pod 一致）复现：

- h2 收到任何 GOAWAY 都把连接状态机置为 `CLOSED`，此后在途流的 `send_data` 与 `RECV_HEADERS` 均抛 `ProtocolError`；
- httpcore 见过 GOAWAY 后对所有在途流抛 `RemoteProtocolError`。

网关的判断本身正确：NO_ERROR GOAWAY 不计入熔断，执行状态不明不重放。

## 修复

新增 `h2_graceful_drain.py`，仅对客户端连接、仅对 NO_ERROR：

- 连接不再接新流，在途流排空后关闭；
- 流 ≤ `last_stream_id` 继续发送请求体、读取响应；
- 流 > `last_stream_id` 走 httpcore 自带的 `ConnectionNotAvailable` 改投新连接（§6.8 保证未处理）；
- 排空中 socket 断开仍以带类型的 GOAWAY 上报，熔断与不重放规则不变；
- 其他错误码维持原行为。

被替换的四个私有函数按源码指纹钉在 `tests/test_h2_graceful_goaway.py`。去掉补丁时 6 个场景失败。`/metrics` 新增 `h2_graceful_goaway_total`、`h2_drained_streams_total`、`h2_rerouted_streams_total`、`h2_drain_interrupted_total`，排空时记 `kind: h2_graceful_goaway`。

## 发布中顺带修复

- **PR #80**：`gemini-4-argon` 促销价按 GitHub 定价页于 2026-12-01 截止，页面未给后续价（Gemini 4 Carbon 给了）。`main` 的计价测试因此当日起失败。保持未知、不编造价格；测试只豁免「促销到期、无后续价、到期前最后一天可计价」的模型。GitHub 公布新价后需补进 `copilot_pricing.py`。
- **PR #81**：发布协调器 preflight 写死恰好 3 个 `api_type` 指标序列；`2aace34` 新增 `decision` 后为 4 个，首次提交 `lb-h2drain-7a9572a` 停在 `incomplete_drain_observability`（未改动生产）。改为要求 `messages`/`responses`/`chat` 必须存在且 active 与 started 两组对称。自 2026-11-26 以来任何发布都会被此拦下。

## 发布记录

| 项 | 值 |
|---|---|
| 协调器 | `zenoseaacr.azurecr.io/lb-release-controller@sha256:b10f7b3f794b175ae6d817902f35e9c8d2831be5339f6f8167478af54c120077`（源码 `9259cce`，2 副本滚动更新） |
| 应用旧镜像 | `…@sha256:39683bee…`（`2aace34`） |
| 应用新镜像 | `…@sha256:e91bb16b…`（`7a9572a`，`operations.build_identity` 本地构建） |
| 发布 | `lb-h2drain-7a9572a-r2`：preflight → pausing → stopping → verifying_backend → verifying_business → finalizing → succeeded（14:56–14:58 +08:00） |
| 业务探针 | 沿用 `2aace34` 的 7 个探针 |

## 未验证

- 真实 GitHub GOAWAY 下在途流是否被服务端处理完。观察 `h2_drained_streams_total` 与 `h2_drain_interrupted_total`；后者增长说明服务端未兑现，Codex 仍会看到断流。
- 修复的流 > `last_stream_id` 改投路径只在 mock backend 上验证。
