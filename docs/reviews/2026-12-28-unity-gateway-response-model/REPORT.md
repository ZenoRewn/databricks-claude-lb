# 2026-12-28 Unity Gateway 响应模型名统一、流式 failover 实测与 AKS 发布

Author: Zeno Ren

## 结论

`lb.zeno.ink` 运行源码 `c9d5a15`（PR #110），镜像 `zenoseaacr.azurecr.io/databricks-claude-lb@sha256:3286af2e9f7c7629badfc713bc7512e1e0be280c9986c3d88bb2d3c0497191a3`。发布 `lb-gwmodel-c9d5a15` 终态 `succeeded`，维护 50.6 秒，`cleanup_errors` 为空，`/version` 为 `c9d5a15` / `matched`。ConfigMap 与环境变量未变，协调器未重建。

本次收掉 [上一份回执](../2026-12-28-adb-unity-gateway-failover/REPORT.md) 的三个未确认项。

## 根因与修复

经 Unity Gateway 服务 Claude 5.6 时，上游自报 `system.ai.claude-*`，经典 `serving-endpoints` 报 `databricks-claude-*`，同一个模型因路径而换名。JSON 与流式 `message_start` 现在统一为后者：只替换网关自己换上去的那个确切值，其余字节原样；遥测的 `resolved_model` 仍记上游自报名。

## 验证

- 测试：先有两条失败测试再实现；pytest 2027 passed / 7 skipped，两个 UI 测试通过；PR #110 的 CI 六项全过。
- 流式 failover（Pod 内独立进程、真实配置、人为打开全部 GHCP 熔断）：Opus / Sonnet 5.6 × 纯文本、工具调用、adaptive thinking，发布前后各 6/6 以 `message_stop` 结束；工具场景 `stop_reason` 为 `tool_use`。
- 发布后流式 6 次与非流式 2 次的 `model` 均为 `databricks-claude-*-5-6`。
- `ZenoRewn` 单账户流式实测：`gpt-6.2-astra`（Responses）、`gemini-4-carbon` / `gemini-4-neon` / `gemini-4-hydrogen`（Chat）均正常结束。
- 公网 Opus / Sonnet 5.6 `end_turn`，`gpt-6.3-astra` `completed`；新 Pod 0 重启，验收时日志无 ERROR。

## 未确认项

- failover 仍是人为熔断，没有等到真实的 GHCP 故障。
- 上一版 Pod 在发布成功约 12 分钟后（11:49）被替换过一次。Deployment 的 spec 与 ConfigMap 均未变，新 Pod 0 重启；事件已过期，原因不明。
- 经 GHCP 正常服务时 `model` 为 GHCP 自报的 `claude-*-5-6`，转到 ADB 后为 `databricks-claude-*-5-6`；跨 provider 不统一名称。
- eastus 开放 5.6 后需补声明；Azure 图像部署的费用仍为未知。
