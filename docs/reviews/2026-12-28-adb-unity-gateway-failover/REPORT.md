# 2026-12-28 ADB Unity Gateway 作为 Claude 5.6 failover、图像计价与 AKS 发布

Author: Zeno Ren

## 结论

`lb.zeno.ink` 运行源码 `d353f07`（PR #108、#29），镜像 `zenoseaacr.azurecr.io/databricks-claude-lb@sha256:d9480a54b11f17886127bada7942e0d75f2d57e43ae9a7e69e0ed50fc48a51ee`。发布 `lb-adbgw-d353f07-r2` 终态 `succeeded`，维护 95.6 秒，7 条业务探针与账本检查通过，`cleanup_errors` 为空，`/version` 为 `d353f07` / `matched`。运行文件清单未变，协调器未重建。

## 根因与修复

| # | 现象 | 原因 | 处理 |
|---|---|---|---|
| 1 | 5.6 只有 GHCP `zenoren-icloud` 一条路径 | ADB 的 5.6 只经 Unity Gateway 提供 | 新增 `endpoints[].unity_gateway_models`，未声明的端点不是候选 |
| 2 | GHCP 全部熔断时 Claude 请求直接 503，不转 ADB | 转移白名单写的是 `lb_unavailable`，实际抛的是 `endpoint_unavailable` | 白名单补上；4xx 与执行状态不明的失败仍不换 provider |
| 3 | 取上游凭据失败后在途计数不归还 | 准入租约在取凭据之前已拿到，异常路径未结算 | 归还租约后再抛出 |
| 4 | 图像费用未知 | 三种 token 单价放不进 input/output 两列 | 解析官方图像价目表；实时按拆分估算，历史给上下界 |
| 5 | Codex 的 `gpt-6.3-astra` 元数据是推定的 | 接入时官方目录未收录 | 换成 Codex 0.180 内置目录内容；过滤 `persistent` 档位与音频输入 |
| 6 | 只配 Copilot 的网关 `/health/ready` 恒 503（PR #29） | 空的 Databricks 端点列表被当成全部熔断 | 空列表视为未启用；一个端点都没配仍为 503。本线上环境不触发 |

## 配置变更

先用新镜像 + 候选 ConfigMap + 真实 Secret 跑校验 Pod（`load_config` 通过，八个工作区 Opus/Sonnet 5.6 共 16 次请求均 200），再更新 ConfigMap 并随同一次发布加载，只中断一次。

- 除 eastus 外的八个 ADB 端点声明 5.6（eastus 当日仍 404）。
- `model_routing` 基线：`gpt-6-astra` 由 `zenoren-icloud` 改为 `ZenoRewn`，新增 `gpt-6.2-astra`、`gpt-6.3-astra` 同样限定 `ZenoRewn`，与运维在面板上保存的规则一致。
- `ZenoRewn` 重新 `discover`：29 → 35 个模型，新增三个 astra 与三个 Gemini 4。

计划 `lb-adbgw-d353f07` 在改 ConfigMap 前生成，未提交；`-r2` 绑定新配置。

## 线上验证

- 5.6 路径诊断：GHCP 1/2、ADB 8/9、Foundry 0/1；公网 Opus/Sonnet 5.6 均 `end_turn`。
- failover：Pod 内独立进程加载真实配置并人为打开 GHCP 熔断，GHCP 返回 503 `endpoint_unavailable`，两个 5.6 均由 ADB 返回 200。
- astra：三个模型生效账户与基线均为 `ZenoRewn`；`gpt-6.3-astra` `completed`。
- 图像：估算 0.5925 credits，等于上游自报 `total_nano_aiu` 592500000；历史页给出区间。
- Codex App 自带二进制（0.180.0-alpha.5.1）解析出 14 个模型，`gpt-6.3-astra` 实际完成一轮。

## 未确认项

- failover 只验证了非流式、人为熔断；没有等到真实的 GHCP 故障，流式转移仅有单元测试覆盖协议与 URL。
- 经 Unity Gateway 服务的响应体 `model` 为 `system.ai.claude-*`，原样透传；依赖该字段的客户端未测。用量仍记 `databricks-claude-*`。
- 三个 Gemini 4 与 `gpt-6.2-astra` 在 `ZenoRewn` 上未逐个推理。
- eastus 开放 5.6 后需补声明；Azure 图像部署的费用仍为未知。
