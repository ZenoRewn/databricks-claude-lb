# 验证与发布索引

Author: Zeno Ren

回执按时点保存，保留失败、修复、镜像身份和未验证边界。源码验证、GitHub 合并、生产部署与长期运行是不同证据，不能互相替代。

| 日期 | 范围 | 入口 |
|---|---|---|
| 2026-12-28 | **AKS 发布** `c9d5a15`：Unity Gateway 响应的 `model` 统一为 `databricks-claude-*`；流式 failover（文本、工具、thinking）与 `ZenoRewn` 四个新模型实测 | [发布回执](2026-12-28-unity-gateway-response-model/REPORT.md) |
| 2026-12-28 | **AKS 发布** `d353f07`：ADB 经 Unity Gateway 接管 Claude 5.6（八个工作区，eastus 除外），并修复 GHCP 熔断从不转 ADB 的白名单错误；GHCP 图像计价；`gpt-6.3-astra` 换官方 Codex 元数据；只配 Copilot 时就绪检查误报（PR #29）；astra 基线改为 `ZenoRewn` | [发布回执](2026-12-28-adb-unity-gateway-failover/REPORT.md) |
| 2026-12-22 | **AKS 发布** `a36a83c`：GHCP Claude Opus/Sonnet 5.6 接入（ADB 仅 Unity Gateway 且未开放）；九个 ADB PAT 同时失效，改用 workload identity（`auth: aad`）；价格基线轮换到 12-22 | [发布回执](2026-12-22-claude-5-6-adb-entra/REPORT.md) |
| 2026-12-18 | **AKS 发布** `90d6616`：会话中途从 Gemini 切到 grok 时，桥写入的 `lbchat1:` reasoning opaque 被回放给 grok 导致 400；原生兼容路径剥离该字段 | [发布回执（追加节）](2026-12-18-codex-app-request-compat/REPORT.md) |
| 2026-12-18 | **AKS 发布** `2ee22f8`：Codex App 0.179 请求兼容 —— App 把工具放进 `additional_tools` 输入项并使用 namespace / custom 工具等扩展，grok-4.7 对 7 类形状各 400、Gemini 桥不认 `additional_tools`。共享规范化层降为普通 function 并还原调用；协调器同步重建；以 App 自带 codex 二进制验收 | [发布回执](2026-12-18-codex-app-request-compat/REPORT.md) |
| 2026-12-18 | **AKS 发布** `25c7a68`：Responses→Chat 桥让 Codex 可用 Gemini 4（三个模型进 Codex 目录，元数据取上游真实值）；grok-4.7 `ultra` 自动降到 `max`。新增运行模块，协调器同步重建；独立评审抓到首帧前断开漏 lease 等 3 项，已修 | [发布回执](2026-12-18-gemini-responses-bridge/REPORT.md) |
| 2026-12-18 | **AKS 发布** `c2e7c93`：Grok/Gemini 目录按实测修正（下线 3 个、新增 Gemini 4 三个 chat-only；ZenoRewn 快照过期重新 discover，icloud 放行 Gemini 4）；新增「Codex 模型」子页与 `/admin/codex-models`，可隐藏种子条目或以模板显示种子外模型。首次提交排空超时回滚；`25dca66` 上线核验发现无 Responses 入口的规则能以 200 落库，`c2e7c93` 改为 400 | [发布回执](2026-12-18-codex-model-visibility/REPORT.md) |
| 2026-12-17 | **AKS 发布** `8f504cc`：新增 `/v1/images/generations` 与 `/v1/images/edits`（GHCP `gpt-image-2.5-flare`，Azure 通过 `image_deployments` 显式开启，与对话模型候选集不相交）；能力发现收录 `type: image`；icloud 的 `allowed_models` 追加该模型；费用报未知 | [接入与发布回执](2026-12-17-images-api/REPORT.md) |
| 2026-12-12 | **AKS 发布** `aa068ca`：Codex 慢上传 408 —— body 读取改为「停滞 60s + 总上限 600s」，接受 zstd 请求体（新增 `zstandard`），客户端开启 `enable_request_compression` | [修复与发布回执](2026-12-12-body-upload-timeout/REPORT.md) |
| 2026-12-12 | **AKS 发布** `9f5e86d`：支持 GHCP `gpt-6.3-astra`（Responses、Codex 目录、计价）；修复 GitHub 价格页结构变化致每周刷新全部失败；发布工具容忍 workload identity env 后缀（协调器 `51de19c`）；含新增 GHCP 模型标准流程 | [修复与发布回执](2026-12-12-gpt-6-3-astra/REPORT.md) |
| 2026-12-07 | **AKS 发布** `95129df`：`/models` 在带 `client_version` 时填充 Codex `models` 目录（静态种子 ∩ 可路由集合，清空 WS/service tier），修复 Codex App 26.12 显示 0 个模型；无版本调用与 Claude 不变；含新增模型时的种子维护步骤 | [修复与发布回执](2026-12-07-codex-model-catalog/REPORT.md) |
| 2026-12-01 | **AKS 发布** `7a9572a`：Copilot HTTP/2 优雅 GOAWAY（NO_ERROR，`last_stream_id=2^31-1`）不再中断在途流（h2/httpcore 补丁，新增 `h2_*` 指标）；顺带修复 `gemini-4-argon` 促销到期致 CI 红、发布协调器写死 3 个 `api_type` 致所有发布卡 preflight | [修复与发布回执](2026-12-01-h2-graceful-goaway/REPORT.md) |
| 2026-11-26 | **AKS 发布** `2aace34`：接入 Foundry `MAI-Decision-1.1`，新增 `POST /v1/decision`（官方判定协议原样透传，与生成式部署候选集分离），`/models` 可发现。第三次提交成功：第一次排空超时，第二次因 `databricks-claude-opus-5` 上游 403（ADB 凭据问题，旧版本同样复现）回滚。上线后补了托管身份的 `Foundry User` 角色，并把 eastus2 endpoint 换成 `services.ai.azure.com`（`cognitiveservices` 域名对 `/providers/*` 仍返回 401） | [接入与发布回执](2026-11-26-mai-decision/REPORT.md) |
| 2026-11-18 | **AKS 发布** `31b84fc`：GPT-6.2 Astra/Sol 接入。真正的阻塞是官方价格页新增的促销后价格句与图像模型表让价格刷新整份被拒，此后上线的模型全为未知；修复后刷新恢复（34 个模型）。运维侧：identity 名单加入两个 6.2、两账户重新 discover、icloud 放行 `gpt-6.2-astra`；入口实测两者 Responses-only。维护约 64 秒、7 条探针全通过 | [接入与发布回执](2026-11-18-gpt-6-2-onboarding/REPORT.md) |
| 2026-10-27 | **AKS 发布** `461de98`（第二次提交）：Codex 重复复发的真因不是回归 —— 稳定化逐模型 opt-in，刚开通的 `gpt-6.1-terra` 不在名单里，79 次请求零 identity 事件。排查中量出 reasoning 项的 id 在自己的生命周期里漂移（`gpt-6.1-sol` 三处三个 id），把稳定化扩到全部输出项。**第一次发布被 `grok-4.7` 的业务探针挡下并干净回滚**：它的 reasoning 项带六个 id，而 `reasoning_summary_*` 不在引用事件集合里，未知事件分支按设计 fail-closed 切断了流。补齐事件 + 加「只改写认全类型」白名单后重发，维护 63.8 秒、5 条探针全通过，并用生产抓的 18 帧真帧重放验证 | [复发诊断与两次发布回执](2026-10-27-identity-all-output-items/REPORT.md) |
| 2026-10-26 | **AKS 发布** `c638187`：运维报「自定义路由策略重新发布就丢失」，真因是 `zeno-sea-mysql` 处于 **Stopped**，`reload()` 每次启动超时，降级规则照约定回落基线 —— 而 per-model 路由的基线是**硬编码默认顺序**，于是每次发布都像规则被清空（启库后 `model_preferences: 2` 原样在，一条没丢）。新增 config 的 `model_routing` 段作为这一层的基线，并让策略库加载失败后退避重试到成功（停止条件是 `fully_loaded`，不是 `state == 'loaded'`）。维护 51.7 秒、11 阶段一次通过；ConfigMap 基线是独立第二步，校验 Pod 的 `fsGroup` 缺失曾造成 4 个账户的假阳性失败 | [修复与发布回执](2026-10-26-routing-config-baseline/REPORT.md) |
| 2026-10-22 | **AKS 发布** `09a9abb`：同一 Codex 会话把相同请求体重发 5 次、每次都 `response.failed`，5 次全部记成账户失败，熔断了 `zenoren-icloud`，无关模型因此拿到 503。改为同一请求体的 `response.failed` 在本轮连续失败里只计一次；同时补记上游错误码、请求体指纹和图片超限张数。一次通过 | [修复与发布回执](2026-10-22-failed-payload-scope/REPORT.md) |
| 2026-10-22 | **AKS 发布** `51507c5`：GHCP 在**每个 delta** 换一个 message ID，按原始字符串保存 alias 使约 5000 delta 的长回答撞 2 MiB 上限而中断（48h 内 10 次，全是 `identity_mapping_limit`）。alias 改存每 attempt 加 key 的 16 字节摘要，`max_aliases` 调到 131072；发布一次通过（首次 submit 因 shell 参数未拆分而未执行，生产未触碰） | [修复与发布回执](2026-10-22-ghcp-identity-digest/REPORT.md) |
| 2026-10-20 | GHCP 原生 Responses 的 message ID 稳定化：默认关闭、按模型启用，保留协议终态/工具字段/用量；本地与独立 QA 已通过，真实桌面与生产另行验收 | [实现与验证](2026-10-20-ghcp-response-identity/REPORT.md) |
| 2026-10-19 | **AKS 发布** `53615db`：Messages 面的候选判断**绕过了四层账户策略** —— 生产实测一次强制走 copilot 的 `/v1/messages` 落在运维**从未启用**的账户上，而诊断同时报它被排除。`select_endpoint` 只看 config 的 `models` 列表，而 Copilot 账户声明 `models: []`，谓词恒真。同一行代码还把 Foundry/GHCP-messages 的遥测归因写死成 databricks。维护 78.5 秒（首次提交在 preflight 403 中止，原因是迁移漏了一步 RBAC，生产未被触碰）| [发布回执](2026-10-19-messages-account-policy/REPORT.md) |
| 2026-10-18 | **AKS 发布 + 运维变更** `1d00c58`：上游 17 条凭据从 ConfigMap 明文迁入 Secret。先发一道**行为无变化**的闸门 —— `${ENV}` 引用解析不出来就拒绝启动，因为此前缺失变量被静默替换成空串且没有任何一层拒绝空 token；再用校验 Pod 确认 `load_config` 退出码 0 才动生产。发布维护 55.4 秒；四条真实上游请求与 MySQL 账本读写均通过 | [迁移回执](2026-10-18-credential-secret-migration/REPORT.md) |
| 2026-10-18 | **AKS 发布** `3464a78`：per-model 规则改为按**模型身份**匹配（三种拼法共用一条）—— 这修掉的不只是「配了没用」，`/v1/messages` 的失败转移先改写模型名，所以按 ADB/Foundry 拼法保存的 GHCP 账户限定**静默地不再做减法**；同时 Messages 面可指定第二跳。维护 62.6 秒、11 阶段一次通过 | [发布回执](2026-10-18-rule-identity-release/REPORT.md) |
| 2026-10-18 | **AKS 发布** `3afb3ac`：`/v1/messages` 优先序可逐模型设定（此前工作台唯一的「Foundry」是 gpt 那一面，对 Claude 无效），并补上 Foundry 的 `/stats`、`/metrics` 与看板入口；维护 58.0 秒、11 阶段一次通过。三个缺陷由真实浏览器实测抓到，fixture 全未覆盖 | [发布回执](2026-10-18-messages-order-release/REPORT.md) |
| 2026-10-17 | **AKS 发布** `0a9f830`：Claude 三路径上线，并首次把 Foundry 凭据配进生产；维护 48.0 秒、11 阶段一次通过。本次控制器必须重建（`APP_FILES` 多一个文件，旧控制器会拒 plan），且 Foundry 不在 `/stats` 与 `/metrics` 里是已知缺口 | [发布回执](2026-10-17-three-paths-release/REPORT.md) |
| 2026-10-17 | Claude 三路径（ADB / GHCP / Foundry）**接入完成**：三家都说 Anthropic Messages，合成器不需要；看板按协议面显示路径；实测抓到凭据进 repr、共享规整污染另外两家等四个真问题 | [接入回执](2026-10-17-claude-three-paths/REPORT.md)、[实测证据](2026-10-17-claude-three-paths/EVIDENCE.md) |
| 2026-10-17 | Claude 三路径实测证据：三家都说 Anthropic Messages，合成器不需要；推翻我自己两条文档推断，并发现已启用的 enterprise 账户 0 个 claude | [实测证据](2026-10-17-claude-three-paths/EVIDENCE.md) |
| 2026-10-17 | **AKS 发布** `34acc39`：Dashboard 工作台与 h2 连接退休一次上线；维护 66.7 秒、11 阶段一次通过，三协议探针与账本验收通过 | [发布回执](2026-10-17-aks-release/REPORT.md) |
| 2026-10-17 | 基于 a2007ad 的 Dashboard「密钥与渠道」五 TAB 与路由工作台优化；包含本地/独立 QA，GitHub 交付与生产发布分别验收 | [实施与验收](2026-10-17-dashboard-keys-channels/REVIEW.md) |
| 2026-10-17 | GHCP 再次 HALF_OPEN：一条 h2 连接用到服务端不再接受新流（无 GOAWAY，池子照旧复用），连接优雅退休与 stream id 观测；排除了体积与多路复用两个假设 | [事件回执](2026-10-17-ghcp-h2-connection/REPORT.md) |
| 2026-10-16 | GHCP HALF_OPEN 事件的证据口径（事件时间、重试预算、恢复可见性、图片判定收敛）AKS 发布；三项优化候选有意未改并记明理由，首轮因发布工具把已通过的镜像预检读成失败而回滚，发布后实测纠正了我自己的一条判断 | [事件与发布回执](2026-10-16-ghcp-half-open/REPORT.md) |
| 2026-10-15 | 面板独立密码与 HttpOnly 会话 AKS 发布；两步发布，并记下一次差点造成镜像回滚的误判 | [部署回执](2026-10-15-panel-password-aks/REPORT.md) |
| 2026-10-14 | 路由规则三段式（模型 → Provider → GHCP 账户）与面板解锁 AKS 发布；密钥驻留契约变更，三处缺陷在验证中发现并修复 | [部署回执](2026-10-14-routing-rules-aks/REPORT.md) |
| 2026-10-14 | 账户先落地后启用、凭据录入与 Foundry v1 AKS 发布；首轮因控制器缺一个 Secret 读权限而在 preflight 中止 | [部署回执](2026-10-14-inert-accounts-aks/REPORT.md) |
| 2026-10-10 | Claude 5.5 模型解析修复 AKS 发布；首轮因探针选用容量受限模型而回滚 | [部署回执](2026-10-10-model-resolution-aks/REPORT.md) |
| 2026-10-10 | 协议保证落地与重放白名单首次扩展 AKS 发布 | [部署回执](2026-10-10-replay-aks/REPORT.md) |
| 2026-10-10 | 停滞信号与证据门控 AKS 发布；preflight 拒绝与账本恢复 | [部署回执](2026-10-10-stall-aks/REPORT.md) |
| 2026-10-09 | 120 秒上游取消的生产取证；两项保护的实测局限 | [流取证](2026-10-09-stream-forensics/REPORT.md) |
| 2026-10-09 | 流协议取证与分层保护 AKS 发布；原故障未复现、未归因 | [部署回执](2026-10-09-stream-aks/REPORT.md)、[本地验证](2026-10-09-stream-reliability/REPORT.md) |
| 2026-10-08 | 图片像素修复 AKS 发布；额外大图上游 503 边界 | [部署回执](2026-10-08-image-budget-aks/REPORT.md)、[本地验证](2026-10-08-image-budget/REPORT.md) |
| 2026-10-01 | 每周价格刷新与 Logo AKS 发布；首次刷新成功不等于已观察一周 | [部署回执](2026-10-01-pricing-aks/REPORT.md)、[本地验证](2026-10-01-pricing-refresh/VALIDATION.md) |
| 2026-10-01 | 历史页参考费用修复：档位不可判时给上下界，无价仍显示未知 | [只读验证](2026-10-01-history-pricing/VALIDATION.md) |
| 2026-09-30 | Dashboard、明亮配色与版本标识 AKS 发布 | [部署回执](2026-09-30-dashboard-aks/REPORT.md) |
| 2026-09-30 | 图表明亮配色与 usage 告警只读评估 | [现场证据与建议](2026-09-30-chart-usage-review/ASSESSMENT.md) |
| 2026-09-30 | Dashboard、运行版本与仓库整理 | [本轮记录](2026-09-30-dashboard/REPORT.md) |
| 2026-09-30 | AKS 生产发布 | [部署回执](2026-09-30-aks-release/REPORT.md) |
| 2026-09-30 | 发布镜像与源码注解一致性 | [工具修复](2026-09-30-release-source-identity/REPORT.md) |
| 2026-09-30 | 诊断、阶段时间、适配与能力目录 | [实现](2026-09-30-lb-contracts/IMPLEMENTATION.md)、[验证](2026-09-30-lb-contracts/VALIDATION.md)、[独立 QA](2026-09-30-lb-contracts/QA.md) |
| 2026-09-30 | OpenClaw 附件与系统性评估 | [评估](2026-09-30-openclaw-assessment/ASSESSMENT.md) |
| 2026-09-21 | SSE 分段与缓存验收回执 | [修复记录](2026-09-21-probe-sse/REPORT.md) |
| 2026-09-21 | 合并前复核 | [Review](2026-09-21-main-merge/REVIEW.md) |
| 2026-09-21 | Copilot 价格与缓存写入 | [验证数据](2026-09-21-copilot-pricing/validation.json) |
| 2026-09-20 | 发布器故障、接管和恢复 | [验证](2026-09-20-post-upgrade-hardening/VALIDATION.md)、[复现入口](2026-09-20-post-upgrade-hardening/REPRODUCE.md) |
| 2026-09-20 | 服务可靠性第一批实现 | [历史记录](2026-09-20-service-optimization/README.md) |

原始日志和 JSON 由相应报告或证据 manifest 引用，保留供回溯，不混入日常快速开始。历史模型/端点样本不证明当前供应商能力或当前生产状态。未跟踪的私有事故目录不属于可公开发布材料。
