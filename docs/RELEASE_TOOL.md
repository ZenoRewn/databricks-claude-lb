# 集群内发布与恢复工具

Author: Zeno Ren

2026-09-30：应用文件清单扩展了诊断、时序、adapter、能力和 build metadata 模块。使用 `python -m operations.build_identity --build-tag ... --platform linux/amd64` 可从本地 Git/source hash 生成构建参数；镜像构建时校验 manifest，`/config/effective` 读回运行匹配状态。该 helper 只构建本地镜像，不推送 registry 或部署。最终 registry/platform digest 仍在推送后绑定到发布回执；本地 image ID 不替代它。

本工具将计划、执行、恢复和验收放在同一持久状态机中。首次实现的本地和一次性 Kind 验证见 [实施与验证记录](reviews/2026-09-20-post-upgrade-hardening/IMPLEMENTATION_PROGRESS.md)。2026-09-30 已对 AKS 既有双协调器做镜像升级，并完成一次应用发布；现场身份、业务/账本、维护清理和未验证边界见 [部署回执](reviews/2026-09-30-aks-release/REPORT.md)。

## 支持范围

- v1 支持本项目单应用容器、单副本、MySQL 用量账本的维护发布；不做数据库迁移、数据恢复、凭据更新、LB 扩容或蓝绿切换。
- JSON 存储仍可用于 LB 服务，但发布器拒绝将其视为已经具备逐请求账本验收的后端。
- HPA 管理的目标、已识别的 GitOps 管理、注入 sidecar、版本绑定的 Service selector、selectorless 直连路由均需独立策略，v1 会拒绝进入维护。
- 全部入口由 Kubernetes 资源发现并对照计划。不存在直接 Pod 调用仍需运维确认；Kubernetes API 不能证明所有客户端的网络行为。
- 首次升级的旧实现只接受已核对的 892e397 运行文件指纹。旧版采用临时关闭全部 Service 的兼容路径；新版使用带所有权和执行代次的可恢复暂停。
- 旧版恢复引用必须是不可变的单平台 manifest digest，并与运行 Pod 的 imageID 相符；准备、集群预检和恢复开流前都核验。可变 tag、缺失 imageID、无法直接核对的多平台 index/config digest 均拒绝。工具不自动修改旧引用或猜测 index 到平台的关系。

## 架构与恢复原则

本地 CLI 只负责生成/提交计划及查询或发出取消、恢复请求。两个跨节点协调器中只有 Lease 持有者执行；工作负载另有互斥 Lease。本机关闭或提交连接丢失，不会结束集群内流程。

计划写入不可变 ConfigMap；完整 Deployment、Service 和恢复材料写入不可变 Secret。可变回执记录阶段、操作意图、读回结果及错误。配置和凭据内容不复制到公开回执；工具检查其身份/内容指纹，拒绝覆盖并发变更。

```text
preflight → gating → pausing → draining → stopping → starting
  → verifying_backend → restoring_routes → verifying_business
  → finalizing → succeeded

失败/取消 → recovering → finalizing → rolled_back / cancelled
所有权冲突、无法确认 writer 或恢复失败 → needs_attention
```

每次写入带对象 UID、resourceVersion、发布 ID 和执行代次条件。接管者重新读回现场；API ACK 丢失不等于写入未发生。前一次执行的暂停/恢复命令会被文件 revision 和 epoch 拒绝。

镜像与 `lb.zeno.ink/source-revision` Pod template 注解在同一次条件补丁中更新；回滚恢复原注解值或其缺失状态，保留无关注解。计划、集群预检和每次实际切换前的 server dry-run 均核对返回的完整目标 Pod spec/注解，正常 ACK 也读回核对；admission 改写不能被当成已应用。ACK 丢失仍先读回，不为补注解重复滚动。注解不替代 runtime hash 或 registry digest 证明。修复与验证见 [源码身份回执](reviews/2026-09-30-release-source-identity/REPORT.md)。

可选的 `target_env` 仅允许两个 Responses 身份配置：`COPILOT_RESPONSES_ITEM_ID_MODE` 和 `COPILOT_RESPONSES_ITEM_ID_MODELS`。它们与镜像、源码注解共用一次条件模板补丁，不支持任意环境变量、凭据修改或单独的环境滚动。旧镜像必须对应私有快照中的完整原环境；目标镜像必须对应计划的完整目标环境。其他 `env`、`envFrom` 和配置引用仍受保护。实际写入同时校验原模板、UID、resourceVersion、发布所有权和执行代次；任何其他环境状态均要求停止处理。

JSON Patch 在 Kubernetes SDK 完成序列化后，对字面 `<`、`>`、`&` 使用语义等价的 `\u003c`、`\u003e`、`\u0026` 转义。2026-10-21 的 AKS 维护前 dry-run 已验证：同一 UID/resourceVersion 和完整模板，默认编码在含这些字符的 initContainer 多行命令上返回 422，等价转义后返回 200。适配器仅包装当前客户端已有的连接池，不修改全局 JSON 编码器、认证、TLS、超时、其他请求类型或原值检查；存在 Content-Length 时同步更新长度。完整模板 CAS 和目标读回检查均保留。真实 SDK 编码回归由 CI 的 Python 3.12 任务安装既有协调器依赖锁后执行；未安装该 SDK 的其他应用测试任务只会显式跳过 SDK 专属用例，其余编码测试照常执行。

带非空 `target_env` 的计划使用 `lb-release-plan-v2`，使旧版协调器明确拒绝，而不会静默忽略环境变更。新协调器继续接受无环境变更的 v1 历史计划；非空环境变更不能塞进 v1。提交 v2 前必须确认两个协调器都已更新为支持它的镜像。回滚恢复整个原 `env` 列表，包括顺序、`valueFrom`、空值及字段缺失状态，不把原来不存在的配置留在旧镜像上。目标仍须使用不同的不可变镜像引用。

**唯一容忍的 env 差异是 AKS workload identity webhook 的后缀。** 带 `azure.workload.identity/use: "true"` 标签的 Pod 会被 webhook 追加 `AZURE_CLIENT_ID` / `AZURE_TENANT_ID` / `AZURE_FEDERATED_TOKEN_FILE` / `AZURE_AUTHORITY_HOST` 四个字面量，模板里没有。2026-12-12 `lb-gpt63-9f5e86d` 因此在 preflight 停在 `pod_environment_does_not_match_reviewed_image`（生产未动）—— 此前带 `target_env` 的发布都早于该标签启用。`verify_pod_environment` 只在标签存在、名字属于这四个、只有 `value`、整段位于模板 env 之后且不遮蔽模板已声明名字时剥掉它；其余任何差异照旧拒绝。

新镜像预检 Pod 使用计划环境，旧镜像预检 Pod 使用原环境；二者在接受成功前都读回核对镜像、`env` 和 `envFrom`。实际新 Pod 和回滚 Pod 在恢复路由前也需通过对应环境检查。预检的历史成功回执仍按原机制持久化，不因后续 deadline 改写而反复运行。配置在应用启动时加载，以上流程不提供在途请求的热切换。

单写者停止使用受控 Pod finalizer 保留容器终止证据，再允许启动替代实例；不通过 force delete 应用 Pod 冒充排空。未调度且已进入删除的 Pod 单独记录“未分配运行节点”的证据。节点失联而没有终止证据时不会启动另一 writer。

默认维护预算为 300 秒，前向切换最多 150 秒、排空最多 60 秒，至少保留 150 秒恢复时间。回滚到已经接过流量的新版之前，同样先暂停、排空并确认退出。预算是自动化恢复目标，不能保证控制平面或节点故障时仍在五分钟内恢复，也不授权强杀长请求。

日志持久化失败会独立尝试安全恢复，并在工作负载留下 recovery-only 标记，防止下一任执行者再次关闭已经恢复的旧路由。恢复动作不能撤销永久 drain，不能覆盖人工接管，也不能按 TTL 无条件打开流量。

## 安装材料

协调器使用独立镜像及 [独立依赖锁](../operations/release/requirements.lock)。

应用新增运行模块时，CLI 与协调器必须使用相同的 `operations/release/model.py` 文件清单；`validate_plan` 要求 `source_hashes` 与 `APP_FILES` 严格集合相等。`responses_item_identity.py` 已加入应用镜像、运行来源清单和 `APP_FILES`，所以后续发布该版本前需要重建并受控更新协调器镜像。协调器 Dockerfile 已复制整个 `operations/release` 目录，无须把应用模块另行复制到协调器；旧协调器不能验证新清单。此依赖不代表本次本地修改已经构建、安装或部署了协调器。

构建命令：

```bash
docker build --platform linux/amd64 -f deploy/release/Dockerfile \
  --build-arg SOURCE_REVISION="$(git rev-parse HEAD)" \
  -t YOUR_REGISTRY/lb-release-controller:YOUR_VERSION .
```

生成安装清单只输出 JSON，不访问或修改集群：

```bash
python -m operations.release.manifests \
  --namespace YOUR_OPERATIONS_NAMESPACE \
  --target-namespace YOUR_TARGET_NAMESPACE \
  --target YOUR_DEPLOYMENT \
  --image YOUR_REGISTRY/lb-release-controller@sha256:YOUR_DIGEST \
  --configmap YOUR_CONFIGMAP \
  --secret YOUR_REFERENCED_SECRET > coordinator.json
```

`--configmap`、`--secret` 可重复，必须列出实际引用。安装应作为明确的独立变更，核对清单和权限后执行；不能拿本仓库的通用 `deploy/k8s/` 覆盖现网。

协调器默认两副本、跨节点反亲和、滚动更新 surge=0/unavailable=1。两个实例未分别 Ready 时，发布预检不会放行。工具不会降低其他工作负载的资源 requests，也不会自动扩容节点。

RBAC 仅允许目标 Deployment 的读取/补丁、目标命名空间的必要 Pod/Service/EndpointSlice/Ingress/HPA 操作、指定配置与 Secret 的读取，以及运维命名空间的计划/回执/Lease。另需只读 Node get 来检查终止证据。Kubernetes RBAC 无法按标签限制动态 Pod 名称的 exec 权限，建议使用专用目标命名空间；代码工作负载白名单不是 RBAC 隔离的替代品。

生产安装不得启用 `--lab`。该选项仅允许 `lb-lab*` 目标命名空间，用于真实 API 写入后的 ACK 丢失、日志失败和受控中断测试；默认安装清单不启用。

## 准备、审阅与提交

安装 CLI 的独立锁定依赖：

```bash
python -m pip install -r operations/release/requirements.lock
```

计划配置示例中的值必须替换为当次真实目标。源 SHA 必须对应本地可读取的 Git 提交；非 lab 模式从该提交计算运行文件 hash，拒绝不一致的人工 manifest。

```yaml
release_id: your-unique-release-id
namespace: your-target-namespace
deployment: your-deployment
container: your-container
source_revision: YOUR_FULL_40_CHARACTER_GIT_SHA
image: YOUR_REGISTRY/YOUR_IMAGE@sha256:YOUR_64_CHARACTER_DIGEST
direct_pod_access: false
storage_compatibility: additive-compatible
legacy_bootstrap: false
public_urls:
  - https://YOUR_LB_HOST
business_probes:
  - api: messages
    model: YOUR_CONFIGURED_CLAUDE_MODEL
    stream: false
    max_tokens: 64
  - api: responses
    model: YOUR_CONFIGURED_OPENAI_MODEL
    stream: true
    max_tokens: 128
  - api: chat
    model: YOUR_CONFIGURED_CHAT_MODEL
    stream: true
    max_tokens: 64
```

需要一并调整身份配置时，可向 profile 增加以下可选块；模型名须替换为当次发现并批准的精确清单：

```yaml
target_env:
  COPILOT_RESPONSES_ITEM_ID_MODE: stabilize
  COPILOT_RESPONSES_ITEM_ID_MODELS: gpt-6-astra,gpt-6-sol
```

模式只能为 `off`、`observe`、`stabilize`。模型 CSV 不允许通配符、空成员、空白或重复项，每个名称最多 128 个 ASCII 字符、最多 128 个名称、总长最多 16384 字符；空字符串表示没有命中的模型。名称允许字母、数字、点、下划线、冒号、斜杠和连字符，并以字母或数字开头。仅接受字面字符串，不能传入 `valueFrom` 或脚本。所选键在原环境中重复时拒绝猜测其优先级。`review.json` 明示这两个允许公开的目标值；私有完整原环境仍仅留在私有快照中。

公开探针目标必须属于实际指向目标 Service 的 Ingress host；不向任意配置 URL 发送 LB 凭据，不跟随推理请求重定向。计划限制 1～8 个固定合成探针，每个最多 512 输出 token、合计最多 2048；`max_tokens` 是输出限制，不是供应商费用报价。

```bash
python -m operations.release --context YOUR_CONTEXT --kubeconfig YOUR_KUBECONFIG \
  --controller-namespace YOUR_OPERATIONS_NAMESPACE \
  plan --profile release.yaml --output .release-private/YOUR_RELEASE_ID
```

`plan` 读取现场并执行 API Server dry-run，不修改应用。新目录为 0700，文件为 0600，不覆盖既有计划。审阅 `review.json` 的旧版本、目标 digest、全部入口、固定探针/生命周期设置、预算与业务探针；私有 `snapshot.json` 不进入 Git、聊天或公开 artifact。

预检还会使用不匹配业务 Service 的短期 Pod 验证新旧镜像可拉取及导入、目标运行文件/真实 Dashboard、配置和只读 MySQL schema。检查列宽、collation、索引与引擎，不执行 DDL。验证 Pod 保留目标资源 requests 和调度条件；没有调度余量会停在维护前。

### 已修（2026-10-18）：首次拉取慢时，通过了的镜像预检会被读成硬失败

`_image_preflight` 的校验 Pod 带 `activeDeadlineSeconds=90`，而该函数在 preflight 阶段**每个 tick（1 秒）都被重新调用**，结论是从 `pod.status.phase` 现场推导的 —— 它不记住上一次的结果。于是 Pod 退出后、phase 尚未落到 `Succeeded` 期间若跨过 deadline，kubelet 会把它判成 `DeadlineExceeded` → `Failed`，下一个 tick 就抛 `image_preflight_failed`。

2026-10-16 实测到的时间线（节点上两个镜像都未缓存）：

| 时刻 | 事件 |
|---|---|
| t+0 | preflight 开始 |
| t+66 | `-new` 校验通过（拉取 + 校验 23 个运行文件共 66s），创建 `-old` |
| t+81 | `-old` 容器 **exit 0**、打印 `OLD_IMAGE_IMPORT_OK` —— 检查其实**通过了** |
| t+156 | `-old` 的 90s deadline 到；phase 迟迟未落到 `Succeeded`（sandbox 到 t+169 才拆），被判 `Failed` |
| t+171 | 下一个 tick 读到 `Failed` → `RuntimeError('image_preflight_failed')` |

**后果有界**：失败发生在 preflight，**不进入维护窗口**（`maintenance_started_at: null`），版本、Pod、generation 全程不变，生产零影响。换一个 release ID 重跑即可通过 —— 此时镜像已缓存在节点上，预检远快于 deadline 窗口。

修法是让 `_image_preflight` 把首次观察到的成功结果记进 `action_receipts`，后续 tick 不再重新推导，与工具里其他步骤的既有写法一致。**不要只调大 `activeDeadlineSeconds`**：那只是把同一枚时间炸弹的引线加长，首次拉取更慢时照样会炸。现场证据见 [2026-10-16 事件回执](reviews/2026-10-16-ghcp-half-open/REPORT.md)。

**2026-10-18 已实施**，并在那之上多加一条更早的成功判据：容器**以 exit code 0 终止**本身即视为通过。它在 `containerStatuses` 里出现的时刻**早于** phase 落定，也不会被后来的 `DeadlineExceeded` 改写 —— 正是上面那条时间线里 t+81 就已具备、而旧实现到 t+171 仍未采信的证据。两条判据任一成立即写入回执，后续 tick 直接返回且**不再读取 Pod**。回归由 `tests/release/test_image_preflight.py` 钉住：把判定还原成修复前的形态，其中 5 条会红。

授权范围和具体计划明确后提交：

```bash
python -m operations.release --context YOUR_CONTEXT --kubeconfig YOUR_KUBECONFIG \
  --controller-namespace YOUR_OPERATIONS_NAMESPACE \
  submit --directory .release-private/YOUR_RELEASE_ID
```

重复提交相同 release ID/相同计划只返回原状态；不同内容不能复用 ID。`submit` 不构建或上传镜像，目标必须已经是可拉取的不可变 digest。

## 状态、取消和恢复

```bash
python -m operations.release --context YOUR_CONTEXT --kubeconfig YOUR_KUBECONFIG \
  --controller-namespace YOUR_OPERATIONS_NAMESPACE status --release-id YOUR_RELEASE_ID

python -m operations.release --context YOUR_CONTEXT --kubeconfig YOUR_KUBECONFIG \
  --controller-namespace YOUR_OPERATIONS_NAMESPACE cancel --release-id YOUR_RELEASE_ID
```

取消是发送安全收尾请求，不是杀进程。旧 writer 未停止时恢复它的准入和原路由；已进入切换则按兼容条件回滚。状态为 `needs_attention` 时先核对实际对象、所有权、writer 和数据状态；人工接管后旧执行者不得继续写入。

在冲突已由责任人解决、恢复目标明确后，`recover --release-id YOUR_RELEASE_ID` 为该回执请求新的受控恢复窗口。它不重新发送执行结果不明的业务探针，不恢复旧数据库快照，不绕过 CAS 或节点失联条件。

`succeeded` 要求：目标身份和后端检查、所有路由读回、公网三协议中计划所列的实际终态、逐请求账本关联与 hash、维护清理全部通过。业务 exec ACK 丢失时读取同一 Pod 内的回执，不自动重复推理。

业务标记通过协议文本重组后检查：Messages 的 text delta、Responses 的 output-text delta、Chat 的首个 choice 内容会先拼接，再匹配 `LB_OK`，不能直接搜索原始 SSE。元数据、工具参数、推理内容不作为回答；有标记但缺少成功终态仍失败。Responses 完整文本快照替代 delta，不重复累加。

此次分段误判的本地复现、修复和生产归因边界见 [验收器修复记录](reviews/2026-09-21-probe-sse/REPORT.md)。

每条已解析检查保留 `completed`、`marker_found`、文本长度/hash 和请求 ID，不保留原始回答。业务 exec 非零后，新协调器通过受限的只读 `receipt` 命令取回同一 Pod 的缓存，并在恢复前写入发布 ConfigMap。应用与协调器须使用包含该能力的配套版本；若 Pod 在取回前消失或状态存储不可用，仍可能缺证据，不能宣称已保存完整原始报文。

`business` 完成失败（包括命中失败缓存）仍返回非零；`receipt` 的退出码 0 仅表示读取成功。尚在运行的缓存返回 `pending=true, verified=false`，协调器继续等待；任何退出码都不能替代对 `verified=true` 及完整发布终态的检查。

`rolled_back` 表示旧版本、原路由、公开健康和持久化就绪状态恢复；不会为了回滚验收再次执行可能已完成的模型请求。它不是“新版发布成功”，也不等于对所有供应商能力重新认证。失败预检 Pod 可保留诊断，回执列出其名称；历史计划和私有备份不自动删除。

协调器提供 `/metrics`，包括需要接管的数量、未结束维护的最老年龄和最近扫描时间，并写入 `ReleaseNeedsAttention` Kubernetes Warning Event。该能力不自动接入 OpenClaw 或任何外部消息系统。

## 验证边界

发布状态机、日志失败、ACK 丢失及真实 Kind 场景分别留有回执。Kind 使用合成上游与隔离 MySQL，不能替代 AKS、真实供应商、长期压力、控制平面灾难或独立发布复核。Lease 与持久时限依赖合理同步的节点时钟；API 不可达时停止未经确认的写操作。usage 仍是内存待写队列，没有零 RPO 承诺。
