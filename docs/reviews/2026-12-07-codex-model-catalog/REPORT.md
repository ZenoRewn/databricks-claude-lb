# 2026-12-07 Codex 模型目录兼容与 AKS 发布

Author: Zeno Ren

## 结论

`lb.zeno.ink` 已运行应用源码 `95129df`（PR #83），镜像 `zenoseaacr.azurecr.io/databricks-claude-lb@sha256:e287064bf3f2252fb64ee4d7a18fecd343c5de4304acb07457d0d2f1a7fff754`。发布 `lb-codexcat-95129df` 终态 `succeeded`，`/version` 为 `95129df` / `matched`。发布协调器同步更新到 `95129df`（`lb-release-controller@sha256:9b4db28d4870ebfb4ebdd06b4cced5d3bda7db16bd985df009c82d91444a736e`），因为其 `APP_FILES` 清单新增了两个文件。

## 事件与根因

Codex App 26.1201（内置 CLI 0.174.0-alpha.17）更新后，模型选择器里网关的模型为 0。`/models` 原先固定返回 `"models": []`，依赖旧版 codex-cli「空目录回落到 config 的 `model`」；新版不再回落。这是网关的兼容假设被客户端推翻，不是网关故障。

## 修复

- `codex_catalog.py` + `codex_models.json`（从 0.174.0-alpha.17 内置目录按精确 slug 取出的 9 条静态种子）。
- 请求带 `?client_version=` 时填充 `models`：与 `data` 同一份 `_collect_model_catalog()` 取交集；按条目 `minimal_client_version` 过滤；`prefer_websockets=false`、`service_tiers`/`additional_speed_tiers` 清空、`default_service_tier=null`（网关无 WS 路由、不转发 service tier）。
- 不带 `client_version` 时 `models` 仍为 `[]`，`data` 形状不变；Claude 只在 `data`，`/v1/messages` 未改动。

## 线上验证

| 请求 | `data` | 其中 Claude | `models` |
|---|---|---|---|
| 无版本 | 58 | 21 | `[]` |
| `client_version=0.174.0` | 58 | 21 | 9 个 GPT |
| `client_version=0.150.0` | 58 | 21 | `gpt-5.6-sol`、`gpt-5.6-luna` |

未在线上实际发起 Claude 推理；「Claude 不受影响」依据是代码路径未变与全量测试（1809 passed）。Codex App 重启后的界面显示由用户确认。

## 客户端切换

已从 `~/.codex/config.toml` 删除顶层 `model_catalog_json`（备份 `config.toml.bak-20261207-catalog`）。本地文件优先于远程目录，保留它会让网关目录失效。回滚：加回该行并重启 App。

## 维护：新增 GHCP 模型时

`data` 会自动收录新模型，但 **`models` 只列种子里有的 slug**——种子没有的模型在 Codex 选择器里静默缺席，没有任何报错。步骤：

1. 从新版 Codex 内置目录（或 `codex debug models`）取出该 slug 的完整条目，追加到 `codex_models.json`；不要手写字段或拷贝其他模型的条目。
2. Claude 等非 OpenAI 模型不进种子。
3. 跑 `tests/test_codex_catalog.py` 与全量测试，按发布工具发布（文件变更会改变 manifest，需走正常镜像发布）。
4. 用 `curl 'https://lb.zeno.ink/v1/models?client_version=<当前CLI版本>'` 核对 slug 出现。
5. 若同一模型也走 Responses，记得同时检查 `COPILOT_RESPONSES_ITEM_ID_MODELS`。

Codex 升级导致条目 schema 变化（新增必填字段）时，同样整体替换种子中对应条目。
