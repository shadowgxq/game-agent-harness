# Game Agent Harness

纯视觉游戏 Agent 研究项目：本地 Qwen 选择短技能，反馈执行器落实操作，可插拔 Manager 处理阶段规划，独立 RiskGuard 负责异常停机。Codex 用于开发和离线评估。

**当前版本：V3.0 本机运行与离线验证版。** 已实现数据导入/人工审核工作流、冻结与评估、只读 DXGI 采集检查、FakeInput 运行和 RiskGuard。本机 RTX 4060 Ti 已跑通未训练的本地视觉 Worker；尚无人工审核的 500 条真实游戏数据、正式基线、训练权重或真实输入验证。

**新增：最小游戏知识包。** 已接入一个角色、一个场景的 Markdown / YAML 规则资料、Manager / Worker 上下文和训练/评估共用格式。实际职业、地图、键位、技能参数仍待校准；知识加载成功不代表已经实现刷图。见 [知识包使用与配置](docs/GAME_KNOWLEDGE.md)。

## V3.0 的第一项学习交付

**同一游戏的小任务 → 500 条人工审核的技能选择样本 → 未训练基线 → 一次 LoRA 实验 → 独立对照报告。**

- 输入：决策前画面、当前目标、当时的合法候选及必要状态。
- 输出：`{"choice":"候选ID"}`。按键时长仍由 Executor 处理，不与原始键鼠标签混训。
- 数据：图片 + JSONL + 划分清单；约 400 训练 / 50 验证 / 50 测试，按原始录制会话分组。
- YOLO / SAM 2：可选辅助标注，第一批 500 条可以不用；不先建标注平台、训练服务或模型注册中心。
- 6GB：2B Q4 是推理候选；视觉 LoRA 必须单独实测。0.8B 可降档，但必须与同规格基线比较。
- Manager：默认 `fixture`；云端 provider、model、reasoning 配置化，不绑定 Luna 或 Terra。

## 文档入口

| 文件 | 用途 |
|---|---|
| [V3.0 实施规格](docs/GAME_AGENT_V3.md) | 当前设计基线、架构、配置和边界 |
| [最小游戏知识包](docs/GAME_KNOWLEDGE.md) | 五篇冒险岛 N 手册、配置、上下文预览与模型接线 |
| [一步步执行流程](docs/EXECUTION_WORKFLOW.md) | 从环境探测到数据、训练、受控运行的顺序 |
| [500 条数据与训练](docs/DATASET_500.md) | 采集、标签、分割、LoRA 与部署复验规格 |
| [采集与训练实操手册](docs/COLLECT_AND_TRAIN_GUIDE.md) | 从录屏/截图到 CSV 审核、冻结、基线评估与 LoRA 训练的完整命令行步骤 |
| [异常检测与人工接管](docs/RISK_GUARD.md) | 可见提示、停止状态机、非固定流程与随机性边界 |
| [鼠标轨迹与键盘间隔算法](docs/INPUT_VARIATION.md) | V3.0 补充：可复现的 FakeInput 离线仿真 |
| [需求与验收](docs/REQUIREMENTS.md) | 可检查的交付条件 |
| [开发路线](docs/ROADMAP.md) | 分批实现及实际状态 |
| [AGENTS.md](AGENTS.md) | Codex 开发约束 |
| [运行配置](configs/ori2.yaml) / [500 条实验配置](configs/dataset_500.yaml) | 运行默认值及待完成的真实数据实验 |
| [评估模板](docs/EVAL_REPORT_TEMPLATE.md) | 基线、微调、硬件和停机证据 |
| [V2.0 历史设计](docs/Ori2_Luna_Qwen_Game_Agent_V2.md) | 保留原文；冲突处以 V3.0 为准 |

## 必须维持的边界

游戏状态只能来自操作系统提供的可见画面。禁止读取或修改目标游戏进程内存、进程注入、游戏 Hook、封包拦截/修改、客户端修改及反作弊绕过。项目自身的图像缓冲、模型显存、运行状态和假输入测试不属于游戏内存读取。

真实输入仅用于明确许可的单人或自建测试环境。冒险岛 N 在本版只作为合法取得的离线画面研究配置，不接正式服自动输入。RiskGuard 收到已配置检测器报告的可见警告、验证、未知模态提示或运行故障时停止并交还人工；不能保证识别未配置画面，也不预测服务端封号。

## 检查游戏知识（不调用模型）

在仓库根目录使用已安装项目依赖的 Python：

```powershell
python -m game_agent_harness knowledge validate --game-profile games/maplestory_n/profile.yaml
python -m game_agent_harness knowledge preview --game-profile games/maplestory_n/profile.yaml --role manager --scene-id maplestory_n_generic
```

初始配置应显示 `calibration_status=incomplete`。按 [profile](games/maplestory_n/profile.yaml) 的缺项填写实际角色、地图和键位；后续给 `run`、`live-observe`、`eval run-worker`、`dataset export-sft` 或训练命令显式传入 `--game-profile`。详细命令及知识与候选配置的区别见 [使用说明](docs/GAME_KNOWLEDGE.md)。

## 在 Windows 上运行（不训练，不发送真实输入）

本机项目已有 `.venv`。新装时以 Python 3.11 创建环境并安装 [Windows 运行时版本锁](requirements-win-py311.lock) 与项目：

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-win-py311.lock
& $py -m pip install -e .
& $py -m game_agent_harness doctor
& $py -m pytest -q
& $py -m game_agent_harness run
& $py -m game_agent_harness sim input-variation
```

更多本机证据、采集和本地视觉自检命令见 [Windows 验收与复现](docs/WINDOWS_LOCAL_RUNBOOK.md)。`run` 默认使用规则 Worker、fixture Manager 和 FakeInput；提供 `--frame-index` 才会回放合法离线素材。`capture-check` 是单独的内存采集诊断，并不实现桌面到真实输入的自动控制。云 Manager 需要显式启用，训练依赖需另建环境。历史 [视觉探针](probe_worker.py) 仅是 Ori 2 左右分类，不能替代完整选择协议和冻结集评估。
