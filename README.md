# Game Agent Harness

纯视觉游戏 Agent 研究项目：本地 Qwen 选择短技能，反馈执行器落实操作，Sol 和 Luna 分工规划与复盘，独立 RiskGuard 负责异常停机。Codex 用于开发和离线评估。

**当前版本：V3.0 本机运行与离线验证版。** 已实现数据导入/人工审核工作流、冻结与评估、只读 DXGI 采集检查、FakeInput 运行和 RiskGuard。本机 RTX 4060 Ti 已跑通未训练的本地视觉 Worker；尚无完成审核的真实游戏数据集、正式基线、训练权重或游戏内真实输入成功证据。独立桌面窗口的键鼠自检已通过。

**游戏知识包**按角色和场景组织 Markdown / YAML 规则资料，供 Manager、Worker、训练和评估使用。实际职业、地图、键位、技能参数仍待校准；知识加载成功不代表已经实现刷图。见 [知识包使用与配置](docs/GAME_KNOWLEDGE.md)。

## Windows 统一工作台

双击根目录的 [start.cmd](start.cmd)。首页自动定位唯一的 MapleStory N 窗口。首页已选中当前地图训练（`training`），预填「在当前地图练级」。点「开始任务」，确认云端调用和真实键鼠后切回游戏。要调整开关或时限，点「配置窗口任务」。点「只读运行」可在本机试跑，不操作角色。启动工作台不会自动打开游戏、截屏或发送按键。

自己玩游戏时，点首页「玩家示范采集」→「开始采集」，切回游戏。工作台根据当前键位预设记录练级动作和操作前画面，按 F12 结束并生成待审核 CSV。详见[示范采集](docs/WORKBENCH.md#玩家示范采集)。

首页、画面观察和冒险岛窗口任务共用窗口选择。只读预览与实时观察可跟随窗口移动并重连。游戏重启后点「重新捕获」并重新选择窗口。任务失焦时会停止输入，只有已确认释放键鼠且保存了可继续计划的任务才能恢复。详见[窗口与暂停操作](docs/WORKBENCH.md)。

工作台默认开启云端规划，确认后可能产生费用。公开资料检索默认关闭，需要时单独开启。Sol 负责首次规划和总结，Luna 复盘并处理 Qwen 的主动求助，Research 按需检索公开资料。见 [Agent 运行机制](docs/AGENT_CONTEXT_DESIGN.md)。

- **数据处理**支持视频抽帧、截图导入、生成标注表、合并人工审核结果、校验、冻结与导出 SFT。
- **模型训练与评估**支持检查环境、生成计划、小步试训、LoRA 训练、单图推理及冻结集评估。左下角可启停本机模型服务。
- **知识与键位、窗口任务、画面观察**整合了原有的校准、对比、桌面自检、窗口任务、单帧与录像分析、实时观察。冒险岛任务在确认后才发送真实键鼠输入，云端仅接收经授权的文字和结构化证据。

[工作台操作与环境说明](docs/WORKBENCH.md) · [安装与本机验收](docs/WINDOWS_LOCAL_RUNBOOK.md)

## V3.0 技能选择实验

按任务选择游戏、场景、角色和键位预设。分别记录每组配置的版本、样本量和评估结果。

- Worker 根据决策前画面、目标、状态和候选返回 `{"choice":"候选ID"}`，Executor 控制按键时长。
- 数据由图片、审核后的 JSONL 和划分清单组成。按原始会话分组，样本量由实验设计决定。[500 条示例](configs/dataset_500.yaml)按约 400/50/50 划分训练、验证和测试集。
- 对比同规格原模型和 LoRA 模型，分别记录推理和训练的显存用量。YOLO 和 SAM 2 可辅助标注。
- 窗口任务用 `SOL_MODEL`、`LUNA_MODEL` 和 `RESEARCH_MODEL` 配置角色。离线回放与实时观察使用独立的本地测试计划。

[冒险岛 N 视觉验收记录](docs/VISUAL_REVIEW.md)列出单次决策、经验数字复核、任务进度和真实窗口的验证范围。

冒险岛 N 有[离线回放](configs/maplestory_offline.yaml)、[窗口观察](configs/maplestory_window_observe.yaml)和[独立窗口任务](configs/maplestory_task.yaml)三种配置。窗口任务的授权、当前键位、时限、暂停与恢复见[运行说明](docs/MAPLE_LEVELING.md)。

## 文档入口

| 文件 | 用途 |
|---|---|
| [V3.0 实施规格](docs/GAME_AGENT_V3.md) | 当前设计基线、架构与配置 |
| [最小游戏知识包](docs/GAME_KNOWLEDGE.md) | 五篇冒险岛 N 手册、配置、上下文预览与模型接线 |
| [一步步执行流程](docs/EXECUTION_WORKFLOW.md) | 从环境探测到数据、训练、受控运行的顺序 |
| [数据与训练示例](docs/DATASET_500.md) | 采集、标签、分割、LoRA 与部署复验规格 |
| [采集与训练实操手册](docs/COLLECT_AND_TRAIN_GUIDE.md) | 从录屏/截图到 CSV 审核、冻结、基线评估与 LoRA 训练的完整命令行步骤 |
| [鼠标轨迹与键盘间隔算法](docs/INPUT_VARIATION.md) | V3.0 补充：可复现的 FakeInput 离线仿真 |
| [开发路线](docs/ROADMAP.md) | 分批实现及实际状态 |
| [运行配置](configs/ori2.yaml) / [500 条实验配置](configs/dataset_500.yaml) | 运行默认值及实验参数示例 |
| [评估模板](docs/EVAL_REPORT_TEMPLATE.md) | 基线、微调、硬件和停机证据 |
| [V2.0 历史设计](docs/Ori2_Luna_Qwen_Game_Agent_V2.md) | 保留原文；冲突处以 V3.0 为准 |

## 检查游戏知识（不调用模型）

在仓库根目录使用已安装项目依赖的 Python：

```powershell
python -m game_agent_harness knowledge validate --game-profile games/maplestory_n/profile.yaml
python -m game_agent_harness knowledge preview --game-profile games/maplestory_n/profile.yaml --role manager --scene-id maplestory_n_generic
```

初始配置应显示 `calibration_status=incomplete`。按 [profile](games/maplestory_n/profile.yaml) 的缺项填写实际角色、地图和键位；后续给 `run`、`live-observe`、`eval run-worker`、`dataset export-sft` 或训练命令显式传入 `--game-profile`。详细命令及知识与候选配置的区别见 [使用说明](docs/GAME_KNOWLEDGE.md)。

自定义按键可[单独保存在当前键位文件](docs/GAME_KNOWLEDGE.md#单独维护当前键位)，配合 `--game-profile` 和 `--key-preset data/keybindings/current.yaml` 使用。

收到键位复核提示时，手动打开快捷键设置，在工作台「知识与键位 → 对比键位截图」中选择截图。[核对步骤与基准说明](docs/GAME_KNOWLEDGE.md#发现反馈不符后核对截图)

已有一张合法离线截图时，可用 [`eval image` 测试本机 Qwen](docs/GAME_KNOWLEDGE.md#用本地-qwen-试一张离线截图)。传入目标、场景候选与可选知识包即可查看模型选择，无需先冻结数据集。

需要单独验证 Windows 真实键鼠服务时，可运行 [专用窗口自检](docs/WINDOWS_LOCAL_RUNBOOK.md#独立桌面键鼠自检)。它只向自建测试窗口发送输入，游戏交互仍未通过验收。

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
