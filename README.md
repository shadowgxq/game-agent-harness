# Game Agent Harness

纯视觉游戏 Agent 研究项目：本地 Qwen 选择短技能，反馈执行器落实操作，可插拔 Manager 处理阶段规划，独立 RiskGuard 负责异常停机。Codex 用于开发和离线评估。

**当前版本：V3.0 方案与配置基线。** 已有可运行代码仍只有 `probe_worker.py` 只读视觉探针；Recorder、Dataset Builder、Trainer、Runtime 和 RiskGuard 均待实现。仓库没有真实 500 条游戏数据、训练权重或目标显卡成绩。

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
| [一步步执行流程](docs/EXECUTION_WORKFLOW.md) | 从环境探测到数据、训练、受控运行的顺序 |
| [500 条数据与训练](docs/DATASET_500.md) | 采集、标签、分割、LoRA 与部署复验规格 |
| [采集与训练实操手册](docs/COLLECT_AND_TRAIN_GUIDE.md) | 从录屏/截图到 CSV 审核、冻结、基线评估与 LoRA 训练的完整命令行步骤 |
| [异常检测与人工接管](docs/RISK_GUARD.md) | 可见提示、停止状态机、非固定流程与随机性边界 |
| [鼠标轨迹与键盘间隔算法](docs/INPUT_VARIATION.md) | V3.0 补充：平滑曲线、有界时间变化、离线仿真伪代码与实施流程；待实现 |
| [需求与验收](docs/REQUIREMENTS.md) | 可检查的交付条件 |
| [开发路线](docs/ROADMAP.md) | 分批实现及实际状态 |
| [AGENTS.md](AGENTS.md) | Codex 开发约束 |
| [运行配置](configs/ori2.yaml) / [500 条实验配置](configs/dataset_500.yaml) | 待实现加载器的配置契约 |
| [评估模板](docs/EVAL_REPORT_TEMPLATE.md) | 基线、微调、硬件和停机证据 |
| [V2.0 历史设计](docs/Ori2_Luna_Qwen_Game_Agent_V2.md) | 保留原文；冲突处以 V3.0 为准 |

## 必须维持的边界

游戏状态只能来自操作系统提供的可见画面。禁止读取或修改目标游戏进程内存、进程注入、游戏 Hook、封包拦截/修改、客户端修改及反作弊绕过。项目自身的图像缓冲、模型显存、运行状态和假输入测试不属于游戏内存读取。

真实输入仅用于明确许可的单人或自建测试环境。冒险岛 N 在本版只作为合法取得的离线画面研究配置，不接正式服自动输入。RiskGuard 发现可见警告、验证、未知界面或运行故障时停止并交还人工；它不预测服务端封号，也不承诺随机操作可以防封。

## 当前可以运行：只读视觉探针

Windows PowerShell：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

按 [V3.0 的模型与硬件说明](docs/GAME_AGENT_V3.md) 选择待测模型，使用已验证的 llama.cpp CUDA 构建、匹配的 GGUF 与视觉组件启动本机服务。原 V2.0 §4 保留了安装示例；其 8GB / Q6 默认值不再代表所有设备。

准备两张主角分别位于左侧、右侧的 Ori 2 截图：

```powershell
.\.venv\Scripts\python.exe .\probe_worker.py .\left.png .\right.png --rounds 15
```

探针仅向 `127.0.0.1:8080` 发送本地图片，不抓屏、不输入、不调用云端；当前提示词仍针对 Ori 2 的白色主角。它不能用于宣称冒险岛识别、500 条评估或真实操作已经通过。重复两张图的延迟也不能代表新画面的在线延迟。

`doctor / record / dataset / train / run / report` 等统一命令尚未实现，详见执行流程。首次训练前另建训练环境；不要把训练依赖装入只读探针环境。
