# 纯视觉游戏 Agent · V3.0 实施规格

2026-12-12 · 北京时间。实现进度及实测记录见[开发路线](ROADMAP.md)。

V3.0 用画面反馈驱动技能选择和执行。按实验目标确定游戏、任务、角色、场景、键位预设和样本量，分别记录模型表现与任务结果。

## 1. 版本关系与交付范围

V3.0 为当前权威规格。[V2.0](Ori2_Luna_Qwen_Game_Agent_V2.md) 保留原文，作为控制细节与历史选型的参考；冲突以本稿为准。

| 项目 | V3.0 决定 |
|---|---|
| 游戏与任务 | 按任务配置角色、能力、键位与场景，可分别评估不同组合 |
| 数据规模 | 根据任务覆盖和独立会话数确定，按来源分组 |
| 训练示例 | `skill_choice_v1` 根据画面和目标选择技能，输出 `choice` |
| 学习工具 | 图片、JSONL、manifest、训练与评估工具 |
| YOLO / SAM 2 | 按需用于辅助标注或感知 |
| Manager | 窗口任务由 Sol 规划，Luna 复盘，Research 独立受权 |
| 低显存部署 | 以 6GB 和 8GB 为例，按目标机器的实测结果选型 |
| 正常操作 | 最新状态驱动的选择与反馈控制，目标或结果变化后再规划 |
| 异常操作 | 独立、确定性的停机与人工接管 |

实验清单记录游戏、场景、角色、键位版本与数据哈希。比较不同配置时，分别统计各组的样本量、决策正确率和交互完成率。

## 2. 架构与职责

```mermaid
flowchart TD
    S["操作系统可见画面"] --> P["感知与状态估计"]
    S --> G["独立 RiskGuard"]
    P --> M["Sol 与 Luna"]
    P --> W["本地 Qwen Worker"]
    M -->|"阶段目标"| W
    W -->|"候选选择"| R["Runtime 校验与调度"]
    G -->|"许可或停止"| R
    R --> E["反馈 Executor"]
    P -->|"实时纠偏"| E
    E --> I["独立输入服务"]
    G -->|"撤销许可与松键"| I
```

| 部件 | 职责 |
|---|---|
| Capture | 采集系统画面，保留原始采集时间和坐标变换信息 [S1] |
| Perception | 估计位置和运动趋势，标记未知字段 |
| Worker | 根据画面、目标和候选快照选择技能 |
| Manager | 划分任务阶段、复查路径 |
| Runtime | 校验版本、时限和候选快照，记录执行结果 |
| Executor / Input | 执行短技能，管理输入租约与持键状态 |
| RiskGuard | 检查可见异常与运行状态，触发暂停和人工接管 |
| Recorder / Builder / Trainer | 整理素材、导出样本、训练和评估 |

Codex 在离线工程层开发、检查数据和分析报告。Runtime 是本项目自己的程序；使用 Codex 不会自动获得游戏运行器、训练系统或免费云端 API。

**数据链路可以先于完整 Runtime 实现。** 人工在录像上登记决策点和候选快照，构建审核样本；不必等 Manager、YOLO、执行器全部完成才开始标注。

## 3. 模型选型与显存配置示例

| 用途 | 6GB 候选 | 8GB 候选 | 选择依据 |
|---|---|---|---|
| Worker 推理 | Qwen3.5-2B Q4_K_M；不足再测 0.8B | 2B Q4_K_M；有余量时对照 Q6_K | 模型+视觉组件+缓存+游戏+桌面的实际峰值 |
| 4B | 不设为首轮默认 | 后续分时质量对照 | 与 2B 的任务质量及等待成本比较 |
| 视觉 LoRA | 可试 2B 或 0.8B，也可另选训练机器 | 2B 仍需单独试训 | 20–50 个含反向/优化器更新的训练 step |
| YOLO / SAM 2 | 可选、离线分时 | 可选、离线分时 | 人工标注节省量与实际显存 |
| Manager | 云端或 fixture | 云端或 fixture | 图片/结构化输出能力、权限与实测延迟 |

这些是待测选择，不能用模型磁盘大小代替显存峰值，不能只由“6GB”推断 BF16 支持、CUDA 兼容性或速度。先记录准确 GPU 型号、驱动、系统内存、推理/训练构建。游戏与训练分开运行。

推理示例采用单 Worker、单并发，使用一张约 640×360 的任务画面和可解释状态；对象太小则在保留任务上下文的前提下调整裁剪。全景/局部变换要可回溯。上下文 4096 是候选上限，实际根据图像 token 检查，不能裁掉候选或图像。

Unsloth 当前说明支持 Qwen3.5 视觉微调，同时不推荐常规 4-bit QLoRA；其示例显存不代表本项目在任意 6GB 卡上可用。[S2] 原始可训练 checkpoint 用于 LoRA，GGUF 用于部署；量化推理与训练精度是两个问题。

窗口任务的角色和预算见 [Agent 运行机制](AGENT_CONTEXT_DESIGN.md)。冒险岛工作台默认开启云端规划，网页检索需单独开启，运行前需确认。直接运行命令行时两项默认关闭。离线实验使用 fixture 计划。

## 4. 技能选择实验

1. 记录决策前画面、目标、当时状态和候选快照。每个候选都附技能、参数和说明。
2. 由人工审核 `choice` 标签。原始按键和后续结果用于复核，决策输入只包含当时可见的信息。
3. 按原始会话分组，冻结测试集。以 [500 条实验配置](../configs/dataset_500.yaml)为例，训练、验证、测试集约为 400、50、50 条。其他规模按实际分组报告。
4. 在相同输入上评估原模型和微调模型，用验证集选版本，再用独立测试集比较。按任务和配置列出结果。

[数据与训练手册](DATASET_500.md)说明了样本格式、分组和模型对照方法。

## 5. 正常运行如何做到不固定流程

[冒险岛 N 窗口任务](MAPLE_LEVELING.md)在真实前台窗口执行同一单选协议。当前实现与原案的逐项复查见[视觉验收记录](VISUAL_REVIEW.md)。

根据画面估计当前位置、运动和任务进度，生成合法技能，Worker 选择，Executor 边执行边纠偏，成功/失败后再观察。开始位置、目标、落点和可见障碍发生变化时，候选自然改变。

| 当前事件 | 处理 |
|---|---|
| 技能完成且目标未达成 | 根据新的真实落点重建候选 |
| 目标改变 | 旧目标/候选失效，在安全边界切换；急停可以直接抢占 |
| 误落到已知平台 | 根据实际位置选择已验证的恢复边，不能重复播放旧路线 |
| 同一边重复失败/连续无进展 | 封闭该边，先查感知与标定，再请求 Manager 复查 |
| 没有可信路线/状态不明 | 松键等待或请求人工 |
| 可见风险提示/失焦/帧龄超限 | RiskGuard 立即接管，正常选择逻辑不再运行 |

默认使用确定性的选择规则和模型解码。测试可改变起点、顺序和等价候选，记录种子以便复现。参见[停止状态机](../game_agent_harness/risk_guard.py)和[故障测试](../tests/test_risk_guard_matrix.py)。

[输入仿真](INPUT_VARIATION.md)用 FakeInput 评估鼠标曲线与键盘间隔，默认模式为 `locked`。仿真结果与真实窗口反馈分别记录。

## 6. 统一协议与时间

沿用 V2 的 `Observation / Plan / Choice / SkillResult`。程序生成时间、ID、版本，模型只返回计划或选择。所有计时用单调时钟；展示时间为 `Asia/Shanghai`。

| 新增/澄清字段 | 含义 |
|---|---|
| `guard_epoch` | 停止、人工恢复都更新；旧代次回复永久不能执行 |
| `candidate_set_id` | 决策时刻的候选快照，绑定具体 `skill + args` |
| `label_source / review_status` | 区分人类审核、教师草稿与未审核记录 |
| `session_id / episode_id` | 追踪源录像，防止训练/测试泄漏 |
| `base_revision / dataset_hash / split_hash` | 训练产物的最小可复现清单 |
| `max_pending_choices` | 暂存的待执行选择，默认值为 1 |
| `max_candidate_options` | 一轮供选择的选项上限，示例为 8，含 wait/request_review/stop |

待执行选择数和候选选项数分别配置。评估选路能力时，单列至少有两个可行非等待选项的样本。

收到模型回复后按请求快照解析，启动前再用新画面核对场景、位置、目标、租约和 Guard 代次。模型取消失败也不能恢复执行权。预取默认关闭。

## 7. 配置与最小工程实现

运行配置按基础配置、硬件覆盖、游戏覆盖、CLI 参数的顺序合并。字典深合并，列表整体替换。加载器见 [config.py](../game_agent_harness/config.py)。

| 文件 | 用途 |
|---|---|
| [ori2.yaml](../configs/ori2.yaml) | 默认观察模式、角色映射、Guard 与日志 |
| [6gb.yaml](../configs/hardware/6gb.yaml) / [8gb.yaml](../configs/hardware/8gb.yaml) | 硬件参数示例 |
| [maplestory_offline.yaml](../configs/maplestory_offline.yaml) | 冒险岛 N 录像回放 |
| [maplestory_window_observe.yaml](../configs/maplestory_window_observe.yaml) | 冒险岛 N 窗口观察，使用 FakeInput |
| [maplestory_task.yaml](../configs/maplestory_task.yaml) | 冒险岛 N 独立窗口任务，默认只读 |
| [dataset_500.yaml](../configs/dataset_500.yaml) | 500 条技能选择与 LoRA 实验示例 |

冒险岛 N 的[窗口实测](WINDOWS_LOCAL_RUNBOOK.md#maplestory-n-窗口验收记录)尚未确认角色移动。回放选择率和窗口任务完成率分别统计。

训练与运行使用独立虚拟环境。`requirements.txt` 维持现有探针环境；`requirements-training.txt` 是未锁定的候选依赖，需按官方安装说明选择 GPU/PyTorch，再在实际机器记录可复现版本。不能声称本次文档检查已经验证训练依赖兼容。

## 8. 验收与版本切换

第一组对照为 **未训练模型 vs 同规格 LoRA 模型**，其余变量固定：提示、图片处理、候选顺序/映射、量化和评估集一致。离线测候选准确率、非法输出、wait/request_review/stop、时延、显存；若换成 0.8B，必须重新取得 0.8B 原始基线。

部署需检查：原始 checkpoint → Adapter → 合并/导出 → 匹配 GGUF 与视觉组件 → 独立进程重载 → 原模型/微调模型同量化复测。不能只检查训练 loss 或文件存在。训练模板、视觉处理器与推理格式也须一致。[S2][S3]

独立 RiskGuard 故障验收在模型之外进行。`SendInput` 只报告插入系统输入流的事件数，不能当作游戏内部松键确认；报告区分接口返回、自己的持键账本和画面证据。[S4]

受控交互可沿用 V2 的 A/B/C/D 对照，云端组按实际配置的 Manager 命名。基本技能、多候选路线、目标改变、误落、过期结果和失焦均需检查。成功率门槛是工程目标，报告分母与未测项；结论应结合实际测试集规模。

不在运行中自动换模型。新版本带完整清单，在新会话启用；失败回退到先前验证的版本。测试集不能用于挑版本或变成下次训练样本。

## 9. 开发顺序与执行入口

完整逐步流程见 [EXECUTION_WORKFLOW.md](EXECUTION_WORKFLOW.md)，里程碑见 [ROADMAP.md](ROADMAP.md)：

**P0 接口与硬件探测 → P1 样本采集与分组 → P2 基线与 LoRA → P3 反馈运行与 RiskGuard → P4 可插拔云端 Manager → P5 可选视觉增强与完整回归。**

数据实验与运行验证可分别开展。训练失败时，可调整模型或图片预算，也可保留原模型继续运行验证。

训练时间使用实际稳定吞吐量估算：`训练样本数 × epoch / 每秒训练样本数`，另加加载、编译、验证、导出耗时。开发周期按每阶段实测障碍更新，不再把“14 天”作为训练和游戏稳定性的承诺。

## 10. 与 V2 的主要差异

| V2 或本轮讨论中的原提案 | 本版处理 |
|---|---|
| 首版不微调 | 可用监督学习实验对比原模型和微调模型 |
| 固定 Luna | 接口与配置可替换，首次 fixture |
| RTX 4060 Ti 8GB / 2B Q6 首测 | 6GB/8GB 候选并列，以实际 GPU 探测决定 |
| YOLO/SAM2 完整平台 | 可选标注助手 |
| 自动恢复描述不统一 | 风险/失焦/未知界面暂停后必须人工重新启用 |
| 文档命令可能误认已实现 | README/执行流程显式列出现有与待实现能力 |

## 11. 核查资料

外部工具事实依据如下（核查于 2026-12-11）；项目样本量、阈值、阶段与选型为本项目工程决定。

- [S1：DXcam 官方仓库](https://github.com/ra1nty/DXcam)：OS 画面采集、重复帧与采集行为。
- [S2：Unsloth Qwen3.5 训练指南](https://unsloth.ai/docs/models/qwen3.5/fine-tune)：视觉 LoRA、精度与导出注意事项。
- [S3：TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) / [视觉数据格式](https://huggingface.co/docs/trl/dataset_formats#vision-datasets)：图像解码、监督与截断。
- [S4：Microsoft SendInput](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput)：系统输入 API 的返回值与边界。
