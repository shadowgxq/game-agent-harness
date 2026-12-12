# 最小游戏知识包：冒险岛 N 单图研究

2026-12-12 · Asia/Shanghai。本文是 V3.0 的知识层增量，覆盖一个职业、一张地图和少量基础能力。已实现本地加载、上下文构建及 Manager / Worker / SFT / 评估接线。实际角色、地图、键位和技能参数待校准；没有新增真实截图、500 条数据、模型权重或游戏刷图成绩。

## 1. 这一版解决什么

给模型提供可以核查的游戏规则和角色配置，帮助它解释当前画面与候选动作。知识包由五篇短手册和一个结构化 profile 组成，不需要 RAG、向量数据库或联网检索。

| 内容 | 入口 | 用途 |
|---|---|---|
| 游戏范围与规则 | [WORLD.md](../games/maplestory_n/WORLD.md) | 基础攻击、经验、掉落及证据边界 |
| 操作语义 | [CONTROLS.md](../games/maplestory_n/CONTROLS.md) | 移动、跳跃、攻击、技能的前置条件与效果证据 |
| UI 说明 | [UI_GUIDE.md](../games/maplestory_n/UI_GUIDE.md) | 血蓝、小地图、技能栏、未知界面 |
| 角色与能力 | [CHARACTER.md](../games/maplestory_n/CHARACTER.md) | 当前职业、主动/被动技能与就绪状态 |
| 单地图与怪物 | [SCENE.md](../games/maplestory_n/SCENE.md) | 场景识别、怪物与平台校准 |
| 精确配置 | [profile.yaml](../games/maplestory_n/profile.yaml) | 角色、地图、键位、技能槽位、来源与预算 |
| 视觉参考清单 | [screenshots/README.md](../games/maplestory_n/screenshots/README.md) | 后续应提供哪些素材及如何记录来源 |

先覆盖左右移动、跳跃、基础攻击和一个主要技能的语义。两个战斗能力槽位预留在 profile 中，所有真实参数为 `null`，不能视为已解锁、已绑定或可执行的技能。技能槽位上限为 5。任务、换图、装备强化、经济、Boss、复杂连招和长期自主刷图不在本次交付内。

## 2. 三类信息各自负责什么

| 信息 | 来源 | 如何使用 |
|---|---|---|
| 静态规则 | 本包 Markdown，附官方来源 | 说明游戏概念和操作条件 |
| 用户配置 | profile 中的职业、键位和技能参数 | 声明已核对的角色能力；空值持续保留为未知 |
| 当前观测 | `Observation`、决策帧与 `visible_state` | 判断此刻的位置、血蓝、怪物与技能状态 |

静态配置不会填补观测中的未知值。例如，技能的 `cooldown_ms` 是规则参数，不能据此推断此刻已经冷却。攻击动画、命中、击杀、掉落也分别需要画面证据。

知识层不生成动作候选、不修改键位、不提供怪物/血条检测器。**候选仍来自原来的场景配置或人工审核快照**；profile 中填写键位后，还须核对 `--scene-config` 与样本候选中的按键一致。现有 `maplestory_n_generic.yaml` 是 FakeInput 演示，其示例按键不能代表你的实际配置。未校准时，手册要求选择已有的等待/复查候选；这属于模型的决策约束，不是新增的确定性动作前置过滤器。

## 3. 加载与注入方式

`load_game_knowledge()` 一次读取 profile 及其声明的本地文档，生成不可变快照。文档路径相对 profile 所在目录解析，拒绝越界路径、符号链接越界、重复 YAML 键、未知字段、重复 ID 和无效来源引用。每个文本文件最大 64 KiB。来源 URL 仅用于追溯，不会在运行时访问。

`ContextBuilder` 从同一快照构建两种上下文：

- **Manager**：基础规则、角色配置与相关手册。只有传入的 `scene_id` 与 profile 匹配时，才加入该场景的具体资料。
- **Worker**：固定决策规则、必要配置和当前候选涉及的技能；不加入整篇攻略，也不扩充候选 ID。模型输出继续使用 `{"choice":"候选ID"}`。

默认预算为 Manager 12,000 字符、Worker 2,600 字符。这里统计字符，**不是模型 token 数**；图片、目标、候选等其他输入不包含在知识预算中。必需规则和配置超限会报错，选填文档整篇略过并记录 `omitted_documents`，不会切断半段规则。模型实际上下文是否容纳全部输入仍需目标模型验证。

每份上下文记录包版本、包内容 SHA-256、上下文 SHA-256、字符数、已加入和略过的文档。一个会话中修改磁盘文件不会改变已经加载的快照；修改知识后启动新会话，并重新记录哈希。

## 4. 先在本地检查与预览

以下命令从仓库根目录执行。Windows 可将 `python` 换成 `.\.venv\Scripts\python.exe`；安装方式见 [README](../README.md)。检查和预览不会访问模型、云端、桌面或游戏窗口。

```powershell
python -m game_agent_harness knowledge validate --game-profile games/maplestory_n/profile.yaml
python -m game_agent_harness knowledge preview --game-profile games/maplestory_n/profile.yaml --role manager --scene-id maplestory_n_generic
python -m game_agent_harness knowledge preview --game-profile games/maplestory_n/profile.yaml --role worker --scene-id maplestory_n_generic --candidate-skill move_left --candidate-skill jump --candidate-skill basic_attack
```

`status=ok` 只说明格式和必需上下文可加载。初始包应报告 `calibration_status=incomplete`、`gameplay_validation=not_assessed` 及缺项列表。预览应显示未知值，不能出现虚构的技能数值或已识别的怪物。

profile 是显式可选参数。已有命令不传 `--game-profile` 时维持原行为。运行类命令还会检查 profile 的 `game_id` 与合并后的运行配置一致，因此冒险岛包要配合冒险岛 overlay：

```powershell
python -m game_agent_harness doctor --game-overlay configs/maplestory_offline.yaml --game-profile games/maplestory_n/profile.yaml
python -m game_agent_harness run --game-overlay configs/maplestory_offline.yaml --game-profile games/maplestory_n/profile.yaml --scene-config configs/scenes/maplestory_n_generic.yaml --ticks 3
```

第二条仅用合成夹具、fixture Manager、规则 Worker 与 FakeInput 验证接线。知识包会被加载并记录，但 fixture Manager / 规则 Worker 不调用模型，不证明模型理解或刷图能力。

已有合法离线素材和本地视觉服务后，可在原回放命令增加同一参数：

```powershell
python -m game_agent_harness run --game-overlay configs/maplestory_offline.yaml --game-profile games/maplestory_n/profile.yaml --scene-config configs/scenes/maplestory_n_generic.yaml --worker llama-cpp --frame-index data/raw/session_001/frame_index.jsonl --ticks 10
```

`data/raw/session_001/frame_index.jsonl` 是待替换的素材路径，不随仓库提供。分辨率与场景校准需一致。`live-observe` 也支持 `--game-profile`，沿用其 FakeInput 只读链路；云 Manager 仍需原有显式启用参数。独立桌面观察台的粗分类界面不使用本包。知识配置不会启用正式服自动输入或修改 RiskGuard。

## 5. 与后续 500 条实验保持一致

运行、离线评估、SFT 导出和 LoRA 数据构建共用同一提示序列化器。启用知识时，参考资料放在独立 `GameKnowledge` 区块，实际观测、候选与标签协议保持原样。未来结果不得进入决策输入。

以下命令中的素材路径同样是占位。先按 [数据流程](COLLECT_AND_TRAIN_GUIDE.md) 建立并冻结真实素材，再运行：

```powershell
python -m game_agent_harness dataset export-sft --curated-dir data/curated/experiment_001 --split train --output data/exports/train.jsonl --game-profile games/maplestory_n/profile.yaml
python -m game_agent_harness train plan --curated-dir data/curated/experiment_001 --game-profile games/maplestory_n/profile.yaml
python -m game_agent_harness eval run-worker --curated-dir data/curated/experiment_001 --game-profile games/maplestory_n/profile.yaml --output reports/knowledge_baseline.md
```

导出会另写 `train.jsonl.manifest.json`，记录知识和冻结数据清单的哈希；知识信息不会回写或改变冻结数据包。训练计划、训练产物和评估报告也记录知识版本。`train plan` 不执行训练；`train smoke` / `train run` 同样支持可选知识参数，实际训练仍需独立训练环境和 GPU 验证。

所有使用知识的命令支持 `--knowledge-sha256`，填入之前记录的 `content_sha256`。不匹配立即报错，可防止比较过程中悄悄换手册。先用完全相同的知识包、候选、图片和提示模板比较未训练模型与 LoRA；如果想评估知识本身的收益，另外设置“不带知识 / 带知识”的对照，不把两种变化混为训练提升。

## 6. 下一步只需补齐什么

1. 选定一个角色和一张地图，核对职业、等级、地图名与目标怪物名。
2. 从实际键位页核对左右移动、跳跃、基础攻击和一个主要技能的绑定，并同步场景候选。无法确认的参数继续留空。
3. 核对主要技能是否已解锁、实际消耗、冷却与适用距离。填表只声明配置，不证明当前技能可用。
4. 按视觉参考清单提供去除私人信息的合法截图/录像；另外完成角色、UI、怪物和地形标定。原始素材不进 Git。
5. 先用少量人工审核的决策帧查看知识是否进入模型输入，再继续原有 500 条数据与训练实验。

这些真实资料不影响知识层代码交付，但没有它们，不能报告单图战斗、识别或训练效果已经通过。

## 7. 验证范围

自动测试覆盖：profile 校验与路径隔离、未知值保留、场景资料筛选、完整文档预算、快照与哈希、Manager 实际请求内容、Worker 候选输出约束、运行/SFT 提示一致、CLI 接线、版本固定，以及导出不改冻结数据。

新功能没有调用真实云模型、运行 GPU 训练或发送游戏输入。实际模型 token 占用、游戏画面识别、所选地图战斗效果及 Windows 端运行成绩需另行记录；本次测试结果不能替代这些验收。
