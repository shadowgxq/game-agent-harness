# V3.0 技能选择数据与 LoRA 实验

离线导入、审核、冻结、SFT 导出和基线入口已实现。真实数据集和 GPU 训练待验收。

## 1. 实验设计

按任务选择游戏、角色、场景和键位预设，分别登记配置版本。采集规模取决于希望比较的任务、决策类型和独立会话数。[dataset_500.yaml](../configs/dataset_500.yaml) 给出一组示例参数。

`skill_choice_v1` 的输入为决策前截图、目标和当时可用的候选，输出为 `{"choice":"候选ID"}`。Qwen 选择技能，Executor 负责按键时机、持键和结束条件。可用播放器与表格审核标签，YOLO 和 SAM 2 可辅助定位对象。

原始按键事件可以留作复盘，但不等于正确标签。例如同一次按右键可能是走路、起跳前对齐或空中修正。按键时序与 `Choice` 标签分开记录。

### 冒险岛 N 键盘示范小样本

在项目根目录运行下面的命令，按时间顺序填入同一轮录制的分段编号。输出目录需要使用新路径。

```powershell
python scripts/analyze_maple_demo.py --root data/raw/work --out data/review/maple_keyboard_new --keyboard-per-action 4 demo_分段编号1 demo_分段编号2
```

每类选 4 个片段，共 24 个。覆盖左移、右移、跳跃、高跳、主攻、下方向键。每条需有操作前截图、按下和松开时间、匹配的预设、两张后续画面以及可比较的小地图、蓝条和经验读数。同一分段内的复核窗口互不重叠。若某类数量不足，导出器报告缺口并停止，不复制样本补数。

打开导出目录下的 `index.html` 查看画面。`keyboard.jsonl` 中的 `keys` 记录片段主按键，`context_keys` 保留同一窗口内的其他按键。连续跳跃可能包含多次按下。后续画面和按键仅用于复核，待审表 `review_candidates.csv` 保留空答案。审核前不计入训练或模型准确率评测。同一轮录制的所有分段共用一个来源组。

## 2. 人怎么采集与标注

| 步骤 | 操作 | 产物与检查 |
|---|---|---|
| 1. 选场景 | 按场景确认平台、路线、能力和键位 | 对应的场景标定；未经验证的路线不列为可执行候选 |
| 2. 分段录制 | 正常操作，保存多个独立 session / episode；覆盖不同起点、目标、等待及误落恢复 | 原始录像或截图；游戏状态只来自可见画面 |
| 3. 选决策点 | 在起步、分岔、落地、改目标、恢复时暂停录像并取当时画面 | 每个样本对应一个真实决策机会，避免用连续近重复帧凑数 |
| 4. 建候选快照 | 已有 Runtime 时导出该时刻候选；尚无 Runtime 时依据同一标定规则人工填写候选表 | 保存完整 `id → skill + args + description`；记录来自人工还是程序 |
| 5. 标正确选择 | 审核者根据决策前信息选一个合理候选；教师模型只能提供待审核草稿 | `label`、`label_source`、`review_status`；含糊样本退回补标 |
| 6. 复核并冻结 | 检查图像、时间、候选、标签及重复，再固定分割 | 审核通过的样本、`manifest.json`、`splits.json` |

人工建候选并非凭空写几个动作：先列出画面中可靠的当前位置，按动作能力、已标定路线、当前目标过滤，再给每个候选加清晰说明。例如 `E01` 是“P0 到 P1，P1 可继续到 P2”。只有 `E01/E03` 这些不带解释的符号，不足以让模型判断路线。导出器将候选说明原样加入输入，后续 Runtime 使用同一格式。

至少保留一批有两个真实可行的非等待候选的决策。始终只有一个候选，只能测试格式遵循，不能证明模型会选路。等待、求助与停止也应有人工确认的样本；风险停止规则本身仍由 Runtime 独立执行，不依赖这次训练。

### 时间和来源

录像与事件使用同一单调时钟，示例单位为毫秒。若采用外部录像，记录视频 PTS 与采集时钟的映射；映射缺失时不声称已精确对齐按键。每条保留原 session、episode、帧引用及采集时间。输入帧不晚于决策点；后续成功结果只能用于复核和结果字段，不拼入训练输入。

示例配置使用单张截图。若判断必须依赖运动方向，可加入仅由过去帧计算的状态，或另建双图实验；训练和推理必须共享相同输入约定。单图无法确定的运动状态应标记未知，不能事后猜出速度再喂给模型。

## 3. 规范样本与最小文件

JSONL 每行一条。以下是格式示例，平台、时间和路线不代表真实采集：

```json
{
  "schema_version": "skill_choice_v1",
  "id": "s0001",
  "session_id": "session_01",
  "episode_id": "episode_003",
  "frame_ref": "images/s0001.jpg",
  "captured_mono_ms": 121000,
  "goal": "到达 P2 平台并站稳，优先选择已验证的较短路线；当前可靠落点是 P0",
  "candidate_set_id": "c0091",
  "candidates": [
    {"id": "a", "skill": "traverse_edge", "args": {"edge_id": "E01"}, "description": "从 P0 到 P1；已验证 P1 可继续到 P2"},
    {"id": "b", "skill": "traverse_edge", "args": {"edge_id": "E03"}, "description": "从 P0 到 P3；已验证 P3 可继续到 P2，路线较长"},
    {"id": "wait", "skill": "wait_and_observe", "args": {}, "description": "松键并等待可靠新画面"},
    {"id": "request_review", "skill": "request_review", "args": {}, "description": "请求复查路线"}
  ],
  "label": {"choice": "a"},
  "label_source": "human_review",
  "review_status": "approved"
}
```

`candidate_set_id` 只标识本条快照；下一条的 `a` 可以代表另一技能。不得把旧答案对应到新候选表。若调整候选排列或 ID，必须同时映射标签。不要使正确答案总落在第一项。当前格式每条记录一个审核通过的答案；存在多个等价合理选择时，采用固定标注规则，或另存可接受集合供评估，不能把合理答案无条件判错。

```text
data/raw/<session_id>/
data/curated/v1/images/
data/curated/v1/samples.jsonl
data/curated/v1/splits.json
data/curated/v1/manifest.json
runs/train/<run_id>/
reports/<run_id>.md
```

`manifest.json` 记录 schema、场景与键位版本、来源、图片变换、候选规则版本、审核计数、分割 seed、实际分割数量及文件哈希。真实截图、录像、权重和训练产物不提交 Git；仓库提交规格、配置和不含真实资产的格式示例。

### 按来源划分样本

当前冻结工具按原始会话、来源和重复画面分组。训练、验证和测试需要至少三个独立组。相关片段、相邻重复帧和增强副本归入同组。默认划分比例约为 80/10/10，报告中填写实际数量。

例如，500 条审核样本可分为约 400 条训练、50 条验证和 50 条测试。验证集用于选择参数和 checkpoint，冻结的测试集用于独立对照。复现这组数量检查时，可使用[专用评估选项](WINDOWS_LOCAL_RUNBOOK.md#有授权素材后)。

导出前检查图片解码、样本与候选 ID、时间来源、标签与候选对应关系、审核状态和分组独立性。统计各类决策及多候选样本数量。

## 4. 转成视觉训练 Dataset

规范 JSONL 保存路径；训练加载器负责解码图片和序列化目标、候选。TRL 的视觉对话格式包含真正的 `image/images` 数据及 image/text 消息块，不能仅把路径文字发给模型。[官方格式说明](https://huggingface.co/docs/trl/dataset_formats#vision-datasets)

下面是加载后的一条**逻辑格式**。`dataset export-sft` 导出的是带图片路径和同一提示模板的 JSONL；具体训练器解码和掩码仍需实测：

```python
{
    "images": [decoded_pil_image],
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": serialized_goal_and_candidates},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": '{"choice":"a"}'}],
        },
    ],
}
```

训练只监督目标答案。锁定并记录 trainer、processor、chat template 版本，检查 assistant 掩码确实覆盖答案且不把全部 token 设成忽略；具体掩码 API 以所选官方 notebook 为准。训练配置不能盲目截断图像 token。先缩图并控制文本长度，再按 TRL 建议设置 `max_length=None` 或验证过的长度上限，同时记录实际 token 峰值。[SFTTrainer 文档](https://huggingface.co/docs/trl/sft_trainer)

## 5. 6GB：先测训练，再决定完整运行

初始训练目标为 `Qwen/Qwen3.5-2B` 原始可训练 checkpoint，单图、batch=1、冻结视觉层、语言侧 LoRA、梯度检查点。训练环境与 Windows 游戏运行环境分开管理；关闭游戏、推理服务及其他 GPU 任务后再测。

先用训练集中的少量样本做 **20～50 个实际训练 step**，包含前向、反向和优化器更新，并完成一次验证及保存/重载。它与“20～50 条样本”或只跑推理不同。记录梯度累积与实际处理样本数，检查有限 loss、正确监督 token、显存峰值及稳定阶段 samples/s；首次编译开销单列。

6GB 能运行量化模型不等于能训练视觉模型。实际卡型、BF16 支持和软件兼容性均需检测；不能仅凭显存容量决定精度。如果 2B 训练 OOM 或不兼容，降低可控图片预算、检查 batch 与缓存后仍失败，可切换到 `Qwen/Qwen3.5-0.8B` 做流程实验，**同时重新测 0.8B 未训练基线**。0.8B Adapter 不能加载到 2B，其结果不能作为 2B 微调收益。若坚持训练 2B，应在可用且获授权的更大训练环境重测，不默默换模型或增加付费资源。

通过探测后，对训练分割中的样本运行少量 epoch，以验证集选择 checkpoint。LoRA rank、学习率、epoch 都是初值，不是保证有效的参数。训练时间按实测估算：

`训练样本数 × epoch ÷ 稳定 samples/s + 加载、编译、验证及保存时间`。

Unsloth 当前提供 Qwen3.5 视觉 LoRA 示例，并不推荐该系列常规 4-bit QLoRA；其参考显存数字不能替代本项目实测。沿用已验证的官方 notebook 与版本，不从其他模型教程直接套参数。[Unsloth 官方 Qwen3.5 训练指南](https://unsloth.ai/docs/models/qwen3.5/fine-tune)

## 6. 训练、导出与评估顺序

| 顺序 | 操作 | 必须保留的证据 |
|---|---|---|
| 1 | 冻结数据和提示模板，在验证集测未训练基线 | 同一图片、目标、候选及输出约束 |
| 2 | 完成训练探测，再进行正式 LoRA | base model/revision、实际配置、日志和 Adapter |
| 3 | 用验证集选 checkpoint，冻结后对两模型运行独立测试集 | 每条预测、解析结果、选择结果、错误分类 |
| 4 | 保存并重载 Adapter + 原始 checkpoint | processor、模板、EOS、模型与数据哈希 |
| 5 | 如需部署，合并/导出 GGUF 与匹配视觉组件 | 导出工具版本、量化与产物哈希 |
| 6 | 在 llama.cpp 重新做视觉与候选选择测试 | 同规模、同量化未训练模型的对照 |
| 7 | 离线收益明确后，在受控环境复核实际执行 | 完成率、接管、失败证据及停止机制测试 |

GGUF 是本项目的推理部署产物，不作为普通 TRL/PEFT 训练输入；不能默认 HF LoRA 文件直接适配任意 llama.cpp 版本。若导出改变视觉组件或模板，需要重新验证，不能沿用旧 `mmproj` 后声称部署已成功。[官方导出说明](https://unsloth.ai/docs/models/qwen3.5/fine-tune)

训练阶段先比较同一 HF 后端、同一 dtype 的原模型与 LoRA；部署后另比较同一 llama.cpp 后端、同一量化的两个 GGUF。P0 的重复左右图探针不能跨阶段作为学习效果基线。

对照报告至少包含合法 JSON 比例、正确候选数/总数、各类决策表现、等待/求助误判、多候选子集表现、延迟、显存和样本数量。不能只比较训练 loss；不能用 2B 未训练对 0.8B 微调归因 LoRA；不能用 BF16 未训练与 Q4 微调归因微调收益。例如，测试集为 50 条时，单条差异就占 2 个百分点，小幅差异不支持稳定提升结论。

若要声称训练提高了看图能力，可在验证集加一次遮图/换图检查；若答案完全由候选文字确定，只能报告技能选择效果，不能据此声称学会视觉控制。

每次训练的清单记录 base revision、Adapter、训练配置、processor/chat template、dataset/split hash、软件版本和评估结论。效果未提升则保留原模型，优先检查数据、输入和标签，不自动扩大训练。

## 7. 完成条件与当前执行入口

- 审核样本数量及来源、分组、哈希可核查，图片与候选标签一致。
- 目标显卡通过实际训练 step 探测，完成至少一次训练、保存和重载；缺硬件时标记“未测”。
- 提交同规格未训练/LoRA 的独立测试报告，明确有提升、无提升或证据不足。
- 若声称可以部署，必须另有 GGUF 视觉和协议复验；离线选择正确不代表游戏交互成功。

当前命令见 [采集和训练实操手册](COLLECT_AND_TRAIN_GUIDE.md) 与 [Windows 验收手册](WINDOWS_LOCAL_RUNBOOK.md)。`dataset` 支持离线导入、审核表、冻结包校验及 SFT 导出，`eval run-worker` 支持本地 Worker 基线，`train plan` 只生成计划。项目内通用训练入口尚未实跑，不能当作已经验证的 Unsloth 官方流程。
