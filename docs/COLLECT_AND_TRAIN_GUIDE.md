# 数据采集、标注、基线评估与 LoRA 训练操作手册（V3.0）

本手册演示如何用 CLI 导入素材、审核标签、冻结数据和评估模型。按任务选择数据规模，训练参数可参考 [dataset_500.yaml](../configs/dataset_500.yaml)。

Windows 上可双击 [start.cmd](../start.cmd)，按[工作台指南](WORKBENCH.md)在「数据处理」「模型评估」「模型训练」完成以下命令对应的操作。仍需在表格软件中逐帧审核，并单独准备 GPU 训练环境。

## 第 0 步：准备环境（Windows PowerShell）

### 1. 运行/数据处理环境（`.venv`）
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m game_agent_harness doctor
```

### 2. 训练专用环境（`.venv-train`，与运行环境分开）
仅在准备做 GPU LoRA 试训/训练时安装（按显卡 CUDA 版本从 PyTorch 官网选对应 wheel，再装 `requirements-training.txt`）：
```powershell
py -3.11 -m venv .venv-train
.\.venv-train\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv-train\Scripts\python.exe -m game_agent_harness train check
```
看到 `"ready_for_gpu_training": true` 且显示了你的 `gpu_name`、`vram_gb`、`bf16_supported` 即可。

---

## 玩家示范采集

在 Windows 项目目录打开 `start.cmd`，点「玩家示范采集」→「开始采集」，确认后切回游戏。先关闭聊天、登录等敏感界面，确保游戏客户区在主屏且无遮挡。按 F12、回车、聊天键或切出窗口结束。工作台和命令行都只在显式启动该任务后采集。在 PowerShell 也可以运行以下命令。

```powershell
py.exe -3.13 -I -S -B -X utf8 -u scripts/maple_demonstration.py --record-gameplay --seconds 180 --goal "在当前地图练级" --key-preset data/keybindings/current.yaml
```

- `configs/dataset_500.yaml` 中的 `sources.record_input_events` 只控制示范采集。普通任务和观察不会自动录制玩家操作。录制练级动作、`games/maplestory_n/agent.yaml` 中列出的额外示范动作和五个鼠标按钮。额外动作不会增加 Agent 的输入权限。按键对应关系从所选预设加载，技能描述会结合知识包。每次换预设后重新采集。
- 命令行添加 `--allow-admin-controls` 可启用工作台默认的按需授权。仅当指定游戏在前台且启动检查返回错误 5 时，系统才会请求本次管理员授权。确认后切回原游戏窗口。仅前台动作检测程序使用该权限，不注册后台键盘事件。此时日志中的 `input_source` 为 `foreground_controls`，预设 1 的主攻、其他技能、道具、界面快捷键、方向和鼠标按钮均使用同一动作表。聊天快捷键只标记结束。未支持的按键映射会在授权前明确报错。轮询可能漏掉极短按键。
- 每次会话生成独立 ID，默认目录 `data/raw/work/`。在 `demo_*.events.jsonl` 中，首行包含预设、知识包哈希、映射、各动作次数 `counts` 和最大轮询间隔，随后每行是一条动作记录。鼠标按钮只记录从游戏客户区内开始的点击，`client_xy` 为相对于客户区左上角的按下位置。普通模式默认通过 Windows Raw Input 接收键盘按下和松开事件，时间换算成本机单调毫秒。工作台显示采集进度，不另开按键窗口。命令行可用 `--input-source poll` 对照旧版轮询，轮询可能漏掉极短按键。记录不能证明按键的硬件来源。启动时已经按住的动作从下次按下开始记录，结束时未松开的动作没有虚构的结束时间。
- `images/` 保存动作前的 PNG，`frame_index.demo_*.episode_001.json` 保存原始时间和摘要。只配对前一次采样已经取得且距动作不超过 150 毫秒的画面。没有合适画面的操作仅留在事件记录。没有配对时不会生成空审核表。
- `demo_*.csv` 的 `notes` 保留动作、键位、持续时间和重叠按键。独立完整的单次动作预填 `choice`，同一帧多次按下、按住其他动作时新增的动作或未确认松开的动作留空。候选是预设模板，需要逐帧核对实际可用性。按键时序仅供复盘，不进入视觉模型输入。采集后直接从第 3 步审核该 CSV。

## 第 1 步：采集原始素材

1. 按任务记录游戏、角色、地图、能力和键位预设。配置变化时，分别保存对应的会话记录。
2. 录制系统屏幕或窗口视频，也可直接保存决策前的 PNG/JPG 截图。
3. 按独立会话分段录制。当前工具需要至少三个独立来源组才能划分训练、验证和测试集。以平台移动为例，可覆盖不同起点、分岔选路、等待和误落恢复。
4. **把原始素材放进本地 `data/raw/`（不进 Git）**：
   - 录像示例：`data/raw/videos/session_01.mp4`, `session_02.mp4`, ...
   - 截图文件夹示例：`data/raw/screenshots/session_01/*.png`

---

## 第 2 步：一键抽帧并生成 Excel/WPS 标注表

### 情况 A：你录的是视频（`.mp4` 等）
对每个独立会话执行一次抽帧（`--fps 1.0` 是抽样频率，不用它推造源时间）。对于同一原始会话分出的多个片段，传入相同的 `--source-group-id`。解码 PTS 不是本机单调时钟；只有已独立验证视频和输入时钟偏移后，才填写 `--pts-to-mono-offset-ms`：
```powershell
.\.venv\Scripts\python.exe -m game_agent_harness dataset extract-video `
  --video data/raw/videos/session_01.mp4 `
  --output-dir data/raw/work `
  --session-id session_01 `
  --episode-id episode_001 `
  --fps 1.0
```

### 情况 B：你采集的是截图文件夹
```powershell
.\.venv\Scripts\python.exe -m game_agent_harness dataset ingest-images `
  --source-dir data/raw/screenshots/session_01 `
  --output-dir data/raw/work `
  --session-id session_01 `
  --episode-id episode_001 `
  --capture-times-json data/raw/screenshots/session_01-times.json
```
截图时间 JSON 格式为 `{"frame_001.png": 123456, "frame_002.png": 123506}`（举例），数值必须来自采集器记录的真实单调毫秒值，不可用文件名或固定步长伪造。没有时间映射的截图可以登记，但不能当作正式标签或计时回放的证据。

### 生成带候选表的 CSV（直接用 Excel / WPS 打开）
```powershell
.\.venv\Scripts\python.exe -m game_agent_harness dataset make-csv `
  --frame-index data/raw/work/frame_index.json `
  --output-csv data/raw/csv/session_01.csv `
  --scene-config configs/scenes/ori2_room_a.yaml `
  --goal "到达目标平台并站稳" `
  --id-prefix s01_
```
> 如果你不用坐标标定、走纯视觉通用动作模式，可以不传 `--scene-config`，工具会自动填入通用候选（`move_right / move_left / jump / wait / request_review`）。

---

## 第 3 步：人工独立审核安全、候选与答案

用 Excel / WPS 打开 `data/raw/csv/session_01.csv`（已带 UTF-8 BOM，中文不会乱码），对照 `data/raw/work/images/` 里的截图逐行审核：

1. 看 `frame_ref` 对应的截图（决策前画面）。
2. 审查该时点的目标、可见状态和每项 `candidates_json`。自动填充只是草稿；只有候选确实合法且说明完整时才将 `candidate_review_status` 改为 `approved`。
3. 单独确认当时既无风险也无敏感内容，再明确填写 `is_risk_or_sensitive=false`。遇到警告、验证码、断线、聊天或私人信息时填 `true` 并排除；不确定则保留空白且不批准。
4. 仅依据该时点画面与合法候选，在 `choice` 填写正确候选 ID，再把 `review_status` 改成 `approved`。不得用未来画面或执行结果反推标签。
5. 模糊、重复或无法确认来源时间的帧保持 `pending` 或标记 `rejected`。

处理完各会话的 CSV 后，按任务统计 `approved` 数量和覆盖情况。

---

## 第 4 步：一键导入、校验、去重并冻结数据集

1. **合并导入所有已审核 CSV → `skill_choice_v1` JSONL**：
```powershell
.\.venv\Scripts\python.exe -m game_agent_harness dataset import-csv `
  --csv data/raw/csv/session_01.csv data/raw/csv/session_02.csv data/raw/csv/session_03.csv `
  --output-jsonl data/raw/work/raw_samples.jsonl
```
2. **检查完整性**（图片可解码、无未来字段、标签必在候选内、多候选占比）：
```powershell
.\.venv\Scripts\python.exe -m game_agent_harness dataset validate `
  --samples data/raw/work/raw_samples.jsonl `
  --root data/raw/work
```
3. **自动去重、按 `session_id` 零泄漏切分（约 80/10/10）并冻结哈希**：
```powershell
.\.venv\Scripts\python.exe -m game_agent_harness dataset freeze `
  --samples data/raw/work/raw_samples.jsonl `
  --root data/raw/work `
  --output data/curated/v1 `
  --seed 37
```
成功后冻结目录包含样本、来源记录、划分、图像副本及 `manifest.json`（覆盖字节哈希和解码像素指纹）。在冻结时单独保存 manifest 的 SHA-256，评估前将该值赋给 `$RecordedManifestSha256`。用验证集调参，保留测试集做独立比较。

---

## 第 5 步：一键跑未训练基线评估（先有基线再训练）

先在本地启动 `llama-server`（加载未训练 Qwen GGUF + 匹配 `mmproj` 到 `127.0.0.1:8080`），再执行：
```powershell
.\.venv\Scripts\python.exe -m game_agent_harness eval run-worker `
  --curated-dir data/curated/v1 `
  --manifest-sha256 $RecordedManifestSha256 `
  --split validation `
  --model-label qwen35_2b_q4_baseline `
  --run-id baseline_val_v1 `
  --save-predictions reports/baseline_val_preds.jsonl `
  --output reports/baseline_val_v1.md
```
如需复现 500 条示例，可额外传入 `--require-experiment-500`。该选项会校验总数、来源、各组数量和多候选覆盖，详见 [Windows 复现说明](WINDOWS_LOCAL_RUNBOOK.md#有授权素材后)。

打开 `reports/baseline_val_v1.md` 查看合法率、正确数/总数、多候选子集与 P50/P95 延迟。如果正确候选根本不在候选表里或画面看不清，先修数据和画面，不要盲目开训。

---

## 第 6 步：待验收的 GPU 试训（30 step）与 LoRA 训练

**本次未安装训练栈或执行下列命令。** 现有 CLI 是待验收的通用 Transformers/PEFT 入口，不等于已验证的 Unsloth 配方。以后获准训练时，先确定训练后端和原始 checkpoint 修订，再运行小步数探测；开始前关闭游戏和 `llama-server`，空出显存。

1. **先跑 30 step 试训探测**（验证图片进模型、assistant-only 掩码、loss 有限、峰值显存、保存与重载）：
```powershell
.\.venv-train\Scripts\python.exe -m game_agent_harness train smoke `
  --dataset-config configs/dataset_500.yaml `
  --curated-dir data/curated/v1 `
  --output-dir runs/train/smoke_v1
```
查看 `runs/train/smoke_v1/run_manifest.json` 中的 `peak_vram_gb`、`samples_per_second`、`train_loss` 和 `reload_verified`。如果 6GB 显卡跑 2B OOM，按 [DATASET_500.md](DATASET_500.md) 评估缩小图片或切到 `Qwen/Qwen3.5-0.8B`（并重测 0.8B 基线）。

2. **试训通过后，从干净 base 跑正式全量 LoRA**：
```powershell
.\.venv-train\Scripts\python.exe -m game_agent_harness train run `
  --dataset-config configs/dataset_500.yaml `
  --curated-dir data/curated/v1 `
  --output-dir runs/train/lora_v1
```
训练完成后会在 `runs/train/lora_v1/adapter` 输出 LoRA Adapter 与处理器，并在 `run_manifest.json` 记录完整可复现清单。

---

## 第 7 步：部署复验与测试集对照

1. 按所选导出流程将 `base + adapter` 合并并导出 GGUF 与匹配视觉组件 `mmproj`（保持与基线同量化，例如同为 `Q4_K_M`）。
2. 用 `llama-server` 分别加载**未训练 GGUF** 和**微调 GGUF**，对冻结的 `--split test` 各跑一次 `eval run-worker`：
```powershell
.\.venv\Scripts\python.exe -m game_agent_harness eval run-worker `
  --curated-dir data/curated/v1 `
  --split test `
  --model-label qwen35_2b_q4_lora_v1 `
  --run-id lora_test_v1 `
  --output reports/lora_test_v1.md
```
3. 对比两份报告：有明确提升才在新会话启用新模型；未提升则保留原模型并排查数据/标签。
