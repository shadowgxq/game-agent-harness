# 数据采集、标注、基线评估与 LoRA 训练操作手册（V3.0）

本手册面向“**直接采集原始素材 → 用现成 CLI 一键跑完整个数据与训练流程**”，不需要再写额外胶水脚本。

> **强制边界提醒**
> - 游戏素材只能来自**操作系统可见画面**（非注入录屏或合法离线录像/截图）；禁止内存读写、DLL 注入、OBS Game Capture 注入式采集、封包拦截。
> - 原始视频、截图、标注表、模型权重和 `.env` 均已被 `.gitignore` 忽略，**不要提交进 Git**。
> - 含登录、密码、聊天、验证码、账号警告、钱包/交易的画面，不要混入动作训练集（在 CSV 里把 `is_risk_or_sensitive` 填 `true` 即可自动隔离）。

---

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

## 第 1 步：采集原始素材（你唯一需要手动做的事）

1. **选定一个小任务**：一款游戏、一个角色、固定键位（如 Ori 2 单人小场景，或合法离线素材）。
2. **用非注入方式录屏或截图**：
   - Windows 推荐用 **Display Capture / Window Capture（Windows Graphics Capture 后端）** 录成 `.mp4`，或直接截多张决策前 PNG/JPG。
   - **不要用 OBS Game Capture**（属于图形接口注入式采集）。
3. **按独立会话分段录制**（非常关键！）：
   - 至少录 **3 个以上** 独立会话（推荐 **10–15 个独立 session**，每个 session 录 30–50 个不同决策点，总共凑齐约 **500 条**）。
   - 覆盖多种情况：不同起点、有 2 个以上可行路线可挑、到达目标后停下（`wait`）、画面不明时等待、误落后恢复。
   - 不要站桩不动连拍几十张重复画面。
4. **把原始素材放进本地 `data/raw/`（不进 Git）**：
   - 录像示例：`data/raw/videos/session_01.mp4`, `session_02.mp4`, ...
   - 截图文件夹示例：`data/raw/screenshots/session_01/*.png`

---

## 第 2 步：一键抽帧并生成 Excel/WPS 标注表

### 情况 A：你录的是视频（`.mp4` 等）
对每个独立会话执行一次抽帧（`--fps 1.0` 表示每秒抽 1 帧，按节奏可调）：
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
  --episode-id episode_001
```

### 生成带候选表的 CSV（直接用 Excel / WPS 打开）
```powershell
.\.venv\Scripts\python.exe -m game_agent_harness dataset make-csv `
  --frame-index data/raw/work/frame_index.json `
  --output-csv data/raw/csv/session_01.csv `
  --scene-config configs/scenes/ori2_room_a.yaml `
  --goal "到达目标平台并站稳" `
  --id-prefix s01_
```
> 如果你不用坐标标定、走纯视觉通用动作模式，可以不传 `--scene-config`，工具会自动填入通用候选（`move_right / move_left / jump / wait / ask`）。

---

## 第 3 步：人工审核 CSV（只改 2 列即可）

用 Excel / WPS 打开 `data/raw/csv/session_01.csv`（已带 UTF-8 BOM，中文不会乱码），对照 `data/raw/work/images/` 里的截图逐行审核：

1. 看 `frame_ref` 对应的截图（决策前画面）。
2. 在 `choice` 列填入你认为当时最合理的候选 ID（必须存在于该行 `candidates_json` 里，例如 `move_right`、`jump`、`wait`、`ask`）。
3. 把 `review_status` 从 `pending` 改成 `approved`。
4. **如果该帧出现弹窗警告、验证码、断线、聊天或私人信息**：不要填 `choice`，直接把 `is_risk_or_sensitive` 改成 `true`，导入时会自动排除隔离。
5. 如果该帧太模糊、重复或不想用：保持 `review_status` 为 `pending` 或改成 `rejected`，导入时会自动跳过。

按同样方式处理完所有 session 的 CSV（例如 `session_01.csv` ~ `session_12.csv`，合计约 500 条 `approved`）。

---

## 第 4 步：一键导入、校验、去重并冻结 400/50/50 数据集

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
成功后会在 `data/curated/v1/` 生成冻结的 `samples.jsonl`、`splits.json` 和 `manifest.json`（含全量 SHA256 哈希）。**测试集从此冻结，严禁用于调参。**

---

## 第 5 步：一键跑未训练基线评估（先有基线再训练）

先在本地启动 `llama-server`（加载未训练 Qwen GGUF + 匹配 `mmproj` 到 `127.0.0.1:8080`），再执行：
```powershell
.\.venv\Scripts\python.exe -m game_agent_harness eval run-worker `
  --curated-dir data/curated/v1 `
  --image-root data/raw/work `
  --split validation `
  --model-label qwen35_2b_q4_baseline `
  --run-id baseline_val_v1 `
  --save-predictions reports/baseline_val_preds.jsonl `
  --output reports/baseline_val_v1.md
```
打开 `reports/baseline_val_v1.md` 查看合法率、正确数/总数、多候选子集与 P50/P95 延迟。如果正确候选根本不在候选表里或画面看不清，先修数据和画面，不要盲目开训。

---

## 第 6 步：一键 GPU 试训（30 step）与正式 LoRA 训练

**开始训练前先关闭游戏和 `llama-server`，空出显存！**

1. **先跑 30 step 试训探测**（验证图片进模型、assistant-only 掩码、loss 有限、峰值显存、保存与重载）：
```powershell
.\.venv-train\Scripts\python.exe -m game_agent_harness train smoke `
  --dataset-config configs/dataset_500.yaml `
  --curated-dir data/curated/v1 `
  --image-root data/raw/work `
  --output-dir runs/train/smoke_v1
```
查看 `runs/train/smoke_v1/run_manifest.json` 中的 `peak_vram_gb`、`samples_per_second`、`train_loss` 和 `reload_verified`。如果 6GB 显卡跑 2B OOM，按 [DATASET_500.md](DATASET_500.md) 评估缩小图片或切到 `Qwen/Qwen3.5-0.8B`（并重测 0.8B 基线）。

2. **试训通过后，从干净 base 跑正式全量 LoRA**：
```powershell
.\.venv-train\Scripts\python.exe -m game_agent_harness train run `
  --dataset-config configs/dataset_500.yaml `
  --curated-dir data/curated/v1 `
  --image-root data/raw/work `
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
  --image-root data/raw/work `
  --split test `
  --model-label qwen35_2b_q4_lora_v1 `
  --run-id lora_test_v1 `
  --output reports/lora_test_v1.md
```
3. 对比两份报告：有明确提升才在新会话启用新模型；未提升则保留原模型并排查数据/标签。
