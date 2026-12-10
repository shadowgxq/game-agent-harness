# Game Agent Harness

受 Lumine 2 启发的双模型视觉游戏 Agent 研究项目。首测使用《奥日与萤火意志》（Ori 2）单人场景；目标硬件为 Windows x64 + RTX 4060 Ti 8GB。

**当前状态：V2.0 设计基线，尚未实现完整 Game Runtime。** 本仓库初始提交包含实施规格、需求、开发计划、配置模板和只读视觉探针，不代表已实现游戏控制、达到性能指标或完成真实硬件测试。

## 架构

```mermaid
flowchart TD
    G[Ori 2 单人测试环境] --> P[本地视觉感知]
    P --> M[Luna Manager]
    P --> W[Qwen Worker]
    M -->|阶段目标与约束| W
    W -->|异常与进度| M
    W --> R[Game Runtime]
    R --> E[Action Executor]
    P --> E
    E --> G
    E --> H[Memory and Eval Harness]
    H --> M
    H --> W
    C[Codex 开发与评估] --> H
```

- Manager：GPT-6 Luna，处理阶段规划与复杂异常。
- Worker：Qwen3.5-2B Q6_K，关闭思考；4B Q4_K_M 用于对照。
- Runtime：Python 3.11、asyncio；维护会话、候选、期限、权限与结果验证。
- Executor：本地反馈控制；仅在授权的单人或自建沙盒环境验证。
- Codex：离线开发、评估、回归；不在实时控制链路内。
- 首版不进行蒸馏或微调。

## 文档入口

| 文件 | 内容 |
|---|---|
| [V2.0 完整实施定稿](docs/Ori2_Luna_Qwen_Game_Agent_V2.md) | 原始 17 章、4 附录完整保留，技术设计与示例的唯一基线 |
| [需求清单](docs/REQUIREMENTS.md) | 范围、功能、非功能、验收条件 |
| [开发路线](docs/ROADMAP.md) | P0–P5、优先级、退出条件 |
| [AGENTS.md](AGENTS.md) | 给 Codex 的仓库工作约定 |
| [配置](configs/ori2.yaml) | 从 V2.0 §12.1 提取的初始配置，默认仅观察 |
| [视觉探针](probe_worker.py) | 从 V2.0 附录 A 提取的只读脚本 |
| [评估报告](docs/EVAL_REPORT_TEMPLATE.md) | 从 V2.0 附录 C 提取的待填写模板 |

## P0：只读视觉验证

在 Windows PowerShell 中运行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

按完整方案 §4 安装 llama.cpp CUDA 构建、下载匹配的 Qwen GGUF 与视觉投影，并启动本机服务。准备两张分别显示主角处于左侧、右侧的截图，执行：

```powershell
.\.venv\Scripts\python.exe .\probe_worker.py .\left.png .\right.png --rounds 15
```

探针只向 `127.0.0.1:8080` 发送图片；不操作游戏、不访问 Luna、不产生云端 API 费用。其延迟结果不代表完整交互性能。依赖列表尚未在目标机器上解析并锁定；安装后记录版本和哈希。

## 开发入口

从 P0 开始，按照 ROADMAP 和 AGENTS.md 推进。`doctor`、`observe`、`calibrate`、`run`、`report` 等是设计中的 CLI 契约，当前初始仓库尚未实现。项目仅用于单人游戏和有明确许可的测试环境，不包含正式服自动操作、反作弊规避或真实账户资产操作。
