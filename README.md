# LUMEN — AI Color Grading Agent

基于 **5 类参数化 3D LUT 调色引擎 + 从零自研多模态 Agent Harness + 多模态样片风格知识库 (Style RAG)** 的全栈智能摄影调色系统（FastAPI 异步多进程后端 + React Native / Expo iOS 跨端客户端）。

---

## 核心架构与工程亮点

### 1. 参数化可解释调色 & 工业标准 `.cube` 3D LUT 管线 (`backend/app/engine/`)
- **拒绝生图模型直接改图像素**：不篡改画面细节与构图，纯 `NumPy` 向量化实现 **白平衡（能量守恒通道增益）、物理光学曝光（$2^{\text{EV}}$ + 高光柔和滚降）与分区影调、Fritsch-Carlson 单调三次埃尔米特 RGB 曲线（零过冲震荡）、8 通道余弦平滑交叠窗口 HSL、三路色轮（Lift / Gamma / Gain）**。
- **33³ 晶格烘焙与三线性插值**：全部算子先在 `33×33×33` 色彩晶格（仅 `35,937` 个点，毫秒级）烘焙为 3D LUT，再经向量化三线性插值（Trilinear Interpolation）渲染原尺寸成品大图，并一键导出兼容 DaVinci Resolve / Premiere Pro / Lightroom 的 `.cube` 文件。

### 2. 从零自研多模态 Agent Harness (`backend/app/harness/`)
- **零 LangChain / LangGraph 框架依赖**：手写事件驱动 ReAct Tool Loop、Pydantic JSON Schema 工具自动反射注册表、异常转 Observation 自愈执行器及 SSE 实时事件流协议。
- **多模态视觉滑动窗口裁剪 (`MultimodalContextPruner`)**：自动剥离历史旧轮次渲染大图、仅保留 `[待修原图 + 当前目标样片 + 最新一版渲染图]` 并保留结构化参数 Diff 摘要，防止多轮闭环与对话微调时 Vision Token 爆炸及 VLM 视觉版本混淆。
- **Sub-Agent 空白上下文隔离委派 (`SubAgentRunner`)**：将 **独立审美质检 (`critic_subagent`)** 与 **参考样片入库逆向解析 (`ingest_subagent`)** 拆分为空白上下文子 Agent，消除主 Agent“既当运动员又当裁判”的确认偏见（Confirmation Bias）。
- **Checkpoint 持久化、Time-travel 任意版本回退 & 长期审美偏好记忆**。

### 3. 四路混合多模态样片风格知识库 Style RAG (`backend/app/infra/style_rag.py`)
- 内置 6 套经典摄影样片卡，并支持用户上传喜欢的参考图 **“一键入库”**（自动提取场景光线标签 + **27 维 OKLab 暗/中/亮三段物理色彩指纹** + 逆向反推基准调色参数模板 + 多模态向量化索引）。
- 检索采用 **四路混合评分与个性化重排（4-Way Hybrid Retrieval & Personalized Rerank）**：
  `0.40 * 语义向量余弦 + 0.25 * 场景光线标签重合 + 0.20 * OKLab 物理光影色彩兼容度 + 0.15 * 用户长期审美记忆权重`，有效规避“把高调晴天风格强套到极暗夜景导致暗部噪点崩坏”的跨光影错配。

### 4. 三维自动化评测与四档消融实验体系 (`backend/app/evals/`)
- **有参考人类专家误差**：Sharma (2005) 完整工业标准 **CIEDE2000 ($\Delta E_{00}$)** 与 **PSNR**（支持对标 MIT-Adobe FiveK Expert C 或合成逆向还原基准）。
- **目标风格迁移对齐度**：**OKLab $(L, a, b)$ 一维分位数推土机距离（Wasserstein EMD）**。
- **无参考摄影技术健康度与失败自动归因**：自动检测 `highlight_overexposed`（高光死白）、`shadow_crushed`（暗部死黑）、`skin_color_cast`（CIELAB 人像肤色椭圆偏离/发绿）与 `lut_color_banding`（`33³` 3D LUT 晶格一阶梯度跳跃伪影）。
- **双向位置交换消偏 VLM 双盲成对裁判 (`judge.py`)**：执行 `(Left=A, Right=B)` 与 `(Left=B, Right=A)` 两次空白上下文交叉盲评以消除大模型位置偏见（Position Bias），并提供一键运行 4 档消融实验报告生成器 `scripts/run_eval_ablation.py`。

### 5. 异步 IO 与多进程 CPU 计算隔离 (`backend/app/engine/worker_pool.py`)
- 使用 `ProcessPoolExecutor` 隔离高分辨率图像解码与 3D LUT 三线性插值运算，彻底避免 GIL 与 CPU 密集计算阻塞 FastAPI `asyncio` 主事件循环与 SSE 实时流推送。
- 实测 `3200×2400` 大图 6 并发全像素渲染 + 15ms SSE 心跳探测（`scripts/benchmark_concurrency.py`）：

| 指标 | 未隔离（主线程直接渲染） | `ProcessPoolExecutor` 多进程隔离 |
| :--- | ---: | ---: |
| **SSE / API 事件循环阻塞 P95** | `18831.14 ms` | **`1.27 ms`**（下降 **99.99%**） |
| **SSE / API 事件循环阻塞 P99** | `18831.14 ms` | **`2.94 ms`** |
| **总耗时 / 吞吐量** | `18.85 s` (`0.32 img/s`) | **`15.84 s` (`0.38 img/s`)** |

---

## 目录结构

```text
color-agent/
├── docker-compose.yml               # PostgreSQL 16 + pgvector 生产环境编排
├── backend/                         # Python FastAPI + 3D LUT 引擎 + 自研 Agent Harness
│   ├── app/
│   │   ├── engine/                  # 5 类色彩算子、33³ LUT 烘焙插值、多进程计算隔离池
│   │   ├── harness/                 # 自研 Loop、多模态上下文裁剪、SubAgent、Checkpoint、Memory
│   │   ├── agents/                  # 主调色 Agent、独立审美质检 SubAgent、样片入库 SubAgent
│   │   ├── infra/                   # SQLAlchemy 异步存储、Storage 抽象层、Style RAG 检索重排
│   │   └── api/                     # REST & SSE 实时流式网关
│   ├── scripts/benchmark_concurrency.py
│   └── tests/                       # 色彩引擎、上下文裁剪与全链路端到端单测
└── mobile/                          # React Native + Expo 跨端客户端（画廊纯白极简 UI）
    ├── App.tsx
    └── src/components/              # 手势前后分屏对比器、Agent 轨迹透视抽屉、样片库管理、iOS 桌面预览框
```

---

## 快速启动

### 1. 启动后端服务
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 复制配置并填入真实多模态大模型 API Key（兼容通义千问 VL / Gemini / GPT-4o / 豆包视觉）
cp .env.example .env
# 编辑 .env 填入 LLM_API_KEY

uvicorn app.main:app --reload --port 8000
```

### 2. 启动 iOS 跨端客户端 (`mobile/`)
```bash
cd mobile
npm install

# 方式 A：Mac 本机免 Xcode 实时预览（内置 1:1 iPhone 真机画框，浏览器访问 http://localhost:8081）
npm run web

# 方式 B：iPhone 真机原生运行（手机安装 Expo Go 扫描终端二维码）
npm run start
```

### 3. 运行测试与并发压测
```bash
cd backend
source .venv/bin/activate
pytest -v
python -m scripts.benchmark_concurrency
```
