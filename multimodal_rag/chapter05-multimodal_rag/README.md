---

## license: apache-2.0

# 多模态 RAG —— 魔乐昇腾空间运行指南

基于 **openmind + Gradio** 的多模态 RAG 教学项目，在魔乐社区 [Modelers.cn](https://modelers.cn) 昇腾 NPU 空间中运行。支持文档建库、检索策略对比、问答对话与评估可视化。

---

## 一、空间要求

### 基础镜像（必选）

```text
openeuler-python3.10-cann8.0.rc3.beta1-pytorch2.1.0-openmind1.0.0
```

- 框架：**PyTorch + NPU**（勿选 MindSpore 镜像）
- `torch` / `torch_npu` / `openmind` 由镜像提供

### 必备文件

魔乐 Gradio 空间至少需要：


| 文件                 | 说明                           |
| ------------------ | ---------------------------- |
| `app.py`           | Gradio 入口，空间自动运行             |
| `requirements.txt` | Python 依赖（不含 torch/openmind） |


本项目还需一并上传：`config.py`、`utils.py`、`core/`、`strategies/`、`multimodal/`、`data/` 等目录。

---



## 二、本机运行：DeepSeek API + Hugging Face 模型

将 `.env.example` 复制为 `.env`，并使用以下配置：

```text
MODEL_BACKEND=local_api
LLM_API_KEY=你的_DeepSeek_API_Key
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_MODEL=deepseek-chat
HF_ENDPOINT=https://hf-mirror.com
HF_EMBEDDING_MODEL=BAAI/bge-m3
HF_RERANK_MODEL=BAAI/bge-reranker-v2-m3
HF_DEVICE=auto
```

本机运行前请创建并激活虚拟环境；本机还必须按 CPU 或 CUDA 环境安装对应版本的 PyTorch。PowerShell 示例：

```powershell
# 在项目根目录执行，仅首次需要创建
python -m venv .venv
（PowerShell）.\.venv\Scripts\Activate.ps1
（cmd）.\.venv\Scripts\activate.bat

# 每次重新打开终端后，先执行上一行激活虚拟环境，再安装/启动
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

- 终端提示符前出现 `(.venv)` 表示虚拟环境已激活；若 PowerShell 拦截脚本执行，请按本机安全策略处理，或使用 `.\.venv\Scripts\activate.bat` 在 CMD 中激活。
- `HF_DEVICE=auto` 会优先使用 CUDA，否则使用 CPU；可显式设置为 `cpu` 或 `cuda`。
- 首次建库和首次使用 `hybrid_rerank` 时，会下载 Embedding / Rerank 模型。项目默认通过 `HF_ENDPOINT=https://hf-mirror.com` 使用 Hugging Face 镜像；若网络可直连官方源，可改为 `https://huggingface.co`。修改后请重启应用。
- 可设置 `HF_CACHE_DIR=./models/huggingface` 固定模型缓存位置；缓存完成后可在离线环境复用。
- `LLM_BASE_URL` 是 OpenAI 兼容端点，因此可替换为其他兼容服务；当前默认配置为 DeepSeek。
- 从 `openmind` 切换到 `local_api`（或反向切换）后，必须在页面勾选“强制重建”重新建库。不同后端生成的向量不可混用。

---



## 三、上传代码到空间



### 方式 A：克隆空间仓库后复制（cmd环境）

```powershell
# 1. 克隆你的空间仓库（在魔乐空间页面复制 Git 地址）
git clone <你的地址>
cd LLM

# 2. 用本地项目覆盖（排除环境与向量库）
robocopy "D:\A-LLM\chapter05-multimodal_rag" "." /E ^
  /XD ".git" ".venv" "vector_db" ".firecrawl" "__pycache__" "dist" "models" "evaluation\results" ".idea" ".vscode" ".cursor" ^
  /XF ".env" "*.pyc"

# 3. 提交推送（密码填魔乐访问令牌 Token）
git add .
git commit -m "upload multimodal RAG"
git push -u origin main
```



### 方式 B：本地仓库添加 remote

```powershell
cd D:\A-LLM\chapter05-multimodal_rag
git remote add origin <你的地址>
git pull modelers main --allow-unrelated-histories

# 若 README.md 冲突，保留项目 README：
git checkout --ours README.md
git add README.md
git commit -m "merge modelers space"

git push -u origin main
```

> 空间模板自带的 README 会被本项目 README 覆盖，这是正常现象。

推送成功后，空间会自动触发镜像构建并启动 Gradio 服务。

---



## 四、首次运行：建库

空间启动后，页面中选择建库管理页面，开始建库

建库成功后会在 `vector_db/` 生成向量索引。之后在 Gradio 页面即可问答。

---



## 五、Gradio 使用说明

空间构建完成后自动打开 Web 界面，包含四个页面：


| 页面       | 功能                                   |
| -------- | ------------------------------------ |
| **问答对话** | 基于向量库的多轮问答                           |
| **检索对比** | 同一 Query 对比各策略的召回结果与来源重合度；分数仅作策略内归一化展示，匹配 benchmark 时显示该样本 Recall@K/MRR |
| **评估看板** | 基于 benchmark 比较 Recall@K、MRR 等指标                  |
| **建库管理** | 上传 PDF/DOCX/图片并自动建库                  |


---



## 六、项目结构

```
chapter05-multimodal_rag/
├── app.py              # Gradio 入口（空间自动运行）
├── requirements.txt    # 依赖（勿含 torch/openmind）
├── config.py           # 全局配置
├── main.py             # CLI 入口
├── core/               # 建库、检索、问答、openmind 加载
├── strategies/         # 分块与检索策略
├── multimodal/         # Caption
├── data/samples/       # 样例语料
└── vector_db/          # 向量库（运行时生成，勿上传）
```

---



## 七、检索策略


| 策略              | 说明                      |
| --------------- | ----------------------- |
| `baseline`      | 纯向量 Top-K               |
| `hybrid`        | BM25 + 向量融合             |
| `hybrid_rerank` | 混合粗召回 + Reranker 精排（推荐） |


通过环境变量 `RAG_STRATEGY=hybrid_rerank` 切换。

---



## 八、模型预加载与缓存

- 默认行为：模型按需懒加载（首次问答/检索时加载），启动更快但首问会有冷启动延迟。
- 启动预热：可在应用启动时预先加载模型，减少首问等待时间。

可用环境变量：

```text
MODEL_PRELOAD_ON_STARTUP=false
MODEL_PRELOAD_COMPONENTS=auto
```

- `MODEL_PRELOAD_ON_STARTUP=true`：开启启动预热。
- `MODEL_PRELOAD_COMPONENTS` 支持：
  - `auto`：预热 Embedding；当 `RAG_STRATEGY=hybrid_rerank` 时自动预热 Rerank；默认不预热 Chat。
  - `all`：预热 Embedding + Rerank + Chat。
  - `embedding,rerank,chat`：按逗号精确指定。

缓存机制说明：

- Embedding：进程内单例缓存（`utils.get_embedding_model()`）。
- Rerank：策略层单例缓存（`get_reranker()`）。
- Chat：OpenMind 模式使用加载器单例缓存；本机模式使用无状态的 API 客户端。
- 已增加并发锁，避免高并发首次请求时重复加载同一模型。

资源权衡：

- 预热越多，启动时间越长、内存占用越高。
- 推荐先用 `auto`，仅在首问延迟仍不可接受时再切换 `all`。

---



## 九、故障排查


| 报错                                       | 原因                     | 解决                                                |
| ---------------------------------------- | ---------------------- | ------------------------------------------------- |
| `Multiple frameworks detected: pt, ms`   | 框架未固定                  | 设 `OPENMIND_FRAMEWORK=pt`，换 PyTorch 镜像            |
| `Descriptors cannot be created directly` | protobuf 冲突            | 设 `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` |
| `AutoTokenizer in experimental mode`     | 误用 MindSpore 镜像        | 换 `pytorch2.1.0-openmind` 镜像                      |
| Embedding / Chat 加载失败                    | 模型 ID 错误或 openmind 未就绪 | 检查环境变量中的模型名与 NPU 状态                               |
| `向量库不存在`                                 | 未建库                    | `python main.py index --rebuild --multimodal off` |
| 构建 push 403 AccessDenied                 | 平台镜像仓库权限               | 重试构建或联系魔乐支持                                       |
| 首页 500 / api_info 崩溃                     | gradio_client 兼容性      | 项目已内置 Gradio 补丁，确认 `gradio==4.44.1`               |


---

