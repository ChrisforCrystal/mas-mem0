# mas-mem0 (Mem0) 安装与使用指南

本指南提供了安装和使用 **Mem0** 的逐步说明。您可以通过以下两种方式使用它：

1.  **作为 Python 库**：直接嵌入到您的 Python 应用程序中。
2.  **作为独立服务**：使用 Docker 部署为 REST API 服务

## 前置条件

- **OpenAI API Key**：Mem0 默认使用 OpenAI 进行 Embeddings 和推理。您需要一个 API Key。
  - 获取地址：[OpenAI Platform](https://platform.openai.com/api-keys)
- **Python**：3.9 或更高版本（用于库方式）。
- **Docker & Docker Compose**：（用于服务端方式）。

---

## 方式 1：Python 库集成（开发推荐）

如果您想用 Python 构建 Agent 或应用，并希望直接在代码中管理记忆，请使用此方法。

### 1. 安装

安装核心包：

```bash
pip install mem0ai
```

_（可选）如果您想使用特定的向量存储（如 Qdrant, Chroma）或图功能：_

```bash
# 支持 Qdrant
pip install "mem0ai[qdrant]"

# 支持 Graph 记忆
pip install "mem0ai[graph]"
```

### 2. 基本用法

这是一个用于验证安装的最小示例。

```python
import os
from mem0 import Memory

# 1. 设置您的 OpenAI API Key
os.environ["OPENAI_API_KEY"] = "sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"

# 2. 初始化 Memory
m = Memory()

# 3. 存储记忆（模拟用户对话）
# 系统会自动提取“用户喜欢 Python”和“用户是工程师”等事实
result = m.add("Hi, I am Alex. I am a Backend Engineer and I love writing Python.", user_id="alex")
print(f"Add Result: {result}")

# 4. 搜索记忆
# 询问与存储信息相关的问题
query = "What is Alex's profession?"
answer = m.search(query, user_id="alex")
print(f"Search Result: {answer}")
```

---

## 方式 2：独立服务（Docker）

如果您需要一个通过 REST API 访问的中心化记忆服务（例如用于 Web 应用或非 Python 后端），请使用此方法。

### 1. 进入服务目录

假设您在 `mas-mem0` 项目根目录下：

```bash
cd mem0/server
```

### 2. 配置环境

您可以直接修改 `docker-compose.yaml` 或创建一个 `.env` 文件。

**选项 A：快速设置（推荐）**
在 `mem0/server/` 下创建 `.env` 文件：

```bash
# mem0/server/.env
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

**选项 B：高级设置**
如果您想自定义数据库（例如使用不同的 Postgres 或 Neo4j 实例），请编辑 `mem0/server/docker-compose.yaml`。

### 3. 启动服务

运行以下命令启动服务（包含 Mem0 API, Postgres, Neo4j）：

```bash
docker-compose up -d
```

- **API Server**: `http://localhost:8000`
- **Postgres (Vector DB)**: 端口 `5432`
- **Neo4j (Graph DB)**: 端口 `7474`

### 4. 验证（通过 API）

您可以通过发送简单的 HTTP 请求来验证。

**添加记忆：**

```bash
curl -X POST "http://localhost:8000/memories" \
     -H "Content-Type: application/json" \
     -d '{
           "messages": [{"role": "user", "content": "我最喜欢的颜色是蓝色。"}],
           "user_id": "test_user"
         }'
```

**搜索记忆：**

```bash
curl -X POST "http://localhost:8000/search" \
     -H "Content-Type: application/json" \
     -d '{
           "query": "我最喜欢的颜色是什么？",
           "user_id": "test_user"
         }'
```

**查看 API 文档：**
在浏览器中打开 `http://localhost:8000/docs` 查看完整的 Swagger UI。

---

## 配置

Mem0 高度可配置。您可以通过传递 `config` 字典来更改向量存储（如 Chroma, Qdrant 等）或 LLM（如 Claude, Groq 等）。

**示例：使用 Qdrant 代替默认配置**

```python
config = {
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "host": "localhost",
            "port": 6333
        }
    }
}

m = Memory.from_config(config)
```
