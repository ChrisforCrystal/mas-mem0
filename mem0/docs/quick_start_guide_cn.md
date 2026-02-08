# mas-mem0 快速入门指南

## 1. 基础：个人助理 (Personal Assistant)

这是最简单的用法，展示如何为你的 AI 助理添加记忆层。
它模拟了一个不断记录用户偏好的过程。

```python
import os
from mem0 import Memory

# 确保设置了 OPENAI_API_KEY
# os.environ["OPENAI_API_KEY"] = "sk-..."

m = Memory()

# 1. 用户告诉 AI 他的偏好
# AI 会自动提取事实： "User likes to play cricket", "User plays on weekends"
m.add("I like to play cricket on weekends", user_id="user_1")

# 2. 也是同一个用户，告诉 AI 更多信息
m.add("I want to buy a new cricket bat", user_id="user_1")

# 3. 检索：现在去问 AI 关于这个用户的信息
# 这通常会在构建 Prompt 时作为 Context 检索出来
history = m.search("What should I buy?", user_id="user_1")
print(history)
# 输出示例:
# [{'memory': 'User likes to play cricket on weekends', ...},
#  {'memory': 'User wants to buy a new cricket bat', ...}]
```

## 2. 进阶：智能体工具 (Agent Tool)

Mem0 可以很容易地作为 LangChain 或其他 Agent 框架的一个 `Tool`。
以下是一个简单的概念示例，展示如何在 OpenAI Function Calling 中使用。

```python
from openai import OpenAI
from mem0 import Memory

client = OpenAI()
memory = Memory()

USER_ID = "traveler_123"

def search_memory(query):
    """Tool function to search specific user memories"""
    results = memory.search(query, user_id=USER_ID)
    return "\n".join([r['memory'] for r in results])

# 1. 预设一些记忆
memory.add("I am allergic to peanuts.", user_id=USER_ID)
memory.add("I prefer vegetarian food.", user_id=USER_ID)

# 2. 用户提问
user_query = "Can I order the Kung Pao Chicken?"

# 3. Agent 流程 (简化版)
# 实际场景中，你会把 search_memory 包装成 Tool 给 Agent
context = search_memory("food preferences and allergies")

prompt = f"""
Context from memory:
{context}

User Query: {user_query}

Answer based on memory:
"""

response = client.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": prompt}]
)

print(response.choices[0].message.content)
# 预期输出: "No, you shouldn't. Kung Pao Chicken usually contains peanuts, and you are allergic to them. Also, it's chicken, and you prefer vegetarian food."
```

## 3. 高级：多用户/多会话 (Multi-User/Session)

Mem0 支持 `agent_id` 和 `run_id` 来隔离不同场景的记忆。

```python
# 场景：你是 Agent A (比如一个编码助手)，正在服务用户 Bob
m.add("Bob prefers Python over Java", user_id="bob", agent_id="coding_assistant_01")

# 场景：你是 Agent B (比如一个旅行助手)，正在服务用户 Bob
m.add("Bob likes hiking", user_id="bob", agent_id="travel_agent_01")

# 检索编码助手的记忆
# 这只会返回 Python 相关的记忆，不会混入登山的记忆
print(m.search("preferences", user_id="bob", agent_id="coding_assistant_01"))
```

## 4. 持久化配置

默认情况下 Mem0 使用本地 SQLite 存储历史记录 (history.db) 并在内存/本地 Qdrant 中存储向量。
生产环境中，你通常会连接到云端向量库（如 Qdrant Cloud, Pinecone）。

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
