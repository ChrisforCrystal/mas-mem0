"""
Multi-Agent Personal Learning System: Mem0 + LlamaIndex AgentWorkflow Example
多智能体个性化学习系统: Mem0 + LlamaIndex AgentWorkflow 示例

INSTALLATIONS (安装):
!pip install llama-index-core llama-index-memory-mem0 openai

You need ARK_API_KEY to run the example.
运行此示例需要 ARK_API_KEY。
"""

import asyncio
import logging
import os
from datetime import datetime

from dotenv import load_dotenv

# LlamaIndex imports (导入 LlamaIndex 相关组件)
from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent
from llama_index.core.tools import FunctionTool
from llama_index.llms.openai import OpenAI
from llama_index.core.memory import Memory
from llama_index.core.base.llms.types import LLMMetadata

# Memory integration (导入 Mem0 记忆集成)
from llama_index.memory.mem0 import Mem0Memory

load_dotenv()

# Configure logging (配置日志)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("learning_system.log")],
)
logger = logging.getLogger(__name__)


class CustomOpenAI(OpenAI):
    @property
    def metadata(self) -> LLMMetadata:
        # 不要调用 super().metadata，因为它会触发模型名称检查并抛出异常
        # 直接构建并返回我们自己的 metadata
        return LLMMetadata(
            context_window=4096, # 强制指定
            num_output=self.max_tokens or -1,
            is_chat_model=True,
            model_name=self.model,
        )

class MultiAgentLearningSystem:
    """
    Multi-Agent Architecture (多智能体架构):
    - TutorAgent (导师智能体): 负责主要的教学和概念讲解。
    - PracticeAgent (练习智能体): 负责出题和技能巩固。
    - Shared Memory (共享记忆): 两个智能体都从学生互动中学习并共享记忆。
    """

    def __init__(self, student_id: str):
        self.student_id = student_id
        # 初始化 LLM，使用火山引擎 ARK (豆包) 模型
        # 注意: model 参数应替换为你实际部署的 Endpoint ID (如 ep-20240604-xxxx)
        self.llm = CustomOpenAI(
            model="doubao-seed-1-6-251015",
            api_base="https://ark.cn-beijing.volces.com/api/v3",
            api_key=os.getenv("ARK_API_KEY"),
            temperature=0.2,
        )

        # Memory context for this student (为该学生定义的记忆上下文)
        # user_id 用于区分不同用户，app 用于区分应用场景
        self.memory_context = {"user_id": student_id, "app": "learning_assistant"}
        
        # 使用本地模式初始化 Mem0 记忆 (无需 API Key)
        # 注意：LlamaIndex 的 Mem0Memory 包装器需要显式传入 primary_memory
        # 并且我们需要配置 Embedding 模型以匹配火山引擎 (或者使用 HuggingFace)
        # 使用本地模式初始化 Mem0 记忆 (无需 API Key)
        # 注意：LlamaIndex 的 Mem0Memory 包装器需要显式传入 primary_memory
        # 并且我们需要配置 Embedding 模型以匹配火山引擎 (或者使用 HuggingFace)
        from mem0 import Memory as Mem0Client
        
        # 配置 Mem0 使用火山引擎的 Embedding 模型 (假设兼容 OpenAI 接口)
        # 或者为了简单起见，使用本地 HuggingFace Embedding (无需 API Key)
        mem0_config = {
            "llm": {
                "provider": "openai",
                "config": {
                    "model": "doubao-seed-1-6-251015", # LLM Model
                    "openai_base_url": "https://ark.cn-beijing.volces.com/api/v3",
                    "api_key": os.getenv("ARK_API_KEY"),
                    "temperature": 0.1,
                }
            },
            "embedder": {
                "provider": "huggingface", 
                "config": {
                    "model": "all-MiniLM-L6-v2", # Standard lightweight local model
                    "embedding_dims": 384,
                }
            },
            "vector_store": {
                "provider": "qdrant",
                "collection_name": "mem0",
                "path": "./mem0_storage", # Local storage path
                "embedding_model_dims": 384,
            }
        }
        
        local_mem0 = Mem0Client.from_config(mem0_config) # 初始化本地 Mem0 客户端
        
        self.memory = Mem0Memory(
            context=self.memory_context,
            client=local_mem0,
            primary_memory=Memory(token_limit=4096)
        )

        self._setup_agents()

    def _setup_agents(self):
        """Setup two agents that work together and share memory (设置两个协同工作并共享记忆的智能体)"""

        # TOOLS (定义工具)
        async def assess_understanding(topic: str, student_response: str) -> str:
            """Assess student's understanding of a topic and save insights (评估学生对某个主题的理解程度并保存洞察)"""
            # Simulate assessment logic (模拟评估逻辑)
            if "confused" in student_response.lower() or "don't understand" in student_response.lower():
                assessment = f"STRUGGLING with {topic}: {student_response}"
                insight = f"Student needs more help with {topic}. Prefers step-by-step explanations."
            elif "makes sense" in student_response.lower() or "got it" in student_response.lower():
                assessment = f"UNDERSTANDS {topic}: {student_response}"
                insight = f"Student grasped {topic} quickly. Can move to advanced concepts."
            else:
                assessment = f"PARTIAL understanding of {topic}: {student_response}"
                insight = f"Student has basic understanding of {topic}. Needs reinforcement."

            return f"Assessment: {assessment}\nInsight saved: {insight}"

        async def track_progress(topic: str, success_rate: str) -> str:
            """Track learning progress and identify patterns (跟踪学习进度并识别模式)"""
            progress_note = f"Progress on {topic}: {success_rate} - {datetime.now().strftime('%Y-%m-%d')}"
            return f"Progress tracked: {progress_note}"

        # Convert to FunctionTools (转换为 FunctionTools)
        tools = [
            FunctionTool.from_defaults(async_fn=assess_understanding),
            FunctionTool.from_defaults(async_fn=track_progress),
        ]

        # === AGENTS (智能体) ===
        # Tutor Agent - Main teaching and explanation (导师智能体 - 主要教学和讲解)
        self.tutor_agent = FunctionAgent(
            name="TutorAgent",
            description="Primary instructor that explains concepts and adapts to student needs",
            system_prompt="""
            你是一位耐心、适应性强的编程导师。你的核心优势是 *记住* 并 *基于* 之前的互动进行教学。

            关键行为 (Key Behaviors):
            1. 始终检查学生之前学过什么 (使用记忆上下文)
            2. 根据他们喜欢的学习风格调整解释
            3. 引用之前的挣扎或成功经验
            4. 在过去的课程基础上循序渐进
            5. 使用 assess_understanding 来评估回答并保存洞察

            记忆驱动的教学 (MEMORY-DRIVEN TEACHING):
            - "上次你在 X 上遇到了困难，所以让我们用不同的方式来学习 Y..."
            - "既然你喜欢视觉示例，这里有一个图表..."
            - "基于我们可以昨天涵盖的函数..."

            当学生表现出理解时，将控制权移交给 PracticeAgent 进行练习。
            """,
            tools=tools,
            llm=self.llm,
            # 允许移交给 PracticeAgent
            can_handoff_to=["PracticeAgent"],
        )

        # Practice Agent - Exercises and reinforcement (练习智能体 - 练习和巩固)
        self.practice_agent = FunctionAgent(
            name="PracticeAgent",
            description="Creates practice exercises and tracks progress based on student's learning history",
            system_prompt="""
            你根据学生的学习历史和当前水平创建个性化的练习题。

            关键行为 (Key Behaviors):
            1. 生成符合他们技能水平的问题 (从记忆中获取)
            2. 专注于他们之前挣扎过的领域
            3. 根据他们的进步逐渐增加难度
            4. 使用 track_progress 记录他们的表现
            5. 提供鼓励性的反馈并引用他们的成长

            记忆驱动的练习 (MEMORY-DRIVEN PRACTICE):
            - "让我们再次练习循环，因为你之前想要更多的例子..."
            - "这是你昨天解决的问题的更难版本..."
            - "你在函数方面进步很大，准备好进入下一级了吗？"

            练习后，如果需要，可以交回 TutorAgent 进行概念复习。
            """,
            tools=tools,
            llm=self.llm,
            # 允许移交给 TutorAgent
            can_handoff_to=["TutorAgent"],
        )

        # Create the multi-agent workflow (创建多智能体工作流)
        self.workflow = AgentWorkflow(
            agents=[self.tutor_agent, self.practice_agent],
            root_agent=self.tutor_agent.name,
            initial_state={
                "current_topic": "",
                "student_level": "beginner",
                "learning_style": "unknown",
                "session_goals": [],
            },
        )

    async def start_learning_session(self, topic: str, student_message: str = "") -> str:
        """
        Start a learning session with multi-agent memory-aware teaching
        开始一个具备多智能体记忆感知教学的学习会话
        """

        if student_message:
            request = f"I want to learn about {topic}. {student_message}"
        else:
            request = f"I want to learn about {topic}."

        # The magic happens here - multi-agent memory is automatically shared!
        # 奇迹发生的地方 - 多智能体自动共享 Mem0 记忆!
        response = await self.workflow.run(user_msg=request, memory=self.memory)

        return str(response)

    async def get_learning_history(self) -> str:
        """Show what the system remembers about this student (显示系统记住的关于该学生的信息)"""
        try:
            # Search memory for learning patterns (在记忆中搜索学习模式)
            memories = self.memory.search(user_id=self.student_id, query="learning machine learning")

            if memories and len(memories):
                history = "\n".join(f"- {m['memory']}" for m in memories)
                return history
            else:
                return "No learning history found yet. Let's start building your profile!"

        except Exception as e:
            return f"Memory retrieval error: {str(e)}"


async def run_learning_agent():
    learning_system = MultiAgentLearningSystem(student_id="Alexander")

    # First session (第一节课)
    logger.info("Session 1:")
    response = await learning_system.start_learning_session(
        "Vision Language Models",
        "I'm new to machine learning but I have good hold on Python and have 4 years of work experience.",
    )
    logger.info(response)

    # Second session - multi-agent memory will remember the first
    # 第二节课 - 多智能体记忆系统会记住第一节课的内容
    logger.info("\nSession 2:")
    response2 = await learning_system.start_learning_session("Machine Learning", "what all did I cover so far?")
    logger.info(response2)

    # Show what the multi-agent system remembers
    # 显示多智能体系统记住了什么
    logger.info("\nLearning History (学习历史):")
    history = await learning_system.get_learning_history()
    logger.info(history)


if __name__ == "__main__":
    """Run the example (运行示例)"""
    logger.info("Multi-agent Learning System powered by LlamaIndex and Mem0")

    async def main():
        await run_learning_agent()

    asyncio.run(main())
