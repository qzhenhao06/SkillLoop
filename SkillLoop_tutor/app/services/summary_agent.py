"""为 Tutor 创建带历史摘要能力的 LangChain Agent。"""

import hashlib

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver

from app.practice.nodes.intent import create_qwen_model


SUMMARY_TRIGGER = ("messages", 8)
SUMMARY_KEEP = ("messages", 4)

SUMMARY_PROMPT = """请把较早的对话整理成后续学习辅导需要的背景。
优先保留用户学过的知识点、仍不熟悉的概念、当前学习目标和必要的解释上下文。
不要保留验证码、访问令牌、API Key、邮箱授权码或其他登录凭据。
摘要要简洁、准确，不要补充对话中没有的信息。

需要整理的对话：
{messages}
"""

summary_checkpointer = InMemorySaver()
_summary_agent = None


def create_summary_agent(
    system_prompt: str,
    model=None,
    checkpointer=None,
    summary_model=None,
):
    """创建摘要 Agent；传入假模型和独立 Saver 可用于离线测试。"""

    if model is None:
        model = create_qwen_model(temperature=0.7)

    if summary_model is None:
        summary_model = model

    if checkpointer is None:
        checkpointer = InMemorySaver()

    summarization_middleware = SummarizationMiddleware(
        model=summary_model,
        trigger=SUMMARY_TRIGGER,
        keep=SUMMARY_KEEP,
        summary_prompt=SUMMARY_PROMPT,
    )

    agent = create_agent(
        model=model,
        tools=[],
        system_prompt=system_prompt,
        middleware=[summarization_middleware],
        checkpointer=checkpointer,
    )

    return agent


def get_summary_agent(system_prompt: str):
    """首次使用时创建 Agent，之后复用 Agent 和摘要 Checkpointer。"""

    global _summary_agent

    if _summary_agent is None:
        model = create_qwen_model(temperature=0.7)
        _summary_agent = create_summary_agent(
            system_prompt=system_prompt,
            model=model,
            checkpointer=summary_checkpointer,
        )

    return _summary_agent


def get_summary_thread_id(owner_email: str, thread_id: str) -> str:
    """将登录用户和父会话组合成稳定且不暴露邮箱的子 Agent 会话编号。"""

    owner_and_thread = owner_email + "|" + thread_id
    encoded_value = owner_and_thread.encode("utf-8")
    summary_thread_id = hashlib.sha256(encoded_value).hexdigest()

    return summary_thread_id
