"""结合训练题目和评分反馈回答知识问题。"""

import json

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer

from app.db.tutor_memory import get_tutor_history, save_tutor_exchange
from app.prompts.prompt_loader import load_prompt
from app.services.summary_agent import get_summary_agent, get_summary_thread_id
from app.practice.state.practice_state import PracticeState


TUTOR_PROMPT_DATA = load_prompt("tutor.yaml")
TUTOR_RULES = "\n".join(TUTOR_PROMPT_DATA["rule"])
TUTOR_PROMPT = f"""【角色】
{TUTOR_PROMPT_DATA["role"]}

【任务】
{TUTOR_PROMPT_DATA["task"]}

【规则】
{TUTOR_RULES}

【输出要求】
{TUTOR_PROMPT_DATA["output"]}
"""


async def tutor_node(
    state: PracticeState,
    config: RunnableConfig | None = None,
) -> dict:
    """读取用户问题和必要训练上下文，回答知识问题但不改训练进度。"""

    subject = state.get("subject", "")
    # last_user_input(用户输出的问题)
    user_question = state.get("last_user_input", "")

    # 使用 Graph 提供的 thread_id 隔离不同会话的答疑历史。
    thread_id = ""
    if config is not None:
        configurable = config.get("configurable", {})
        thread_id = configurable.get("thread_id", "")

    history = []
    if thread_id:
        try:
            history = get_tutor_history(thread_id)
        except Exception:
            # Redis 不可用时，Tutor 继续使用当前 State 上下文答疑。
            history = []

    current_question = state.get("current_question")
    question_text = "当前没有正在复习的题目。"

    # 让 Tutor 同时兼容有题目和没有有题目的情况
    if current_question is not None:
        question_text = current_question.get("question_text", "")

    # 读取评价节点返回的得分点
    evaluation_items = state.get("evaluation_items", [])
    evaluation_items_text = json.dumps(evaluation_items, ensure_ascii=False)

    evaluation_feedback = state.get("evaluation_feedback", "")
    base_score = state.get("base_score", 0)
    hint_deduction = state.get("hint_deduction", 0)
    final_score = state.get("final_score", 0)

    # 把取出来的数据平成模型消息
    human_message = f"用户问题：{user_question}\n"
    human_message += f"学习主题：{subject}\n"
    human_message += f"当前题目：{question_text}\n"
    human_message += f"评分点结果：{evaluation_items_text}\n"
    human_message += f"评分反馈：{evaluation_feedback}\n"
    human_message += (
        f"成绩信息：基础分 {base_score}/100，提示扣分 {hint_deduction}，"
        f"最终分 {final_score}/100"
    )

    writer = get_stream_writer()
    tutor_reply_parts = []

    try:
        owner_email = state.get("owner_email", "")
        summary_thread_id = get_summary_thread_id(owner_email, thread_id)
        summary_config = {
            "configurable": {
                "thread_id": summary_thread_id,
            }
        }

        tutor_agent = get_summary_agent(TUTOR_PROMPT)
        summary_state = tutor_agent.get_state(summary_config)
        saved_messages = summary_state.values.get("messages", [])

        # 子 Agent 第一次建立状态时，用 Redis 最近消息恢复上下文。
        agent_messages = []
        if not saved_messages:
            for history_message in history:
                role = history_message["role"]
                content = history_message["content"]

                if role == "user":
                    agent_messages.append({"role": "user", "content": content})
                elif role == "assistant":
                    agent_messages.append({"role": "assistant", "content": content})

        # 后续每次只追加当前问题，避免重复传入 Redis 历史。
        agent_messages.append({"role": "user", "content": human_message})

        summary_input = {"messages": agent_messages}
        async for response_chunk, _metadata in tutor_agent.astream(
            summary_input,
            config=summary_config,
            stream_mode="messages",
        ):
            content = response_chunk.content
            if not isinstance(content, str):
                continue
            if not content:
                continue

            tutor_reply_parts.append(content)
            writer({"type": "tutor_token", "content": content})

        tutor_reply = "".join(tutor_reply_parts).strip()
    except Exception:
        writer({"type": "tutor_error"})
        return {"reply": "答疑暂时失败，训练进度没有变化，请稍后重试。"}

    if not tutor_reply:
        writer({"type": "tutor_error"})
        return {"reply": "暂时没有生成答疑内容，请换个问法或稍后重试。"}

    # 只有完整回复成功后，才把这轮 Tutor 对话写入 Redis 窗口。
    if thread_id:
        try:
            save_tutor_exchange(thread_id, user_question, tutor_reply)
        except Exception:
            # Redis 写入失败不影响已经生成的答疑回复。
            pass

    return {"reply": tutor_reply}
