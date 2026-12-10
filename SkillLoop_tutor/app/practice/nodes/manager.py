"""根据 Intent 结果更新回复，并选择下一步工作流节点。"""

import asyncio
import logging
import os
from uuid import uuid4

from langgraph.graph import END
from app.services.local_chat import generate_local_chat_reply

logger = logging.getLogger(__name__)


def _log_manager_route(state: dict, node: str) -> str:
    """开发环境显式开启调试时，记录阶段、意图和最终路由。"""

    if os.getenv("SKILLLOOP_INTENT_DEBUG", "").lower() in ["1", "true", "yes"]:
        logger.info(
            "Manager route phase=%s intent=%s sub_intent=%s node=%s",
            state.get("phase", "idle"),
            state.get("intent"),
            state.get("sub_intent"),
            node,
        )
    return node


def manager_node(state: dict) -> dict:
    """根据意图与训练阶段准备回复或重置新一轮状态。"""

    # 先检查 intent 是否有提示信息
    if state["intent_notice"]:
        return {"reply": state["intent_notice"]}

    # 获取 intent 识别结果
    intent = state["intent"]
    sub_intent = state["sub_intent"]
    phase = state.get("phase", "idle")
    slots = state.get("slots", {})

    # 只有明确识别为普通闲聊时才调用本地模型。
    if intent == "other" and slots.get("other_type") == "chat":
        try:
            # 保持 Manager 为同步节点，兼容项目现有的 graph.invoke()。
            reply = asyncio.run(
                generate_local_chat_reply(state.get("last_user_input", ""))
            )
        except Exception:
            reply = "本地闲聊服务暂时不可用，请稍后重试。"
        return {"reply": reply}

    # 进度查询是只读操作，可以在任何训练阶段执行。
    if intent == "query_progress":
        return {"reply": ""}

    # Word 报告由 API 层在 Graph 结束后生成，不改变训练状态。
    if intent == "generate_report":
        return {"reply": ""}

    # 邮件发送由 API 在 Graph 结束后执行，不推进训练状态。
    if intent == "send_report_email":
        return {"reply": ""}

    # 当前训练轮次未结束时，不允许开始新一轮并清空进度。
    if intent == "train_action" and sub_intent == "start":
        if phase == "awaiting_answer":
            return {"reply": "当前题目还未完成，题目和进度已保留。请先回答当前题。"}
        if phase == "awaiting_next":
            return {"reply": "当前训练轮次还未结束，已保存的答题进度会保留。请说‘下一题’继续。"}

    if intent == "request_hint":
        if phase == "awaiting_answer" and state.get("current_question") is not None:
            return {"reply": ""}
        return {"reply": "当前没有待回答的题目，暂时无法提供提示。"}

    if intent == "train_action" and sub_intent == "answer":
        if phase == "awaiting_answer":
            return {"reply": ""}
        if phase == "awaiting_next":
            return {"reply": "本题已经完成评分。你可以提出知识问题，或说‘下一题’继续。"}
        if phase == "round_finished":
            return {"reply": "本轮训练已经结束。你可以提出知识问题，或说‘开始训练’开启新一轮。"}
        return {"reply": "当前没有等待评分的答案。请先开始训练。"}

    if intent == "train_action" and sub_intent == "next":
        if phase == "awaiting_next":
            return {"reply": ""}
        if phase == "round_finished":
            return {"reply": "本轮训练已经结束，没有下一题。你可以说‘开始训练’开启新一轮。"}
        if phase == "awaiting_answer":
            return {"reply": "当前题目还未完成，请先回答当前题。"}
        return {"reply": "当前没有进行中的训练轮次。你可以先说‘开始训练’。"}

    if intent == "ask_knowledge":
        if phase in ["idle", "awaiting_next", "round_finished"]:
            return {"reply": ""}
        if phase == "awaiting_answer":
            return {"reply": "答题过程中暂不开放知识答疑。你可以先请求提示或提交答案，评分后即可继续提问。"}

    if intent == "train_action" and sub_intent == "start":
        subject = slots.get("subject", "")
        if not subject:
            subject = state["subject"]
        target_count = slots.get("target_count", 10)

        # 新一轮开始时，清空上一轮进度和成绩。
        return {
            "subject": subject,
            "target_count": target_count,
            "phase": "idle",
            "round_id": str(uuid4()),
            "current_question": None,
            "hint_level": 0,
            "asked_question_ids": [],
            "answered_count": 0,
            "round_records": [],
            "round_end_reason": "",
            "base_score": 0,
            "hint_deduction": 0,
            "final_score": 0,
            "evaluation_items": [],
            "evaluation_feedback": "",
            "reply": "",
        }

    if intent == "other":
        if phase == "awaiting_next":
            return {"reply": "好的，当前训练进度已保留。准备好后可以说‘下一题’或‘继续训练’。"}
        if phase == "round_finished":
            return {"reply": "本轮训练已结束。你可以提出知识问题，或说‘开始训练’开启新一轮。"}

    return {"reply": "当前请求对应的功能暂未接入。"}


def manager_router(state: dict) -> str:
    """结合意图和当前阶段选择出题、提示、评分、答疑或结束。"""

    if state["intent_notice"]:
        return _log_manager_route(state, END)

    intent = state["intent"]
    sub_intent = state["sub_intent"]
    phase = state.get("phase", "idle")

    if intent == "query_progress":
        return _log_manager_route(state, "progress")

    if intent == "generate_report":
        return _log_manager_route(state, END)

    if intent == "send_report_email":
        return _log_manager_route(state, END)

    if intent == "train_action" and sub_intent == "start":
        if phase in ["awaiting_answer", "awaiting_next"]:
            return _log_manager_route(state, END)
        return _log_manager_route(state, "question")

    if intent == "request_hint":
        if phase == "awaiting_answer" and state.get("current_question") is not None:
            return _log_manager_route(state, "hint")
        return _log_manager_route(state, END)

    if intent == "train_action" and sub_intent == "answer":
        if phase == "awaiting_answer":
            return _log_manager_route(state, "evaluate")
        return _log_manager_route(state, END)

    if intent == "train_action" and sub_intent == "next":
        if phase != "awaiting_next":
            return _log_manager_route(state, END)
        if state.get("answered_count", 0) >= state.get("target_count", 0):
            return _log_manager_route(state, END)
        return _log_manager_route(state, "question")

    if intent == "ask_knowledge":
        if phase in ["idle", "awaiting_next", "round_finished"]:
            return _log_manager_route(state, "tutor")
        return _log_manager_route(state, END)

    return _log_manager_route(state, END)

def round_router(state: dict) -> str:
    """评分后达到目标题数时复盘，否则停下等待用户继续。"""

    # 评分或保存失败时保留当前题，等待用户重新提交。
    if state["phase"] == "awaiting_answer":
        return END

    if state.get("round_end_reason") == "target_count":
        return "review"

    answered_count = state.get("answered_count", 0)
    target_count = state.get("target_count", 0)
    if answered_count >= target_count:
        return "review"

    return END


def question_router(state: dict) -> str:
    """题库耗尽时进入复盘；正常取题后等待用户回答。"""

    if state["round_end_reason"] == "question_bank_empty":
        return "review"

    return END


if __name__ == "__main__":
    test_states = [
        {
            "intent": "train_action",
            "sub_intent": "start",
            "slots": {"subject": "LangGraph"},
            "subject": "FastAPI",
            "intent_notice": "",
            "reply": "",
        },
        {
            "intent": "train_action",
            "sub_intent": "answer",
            "intent_notice": "",
            "reply": "",
        },
        {
            "intent": "other",
            "sub_intent": "none",
            "intent_notice": "暂停或结束训练功能暂未接入，训练状态没有变化。",
            "reply": "",
        },
    ]

    for state in test_states:
        # 让 Manager 处理当前模拟 State
        reply_update = manager_node(state)

        # 模拟 LangGraph 把节点返回的字段合并回 State
        state_after_manager = state.copy()
        state_after_manager.update(reply_update)

        # 根据更新后的 State 选择下一节点
        next_node = manager_router(state_after_manager)

        # 分步读取要显示的信息
        slots = state.get("slots", {})
        recognized_subject = slots.get("subject", "")
        current_subject = state_after_manager.get("subject", "")
        reply = state_after_manager["reply"]

        # 分别打印结果
        print("识别主题：", recognized_subject)
        print("State主题：", current_subject)
        print("回复：", reply)
        print("路由：", next_node)
        print()
