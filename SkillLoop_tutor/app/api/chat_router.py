"""SkillLoop 聊天和历史会话接口。"""

import asyncio
import json
import logging
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage

from app.api.auth_router import get_current_email
from app.db.chat_history import (
    create_conversation,
    get_conversation,
    get_conversation_messages,
    get_conversations,
    save_chat_turn,
)
from app.services.email_sender import send_text_email
from app.services.word_report import generate_round_report, get_report_file_path


chat_router = APIRouter()
logger = logging.getLogger(__name__)


def _restore_recent_messages(chat_messages: list[dict], current_message: str) -> list:
    """把 MySQL 中旧会话最近五条可见消息恢复为 LangChain 消息，并接上当前消息。"""

    restored_messages = []
    recent_chat_messages = chat_messages[-5:]

    for saved_message in recent_chat_messages:
        role = saved_message.get("role", "")
        content = saved_message.get("content", "")

        if role == "user":
            restored_messages.append(HumanMessage(content=content))
        elif role == "assistant":
            restored_messages.append(AIMessage(content=content))

    restored_messages.append(HumanMessage(content=current_message))
    return restored_messages


async def _append_assistant_message(graph, config: dict, reply: str) -> None:
    """在一轮完整回复保存后，把助手消息追加到同一 thread_id 的 Checkpointer。"""

    assistant_message = AIMessage(content=reply)
    await graph.aupdate_state(
        config,
        {"messages": [assistant_message]},
    )


def _create_initial_state(message: str) -> dict:
    """为首次访问的 thread_id 准备完整的初始训练状态。"""

    return {
        "subject": "",
        "messages": [HumanMessage(content=message)],
        "last_user_input": message,
        "intent": "unknown",
        "sub_intent": "none",
        "slots": {},
        "intent_notice": "",
        "phase": "idle",
        "round_id": "",
        "current_question": None,
        "hint_level": 0,
        "asked_question_ids": [],
        "answered_count": 0,
        "round_records": [],
        "round_end_reason": "",
        "progress_data": {},
        "progress_query_failed": False,
        "reply": "",
        "target_count": 10,
        "base_score": 0,
        "hint_deduction": 0,
        "final_score": 0,
        "evaluation_items": [],
        "evaluation_feedback": "",
    }


@chat_router.get("/conversations")
def list_conversations(
    owner_email: str = Depends(get_current_email),
) -> list[dict]:
    """返回当前登录邮箱拥有的历史会话列表。"""

    return get_conversations(owner_email)


@chat_router.post("/conversations")
def start_conversation(
    owner_email: str = Depends(get_current_email),
) -> dict:
    """创建一个新的会话编号，不继承其他会话的训练状态。"""

    thread_id = str(uuid4())
    conversation = create_conversation(owner_email, thread_id)
    return conversation


@chat_router.get("/conversations/{thread_id}/messages")
def load_conversation_messages(
    thread_id: str,
    request: Request,
    owner_email: str = Depends(get_current_email),
) -> dict:
    """按归属邮箱读取聊天记录和少量可展示的训练进度。"""

    conversation = get_conversation(owner_email, thread_id)
    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="会话不存在或无权访问。",
        )

    messages = get_conversation_messages(owner_email, thread_id)
    config = {"configurable": {"thread_id": thread_id}}
    state_summary = {
        "phase": "idle",
        "subject": "",
        "answered_count": 0,
        "target_count": 10,
        "round_end_reason": "",
    }

    try:
        saved_state = request.app.state.graph.get_state(config)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="读取训练状态失败，请检查服务日志。",
        ) from error

    state_available = bool(saved_state.values)
    if saved_state.values:
        values = saved_state.values
        state_summary["phase"] = values.get("phase", "idle")
        state_summary["subject"] = values.get("subject", "")
        state_summary["answered_count"] = values.get("answered_count", 0)
        state_summary["target_count"] = values.get("target_count", 10)
        state_summary["round_end_reason"] = values.get("round_end_reason", "")

    return {
        "thread_id": thread_id,
        "messages": messages,
        "state": state_summary,
        "state_available": state_available or not messages,
    }


async def _prepare_chat_request(
    payload: dict,
    request: Request,
    owner_email: str,
) -> tuple[str, str, dict, dict, object]:
    """验证消息和会话归属，并准备 Graph 输入。"""

    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        raise HTTPException(
            status_code=400,
            detail="message 必须是非空字符串。",
        )

    requested_thread_id = payload.get("thread_id")
    is_new_conversation = False

    if requested_thread_id is None or requested_thread_id == "":
        thread_id = str(uuid4())
        create_conversation(owner_email, thread_id)
        is_new_conversation = True
    elif not isinstance(requested_thread_id, str):
        raise HTTPException(
            status_code=400,
            detail="thread_id 必须是字符串。",
        )
    else:
        thread_id = requested_thread_id.strip()
        if not thread_id:
            thread_id = str(uuid4())
            create_conversation(owner_email, thread_id)
            is_new_conversation = True
        else:
            conversation = get_conversation(owner_email, thread_id)
            if conversation is None:
                raise HTTPException(
                    status_code=404,
                    detail="会话不存在或无权访问。",
                )

    config = {"configurable": {"thread_id": thread_id}}
    graph = request.app.state.graph

    try:
        saved_state = await graph.aget_state(config)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="读取会话状态失败，请检查服务日志。",
        ) from error

    if saved_state.values:
        graph_input = {"last_user_input": message}
        graph_input["messages"] = [HumanMessage(content=message)]

        # 旧版 Checkpoint 没有 messages 时，从当前用户自己的聊天记录补回上下文。
        saved_graph_messages = saved_state.values.get("messages", [])
        if not saved_graph_messages:
            saved_chat_messages = get_conversation_messages(owner_email, thread_id)
            if saved_chat_messages:
                graph_input["messages"] = _restore_recent_messages(
                    saved_chat_messages,
                    message,
                )
    elif is_new_conversation:
        graph_input = _create_initial_state(message)
    else:
        saved_messages = get_conversation_messages(owner_email, thread_id)
        if saved_messages:
            raise HTTPException(
                status_code=409,
                detail="该会话的训练状态已丢失，请新建会话后继续。",
            )
        graph_input = _create_initial_state(message)

    # 身份来自已验证的 JWT；客户端请求体不能指定其他邮箱。
    graph_input["owner_email"] = owner_email

    return message, thread_id, graph_input, config, graph


def _sse_data(event_data: dict) -> str:
    """把一个 JSON 事件包装成 SSE 的 data 消息。"""

    data_text = json.dumps(event_data, ensure_ascii=False)
    return "data: " + data_text + "\n\n"


def _prepare_report_reply(
    result: dict,
    owner_email: str,
    thread_id: str,
) -> tuple[str, dict | None]:
    """只在 Intent 识别到报告请求时，生成一轮训练报告。"""

    reply = result.get("reply") or "本次请求已完成。"
    if result.get("intent") != "generate_report":
        return reply, None

    target_count = result.get("target_count", 10)
    try:
        report_card = generate_round_report(
            owner_email=owner_email,
            thread_id=thread_id,
            target_count=target_count,
        )
    except Exception:
        return "Word 报告生成失败，请确认已安装 python-docx 并执行数据库迁移。", None

    if report_card is None:
        return (
            f"当前会话中没有找到完整完成 {target_count} 道题的训练记录。"
            "完成一轮训练后，可以再次请求生成报告。",
            None,
        )

    report_reply = f"已生成本次训练报告：{report_card['title']}。"
    return report_reply, report_card


def _prepare_report_email_reply(
    result: dict,
    owner_email: str,
    thread_id: str,
) -> tuple[str | None, dict | None]:
    """仅在用户明确请求时，把当前会话最近一轮完整报告发到登录邮箱。"""

    if result.get("intent") != "send_report_email":
        return None, None

    target_count = result.get("target_count", 10)
    try:
        report_card = generate_round_report(
            owner_email=owner_email,
            thread_id=thread_id,
            target_count=target_count,
        )
    except Exception as error:
        logger.error(
            "训练报告生成失败，异常类型：%s",
            type(error).__name__,
        )
        return "Word 报告生成失败，本次未发送邮件。", None

    if report_card is None:
        return "当前没有完整的本轮训练报告，请先完成一轮训练。", None

    try:
        report_path = get_report_file_path(thread_id, report_card["round_id"])
        send_text_email(
            owner_email,
            "SkillLoop 训练复盘报告",
            "你好，附件是本轮训练的 Word 复盘报告。",
            attachment_path=report_path,
        )
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        logger.error(
            "训练报告邮件发送失败，异常类型：%s",
            type(error).__name__,
        )
        return f"报告已生成，但邮件发送失败：{error}", report_card
    except Exception as error:
        logger.error(
            "训练报告邮件发送失败，异常类型：%s",
            type(error).__name__,
        )
        return "报告已生成，但邮件发送失败，请稍后重试。", report_card

    return "本轮训练报告已发送至你的登录邮箱。", report_card


def _build_analysis_card(result: dict) -> dict | None:
    """仅在学习进度查询时，提取可用于 ECharts 的真实统计数据。"""

    if result.get("intent") != "query_progress":
        return None

    progress_data = result.get("progress_data", {})
    if not isinstance(progress_data, dict):
        progress_data = {}

    summary = progress_data.get("summary", {})
    if not isinstance(summary, dict):
        summary = {}

    if result.get("progress_query_failed"):
        status = "query_failed"
    elif summary.get("completed_attempts", 0) == 0:
        status = "no_data"
    else:
        status = "ready"

    return {
        "type": "progress_analysis",
        "status": status,
        "time_range": progress_data.get("time_range", {}),
        "daily_trend": progress_data.get("daily_trend", []),
        "subject_stats": progress_data.get("subject_stats", []),
    }


@chat_router.post("/chat")
async def chat(
    payload: dict,
    request: Request,
    owner_email: str = Depends(get_current_email),
) -> dict:
    """运行完整 Graph 并以原 JSON 格式返回结果。"""

    message, thread_id, graph_input, config, graph = await _prepare_chat_request(
        payload,
        request,
        owner_email,
    )

    try:
        result = await graph.ainvoke(graph_input, config=config)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="消息处理失败，请检查模型、数据库配置或服务日志。",
        ) from error

    reply, report_card = _prepare_report_reply(result, owner_email, thread_id)
    email_reply, email_report_card = _prepare_report_email_reply(
        result,
        owner_email,
        thread_id,
    )
    if email_reply is not None:
        reply = email_reply
        report_card = email_report_card
    analysis_card = _build_analysis_card(result)

    try:
        if analysis_card is None:
            save_chat_turn(owner_email, thread_id, message, reply)
        else:
            save_chat_turn(
                owner_email,
                thread_id,
                message,
                reply,
                analysis_card=analysis_card,
            )
        await _append_assistant_message(graph, config, reply)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="聊天记录或对话上下文保存失败，请检查服务日志。",
        ) from error

    progress_data = {}
    if result.get("intent") == "query_progress":
        progress_data = result.get("progress_data", {})

    return {
        "thread_id": thread_id,
        "reply": reply,
        "phase": result.get("phase", "idle"),
        "answered_count": result.get("answered_count", 0),
        "target_count": result.get("target_count", 10),
        "round_end_reason": result.get("round_end_reason", ""),
        "progress_data": progress_data,
        "analysis_card": analysis_card,
        "report_card": report_card,
    }


@chat_router.post("/chat/stream")
async def chat_stream(
    payload: dict,
    request: Request,
    owner_email: str = Depends(get_current_email),
) -> StreamingResponse:
    """流式返回 Tutor token；完成后只保存一次完整聊天记录。"""

    message, thread_id, graph_input, config, graph = await _prepare_chat_request(
        payload,
        request,
        owner_email,
    )

    async def generate_events():
        yield _sse_data({"type": "meta", "thread_id": thread_id})
        tutor_failed = False

        try:
            async for graph_event in graph.astream(
                graph_input,
                config=config,
                stream_mode="custom",
            ):
                if not isinstance(graph_event, dict):
                    continue

                event_type = graph_event.get("type")
                if event_type == "tutor_token":
                    token_text = graph_event.get("content", "")
                    if isinstance(token_text, str) and token_text:
                        yield _sse_data({
                            "type": "token",
                            "content": token_text,
                        })
                elif event_type == "tutor_error":
                    tutor_failed = True
        except asyncio.CancelledError:
            raise
        except Exception:
            yield _sse_data({
                "type": "error",
                "message": "流式回复未完成，本轮聊天没有保存，请重试。",
            })
            return

        if tutor_failed:
            yield _sse_data({
                "type": "error",
                "message": "答疑未能完整生成，本轮聊天没有保存，请重试。",
            })
            return

        if await request.is_disconnected():
            return

        try:
            saved_state = await graph.aget_state(config)
        except Exception:
            yield _sse_data({
                "type": "error",
                "message": "读取训练结果失败，本轮聊天没有保存。",
            })
            return

        result = saved_state.values
        if not result:
            yield _sse_data({
                "type": "error",
                "message": "训练结果不完整，本轮聊天没有保存。",
            })
            return

        reply, report_card = _prepare_report_reply(
            result,
            owner_email,
            thread_id,
        )
        email_reply, email_report_card = _prepare_report_email_reply(
            result,
            owner_email,
            thread_id,
        )
        if email_reply is not None:
            reply = email_reply
            report_card = email_report_card
        analysis_card = _build_analysis_card(result)

        try:
            if analysis_card is None:
                save_chat_turn(owner_email, thread_id, message, reply)
            else:
                save_chat_turn(
                    owner_email,
                    thread_id,
                    message,
                    reply,
                    analysis_card=analysis_card,
                )
        except Exception:
            yield _sse_data({
                "type": "error",
                "message": "聊天记录保存失败，本次回复未记为成功。",
            })
            return

        try:
            await _append_assistant_message(graph, config, reply)
        except Exception:
            yield _sse_data({
                "type": "error",
                "message": "聊天记录已保存，但对话上下文保存失败，请刷新会话后重试。",
            })
            return

        progress_data = {}
        if result.get("intent") == "query_progress":
            progress_data = result.get("progress_data", {})

        yield _sse_data({
            "type": "done",
            "thread_id": thread_id,
            "reply": reply,
            "phase": result.get("phase", "idle"),
            "answered_count": result.get("answered_count", 0),
            "target_count": result.get("target_count", 10),
            "round_end_reason": result.get("round_end_reason", ""),
            "progress_data": progress_data,
            "analysis_card": analysis_card,
            "report_card": report_card,
        })

    return StreamingResponse(
        generate_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
