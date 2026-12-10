import os
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import BytesIO, StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
from docx import Document
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from app.api.chat_router import _build_analysis_card
from app.db import chat_history
from app.services.auth_service import get_code_keys
from app.services.email_sender import send_text_email
from app.tools.email_tool import run_manual_email_demo, send_email_tool
from app.main import app


class FakeRedis:
    """只实现认证 Demo 测试需要的几个 Redis 基础操作。"""

    def __init__(self):
        self.values = {}
        self.expirations = {}
        self.closed = False

    def _remove_expired_value(self, key):
        expires_at = self.expirations.get(key)
        if expires_at is not None and datetime.now().timestamp() >= expires_at:
            self.values.pop(key, None)
            self.expirations.pop(key, None)

    async def ping(self):
        return True

    async def set(self, name, value, ex=None, nx=False):
        self._remove_expired_value(name)
        if nx and name in self.values:
            return None

        self.values[name] = str(value)
        if ex is not None:
            self.expirations[name] = datetime.now().timestamp() + ex
        return True

    async def get(self, name):
        self._remove_expired_value(name)
        return self.values.get(name)

    async def delete(self, *names):
        deleted_count = 0
        for name in names:
            if name in self.values:
                deleted_count += 1
            self.values.pop(name, None)
            self.expirations.pop(name, None)
        return deleted_count

    async def incr(self, name):
        current_value = int(await self.get(name) or 0)
        new_value = current_value + 1
        self.values[name] = str(new_value)
        return new_value

    async def expire(self, name, seconds):
        if name not in self.values:
            return False
        self.expirations[name] = datetime.now().timestamp() + seconds
        return True

    async def aclose(self):
        self.closed = True

    def remove_now(self, name):
        self.values.pop(name, None)
        self.expirations.pop(name, None)


class AuthDemoTests(unittest.TestCase):
    def setUp(self):
        self.checkpoint_directory = tempfile.TemporaryDirectory()
        self.redis = FakeRedis()
        self.redis_patch = patch(
            "app.main.Redis.from_url",
            return_value=self.redis,
        )
        self.redis_patch.start()

        self.sender_patch = patch("app.services.auth_service.send_text_email")
        self.sender = self.sender_patch.start()

        self.code_patch = patch(
            "app.services.auth_service.generate_verification_code",
            return_value="314159",
        )
        self.code_patch.start()

        self.environment_patch = patch.dict(
            os.environ,
            {
                "JWT_SECRET_KEY": "unit-test-only-secret-at-least-32-bytes",
                "JWT_EXPIRE_MINUTES": "60",
                "LANGGRAPH_CHECKPOINT_PATH": str(
                    Path(self.checkpoint_directory.name) / "checkpoints.sqlite"
                ),
            },
        )
        self.environment_patch.start()

        self.client_context = TestClient(app)
        self.client = self.client_context.__enter__()
        self.graph = self.client.app.state.graph
        self.graph_update_patch = patch.object(
            self.graph,
            "aupdate_state",
            new_callable=AsyncMock,
        )
        self.graph_update = self.graph_update_patch.start()

    def tearDown(self):
        self.graph_update_patch.stop()
        self.client_context.__exit__(None, None, None)
        self.environment_patch.stop()
        self.checkpoint_directory.cleanup()
        self.code_patch.stop()
        self.sender_patch.stop()
        self.redis_patch.stop()

    def request_code(self, email="learner@example.com"):
        return self.client.post("/auth/code", json={"email": email})

    def auth_headers(self):
        if not hasattr(self, "access_token"):
            self.request_code()
            login_response = self.client.post(
                "/auth/login",
                json={"email": "learner@example.com", "code": "314159"},
            )
            self.assertEqual(login_response.status_code, 200)
            self.access_token = login_response.json()["access_token"]

        return {"Authorization": "Bearer " + self.access_token}

    def send_report_email_request(self, report_card, smtp_error=None, target_count=10):
        graph = self.client.app.state.graph
        state_after_graph = SimpleNamespace(values={
            "reply": "",
            "phase": "round_finished",
            "answered_count": target_count,
            "target_count": target_count,
            "round_end_reason": "target_count",
            "intent": "send_report_email",
            "progress_data": {},
        })

        async def fake_astream(graph_input, config=None, stream_mode=None):
            yield {"type": "unused_event"}

        attachment_path = Path(self.checkpoint_directory.name) / "report.docx"
        with patch(
            "app.api.chat_router.create_conversation",
        ), patch(
            "app.api.chat_router.generate_round_report",
            return_value=report_card,
        ) as generate_report, patch(
            "app.api.chat_router.get_report_file_path",
            return_value=attachment_path,
        ), patch(
            "app.api.chat_router.send_text_email",
            side_effect=smtp_error,
        ) as send_email, patch(
            "app.api.chat_router.save_chat_turn",
        ) as save_chat_turn, patch.object(
            graph,
            "aget_state",
            side_effect=[SimpleNamespace(values={}), state_after_graph],
        ), patch.object(
            graph,
            "astream",
            new=fake_astream,
        ):
            response = self.client.post(
                "/chat/stream",
                json={"message": "把本轮训练报告发送到我的邮箱"},
                headers=self.auth_headers(),
            )

        return response, generate_report, send_email, save_chat_turn, attachment_path

    def test_three_auth_routes_are_registered(self):
        route_paths = list(app.openapi()["paths"].keys())

        self.assertIn("/auth/code", route_paths)
        self.assertIn("/auth/login", route_paths)
        self.assertIn("/auth/me", route_paths)
        self.assertIn("/chat", route_paths)
        self.assertIn("/chat/stream", route_paths)
        self.assertIn("/conversations", route_paths)
        self.assertIn("/conversations/{thread_id}/messages", route_paths)

    def test_home_page_serves_the_history_chat_interface(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn("历史会话", response.text)
        self.assertIn("登录 SkillLoop", response.text)

    def test_echarts_asset_is_served_from_local_static_directory(self):
        response = self.client.get("/static/echarts.min.js")

        self.assertEqual(response.status_code, 200)
        self.assertIn("echarts", response.text[:2000].lower())

    def test_analysis_card_is_only_created_for_progress_and_has_real_data_status(self):
        self.assertIsNone(_build_analysis_card({"intent": "ask_knowledge"}))

        empty_card = _build_analysis_card({
            "intent": "query_progress",
            "progress_data": {
                "summary": {"completed_attempts": 0},
                "daily_trend": [],
                "subject_stats": [],
                "time_range": {"days": 7},
            },
            "progress_query_failed": False,
        })
        self.assertEqual(empty_card["status"], "no_data")
        self.assertEqual(empty_card["daily_trend"], [])
        self.assertEqual(empty_card["subject_stats"], [])

        failed_card = _build_analysis_card({
            "intent": "query_progress",
            "progress_data": {"summary": {"completed_attempts": 0}},
            "progress_query_failed": True,
        })
        self.assertEqual(failed_card["status"], "query_failed")

    def test_chat_requires_jwt(self):
        response = self.client.post("/chat", json={"message": "开始训练"})
        self.assertEqual(response.status_code, 401)

    def test_chat_stream_requires_jwt(self):
        response = self.client.post(
            "/chat/stream",
            json={"message": "State 是什么？"},
        )

        self.assertEqual(response.status_code, 401)

    def test_chat_stream_checks_conversation_owner_before_graph(self):
        graph = self.client.app.state.graph
        with patch(
            "app.api.chat_router.get_conversation",
            return_value=None,
        ), patch.object(graph, "astream") as graph_stream:
            response = self.client.post(
                "/chat/stream",
                json={
                    "thread_id": "another-users-thread",
                    "message": "State 是什么？",
                },
                headers=self.auth_headers(),
            )

        self.assertEqual(response.status_code, 404)
        graph_stream.assert_not_called()

    def test_chat_stream_saves_only_after_complete_graph_reply(self):
        graph = self.client.app.state.graph
        state_after_graph = SimpleNamespace(values={
            "reply": "State 是节点之间共享的数据。",
            "phase": "idle",
            "answered_count": 0,
            "target_count": 10,
            "round_end_reason": "",
            "intent": "ask_knowledge",
            "progress_data": {},
        })

        async def fake_astream(graph_input, config=None, stream_mode=None):
            self.assertEqual(graph_input["last_user_input"], "解释 State")
            self.assertEqual(len(graph_input["messages"]), 1)
            self.assertEqual(graph_input["messages"][0].content, "解释 State")
            self.assertEqual(graph_input["owner_email"], "learner@example.com")
            self.assertEqual(stream_mode, "custom")
            yield {"type": "tutor_token", "content": "State 是节点间"}
            yield {"type": "tutor_token", "content": "共享的数据。"}

        with patch(
            "app.api.chat_router.create_conversation",
        ) as create_conversation, patch(
            "app.api.chat_router.save_chat_turn",
        ) as save_chat_turn, patch.object(
            graph,
            "aget_state",
            side_effect=[
                SimpleNamespace(values={}),
                state_after_graph,
            ],
        ), patch.object(
            graph,
            "astream",
            new=fake_astream,
        ):
            event_order = []
            save_chat_turn.side_effect = lambda *args, **kwargs: event_order.append(
                "mysql"
            )

            async def record_checkpoint_update(config, values):
                event_order.append("checkpointer")

            self.graph_update.side_effect = record_checkpoint_update
            response = self.client.post(
                "/chat/stream",
                json={"message": "解释 State"},
                headers=self.auth_headers(),
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(
            response.headers["content-type"].startswith("text/event-stream")
        )
        self.assertIn('"type": "token"', response.text)
        self.assertIn('"type": "done"', response.text)

        thread_id = create_conversation.call_args.args[1]
        save_chat_turn.assert_called_once_with(
            "learner@example.com",
            thread_id,
            "解释 State",
            "State 是节点之间共享的数据。",
        )
        self.graph_update.assert_awaited_once()
        update_config, update_values = self.graph_update.call_args.args
        self.assertEqual(update_config["configurable"]["thread_id"], thread_id)
        self.assertEqual(len(update_values["messages"]), 1)
        self.assertIsInstance(update_values["messages"][0], AIMessage)
        self.assertEqual(
            update_values["messages"][0].content,
            "State 是节点之间共享的数据。",
        )
        self.assertEqual(event_order, ["mysql", "checkpointer"])

    def test_chat_stream_failure_does_not_save_partial_reply(self):
        graph = self.client.app.state.graph

        async def fake_astream(graph_input, config=None, stream_mode=None):
            yield {"type": "tutor_token", "content": "未完成片段"}
            yield {"type": "tutor_error"}

        with patch(
            "app.api.chat_router.create_conversation",
        ), patch(
            "app.api.chat_router.save_chat_turn",
        ) as save_chat_turn, patch.object(
            graph,
            "aget_state",
            return_value=SimpleNamespace(values={}),
        ), patch.object(
            graph,
            "astream",
            new=fake_astream,
        ):
            response = self.client.post(
                "/chat/stream",
                json={"message": "解释 State"},
                headers=self.auth_headers(),
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn('"type": "error"', response.text)
        self.assertNotIn('"type": "done"', response.text)
        save_chat_turn.assert_not_called()
        self.graph_update.assert_not_awaited()

    def test_chat_stream_sends_complete_report_once_to_jwt_email(self):
        report_card = {
            "round_id": "round-1",
            "title": "LangGraph训练复盘报告.docx",
            "open_url": "/reports/thread/round-1",
            "preview_url": "/reports/thread/round-1/preview",
            "download_url": "/reports/thread/round-1?download=true",
        }

        response, generate_report, send_email, save_chat_turn, attachment_path = (
            self.send_report_email_request(report_card, target_count=8)
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("本轮训练报告已发送至你的登录邮箱。", response.text)
        self.assertIn('"type": "done"', response.text)
        send_email.assert_called_once_with(
            "learner@example.com",
            "SkillLoop 训练复盘报告",
            "你好，附件是本轮训练的 Word 复盘报告。",
            attachment_path=attachment_path,
        )
        generate_report.assert_called_once()
        self.assertEqual(generate_report.call_args.kwargs["target_count"], 8)
        save_chat_turn.assert_called_once()

    def test_incomplete_training_does_not_send_report_email(self):
        response, generate_report, send_email, _, _ = (
            self.send_report_email_request(None)
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("请先完成一轮训练", response.text)
        self.assertNotIn("已发送至你的登录邮箱", response.text)
        generate_report.assert_called_once()
        send_email.assert_not_called()

    def test_smtp_failure_does_not_claim_report_was_sent(self):
        report_card = {
            "round_id": "round-1",
            "title": "LangGraph训练复盘报告.docx",
            "open_url": "/reports/thread/round-1",
            "preview_url": "/reports/thread/round-1/preview",
            "download_url": "/reports/thread/round-1?download=true",
        }

        response, _, send_email, _, _ = self.send_report_email_request(
            report_card,
            smtp_error=RuntimeError("QQ SMTP 邮件发送失败"),
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("报告已生成，但邮件发送失败", response.text)
        self.assertNotIn("本轮训练报告已发送至你的登录邮箱", response.text)
        send_email.assert_called_once()

    def test_chat_stream_returns_and_saves_progress_analysis_card(self):
        graph = self.client.app.state.graph
        progress_data = {
            "time_range": {
                "days": 7,
                "start_date": "2026-10-30",
                "end_date": "2026-11-05",
            },
            "summary": {"completed_attempts": 2},
            "daily_trend": [
                {"date": "2026-11-04", "average_final_score": 80.0},
                {"date": "2026-11-05", "average_final_score": None},
            ],
            "subject_stats": [
                {"subject": "LangGraph", "average_final_score": 80.0},
            ],
        }
        state_after_graph = SimpleNamespace(values={
            "reply": "最近完成 2 次作答。",
            "phase": "idle",
            "answered_count": 0,
            "target_count": 10,
            "round_end_reason": "",
            "intent": "query_progress",
            "progress_data": progress_data,
            "progress_query_failed": False,
        })

        async def fake_astream(graph_input, config=None, stream_mode=None):
            self.assertEqual(graph_input["owner_email"], "learner@example.com")
            yield {"type": "unused_event"}

        with patch(
            "app.api.chat_router.create_conversation",
        ) as create_conversation, patch(
            "app.api.chat_router.save_chat_turn",
        ) as save_chat_turn, patch.object(
            graph,
            "aget_state",
            side_effect=[SimpleNamespace(values={}), state_after_graph],
        ), patch.object(
            graph,
            "astream",
            new=fake_astream,
        ):
            response = self.client.post(
                "/chat/stream",
                json={"message": "分析最近7天的学习情况"},
                headers=self.auth_headers(),
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn('"type": "done"', response.text)
        self.assertIn('"type": "progress_analysis"', response.text)
        self.assertIn('"status": "ready"', response.text)
        self.assertEqual(save_chat_turn.call_count, 1)
        saved_arguments = save_chat_turn.call_args
        self.assertEqual(saved_arguments.args[0], "learner@example.com")
        self.assertEqual(saved_arguments.args[2], "分析最近7天的学习情况")
        self.assertEqual(
            saved_arguments.kwargs["analysis_card"]["daily_trend"],
            progress_data["daily_trend"],
        )

    def test_progress_analysis_card_is_saved_and_restored_with_history(self):
        save_connection = MagicMock()
        save_cursor = save_connection.cursor.return_value.__enter__.return_value
        save_cursor.fetchone.return_value = {"title": "学习分析"}

        read_connection = MagicMock()
        read_cursor = read_connection.cursor.return_value.__enter__.return_value

        analysis_card = {
            "type": "progress_analysis",
            "status": "ready",
            "time_range": {"days": 7},
            "daily_trend": [{"date": "2026-11-05", "average_final_score": 75}],
            "subject_stats": [{"subject": "Python", "average_final_score": 75}],
        }

        with patch(
            "app.db.chat_history.get_db_connection",
            side_effect=[save_connection, read_connection],
        ):
            chat_history.save_chat_turn(
                "learner@example.com",
                "thread-1",
                "分析最近7天",
                "最近完成 1 次作答。",
                analysis_card=analysis_card,
            )

            stored_assistant_content = save_cursor.execute.call_args_list[2].args[1][2]
            read_cursor.fetchall.return_value = [{
                "role": "assistant",
                "content": stored_assistant_content,
                "created_at": datetime.now(),
            }]
            messages = chat_history.get_conversation_messages(
                "learner@example.com",
                "thread-1",
            )

        self.assertEqual(messages[0]["content"], "最近完成 1 次作答。")
        self.assertEqual(messages[0]["analysis_card"], analysis_card)

    def test_conversation_list_is_scoped_to_jwt_email(self):
        with patch(
            "app.api.chat_router.get_conversations",
            return_value=[],
        ) as get_conversations:
            response = self.client.get(
                "/conversations",
                headers=self.auth_headers(),
            )

        self.assertEqual(response.status_code, 200)
        get_conversations.assert_called_once_with("learner@example.com")

    def test_user_cannot_read_another_conversations_messages(self):
        with patch(
            "app.api.chat_router.get_conversation",
            return_value=None,
        ) as get_conversation:
            response = self.client.get(
                "/conversations/private-thread/messages",
                headers=self.auth_headers(),
            )

        self.assertEqual(response.status_code, 404)
        get_conversation.assert_called_once_with(
            "learner@example.com",
            "private-thread",
        )

    def test_new_conversation_is_created_for_authenticated_user(self):
        def make_conversation(owner_email, thread_id):
            return {"thread_id": thread_id, "title": "新会话"}

        with patch(
            "app.api.chat_router.create_conversation",
            side_effect=make_conversation,
        ) as create_conversation:
            response = self.client.post(
                "/conversations",
                headers=self.auth_headers(),
            )

        self.assertEqual(response.status_code, 200)
        created_thread_id = create_conversation.call_args.args[1]
        self.assertEqual(response.json()["thread_id"], created_thread_id)
        create_conversation.assert_called_once_with(
            "learner@example.com",
            created_thread_id,
        )

    def test_history_returns_messages_but_not_internal_question_data(self):
        graph = self.client.app.state.graph
        saved_state = SimpleNamespace(values={
            "phase": "awaiting_answer",
            "subject": "LangGraph",
            "answered_count": 1,
            "target_count": 10,
            "round_end_reason": "",
            "current_question": {
                "question_text": "State 是什么？",
                "reference_answer": "内部参考答案",
                "rubric_json": [{"key": "内部评分点"}],
            },
        })

        with patch(
            "app.api.chat_router.get_conversation",
            return_value={"thread_id": "history-thread", "title": "训练"},
        ), patch(
            "app.api.chat_router.get_conversation_messages",
            return_value=[{"role": "user", "content": "开始训练"}],
        ), patch.object(
            graph,
            "get_state",
            return_value=saved_state,
        ):
            response = self.client.get(
                "/conversations/history-thread/messages",
                headers=self.auth_headers(),
            )

        self.assertEqual(response.status_code, 200)
        response_data = response.json()
        self.assertEqual(response_data["messages"][0]["content"], "开始训练")
        self.assertTrue(response_data["state_available"])
        self.assertEqual(response_data["state"]["subject"], "LangGraph")
        self.assertNotIn("current_question", response_data["state"])
        self.assertNotIn("reference_answer", response.text)

    def test_old_messages_without_checkpoint_are_marked_unavailable(self):
        graph = self.client.app.state.graph

        with patch(
            "app.api.chat_router.get_conversation",
            return_value={"thread_id": "lost-thread", "title": "旧训练"},
        ), patch(
            "app.api.chat_router.get_conversation_messages",
            return_value=[{"role": "user", "content": "开始训练"}],
        ), patch.object(
            graph,
            "get_state",
            return_value=SimpleNamespace(values={}),
        ):
            response = self.client.get(
                "/conversations/lost-thread/messages",
                headers=self.auth_headers(),
            )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["state_available"])

    def test_chat_does_not_silently_reset_missing_checkpoint(self):
        graph = self.client.app.state.graph

        with patch(
            "app.api.chat_router.get_conversation",
            return_value={"thread_id": "lost-thread", "title": "旧训练"},
        ), patch(
            "app.api.chat_router.get_conversation_messages",
            return_value=[{"role": "user", "content": "开始训练"}],
        ), patch.object(
            graph,
            "aget_state",
            return_value=SimpleNamespace(values={}),
        ), patch.object(graph, "invoke") as graph_invoke:
            response = self.client.post(
                "/chat",
                json={"thread_id": "lost-thread", "message": "继续"},
                headers=self.auth_headers(),
            )

        self.assertEqual(response.status_code, 409)
        graph_invoke.assert_not_called()

    def test_chat_starts_new_graph_thread(self):
        graph_result = {
            "reply": "已收到",
            "phase": "idle",
            "answered_count": 0,
            "target_count": 10,
            "round_end_reason": "",
            "intent": "chat",
            "progress_data": {},
        }

        graph = self.client.app.state.graph
        with patch(
            "app.api.chat_router.create_conversation",
            return_value={"thread_id": "unused-return-value", "title": "新会话"},
        ) as create_conversation, patch(
            "app.api.chat_router.save_chat_turn",
        ) as save_chat_turn, patch.object(
            graph,
            "aget_state",
            return_value=SimpleNamespace(values={}),
        ), patch.object(
            graph,
            "ainvoke",
            return_value=graph_result,
        ) as graph_invoke:
            response = self.client.post(
                "/chat",
                json={"message": "开始练习 LangGraph"},
                headers=self.auth_headers(),
            )

        self.assertEqual(response.status_code, 200)
        created_thread_id = create_conversation.call_args.args[1]
        self.assertEqual(response.json()["thread_id"], created_thread_id)
        self.assertEqual(response.json()["reply"], "已收到")
        create_conversation.assert_called_once_with(
            "learner@example.com",
            created_thread_id,
        )
        graph_input = graph_invoke.call_args.args[0]
        self.assertEqual(graph_input["last_user_input"], "开始练习 LangGraph")
        self.assertEqual(graph_input["phase"], "idle")
        self.assertEqual(graph_input["owner_email"], "learner@example.com")
        self.assertEqual(len(graph_input["messages"]), 1)
        self.assertIsInstance(graph_input["messages"][0], HumanMessage)
        self.assertEqual(graph_input["messages"][0].content, "开始练习 LangGraph")
        save_chat_turn.assert_called_once_with(
            "learner@example.com",
            created_thread_id,
            "开始练习 LangGraph",
            "已收到",
        )

    def test_chat_resumes_existing_graph_thread(self):
        saved_state = SimpleNamespace(values={"phase": "awaiting_answer"})
        graph_result = {
            "reply": "已收到答案",
            "phase": "awaiting_answer",
            "answered_count": 0,
            "target_count": 10,
            "round_end_reason": "",
            "intent": "train_action",
            "progress_data": {},
        }

        graph = self.client.app.state.graph
        with patch(
            "app.api.chat_router.get_conversation",
            return_value={"thread_id": "existing-thread", "title": "训练"},
        ), patch(
            "app.api.chat_router.save_chat_turn",
        ) as save_chat_turn, patch.object(
            graph,
            "aget_state",
            return_value=saved_state,
        ), patch(
            "app.api.chat_router.get_conversation_messages",
            return_value=[],
        ), patch.object(
            graph,
            "ainvoke",
            return_value=graph_result,
        ) as graph_invoke:
            response = self.client.post(
                "/chat",
                json={
                    "thread_id": "existing-thread",
                    "message": "State 会保存流程数据",
                },
                headers=self.auth_headers(),
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["thread_id"], "existing-thread")
        self.assertEqual(
            graph_invoke.call_args.args[0],
            {
                "last_user_input": "State 会保存流程数据",
                "messages": [HumanMessage(content="State 会保存流程数据")],
                "owner_email": "learner@example.com",
            },
        )
        save_chat_turn.assert_called_once_with(
            "learner@example.com",
            "existing-thread",
            "State 会保存流程数据",
            "已收到答案",
        )

    def test_chat_restores_legacy_mysql_history_and_keeps_last_six_messages(self):
        graph_result = {
            "reply": "已收到",
            "phase": "idle",
            "answered_count": 0,
            "target_count": 10,
            "round_end_reason": "",
            "intent": "ask_knowledge",
            "progress_data": {},
        }
        saved_history = [
            {"role": "user", "content": "旧问题一"},
            {"role": "assistant", "content": "旧回答一"},
            {"role": "user", "content": "旧问题二"},
            {"role": "assistant", "content": "旧回答二"},
            {"role": "user", "content": "旧问题三"},
            {"role": "assistant", "content": "旧回答三"},
        ]
        graph = self.client.app.state.graph

        with patch(
            "app.api.chat_router.get_conversation",
            return_value={"thread_id": "legacy-thread", "title": "旧会话"},
        ), patch(
            "app.api.chat_router.get_conversation_messages",
            return_value=saved_history,
        ), patch(
            "app.api.chat_router.save_chat_turn",
        ), patch.object(
            graph,
            "aget_state",
            return_value=SimpleNamespace(values={"phase": "awaiting_next"}),
        ), patch.object(
            graph,
            "ainvoke",
            return_value=graph_result,
        ) as graph_invoke:
            response = self.client.post(
                "/chat",
                json={"thread_id": "legacy-thread", "message": "它是什么意思？"},
                headers=self.auth_headers(),
            )

        self.assertEqual(response.status_code, 200)
        graph_messages = graph_invoke.call_args.args[0]["messages"]
        self.assertEqual(len(graph_messages), 6)
        self.assertEqual(
            [(message.type, message.content) for message in graph_messages],
            [
                ("ai", "旧回答一"),
                ("human", "旧问题二"),
                ("ai", "旧回答二"),
                ("human", "旧问题三"),
                ("ai", "旧回答三"),
                ("human", "它是什么意思？"),
            ],
        )

    def test_valid_code_login_me_and_one_time_use(self):
        response = self.request_code()
        self.assertEqual(response.status_code, 200)
        self.sender.assert_called_once()

        login_response = self.client.post(
            "/auth/login",
            json={"email": "learner@example.com", "code": "314159"},
        )
        self.assertEqual(login_response.status_code, 200)
        access_token = login_response.json()["access_token"]

        code_key, _, _ = get_code_keys("learner@example.com")
        self.assertIsNone(self.redis.values.get(code_key))

        me_response = self.client.get(
            "/auth/me",
            headers={"Authorization": "Bearer " + access_token},
        )
        self.assertEqual(me_response.status_code, 200)
        self.assertEqual(me_response.json()["email"], "learner@example.com")

        reused_response = self.client.post(
            "/auth/login",
            json={"email": "learner@example.com", "code": "314159"},
        )
        self.assertEqual(reused_response.status_code, 401)

    def test_expired_or_missing_code_is_rejected(self):
        self.request_code()
        code_key, _, _ = get_code_keys("learner@example.com")
        self.redis.remove_now(code_key)

        response = self.client.post(
            "/auth/login",
            json={"email": "learner@example.com", "code": "314159"},
        )
        self.assertEqual(response.status_code, 401)

    def test_wrong_attempt_limit_and_send_cooldown(self):
        self.request_code()

        cooldown_response = self.request_code()
        self.assertEqual(cooldown_response.status_code, 429)

        for attempt_number in range(4):
            response = self.client.post(
                "/auth/login",
                json={"email": "learner@example.com", "code": "000000"},
            )
            self.assertEqual(response.status_code, 401, attempt_number)

        last_response = self.client.post(
            "/auth/login",
            json={"email": "learner@example.com", "code": "000000"},
        )
        self.assertEqual(last_response.status_code, 429)

    def test_smtp_failure_returns_safe_error_and_cleans_redis(self):
        self.sender.side_effect = RuntimeError("mock SMTP failure")

        response = self.request_code()

        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.redis.values, {})

    def test_invalid_and_expired_jwt_return_401(self):
        invalid_response = self.client.get(
            "/auth/me",
            headers={"Authorization": "Bearer not-a-jwt"},
        )
        self.assertEqual(invalid_response.status_code, 401)

        expired_token = jwt.encode(
            {
                "sub": "learner@example.com",
                "exp": datetime.now(timezone.utc) - timedelta(seconds=5),
            },
            "unit-test-only-secret-at-least-32-bytes",
            algorithm="HS256",
        )
        expired_response = self.client.get(
            "/auth/me",
            headers={"Authorization": "Bearer " + expired_token},
        )
        self.assertEqual(expired_response.status_code, 401)


class EmailToolTests(unittest.TestCase):
    def test_smtp_configuration_error_is_reported(self):
        with patch.dict(
            os.environ,
            {
                "QQ_EMAIL": "",
                "QQ_EMAIL_AUTH_CODE": "",
                "QQ_SMTP_HOST": "smtp.qq.com",
                "QQ_SMTP_PORT": "465",
            },
        ):
            with self.assertRaises(ValueError):
                send_text_email(
                    "learner@example.com",
                    "主题",
                    "正文",
                )

    def test_smtp_uses_ssl_and_sends_utf8_text(self):
        with patch.dict(
            os.environ,
            {
                "QQ_EMAIL": "sender@example.com",
                "QQ_EMAIL_AUTH_CODE": "mock-only-auth-code",
                "QQ_SMTP_HOST": "smtp.qq.com",
                "QQ_SMTP_PORT": "465",
            },
        ):
            with patch("app.services.email_sender.smtplib.SMTP_SSL") as smtp_factory:
                smtp = smtp_factory.return_value.__enter__.return_value
                send_text_email(
                    "learner@example.com",
                    "中文主题",
                    "中文正文",
                )

        smtp_factory.assert_called_once_with("smtp.qq.com", 465, timeout=15)
        sent_message = smtp.send_message.call_args.args[0]
        self.assertEqual(sent_message["To"], "learner@example.com")
        self.assertIn("中文正文", sent_message.get_content())

    def test_smtp_sends_a_valid_docx_attachment(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            attachment_path = Path(temporary_directory) / "training-report.docx"
            document = Document()
            document.add_paragraph("本轮训练报告内容")
            document.save(attachment_path)

            with patch.dict(
                os.environ,
                {
                    "QQ_EMAIL": "sender@example.com",
                    "QQ_EMAIL_AUTH_CODE": "mock-only-auth-code",
                    "QQ_SMTP_HOST": "smtp.qq.com",
                    "QQ_SMTP_PORT": "465",
                },
            ), patch("app.services.email_sender.smtplib.SMTP_SSL") as smtp_factory:
                smtp = smtp_factory.return_value.__enter__.return_value
                send_text_email(
                    "learner@example.com",
                    "SkillLoop 训练复盘报告",
                    "附件是本轮训练的 Word 复盘报告。",
                    attachment_path=attachment_path,
                )

            sent_message = smtp.send_message.call_args.args[0]
            attachments = list(sent_message.iter_attachments())
            self.assertEqual(len(attachments), 1)
            self.assertEqual(
                attachments[0].get_filename(),
                "training-report.docx",
            )
            attached_document = Document(BytesIO(attachments[0].get_content()))
            self.assertEqual(
                attached_document.paragraphs[0].text,
                "本轮训练报告内容",
            )

    def test_tool_validates_parameters_and_uses_shared_sender(self):
        with self.assertRaises((ValidationError, ValueError)):
            send_email_tool.invoke(
                {
                    "to": "not-an-email",
                    "subject": "主题",
                    "content": "正文",
                }
            )

        with patch("app.tools.email_tool.send_text_email") as sender:
            result = send_email_tool.invoke(
                {
                    "to": "learner@example.com",
                    "subject": "学习报告",
                    "content": "你的复习报告已经生成。",
                }
            )

        sender.assert_called_once_with(
            "learner@example.com",
            "学习报告",
            "你的复习报告已经生成。",
        )
        self.assertEqual(result, "邮件发送成功。")

    def test_manual_demo_cancels_without_explicit_confirmation(self):
        with patch(
            "builtins.input",
            side_effect=[
                "learner@example.com",
                "主题",
                "正文",
                "NO",
            ],
        ):
            with patch("app.tools.email_tool.send_email_tool") as tool_mock:
                with redirect_stdout(StringIO()):
                    run_manual_email_demo()

        tool_mock.invoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
