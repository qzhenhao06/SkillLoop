"""Word 训练报告的单元测试。"""

import json
import sys
import tempfile
import types
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.api.report_router import (
    open_or_download_report,
    preview_report,
    report_router,
)
from app.api.chat_router import _prepare_report_reply
from app.db.practice_record import get_latest_complete_round_records
from app.practice.nodes.intent import intent_node
from app.practice.nodes.manager import manager_node, manager_router
from app.services import word_report

try:
    from docx import Document as RealDocument
except ImportError:
    RealDocument = None


def make_records(count=10):
    """准备同一轮的模拟答题记录。"""

    records = []
    now = datetime.now()
    round_id = str(uuid4())
    rubric = [{"key": "State 作用", "max_score": 100}]

    for index in range(count):
        records.append({
            "round_id": round_id,
            "question_id": index + 1,
            "subject": "LangGraph",
            "question_text": f"第 {index + 1} 道题目",
            "user_answer": f"第 {index + 1} 道答案",
            "base_score": 80,
            "max_score": 100,
            "hint_level": 0,
            "hint_deduction": 0,
            "final_score": 80,
            "evaluation_items": json.dumps([
                {"key": "State 作用", "score": 80}
            ]),
            "evaluation_feedback": "主要概念正确。",
            "created_at": now + timedelta(minutes=index),
            "rubric_json": json.dumps(rubric),
        })

    return records


class FakeCell:
    def __init__(self):
        self.text = ""


class FakeRow:
    def __init__(self, cell_count):
        self.cells = [FakeCell() for _ in range(cell_count)]


class FakeTable:
    def __init__(self, row_count, col_count):
        self.col_count = col_count
        self.rows = []
        for _ in range(row_count):
            self.rows.append(FakeRow(col_count))

    def add_row(self):
        row = FakeRow(self.col_count)
        self.rows.append(row)
        return row


class FakeDocument:
    def __init__(self):
        self.tables = []

    def add_heading(self, text, level=0):
        return None

    def add_table(self, rows, cols):
        table = FakeTable(rows, cols)
        self.tables.append(table)
        return table

    def add_paragraph(self, text, style=None):
        return None

    def save(self, path):
        Path(path).write_bytes(b"mock docx")


class WordReportTests(unittest.TestCase):
    def test_manager_routes_report_request_to_graph_end_without_state_changes(self):
        state = {
            "intent": "generate_report",
            "sub_intent": "none",
            "intent_notice": "",
            "phase": "round_finished",
            "round_id": str(uuid4()),
            "answered_count": 10,
        }

        update = manager_node(state)
        updated_state = state.copy()
        updated_state.update(update)

        self.assertEqual(manager_router(updated_state), "__end__")
        self.assertEqual(updated_state["round_id"], state["round_id"])
        self.assertEqual(updated_state["answered_count"], 10)

    def test_manager_routes_email_report_request_to_graph_end(self):
        state = {
            "intent": "send_report_email",
            "sub_intent": "none",
            "intent_notice": "",
            "phase": "round_finished",
            "round_id": str(uuid4()),
            "answered_count": 10,
        }

        update = manager_node(state)
        state_after_manager = state.copy()
        state_after_manager.update(update)

        self.assertEqual(manager_router(state_after_manager), "__end__")
        self.assertEqual(state_after_manager["round_id"], state["round_id"])
        self.assertEqual(state_after_manager["answered_count"], 10)

    def test_manager_assigns_a_new_round_id_when_training_restarts(self):
        state = {
            "intent": "train_action",
            "sub_intent": "start",
            "slots": {"subject": "LangGraph", "target_count": 5},
            "intent_notice": "",
            "phase": "round_finished",
            "round_id": str(uuid4()),
            "subject": "Python",
            "target_count": 8,
        }

        update = manager_node(state)

        self.assertNotEqual(update["round_id"], state["round_id"])
        self.assertEqual(update["subject"], "LangGraph")
        self.assertEqual(update["target_count"], 5)

    def test_new_round_without_a_selected_count_uses_ten(self):
        state = {
            "intent": "train_action",
            "sub_intent": "start",
            "slots": {"subject": "Python"},
            "intent_notice": "",
            "phase": "round_finished",
            "target_count": 5,
        }

        update = manager_node(state)

        self.assertEqual(update["target_count"], 10)

    def test_chat_reply_only_generates_report_for_report_intent(self):
        report_card = {
            "round_id": str(uuid4()),
            "title": "LangGraph训练复盘报告.docx",
            "open_url": "/reports/thread/round",
            "download_url": "/reports/thread/round?download=true",
        }

        with patch(
            "app.api.chat_router.generate_round_report",
            return_value=report_card,
        ) as generate_report:
            reply, returned_card = _prepare_report_reply(
                {"intent": "generate_report", "target_count": 10},
                "learner@example.com",
                str(uuid4()),
            )

        self.assertIn("已生成", reply)
        self.assertEqual(returned_card, report_card)
        generate_report.assert_called_once()

        with patch(
            "app.api.chat_router.generate_round_report",
        ) as generate_report:
            reply, returned_card = _prepare_report_reply(
                {"intent": "ask_knowledge", "reply": "答案"},
                "learner@example.com",
                str(uuid4()),
            )

        self.assertEqual(reply, "答案")
        self.assertIsNone(returned_card)
        generate_report.assert_not_called()

    def test_report_download_route_is_registered(self):
        from app.main import app

        self.assertIn("/reports/{thread_id}/{round_id}", app.openapi()["paths"])
        self.assertIn(
            "/reports/{thread_id}/{round_id}/preview",
            app.openapi()["paths"],
        )

    def test_report_preview_route_requires_jwt(self):
        app = FastAPI()
        app.include_router(report_router)

        with TestClient(app) as client:
            response = client.get(
                f"/reports/{uuid4()}/{uuid4()}/preview"
            )

        self.assertEqual(response.status_code, 401)

    def test_report_preview_checks_conversation_owner(self):
        with patch(
            "app.api.report_router.get_conversation",
            return_value=None,
        ), patch(
            "app.api.report_router.get_round_report_preview",
        ) as read_preview:
            with self.assertRaises(HTTPException) as error:
                preview_report(
                    str(uuid4()),
                    str(uuid4()),
                    owner_email="other@example.com",
                )

        self.assertEqual(error.exception.status_code, 404)
        read_preview.assert_not_called()

    def test_owned_report_preview_uses_requested_round(self):
        thread_id = str(uuid4())
        round_id = str(uuid4())
        expected_preview = {
            "title": "LangGraph训练复盘报告",
            "subject": "LangGraph",
            "completed_count": 8,
            "target_count": 8,
            "average_score": 80,
            "highest_score": 80,
            "lowest_score": 80,
            "time_range": "2026-11-05 10:00 至 2026-11-05 11:00",
            "question_details": [],
            "weak_points": [],
            "review_text": "本轮复盘",
            "suggestions": ["继续练习"],
        }

        with tempfile.TemporaryDirectory() as temp_directory:
            report_path = Path(temp_directory) / "report.docx"
            report_path.write_bytes(b"docx")
            with patch(
                "app.api.report_router.get_conversation",
                return_value={"thread_id": thread_id},
            ), patch(
                "app.api.report_router.get_report_file_path",
                return_value=report_path,
            ), patch(
                "app.api.report_router.get_round_report_preview",
                return_value=expected_preview,
            ) as read_preview:
                result = preview_report(
                    thread_id,
                    round_id,
                    target_count=8,
                    owner_email="learner@example.com",
                )

        self.assertEqual(result, expected_preview)
        read_preview.assert_called_once_with(
            owner_email="learner@example.com",
            thread_id=thread_id,
            round_id=round_id,
            target_count=8,
        )

    def test_intent_accepts_word_report_category(self):
        model_result = {
            "intent": "generate_report",
            "sub_intent": "none",
            "slots": {"subject": "", "answer_text": "", "unsupported_feature": "none", "days": 7},
            "intent_notice": "",
        }

        class FakeModel:
            def invoke(self, messages):
                return types.SimpleNamespace(content=json.dumps(model_result))

        state = {
            "phase": "round_finished",
            "subject": "LangGraph",
            "last_user_input": "把刚才训练生成 Word 报告",
        }

        with patch("app.practice.nodes.intent.create_qwen_model", return_value=FakeModel()):
            result = intent_node(state)

        self.assertEqual(result["intent"], "generate_report")

    def test_intent_distinguishes_email_send_from_report_generation(self):
        for user_text, expected_intent in [
            ("把本轮训练报告发到我的邮箱", "send_report_email"),
            ("仅生成本轮 Word 报告", "generate_report"),
        ]:
            model_result = {
                "intent": expected_intent,
                "sub_intent": "none",
                "slots": {
                    "subject": "",
                    "answer_text": "",
                    "unsupported_feature": "none",
                    "days": 7,
                    "target_count": 10,
                },
                "intent_notice": "",
            }

            class FakeModel:
                def invoke(self, messages):
                    return types.SimpleNamespace(
                        content=json.dumps(model_result, ensure_ascii=False)
                    )

            state = {
                "phase": "round_finished",
                "subject": "LangGraph",
                "last_user_input": user_text,
            }

            with patch(
                "app.practice.nodes.intent.create_qwen_model",
                return_value=FakeModel(),
            ):
                result = intent_node(state)

            self.assertEqual(result["intent"], expected_intent)
            self.assertEqual(result["sub_intent"], "none")
            self.assertEqual(
                set(result["slots"]),
                {
                    "subject",
                    "answer_text",
                    "unsupported_feature",
                    "other_type",
                    "days",
                    "target_count",
                },
            )

    def test_intent_distinguishes_small_talk_from_other_requests(self):
        cases = [
            ("你好，你是谁？", "idle", "chat"),
            ("今天有点累，聊聊天", "awaiting_next", "chat"),
            ("明白了", "awaiting_next", "none"),
            ("我不会这道题", "awaiting_answer", "none"),
        ]

        for user_text, phase, expected_other_type in cases:
            model_result = {
                "intent": "other",
                "sub_intent": "none",
                "slots": {
                    "subject": "",
                    "answer_text": "",
                    "unsupported_feature": "none",
                    "other_type": expected_other_type,
                    "days": 7,
                    "target_count": 10,
                },
                "intent_notice": "",
            }

            class FakeModel:
                def invoke(self, messages):
                    return types.SimpleNamespace(
                        content=json.dumps(model_result, ensure_ascii=False)
                    )

            state = {
                "phase": phase,
                "subject": "LangGraph",
                "last_user_input": user_text,
            }

            with self.subTest(user_text=user_text), patch(
                "app.practice.nodes.intent.create_qwen_model",
                return_value=FakeModel(),
            ):
                result = intent_node(state)

            self.assertEqual(result["intent"], "other")
            self.assertEqual(
                result["slots"]["other_type"], expected_other_type
            )

    def test_manager_calls_local_model_for_small_talk_only(self):
        user_messages = ["你好，你是谁？", "今天有点累，聊聊天"]

        async def fake_local_reply(user_message):
            return "本地模型回复"

        with patch(
            "app.practice.nodes.manager.generate_local_chat_reply",
            new_callable=AsyncMock,
            side_effect=fake_local_reply,
        ) as local_chat:
            for user_message in user_messages:
                state = {
                    "intent": "other",
                    "sub_intent": "none",
                    "slots": {"other_type": "chat"},
                    "intent_notice": "",
                    "phase": "idle",
                    "last_user_input": user_message,
                    "answered_count": 2,
                }

                update = manager_node(state)

                self.assertEqual(update, {"reply": "本地模型回复"})
                self.assertEqual(state["answered_count"], 2)

        self.assertEqual(local_chat.await_count, 2)
        local_chat.assert_any_await(user_messages[0])
        local_chat.assert_any_await(user_messages[1])

    def test_manager_keeps_non_chat_requests_away_from_local_model(self):
        states = [
            {
                "intent": "other",
                "sub_intent": "none",
                "slots": {"other_type": "none"},
                "intent_notice": "",
                "phase": "awaiting_answer",
                "last_user_input": "我不会这道题",
            },
            {
                "intent": "generate_report",
                "sub_intent": "none",
                "slots": {"other_type": "none"},
                "intent_notice": "",
                "phase": "round_finished",
                "last_user_input": "生成本轮 Word 报告",
            },
            {
                "intent": "send_report_email",
                "sub_intent": "none",
                "slots": {"other_type": "none"},
                "intent_notice": "",
                "phase": "round_finished",
                "last_user_input": "把报告发到我的邮箱",
            },
        ]

        with patch(
            "app.practice.nodes.manager.generate_local_chat_reply",
            new_callable=AsyncMock,
        ) as local_chat:
            for state in states:
                manager_node(state)

        local_chat.assert_not_awaited()

    def test_manager_handles_local_model_failure(self):
        state = {
            "intent": "other",
            "sub_intent": "none",
            "slots": {"other_type": "chat"},
            "intent_notice": "",
            "phase": "idle",
            "last_user_input": "你好",
            "answered_count": 3,
            "round_id": "round-1",
        }

        with patch(
            "app.practice.nodes.manager.generate_local_chat_reply",
            new_callable=AsyncMock,
            side_effect=ConnectionError("本地服务不可用"),
        ):
            update = manager_node(state)

        self.assertEqual(
            update["reply"], "本地闲聊服务暂时不可用，请稍后重试。"
        )
        self.assertEqual(state["answered_count"], 3)
        self.assertEqual(state["round_id"], "round-1")

    def test_intent_extracts_training_count_and_rejects_invalid_counts(self):
        cases = [
            ("开始练习8道 Python 题", 10, 8, ""),
            ("给我出5道 LangGraph 题", 5, 5, ""),
            ("开始练习 Python", 10, 10, ""),
            (
                "开始练习0道 Python 题",
                10,
                10,
                "每轮训练题数需为1到30之间的整数，请重新输入。",
            ),
            (
                "开始练习31道 Python 题",
                10,
                10,
                "每轮训练题数需为1到30之间的整数，请重新输入。",
            ),
            (
                "开始练习8.5道 Python 题",
                10,
                10,
                "每轮训练题数需为1到30之间的整数，请重新输入。",
            ),
        ]

        for user_text, model_count, expected_count, expected_notice in cases:
            with self.subTest(user_text=user_text):
                model_result = {
                    "intent": "train_action",
                    "sub_intent": "start",
                    "slots": {
                        "subject": "Python",
                        "answer_text": "",
                        "unsupported_feature": "none",
                        "days": 7,
                        "target_count": model_count,
                    },
                    "intent_notice": "",
                }

                class FakeModel:
                    def invoke(self, messages):
                        return types.SimpleNamespace(
                            content=json.dumps(model_result, ensure_ascii=False)
                        )

                state = {
                    "phase": "idle",
                    "subject": "",
                    "last_user_input": user_text,
                }

                with patch(
                    "app.practice.nodes.intent.create_qwen_model",
                    return_value=FakeModel(),
                ):
                    result = intent_node(state)

                self.assertEqual(result["slots"]["target_count"], expected_count)
                self.assertEqual(result["intent_notice"], expected_notice)

                state_after_manager = state.copy()
                state_after_manager.update(result)
                manager_update = manager_node(state_after_manager)
                state_after_manager.update(manager_update)
                if expected_notice:
                    self.assertEqual(manager_router(state_after_manager), "__end__")
                    self.assertEqual(state_after_manager.get("target_count"), None)


    def test_report_summary_reuses_round_records_and_progress_weak_points(self):
        records = make_records()

        result = word_report._build_report_data(records, target_count=10)

        self.assertEqual(result["completed_count"], 10)
        self.assertEqual(result["average_score"], 80)
        self.assertEqual(result["highest_score"], 80)
        self.assertEqual(result["lowest_score"], 80)
        self.assertEqual(result["weak_points"][0]["point"], "State 作用")
        self.assertIn("完成题数：10/10", result["review_text"])

    def test_report_preview_uses_same_complete_round_report_data(self):
        records = make_records()
        round_id = records[0]["round_id"]
        thread_id = str(uuid4())

        with patch(
            "app.services.word_report.get_latest_complete_round_records",
            return_value=records,
        ) as read_records:
            result = word_report.get_round_report_preview(
                owner_email="learner@example.com",
                thread_id=thread_id,
                round_id=round_id,
            )

        self.assertEqual(result["completed_count"], 10)
        self.assertEqual(len(result["question_details"]), 10)
        self.assertEqual(result["question_details"][0]["question_text"], "第 1 道题目")
        self.assertEqual(result["weak_points"][0]["point"], "State 作用")
        self.assertIn("完成题数：10/10", result["review_text"])
        self.assertTrue(result["suggestions"])
        read_records.assert_called_once_with(
            owner_email="learner@example.com",
            thread_id=thread_id,
            target_count=10,
            round_id=round_id,
        )

    def test_incomplete_round_does_not_generate_report(self):
        with patch(
            "app.services.word_report.get_latest_complete_round_records",
            return_value=[],
        ):
            result = word_report.generate_round_report(
                owner_email="learner@example.com",
                thread_id=str(uuid4()),
            )

        self.assertIsNone(result)

    def test_round_query_scopes_records_to_owner_and_thread(self):
        connection = MagicMock()
        cursor = MagicMock()
        connection.cursor.return_value.__enter__.return_value = cursor
        cursor.fetchone.return_value = {"round_id": str(uuid4())}
        cursor.fetchall.return_value = make_records()
        thread_id = str(uuid4())

        with patch(
            "app.db.practice_record.get_db_connection",
            return_value=connection,
        ):
            records = get_latest_complete_round_records(
                owner_email="learner@example.com",
                thread_id=thread_id,
                target_count=10,
            )

        self.assertEqual(len(records), 10)
        query_text, query_params = cursor.execute.call_args_list[0].args
        self.assertIn("conversations.owner_email = %s", query_text)
        self.assertEqual(query_params, ("learner@example.com", thread_id, 10))

    def test_complete_round_creates_report_file_and_card(self):
        records = make_records()
        fake_docx = types.ModuleType("docx")
        fake_docx.Document = FakeDocument

        with tempfile.TemporaryDirectory() as temp_directory:
            with patch.dict(sys.modules, {"docx": fake_docx}):
                with patch(
                    "app.services.word_report.get_latest_complete_round_records",
                    return_value=records,
                ):
                    with patch.object(
                        word_report,
                        "REPORT_DIRECTORY",
                        Path(temp_directory),
                    ):
                        result = word_report.generate_round_report(
                            owner_email="learner@example.com",
                            thread_id=str(uuid4()),
                        )

            report_file = Path(temp_directory) / (
                result["open_url"].split("/")[-2]
                + "_"
                + result["round_id"]
                + ".docx"
            )
            self.assertTrue(report_file.is_file())
        self.assertTrue(result["download_url"].endswith("?target_count=10&download=true"))
        self.assertTrue(result["preview_url"].endswith("/preview?target_count=10"))

    def test_eight_question_round_generates_eight_question_report(self):
        records = make_records(count=8)
        thread_id = str(uuid4())
        fake_docx = types.ModuleType("docx")
        fake_docx.Document = FakeDocument

        with tempfile.TemporaryDirectory() as temp_directory:
            with patch.dict(sys.modules, {"docx": fake_docx}):
                with patch(
                    "app.services.word_report.get_latest_complete_round_records",
                    return_value=records,
                ) as read_records, patch.object(
                    word_report,
                    "REPORT_DIRECTORY",
                    Path(temp_directory),
                ):
                    report_card = word_report.generate_round_report(
                        owner_email="learner@example.com",
                        thread_id=thread_id,
                        target_count=8,
                    )
                    preview = word_report.get_round_report_preview(
                        owner_email="learner@example.com",
                        thread_id=thread_id,
                        round_id=report_card["round_id"],
                        target_count=8,
                    )

            self.assertEqual(preview["completed_count"], 8)
            self.assertEqual(preview["target_count"], 8)
            self.assertEqual(len(preview["question_details"]), 8)
            self.assertIn("完成题数：8/8", preview["review_text"])
            self.assertIn("target_count=8", report_card["preview_url"])
            self.assertIn("target_count=8", report_card["download_url"])
            self.assertEqual(read_records.call_count, 2)

    @unittest.skipIf(RealDocument is None, "python-docx is not installed")
    def test_generated_word_file_can_be_reopened(self):
        records = make_records()
        thread_id = str(uuid4())
        with tempfile.TemporaryDirectory() as temp_directory:
            with patch(
                "app.services.word_report.get_latest_complete_round_records",
                return_value=records,
            ):
                with patch.object(
                    word_report,
                    "REPORT_DIRECTORY",
                    Path(temp_directory),
                ):
                    result = word_report.generate_round_report(
                        owner_email="learner@example.com",
                        thread_id=thread_id,
                    )

            report_path = Path(temp_directory) / (
                thread_id + "_" + result["round_id"] + ".docx"
            )
            document = RealDocument(report_path)
            paragraph_text = "\n".join(
                paragraph.text for paragraph in document.paragraphs
            )
            self.assertIn("整体学习评价", paragraph_text)
            self.assertIn("针对性的改进建议", paragraph_text)

    def test_existing_report_file_is_reused(self):
        records = make_records()
        thread_id = str(uuid4())
        fake_docx = types.ModuleType("docx")
        fake_docx.Document = FakeDocument

        with tempfile.TemporaryDirectory() as temp_directory:
            with patch.dict(sys.modules, {"docx": fake_docx}):
                with patch(
                    "app.services.word_report.get_latest_complete_round_records",
                    return_value=records,
                ), patch.object(
                    word_report,
                    "REPORT_DIRECTORY",
                    Path(temp_directory),
                ):
                    first_card = word_report.generate_round_report(
                        owner_email="learner@example.com",
                        thread_id=thread_id,
                        target_count=10,
                    )
                    report_path = word_report.get_report_file_path(
                        thread_id,
                        first_card["round_id"],
                    )
                    self.assertTrue(report_path.is_file())

                    fake_docx.Document = lambda: self.fail(
                        "已有报告文件时不应重新生成 Word"
                    )
                    second_card = word_report.generate_round_report(
                        owner_email="learner@example.com",
                        thread_id=thread_id,
                        target_count=10,
                    )

        self.assertEqual(first_card, second_card)

    def test_report_download_requires_conversation_owner(self):
        with patch(
            "app.api.report_router.get_conversation",
            return_value=None,
        ), patch(
            "app.api.report_router.get_latest_complete_round_records",
        ) as read_records:
            with self.assertRaises(HTTPException) as error:
                open_or_download_report(
                    str(uuid4()),
                    str(uuid4()),
                    owner_email="other@example.com",
                )

        self.assertEqual(error.exception.status_code, 404)
        read_records.assert_not_called()

    def test_owned_complete_round_can_open_or_download_file(self):
        thread_id = str(uuid4())
        round_id = str(uuid4())
        with tempfile.TemporaryDirectory() as temp_directory:
            report_path = Path(temp_directory) / "report.docx"
            report_path.write_bytes(b"docx")
            with patch(
                "app.api.report_router.get_conversation",
                return_value={"thread_id": thread_id},
            ), patch(
                "app.api.report_router.get_latest_complete_round_records",
                return_value=make_records(count=8),
            ), patch(
                "app.api.report_router.get_report_file_path",
                return_value=report_path,
            ):
                response = open_or_download_report(
                    thread_id,
                    round_id,
                    download=True,
                    target_count=8,
                    owner_email="learner@example.com",
                )

        self.assertEqual(response.path, report_path)
        self.assertIn("attachment", response.headers["content-disposition"])

    def test_report_download_passes_dynamic_target_to_record_query(self):
        thread_id = str(uuid4())
        round_id = str(uuid4())
        with tempfile.TemporaryDirectory() as temp_directory:
            report_path = Path(temp_directory) / "report.docx"
            report_path.write_bytes(b"docx")
            with patch(
                "app.api.report_router.get_conversation",
                return_value={"thread_id": thread_id},
            ), patch(
                "app.api.report_router.get_latest_complete_round_records",
                return_value=make_records(count=8),
            ) as read_records, patch(
                "app.api.report_router.get_report_file_path",
                return_value=report_path,
            ):
                response = open_or_download_report(
                    thread_id,
                    round_id,
                    download=True,
                    target_count=8,
                    owner_email="learner@example.com",
                )

        self.assertEqual(response.path, report_path)
        read_records.assert_called_once_with(
            owner_email="learner@example.com",
            thread_id=thread_id,
            target_count=8,
            round_id=round_id,
        )


if __name__ == "__main__":
    unittest.main()
