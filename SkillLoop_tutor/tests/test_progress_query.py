import json
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.db.practice_record import get_recent_progress_records
from app.practice.graph.practice_graph import build_practice_graph
from app.practice.nodes.intent import intent_node
from app.practice.nodes.progress import _build_progress_data, progress_node


class FakeModel:
    def __init__(self, content="", error=None):
        self.content = content
        self.error = error
        self.messages = []

    def invoke(self, messages):
        self.messages.append(messages)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(content=self.content)


def make_progress_state(days=7, subject="", phase="idle"):
    return {
        "subject": subject,
        "last_user_input": "查看近期学习情况",
        "intent": "query_progress",
        "sub_intent": "none",
        "slots": {
            "subject": subject,
            "answer_text": "",
            "unsupported_feature": "none",
            "days": days,
        },
        "intent_notice": "",
        "phase": phase,
        "current_question": None,
        "hint_level": 0,
        "asked_question_ids": [],
        "answered_count": 0,
        "round_records": [],
        "round_end_reason": "",
        "reply": "",
        "progress_data": {},
        "owner_email": "learner@example.com",
        "progress_query_failed": False,
        "target_count": 10,
        "base_score": 0,
        "hint_deduction": 0,
        "final_score": 0,
        "evaluation_items": [],
        "evaluation_feedback": "",
    }


def make_record(
    subject,
    final_score,
    point_key,
    point_score,
    point_max_score,
    created_at,
):
    evaluation_items = [{
        "key": point_key,
        "score": point_score,
        "reason": "测试评分点",
    }]
    rubric = [{
        "key": point_key,
        "max_score": point_max_score,
    }]

    return {
        "question_id": 1,
        "subject": subject,
        "final_score": final_score,
        "max_score": 100,
        "evaluation_items": json.dumps(evaluation_items, ensure_ascii=False),
        "created_at": created_at,
        "rubric_json": json.dumps(rubric, ensure_ascii=False),
    }


def make_intent_state():
    state = make_progress_state()
    state["last_user_input"] = "查看近期学习情况"
    return state


class ProgressQueryTests(unittest.TestCase):
    def test_progress_data_summarizes_subject_daily_and_weak_points(self):
        start_time = datetime(2026, 1, 1, 12, 0, 0)
        end_time = start_time + timedelta(days=7)
        records = [
            make_record(
                "LangGraph", 60, "State 的作用", 15, 30,
                datetime(2026, 1, 7, 10, 0, 0),
            ),
            make_record(
                "LangGraph", 50, "State 的作用", 10, 30,
                datetime(2026, 1, 8, 9, 0, 0),
            ),
            make_record(
                "FastAPI", 90, "路由装饰器", 27, 30,
                datetime(2026, 1, 8, 10, 0, 0),
            ),
        ]

        progress_data = _build_progress_data(records, 7, end_time)

        summary = progress_data["summary"]
        self.assertEqual(summary["completed_attempts"], 3)
        self.assertEqual(summary["total_final_score"], 200)
        self.assertEqual(summary["total_max_score"], 300)
        self.assertEqual(summary["average_final_score"], 66.7)
        self.assertEqual(summary["score_rate"], 66.7)

        subject_stats = progress_data["subject_stats"]
        self.assertEqual(len(subject_stats), 2)
        self.assertEqual(subject_stats[0]["subject"], "LangGraph")
        self.assertEqual(subject_stats[0]["attempt_count"], 2)
        self.assertEqual(subject_stats[0]["average_final_score"], 55.0)
        self.assertEqual(subject_stats[0]["score_rate"], 55.0)

        daily_trend = progress_data["daily_trend"]
        self.assertEqual(len(daily_trend), 8)
        self.assertEqual(daily_trend[0]["date"], "2026-01-01")
        self.assertEqual(daily_trend[0]["attempt_count"], 0)
        self.assertIsNone(daily_trend[0]["average_final_score"])
        self.assertEqual(daily_trend[6]["attempt_count"], 1)
        self.assertEqual(daily_trend[7]["attempt_count"], 2)
        self.assertEqual(daily_trend[7]["total_final_score"], 140)

        weak_point = progress_data["weak_points"][0]
        self.assertEqual(weak_point["subject"], "LangGraph")
        self.assertEqual(weak_point["point"], "State 的作用")
        self.assertEqual(weak_point["attempt_count"], 2)
        self.assertEqual(weak_point["total_score"], 25)
        self.assertEqual(weak_point["total_max_score"], 60)
        self.assertEqual(weak_point["score_rate"], 41.7)
        self.assertIn("初步观察", weak_point["sample_note"])

    def test_progress_node_returns_structured_data_and_sends_it_to_qwen(self):
        end_time = datetime.now()
        start_time = end_time - timedelta(days=7)
        records = [
            make_record(
                "LangGraph", 80, "State 的作用", 24, 30,
                end_time - timedelta(hours=1),
            )
        ]
        fake_model = FakeModel("最近整体表现稳定。")

        with patch(
            "app.practice.nodes.progress._get_current_time",
            return_value=end_time,
        ):
            with patch(
                "app.practice.nodes.progress.get_recent_progress_records",
                return_value=records,
            ) as query_mock:
                with patch(
                    "app.practice.nodes.progress.create_qwen_model",
                    return_value=fake_model,
                ):
                    result = progress_node(make_progress_state())

        query_mock.assert_called_once_with(
            days=7,
            end_time=end_time,
            owner_email="learner@example.com",
        )
        self.assertEqual(result["reply"], "最近整体表现稳定。")
        progress_data = result["progress_data"]
        self.assertEqual(progress_data["time_range"]["start"], start_time.isoformat())
        self.assertEqual(progress_data["summary"]["completed_attempts"], 1)
        self.assertEqual(len(progress_data["daily_trend"]), 8)

        human_message = fake_model.messages[0][1][1]
        self.assertIn('"daily_trend"', human_message)
        self.assertIn('"weak_points"', human_message)
        self.assertIn('"score_rate": 80.0', human_message)

    def test_no_history_returns_empty_statistics_and_zero_filled_dates(self):
        fake_model = FakeModel("不应调用 Qwen")
        end_time = datetime.now()

        with patch(
            "app.practice.nodes.progress._get_current_time",
            return_value=end_time,
        ):
            with patch(
                "app.practice.nodes.progress.get_recent_progress_records",
                return_value=[],
            ):
                with patch(
                    "app.practice.nodes.progress.create_qwen_model",
                    return_value=fake_model,
                ):
                    result = progress_node(make_progress_state())

        self.assertIn("最近 7 天没有查到作答记录", result["reply"])
        self.assertEqual(result["progress_data"]["summary"]["completed_attempts"], 0)
        self.assertEqual(result["progress_data"]["subject_stats"], [])
        self.assertEqual(result["progress_data"]["weak_points"], [])
        self.assertEqual(len(result["progress_data"]["daily_trend"]), 8)
        self.assertEqual(fake_model.messages, [])

        for day_stat in result["progress_data"]["daily_trend"]:
            self.assertEqual(day_stat["attempt_count"], 0)
            self.assertIsNone(day_stat["score_rate"])

    def test_database_failure_returns_empty_statistics_without_qwen(self):
        end_time = datetime.now()
        fake_model = FakeModel("不应调用 Qwen")

        with patch(
            "app.practice.nodes.progress._get_current_time",
            return_value=end_time,
        ):
            with patch(
                "app.practice.nodes.progress.get_recent_progress_records",
                side_effect=RuntimeError("database unavailable"),
            ):
                with patch(
                    "app.practice.nodes.progress.create_qwen_model",
                    return_value=fake_model,
                ):
                    result = progress_node(make_progress_state())

        self.assertIn("近期学习记录查询失败", result["reply"])
        self.assertEqual(result["progress_data"]["summary"]["completed_attempts"], 0)
        self.assertEqual(len(result["progress_data"]["daily_trend"]), 8)
        self.assertTrue(result["progress_query_failed"])
        self.assertEqual(fake_model.messages, [])

    def test_days_and_subject_filter_are_applied(self):
        end_time = datetime.now()
        records = [
            make_record(
                "LangGraph", 70, "State 的作用", 21, 30,
                end_time - timedelta(hours=2),
            ),
            make_record(
                "FastAPI", 90, "路由装饰器", 27, 30,
                end_time - timedelta(hours=1),
            ),
        ]

        with patch(
            "app.practice.nodes.progress._get_current_time",
            return_value=end_time,
        ):
            with patch(
                "app.practice.nodes.progress.get_recent_progress_records",
                return_value=records,
            ) as query_mock:
                with patch(
                    "app.practice.nodes.progress.create_qwen_model",
                    return_value=FakeModel("LangGraph 表现不错。"),
                ):
                    result = progress_node(
                        make_progress_state(days=30, subject="LangGraph")
                    )

        query_mock.assert_called_once_with(
            days=30,
            end_time=end_time,
            owner_email="learner@example.com",
        )
        self.assertEqual(result["progress_data"]["summary"]["completed_attempts"], 1)
        self.assertEqual(
            result["progress_data"]["subject_stats"][0]["subject"],
            "LangGraph",
        )
        self.assertEqual(result["progress_data"]["time_range"]["days"], 30)

    def test_qwen_failure_keeps_statistics_and_does_not_mutate_input_state(self):
        end_time = datetime.now()
        records = [
            make_record(
                "LangGraph", 60, "State 的作用", 15, 30,
                end_time - timedelta(hours=1),
            )
        ]
        state = make_progress_state(phase="awaiting_answer")
        state["current_question"] = {"id": 12, "question_text": "当前题目"}
        state["answered_count"] = 2
        state["round_records"] = [{"question_id": 11, "final_score": 70}]
        state_before = state.copy()

        with patch(
            "app.practice.nodes.progress._get_current_time",
            return_value=end_time,
        ):
            with patch(
                "app.practice.nodes.progress.get_recent_progress_records",
                return_value=records,
            ):
                with patch(
                    "app.practice.nodes.progress.create_qwen_model",
                    return_value=FakeModel(error=RuntimeError("Qwen failed")),
                ):
                    result = progress_node(state)

        self.assertIn("完成作答 1 次", result["reply"])
        self.assertIn("平均最终分 60.0/100", result["reply"])
        self.assertEqual(result["progress_data"]["summary"]["completed_attempts"], 1)
        self.assertEqual(state, state_before)

    def test_graph_progress_query_preserves_training_state(self):
        state = make_progress_state(phase="awaiting_answer")
        state["last_user_input"] = "我最近一周学得怎么样？"
        state["current_question"] = {
            "id": 12,
            "question_text": "当前保留的题目",
        }
        state["hint_level"] = 2
        state["asked_question_ids"] = [10, 12]
        state["answered_count"] = 1
        state["round_records"] = [{"question_id": 10, "final_score": 70}]
        record = make_record(
            "LangGraph", 70, "State 的作用", 21, 30,
            datetime.now() - timedelta(hours=1),
        )

        intent_update = {
            "intent": "query_progress",
            "sub_intent": "none",
            "slots": {
                "subject": "",
                "answer_text": "",
                "unsupported_feature": "none",
                "days": 7,
            },
            "intent_notice": "",
        }

        with patch(
            "app.practice.graph.practice_graph.intent_node",
            return_value=intent_update,
        ):
            with patch(
                "app.practice.nodes.progress.get_recent_progress_records",
                return_value=[record],
            ):
                with patch(
                    "app.practice.nodes.progress.create_qwen_model",
                    return_value=FakeModel("最近完成 1 次作答。"),
                ):
                    graph = build_practice_graph()
                    result = graph.invoke(
                        state,
                        config={"configurable": {"thread_id": "progress-active-round"}},
                    )

        self.assertEqual(result["phase"], "awaiting_answer")
        self.assertEqual(result["current_question"], state["current_question"])
        self.assertEqual(result["hint_level"], 2)
        self.assertEqual(result["asked_question_ids"], [10, 12])
        self.assertEqual(result["answered_count"], 1)
        self.assertEqual(result["round_records"], state["round_records"])
        self.assertEqual(result["progress_data"]["summary"]["completed_attempts"], 1)

    def test_intent_extracts_progress_days_and_subject(self):
        model_output = {
            "intent": "query_progress",
            "sub_intent": "none",
            "slots": {
                "subject": "LangGraph",
                "answer_text": "",
                "unsupported_feature": "none",
                "days": 30,
            },
            "intent_notice": "",
            "phase": "idle",
            "answered_count": 999,
        }
        fake_model = FakeModel(json.dumps(model_output, ensure_ascii=False))

        with patch(
            "app.practice.nodes.intent.create_qwen_model",
            return_value=fake_model,
        ):
            result = intent_node(make_intent_state())

        self.assertEqual(result["intent"], "query_progress")
        self.assertEqual(result["slots"]["days"], 30)
        self.assertEqual(result["slots"]["subject"], "LangGraph")
        self.assertNotIn("phase", result)
        self.assertNotIn("answered_count", result)

    def test_intent_defaults_missing_days_to_seven(self):
        model_output = {
            "intent": "query_progress",
            "sub_intent": "none",
            "slots": {
                "subject": "",
                "answer_text": "",
                "unsupported_feature": "none",
            },
            "intent_notice": "",
        }
        fake_model = FakeModel(json.dumps(model_output, ensure_ascii=False))

        with patch(
            "app.practice.nodes.intent.create_qwen_model",
            return_value=fake_model,
        ):
            result = intent_node(make_intent_state())

        self.assertEqual(result["slots"]["days"], 7)

    def test_intent_accepts_only_three_seven_or_thirty_days(self):
        for requested_days, expected_days in [(3, 3), (7, 7), (30, 30), (5, 7)]:
            model_output = {
                "intent": "query_progress",
                "sub_intent": "none",
                "slots": {
                    "subject": "",
                    "answer_text": "",
                    "unsupported_feature": "none",
                    "days": requested_days,
                },
                "intent_notice": "",
            }
            fake_model = FakeModel(json.dumps(model_output, ensure_ascii=False))

            with patch(
                "app.practice.nodes.intent.create_qwen_model",
                return_value=fake_model,
            ):
                result = intent_node(make_intent_state())

            self.assertEqual(result["slots"]["days"], expected_days)

    def test_progress_database_query_filters_by_authenticated_email(self):
        end_time = datetime(2026, 11, 5, 12, 0, 0)
        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchall.return_value = []

        with patch(
            "app.db.practice_record.get_db_connection",
            return_value=connection,
        ):
            get_recent_progress_records(
                days=3,
                end_time=end_time,
                owner_email="learner@example.com",
            )

        query_sql, query_params = cursor.execute.call_args.args
        self.assertIn("conversations.owner_email = %s", query_sql)
        self.assertNotIn("practice_record.user_id = %s", query_sql)
        self.assertEqual(query_params[0], "learner@example.com")
        self.assertEqual(query_params[1], end_time - timedelta(days=3))
        self.assertEqual(query_params[2], end_time)
        connection.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
