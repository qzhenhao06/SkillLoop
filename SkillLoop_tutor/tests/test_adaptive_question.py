import json
import unittest
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

from app.db.question_bank import get_question_candidates, get_random_question
from app.practice.nodes.evaluate import _calculate_score
from app.practice.nodes.progress import get_recent_weak_points
from app.practice.nodes.question import question_node


def make_question(question_id: int, *point_keys: str) -> dict:
    rubric = []
    for point_key in point_keys:
        rubric.append({"key": point_key, "max_score": 100})

    return {
        "id": question_id,
        "subject": "LangGraph",
        "difficulty": "A",
        "question_text": f"测试题 {question_id}",
        "reference_answer": "参考答案",
        "rubric_json": rubric,
    }


def make_state(asked_question_ids=None) -> dict:
    if asked_question_ids is None:
        asked_question_ids = []

    return {
        "subject": "LangGraph",
        "asked_question_ids": asked_question_ids,
        "evaluation_feedback": "",
    }


def make_weak_point(point_key, score_rate, attempt_count=3):
    return {
        "subject": "LangGraph",
        "point": point_key,
        "attempt_count": attempt_count,
        "score_rate": score_rate,
    }


class CandidateQueryTests(unittest.TestCase):
    def test_candidate_query_filters_subject_and_parses_rubric(self):
        connection = MagicMock()
        cursor_context = connection.cursor.return_value
        cursor = cursor_context.__enter__.return_value
        question = make_question(8, "State 作用")
        question["rubric_json"] = json.dumps(question["rubric_json"])
        cursor.fetchall.return_value = [question]

        with patch(
            "app.db.question_bank.get_db_connection",
            return_value=connection,
        ):
            result = get_question_candidates(
                subject="LangGraph",
                exclude_ids=[3, 5],
            )

        sql_text, sql_params = cursor.execute.call_args.args
        select_text = sql_text.split("FROM question_bank", 1)[0]
        column_text = select_text.split("SELECT", 1)[1]
        selected_columns = []

        for column in column_text.split(","):
            selected_columns.append(column.strip())

        self.assertEqual(selected_columns, [
            "id",
            "question_key",
            "subject",
            "difficulty",
            "question_type",
            "question_text",
            "reference_answer",
            "rubric_json",
            "source",
        ])
        self.assertIn("AND subject = %s", sql_text)
        self.assertIn("AND id NOT IN (%s, %s)", sql_text)
        self.assertNotIn("LangGraph", sql_text)
        self.assertEqual(sql_params, ("LangGraph", 3, 5))
        self.assertEqual(
            result[0]["rubric_json"],
            [{"key": "State 作用", "max_score": 100}],
        )
        connection.close.assert_called_once()

    def test_candidate_query_skips_questions_that_cannot_be_scored(self):
        valid_question = make_question(1, "State 作用")

        missing_text = make_question(2, "State 作用")
        missing_text["question_text"] = "  "

        missing_answer = make_question(3, "State 作用")
        missing_answer["reference_answer"] = ""

        invalid_rubric = make_question(4, "State 作用")
        invalid_rubric["rubric_json"] = [{"key": "State 作用", "max_score": 90}]

        malformed_rubric = make_question(5, "State 作用")
        malformed_rubric["rubric_json"] = "not-json"

        connection = MagicMock()
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.fetchall.return_value = [
            valid_question,
            missing_text,
            missing_answer,
            invalid_rubric,
            malformed_rubric,
        ]

        with patch(
            "app.db.question_bank.get_db_connection",
            return_value=connection,
        ):
            result = get_question_candidates(subject="LangGraph")

        self.assertEqual([question["id"] for question in result], [1])

    def test_random_question_selects_valid_candidate(self):
        question = make_question(8, "State 作用")

        with patch(
            "app.db.question_bank.get_question_candidates",
            return_value=[question],
        ) as candidates_mock, patch(
            "app.db.question_bank.random.choice",
            return_value=question,
        ) as choice_mock:
            result = get_random_question(
                subject="LangGraph",
                exclude_ids=[3, 5],
            )

        candidates_mock.assert_called_once_with(
            subject="LangGraph",
            exclude_ids=[3, 5],
        )
        choice_mock.assert_called_once_with([question])
        self.assertEqual(result["id"], 8)

    def test_all_langgraph_rubrics_can_be_accepted_by_evaluate(self):
        questions = [
            make_question(1, "State 作用"),
            make_question(2, "Node 作用"),
        ]

        for question in questions:
            rubric = question["rubric_json"]
            evaluation_items = []

            for rubric_item in rubric:
                evaluation_items.append({
                    "key": rubric_item["key"],
                    "score": rubric_item["max_score"],
                    "reason": "测试评分点",
                })

            evaluation = {
                "items": evaluation_items,
                "feedback": "测试反馈",
            }
            result = _calculate_score(rubric, evaluation)

            self.assertIsNotNone(result)
            self.assertEqual(result["max_score"], 100)


class WeakPointReuseTests(unittest.TestCase):
    def test_recent_weak_points_reuses_progress_calculation_and_subject_filter(self):
        now = datetime.now()
        records = []

        for score in [10, 20, 30]:
            records.append({
                "subject": "LangGraph",
                "final_score": score,
                "max_score": 100,
                "created_at": now - timedelta(hours=1),
                "evaluation_items": json.dumps([{
                    "key": "State 作用",
                    "score": score,
                    "reason": "测试反馈",
                }], ensure_ascii=False),
                "rubric_json": json.dumps(
                    [{"key": "State 作用", "max_score": 100}],
                    ensure_ascii=False,
                ),
            })

        records.append({
            "subject": "FastAPI",
            "final_score": 20,
            "max_score": 100,
            "created_at": now - timedelta(hours=1),
            "evaluation_items": json.dumps([{
                "key": "State 作用",
                "score": 20,
                "reason": "其他主题样例",
            }], ensure_ascii=False),
            "rubric_json": json.dumps(
                [{"key": "State 作用", "max_score": 100}],
                ensure_ascii=False,
            ),
        })

        with patch(
            "app.practice.nodes.progress._build_progress_data",
            side_effect=AssertionError("weak-point lookup should not build full statistics"),
        ), patch(
            "app.practice.nodes.progress.get_recent_progress_records",
            return_value=records,
        ) as query_mock:

            weak_points = get_recent_weak_points(
                subject_filter="langgraph",
                days=7,
            )

        query_mock.assert_called_once()
        self.assertEqual(len(weak_points), 1)
        self.assertEqual(weak_points[0]["subject"], "LangGraph")
        self.assertEqual(weak_points[0]["point"], "State 作用")
        self.assertEqual(weak_points[0]["attempt_count"], 3)
        self.assertEqual(weak_points[0]["score_rate"], 20.0)


class AdaptiveQuestionTests(unittest.TestCase):
    def test_one_weak_point_selects_related_question(self):
        unrelated = make_question(1, "Node 作用")
        related = make_question(2, "State 作用")
        weak_points = [make_weak_point("State 作用", 20)]

        with patch(
            "app.practice.nodes.question.get_recent_weak_points",
            return_value=weak_points,
        ), patch(
            "app.practice.nodes.question.get_question_candidates",
            return_value=[unrelated, related],
        ):
            result = question_node(make_state())

        self.assertEqual(result["current_question"]["id"], 2)

    def test_more_matching_weak_points_outrank_one_lower_rate_match(self):
        two_matches = make_question(1, "State 作用", "Node 作用")
        one_match = make_question(2, "Edge 作用")
        weak_points = [
            make_weak_point("State 作用", 40),
            make_weak_point("Node 作用", 50),
            make_weak_point("Edge 作用", 5),
        ]

        with patch(
            "app.practice.nodes.question.get_recent_weak_points",
            return_value=weak_points,
        ), patch(
            "app.practice.nodes.question.get_question_candidates",
            return_value=[one_match, two_matches],
        ):
            result = question_node(make_state())

        self.assertEqual(result["current_question"]["id"], 1)

    def test_equal_priority_candidates_are_chosen_randomly(self):
        first = make_question(1, "State 作用")
        second = make_question(2, "State 作用")
        weak_points = [make_weak_point("State 作用", 20)]

        with patch(
            "app.practice.nodes.question.get_recent_weak_points",
            return_value=weak_points,
        ), patch(
            "app.practice.nodes.question.get_question_candidates",
            return_value=[first, second],
        ), patch(
            "app.practice.nodes.question.random.choice",
            return_value=second,
        ) as random_choice:
            result = question_node(make_state())

        self.assertEqual(result["current_question"]["id"], 2)
        random_choice.assert_called_once_with([first, second])

    def test_no_history_uses_original_random_question_function(self):
        question = make_question(8, "State 作用")
        state = make_state([5])

        with patch(
            "app.practice.nodes.question.get_recent_weak_points",
            return_value=[],
        ), patch(
            "app.practice.nodes.question.get_question_candidates",
        ) as candidate_mock, patch(
            "app.practice.nodes.question.get_random_question",
            return_value=question,
        ) as random_question_mock:
            result = question_node(state)

        random_question_mock.assert_called_once_with(
            subject="LangGraph",
            exclude_ids=[5],
        )
        candidate_mock.assert_not_called()
        self.assertEqual(result["asked_question_ids"], [5, 8])

    def test_small_sample_does_not_trigger_adaptive_query(self):
        question = make_question(8, "State 作用")
        weak_points = [make_weak_point("State 作用", 1, attempt_count=2)]

        with patch(
            "app.practice.nodes.question.get_recent_weak_points",
            return_value=weak_points,
        ), patch(
            "app.practice.nodes.question.get_question_candidates",
        ) as candidate_mock, patch(
            "app.practice.nodes.question.get_random_question",
            return_value=question,
        ) as random_question_mock:
            result = question_node(make_state())

        candidate_mock.assert_not_called()
        random_question_mock.assert_called_once()
        self.assertEqual(result["current_question"]["id"], 8)

    def test_no_candidate_match_uses_random_candidate(self):
        unrelated = make_question(8, "Node 作用")
        weak_points = [make_weak_point("State 作用", 20)]

        with patch(
            "app.practice.nodes.question.get_recent_weak_points",
            return_value=weak_points,
        ), patch(
            "app.practice.nodes.question.get_question_candidates",
            return_value=[unrelated],
        ), patch(
            "app.practice.nodes.question.random.choice",
            return_value=unrelated,
        ):
            result = question_node(make_state())

        self.assertEqual(result["current_question"]["id"], 8)

    def test_all_candidates_excluded_uses_question_bank_empty_result(self):
        weak_points = [make_weak_point("State 作用", 20)]

        with patch(
            "app.practice.nodes.question.get_recent_weak_points",
            return_value=weak_points,
        ), patch(
            "app.practice.nodes.question.get_question_candidates",
            return_value=[],
        ) as candidate_mock:
            result = question_node(make_state([1, 2, 3]))

        candidate_mock.assert_called_once_with(
            subject="LangGraph",
            exclude_ids=[1, 2, 3],
        )
        self.assertIsNone(result["current_question"])
        self.assertEqual(result["phase"], "round_finished")
        self.assertEqual(result["round_end_reason"], "question_bank_empty")

    def test_adaptive_question_is_appended_to_asked_ids(self):
        question = make_question(8, "State 作用")
        weak_points = [make_weak_point("State 作用", 20)]
        state = make_state([5])

        with patch(
            "app.practice.nodes.question.get_recent_weak_points",
            return_value=weak_points,
        ), patch(
            "app.practice.nodes.question.get_question_candidates",
            return_value=[question],
        ) as candidate_mock:
            result = question_node(state)

        candidate_mock.assert_called_once_with(
            subject="LangGraph",
            exclude_ids=[5],
        )
        self.assertEqual(result["asked_question_ids"], [5, 8])

    def test_weak_point_query_failure_falls_back_to_random(self):
        question = make_question(8, "State 作用")

        with patch(
            "app.practice.nodes.question.get_recent_weak_points",
            side_effect=RuntimeError("progress query unavailable"),
        ), patch(
            "app.practice.nodes.question.get_random_question",
            return_value=question,
        ) as random_question_mock:
            result = question_node(make_state())

        random_question_mock.assert_called_once()
        self.assertEqual(result["current_question"]["id"], 8)


if __name__ == "__main__":
    unittest.main()
