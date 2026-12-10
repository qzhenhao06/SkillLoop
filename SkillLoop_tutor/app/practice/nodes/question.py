import random

from app.db.question_bank import get_question_candidates, get_random_question
from app.practice.nodes.progress import (
    MIN_WEAKNESS_SAMPLE_COUNT,
    get_recent_weak_points,
)
from app.practice.state.practice_state import PracticeState


def _select_adaptive_question(
    candidates: list[dict],
    weak_points: list[dict],
) -> dict | None:
    """优先选择匹配更多薄弱评分点且平均得分率更低的题目。"""

    if not candidates:
        return None

    best_questions = []
    best_match_count = 0
    best_average_rate = 101.0

    for question in candidates:
        question_subject = str(question.get("subject", "")).lower()
        rubric = question.get("rubric_json", [])
        matched_weak_points = []

        for weak_point in weak_points:
            attempt_count = weak_point.get("attempt_count", 0)
            if attempt_count < MIN_WEAKNESS_SAMPLE_COUNT:
                continue

            weak_subject = str(weak_point.get("subject", "")).lower()
            if weak_subject != question_subject:
                continue

            point_key = weak_point.get("point")
            if not isinstance(point_key, str):
                continue

            for rubric_item in rubric:
                if not isinstance(rubric_item, dict):
                    continue

                if rubric_item.get("key") == point_key:
                    matched_weak_points.append(weak_point)
                    break

        match_count = len(matched_weak_points)
        if match_count == 0:
            continue

        total_score_rate = 0
        for weak_point in matched_weak_points:
            total_score_rate += float(weak_point.get("score_rate", 100))

        average_score_rate = total_score_rate / match_count

        if match_count > best_match_count:
            best_questions = [question]
            best_match_count = match_count
            best_average_rate = average_score_rate
        elif match_count == best_match_count:
            if average_score_rate < best_average_rate:
                best_questions = [question]
                best_average_rate = average_score_rate
            elif average_score_rate == best_average_rate:
                best_questions.append(question)

    if best_questions:
        return random.choice(best_questions)

    # 没有候选题命中可靠薄弱点时，在可用题目中随机选题。
    return random.choice(candidates)


def question_node(state: PracticeState) -> dict:
    """结合近期薄弱点选择题目，并更新训练状态。"""

    subject = state["subject"]
    asked_question_ids = state["asked_question_ids"]

    # 薄弱点查询失败或数据不足时，继续使用原来的随机抽题函数。
    try:
        weak_points = get_recent_weak_points(
            subject_filter=subject,
            days=7,
        )
    except Exception:
        weak_points = []

    reliable_weak_points = []
    for weak_point in weak_points:
        attempt_count = weak_point.get("attempt_count", 0)

        if attempt_count >= MIN_WEAKNESS_SAMPLE_COUNT:
            reliable_weak_points.append(weak_point)

    if reliable_weak_points:
        candidates = get_question_candidates(
            subject=subject,
            exclude_ids=asked_question_ids,
        )
        question = _select_adaptive_question(candidates, reliable_weak_points)
    else:
        question = get_random_question(
            subject=subject,
            exclude_ids=asked_question_ids,
        )

    # 保存上一题的评价，避免新题覆盖评分反馈
    previous_feedback = state["evaluation_feedback"]

    if question is None:
        reply = "题库中暂时没有更多题目。"

        if previous_feedback:
            reply = previous_feedback + "\n\n" + reply

        return {
            "phase": "round_finished",
            "round_end_reason": "question_bank_empty",
            "current_question": None,
            "reply": reply,
        }

    # 复制已出题 ID 列表，再记录刚取出的题目 ID
    updated_asked_question_ids = asked_question_ids.copy()
    updated_asked_question_ids.append(question["id"])

    # 有上一题评价时，同时展示评价和新题
    if previous_feedback:
        reply = previous_feedback + "\n\n下一题：\n"
        reply += question["question_text"]
    else:
        reply = question["question_text"]

    return {
        "phase": "awaiting_answer",
        "round_end_reason": "",
        "current_question": question,
        "hint_level": 0,
        "asked_question_ids": updated_asked_question_ids,
        "reply": reply,
    }
