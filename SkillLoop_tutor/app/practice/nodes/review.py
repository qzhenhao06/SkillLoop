from app.practice.state.practice_state import PracticeState


def review_node(state: PracticeState) -> dict:
    """汇总本轮最终分、基础分、提示扣分和完成题数。"""

    round_records = state.get("round_records", [])
    completed_count = len(round_records)
    total_final_score = 0
    total_base_score = 0
    total_hint_deduction = 0
    total_max_score = 0

    for record in round_records:
        total_final_score += record["final_score"]
        total_base_score += record["base_score"]
        total_hint_deduction += record["hint_deduction"]
        total_max_score += record["max_score"]

    if total_max_score > 0:
        score_rate = total_final_score * 100 / total_max_score
    else:
        score_rate = 0

    if completed_count > 0:
        average_score = total_final_score / completed_count
    else:
        average_score = 0

    round_end_reason = state.get("round_end_reason", "")
    if round_end_reason == "target_count":
        end_message = "已达到本轮计划题数"
    elif round_end_reason == "question_bank_empty":
        end_message = "题库没有更多未做题目，本轮提前结束"
    else:
        end_message = "本轮训练已结束"

    subject = state.get("subject", "")
    target_count = state.get("target_count", 0)

    review_text = f"本轮复盘：{subject}\n"
    review_text += f"结束情况：{end_message}\n"
    review_text += f"完成题数：{completed_count}/{target_count}\n"
    review_text += f"最终总分：{total_final_score}/{total_max_score}\n"
    review_text += f"平均得分：{average_score:.1f}/100\n"
    review_text += f"基础总分：{total_base_score}/{total_max_score}\n"
    review_text += f"提示总扣分：{total_hint_deduction}\n"
    review_text += f"得分率：{score_rate:.1f}%"

    # 保留最后一次评分反馈或题库不足提示
    previous_reply = state.get("reply", "")
    if previous_reply:
        reply = previous_reply + "\n\n" + review_text
    else:
        reply = review_text

    return {"phase": "round_finished", "reply": reply}
