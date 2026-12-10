"""根据题目评分点评价用户答案。"""

import json
from uuid import uuid4
from typing import Optional

from langchain_core.runnables import RunnableConfig

from app.db.practice_record import save_practice_record
from app.prompts.prompt_loader import load_prompt
from app.practice.nodes.intent import create_qwen_model
from app.practice.state.practice_state import PracticeState


# 读取评分提示词
EVALUATE_PROMPT_DATA = load_prompt("evaluate.yaml")

# 用换行符连接所有评分规则
rules_text = "\n".join(EVALUATE_PROMPT_DATA["rule"])

# 用多行字符串组成完整提示词
EVALUATE_PROMPT = f"""【角色】
{EVALUATE_PROMPT_DATA["role"]}

【任务】
{EVALUATE_PROMPT_DATA["task"]}

【规则】
{rules_text}

【输出格式】
{EVALUATE_PROMPT_DATA["output"]}

【示例】
{EVALUATE_PROMPT_DATA["example"]}
"""


def _prepare_human_message(current_question: dict, user_answer: str) -> str:
    """把题目、参考答案、评分点和用户答案整理成评分消息。
    负责把评分所需的信息交给大模型。
    """

    question_text = current_question["question_text"]
    reference_answer = current_question["reference_answer"]
    # rubric 是题目的评分标准，里面包含不同的评分点和对应满分
    rubric = current_question["rubric_json"]
    # 将 Python 列表、字典转换成 JSON 字符串，方便放入模型提示消息。
    rubric_text = json.dumps(rubric, ensure_ascii=False)

    human_message = f"题目：{question_text}\n"
    human_message += f"参考答案：{reference_answer}\n"
    human_message += f"评分点：{rubric_text}\n"
    human_message += f"用户答案：{user_answer}"

    return human_message


def _call_model_and_parse(human_message: str) -> tuple[Optional[dict], str]:
    """调用 Qwen 并把模型返回的 JSON 文本转换成字典。"""

    try:
        model = create_qwen_model(temperature=0.0)
        response = model.invoke(
            [
                ("system", EVALUATE_PROMPT),
                ("human", human_message),
            ]
        )
    except Exception:
        error_message = "评分模型暂时失败，本题没有计入进度，请重新提交答案。"
        return None, error_message

    try:
        content = response.content.replace("```json", "")
        content = content.replace("```", "")
        content = content.strip()
        evaluation = json.loads(content)
    except Exception:
        error_message = "评分结果格式无效，本题没有计入进度，请重新提交答案。"
        return None, error_message

    if not isinstance(evaluation, dict):
        error_message = "评分结果格式无效，本题没有计入进度，请重新提交答案。"
        return None, error_message

    return evaluation, ""


def _calculate_score(rubric: list[dict], evaluation: dict) -> Optional[dict]:
    """检查评分结构和分数范围，并计算本题得分。"""

    evaluation_items = evaluation.get("items")
    evaluation_feedback = evaluation.get("feedback")

    if not isinstance(rubric, list) or not isinstance(evaluation_items, list):
        return None

    #假设 rubric 有3个评分点，但 Qwen 只返回2个。直接判定结果无效。（防止模型返回的评分名称与题库标准不一致）
    if len(evaluation_items) != len(rubric):
        return None

    if not isinstance(evaluation_feedback, str) or not evaluation_feedback.strip():
        return None

    # 模型返回的评分项应当是字典，后面才能按 key 和 score 读取
    for evaluation_item in evaluation_items:
        if not isinstance(evaluation_item, dict):
            return None

    base_score = 0
    max_score = 0

    for index in range(len(rubric)):
        rubric_item = rubric[index]
        evaluation_item = evaluation_items[index]

        if not isinstance(rubric_item, dict):
            return None

        max_item_score = rubric_item.get("max_score")
        item_score = evaluation_item.get("score")

        # 验证评分点是否对应
        if evaluation_item.get("key") != rubric_item.get("key"):
            return None

        if type(max_item_score) is not int or type(item_score) is not int:
            return None

        #验证分数范围
        if max_item_score < 0 or item_score < 0 or item_score > max_item_score:
            return None

        base_score += item_score
        max_score += max_item_score

    # 题库评分点必须合计为 100 分。
    if max_score != 100:
        return None

    score_result = {
        "base_score": base_score,
        "max_score": max_score,
        "evaluation_items": evaluation_items,
        "evaluation_feedback": evaluation_feedback,
    }
    return score_result

    ### Qwen提供每个评分点的语义判断，Python 负责校验和累加，避免模型直接决定整个业务最终分数。

def _calculate_hint_deduction(hint_level: int) -> Optional[int]:
    """按本题使用过的最高提示级别计算一次扣分。
    根据提示等级计算扣分
    """

    if type(hint_level) is not int:
        return None

    if hint_level == 0:
        return 0
    elif hint_level == 1:
        return 5
    elif hint_level == 2:
        return 10
    elif hint_level == 3:
        return 15

    return None


def evaluate_node(state: PracticeState, config: Optional[RunnableConfig] = None) -> dict:
    """评分、保存单题记录，并在保存成功后更新本轮 State。"""

    # 读取当前题目和用户答案
    current_question = state["current_question"]
    user_answer = state["last_user_input"]

    if current_question is None:
        return {
            "phase": "awaiting_answer",
            "reply": "当前没有待评分的题目，请先获取题目。",
        }

    # 准备评分消息，再调用 Qwen 并解析 JSON
    human_message = _prepare_human_message(current_question, user_answer)
    evaluation, error_message = _call_model_and_parse(human_message)

    if evaluation is None:
        return {
            "phase": "awaiting_answer",
            "reply": error_message,
        }

    # 根据题库评分点计算分数
    rubric = current_question["rubric_json"]
    score_result = _calculate_score(rubric, evaluation)

    if score_result is None:
        return {
            "phase": "awaiting_answer",
            "reply": "评分结果无效或评分点满分合计不是 100，本题没有计入进度，请重新提交答案。",
        }

    base_score = score_result["base_score"]
    max_score = score_result["max_score"]
    evaluation_items = score_result["evaluation_items"]
    evaluation_feedback = score_result["evaluation_feedback"]

    # 只根据提示最高等级扣一次分，不按提示请求次数累计。
    hint_level = state.get("hint_level", 0)
    hint_deduction = _calculate_hint_deduction(hint_level)

    if hint_deduction is None:
        return {
            "phase": "awaiting_answer",
            "reply": "提示等级无效，本题没有计入进度，请重新提交答案。",
        }

    final_score = max(0, base_score - hint_deduction)

    # Graph 需要提供 thread_id，MySQL 才能保存本题记录
    if config is None:
        return {
            "phase": "awaiting_answer",
            "reply": "本次训练缺少会话信息，评分结果没有保存，也没有计入进度。",
        }

    configurable = config.get("configurable", {})
    thread_id = configurable.get("thread_id")

    if not thread_id:
        return {
            "phase": "awaiting_answer",
            "reply": "本次训练缺少会话编号，评分结果没有保存，也没有计入进度。",
        }

    # 新版 State 在开始训练时已有轮次编号；兼容已开始的旧会话。
    round_id = state.get("round_id", "")
    if not round_id:
        round_id = str(uuid4())

    # 数据库保存失败时不更新答题数和本轮摘要
    try:
        save_practice_record(
            thread_id=thread_id,
            round_id=round_id,
            question=current_question,
            user_answer=user_answer,
            base_score=base_score,
            max_score=max_score,
            hint_level=hint_level,
            hint_deduction=hint_deduction,
            final_score=final_score,
            evaluation_items=evaluation_items,
            evaluation_feedback=evaluation_feedback,
        )
    except Exception:
        return {
            "phase": "awaiting_answer",
            "reply": "本题保存失败，没有计入本轮进度，请稍后重新提交答案。",
        }

    # 保存成功后，复制并追加本轮答题摘要（把当前题的评分你摘要加入本轮训练记录中）
    #（保存的是本轮训练摘要，供 Review 等流程使用）
    round_records = state.get("round_records", [])
    updated_round_records = round_records.copy()
    current_record = {
        "question_id": current_question["id"],
        "subject": current_question["subject"],
        "base_score": base_score,
        "max_score": max_score,
        "hint_level": hint_level,
        "hint_deduction": hint_deduction,
        "final_score": final_score,
        "evaluation_feedback": evaluation_feedback,
    }
    updated_round_records.append(current_record)

    answered_count = state["answered_count"] + 1
    phase = "awaiting_next"
    round_end_reason = ""

    if answered_count >= state["target_count"]:
        round_end_reason = "target_count"

    reply = (
        f"基础得分：{base_score}/100 分；提示扣分：{hint_deduction} 分；"
        f"最终得分：{final_score}/100 分。\n{evaluation_feedback}"
    )

    return {
        "base_score": base_score,
        "hint_deduction": hint_deduction,
        "final_score": final_score,
        "evaluation_items": evaluation_items,
        "evaluation_feedback": evaluation_feedback,
        "answered_count": answered_count,
        "round_id": round_id,
        "round_records": updated_round_records,
        "round_end_reason": round_end_reason,
        "phase": phase,
        "reply": reply,
    }


if __name__ == "__main__":
    print("请从 practice_graph.py 运行评分流程，Graph 会提供 thread_id 并保存答题记录。")
