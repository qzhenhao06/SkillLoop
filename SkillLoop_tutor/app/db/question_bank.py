import json
import random

from app.db.mysql import get_db_connection


def _prepare_training_question(question: dict) -> dict | None:
    """解析评分标准，并跳过无法正常出题或评分的题目。"""

    question_text = question.get("question_text")
    reference_answer = question.get("reference_answer")

    if not isinstance(question_text, str) or not question_text.strip():
        return None

    if not isinstance(reference_answer, str) or not reference_answer.strip():
        return None

    rubric = question.get("rubric_json")

    if isinstance(rubric, str):
        try:
            rubric = json.loads(rubric)
        except json.JSONDecodeError:
            return None

    if not isinstance(rubric, list) or not rubric:
        return None

    rubric_total = 0

    for rubric_item in rubric:
        if not isinstance(rubric_item, dict):
            return None

        point_key = rubric_item.get("key")
        max_score = rubric_item.get("max_score")

        if not isinstance(point_key, str) or not point_key.strip():
            return None

        if type(max_score) is not int or max_score < 0:
            return None

        rubric_total += max_score

    # Evaluate 要求每题评分点的满分合计为 100 分。
    if rubric_total != 100:
        return None

    question["rubric_json"] = rubric
    return question


def get_random_question(subject: str | None = None, exclude_ids: list[int] | None = None):
    """从可正常评分的候选题中随机获取一道题。"""

    candidates = get_question_candidates(
        subject=subject,
        exclude_ids=exclude_ids,
    )

    if not candidates:
        return None

    return random.choice(candidates)



def get_question_candidates(
    subject: str | None = None,
    #排除已经做过的题目ID
    exclude_ids: list[int] | None = None,
) -> list[dict]: #现在返回多道题
    """查询符合训练条件的题目，供 Question 节点进行排序。"""

    # 获取连接数据库
    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            sql = """
                SELECT
                    id,
                    question_key,
                    subject,
                    difficulty,
                    question_type,
                    question_text,
                    reference_answer,
                    rubric_json,
                    source
                FROM question_bank
                WHERE 1 = 1
            """
            params = []

            if subject:
                sql = sql + " AND subject = %s"
                #加入主题删选参数
                params.append(subject)

            if exclude_ids:
                placeholders = []
                for question_id in exclude_ids:
                    placeholders.append("%s")

                placeholder_text = ", ".join(placeholders)
                sql = sql + " AND id NOT IN (" + placeholder_text + ")"
                #加入需要排除的题目ID
                params.extend(exclude_ids)

            sql = sql + " ORDER BY id ASC"
            cursor.execute(sql, tuple(params))
            # 读取符合主题和本轮排除条件的题目
            questions = cursor.fetchall()

            usable_questions = []

            for question in questions:
                prepared_question = _prepare_training_question(question)

                if prepared_question is not None:
                    usable_questions.append(prepared_question)

            return usable_questions

    finally:
        connection.close()


if __name__ == "__main__":
    print("测试：随机获取一道可用于训练的题目")
    question = get_random_question()

    if question:
        print(f"主题：{question['subject']}")
        print(f"题目：{question['question_text']}")
        print(f"评分点：{question['rubric_json']}")
    else:
        print("没有找到可用于训练的题目。")

    print("\n测试：随机获取一道 LangGraph 题目")
    langgraph_question = get_random_question(subject="LangGraph")

    if langgraph_question:
        print(f"题目：{langgraph_question['question_text']}")
    else:
        print("没有找到可用于训练的 LangGraph 题目。")
