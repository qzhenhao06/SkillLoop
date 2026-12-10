"""保存刷题训练中的单题作答记录。"""

import json
from datetime import datetime, timedelta

from app.db.mysql import get_db_connection


def save_practice_record(
    thread_id: str,                      # 线程ID（会话编号）
    question: dict,
    user_answer: str,
    base_score: int,                     # Qwen 评出的基础分
    max_score: int,                      # 题目满分
    hint_level: int,                     # 本题使用过的最高提示级别
    hint_deduction: int,                 # 提示扣分
    final_score: int,                    # 扣除提示分后的最终分
    evaluation_items: list[dict],        # 多个评分点
    evaluation_feedback: str,            # 整体评价
    user_id: str = "local_user",         # 默认本地用户（如果调用函数时没有传入 user_id，就使用默认值 "local_user"）
    round_id: str | None = None,         # 同一训练轮次的唯一编号
) -> None:
    """将一道已评分题目的结果写入 practice_record 表。
    （保存每次答题结果）
    """

    # 从题目字典中读取题目基本信息
    question_id = question["id"]
    subject = question["subject"]
    difficulty = question["difficulty"]
    question_text = question["question_text"]

    # MySQL JSON 字段接收 JSON 格式字符串
    evaluation_items_text = json.dumps(
        evaluation_items,
        ensure_ascii=False,
    )

    # 获取数据库连接
    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            # 使用参数化 SQL 插入，避免把用户内容拼到 SQL 语句中
            sql = """
                INSERT INTO practice_record (
                    user_id,
                    thread_id,
                    round_id,
                    question_id,
                    subject,
                    difficulty,
                    question_text,
                    user_answer,
                    base_score,
                    max_score,
                    hint_level,
                    hint_deduction,
                    final_score,
                    evaluation_items,
                    evaluation_feedback
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """

            # 按照 SQL 字段顺序准备数据
            params = (
                user_id,
                thread_id,
                round_id,
                question_id,
                subject,
                difficulty,
                question_text,
                user_answer,
                base_score,
                max_score,
                hint_level,
                hint_deduction,
                final_score,
                evaluation_items_text,
                evaluation_feedback,
            )

            cursor.execute(sql, params)

        # 确认写入数据库
        connection.commit()

    finally:
        # 无论写入成功还是失败，都关闭连接
        connection.close()

def get_recent_practice_records(
    user_id: str = "local_user",
    days: int = 7,    # 默认查询七天的记录，也可以选择十天及以上的
) -> list[dict]:
    """查询指定用户最近几天的答题记录。
    （查询最近的每一条答题记录）
    """

    # 计算查询的起始时间（当前的时间减去七天，得到七天奇纳的时间点）
    # 第一步：获取当前时间
    current_time = datetime.now()
    # 第二步：创建一段指定天数的时间长度
    time_difference = timedelta(days=days)
    # 第三步：计算查询起始时间
    start_time = current_time - time_difference
    # 第四步：将起始时间格式化为字符串，以便在 SQL 语句中使用
    # 获取数据库连接
    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            # 按用户和时间查询答题记录，最新的记录排在前面
            sql = """
                SELECT
                    id,
                    thread_id,
                    question_id,
                    subject,
                    difficulty,
                    question_text,
                    user_answer,
                    base_score,
                    max_score,
                    hint_level,
                    hint_deduction,
                    final_score,
                    evaluation_items,
                    evaluation_feedback,
                    created_at
                FROM practice_record       
                WHERE user_id = %s          
                  AND created_at >= %s
                ORDER BY created_at DESC
            """

            # 按 SQL 中两个 %s 的顺序提供参数
            params = (user_id, start_time)
            cursor.execute(sql, params)

            # mysql.py 使用 DictCursor，因此每条记录会以字典形式返回
            records = cursor.fetchall()
            return records

    finally:
        # 查询完成后关闭数据库连接
        connection.close()



def get_subject_progress(
    user_id: str = "local_user",
    days: int = 7,
) -> list[dict]:
    """查询用户最近几天各科目的答题数量和得分率。
    （按主题统计答题数量、总分和得分率）
    """

    # 计算查询的起始时间
    start_time = datetime.now() - timedelta(days=days)

    # 获取数据库连接
    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            # 按科目汇总答题记录和得分
            sql = """
                SELECT
                    subject,
                    COUNT(*) AS answered_count,
                    SUM(final_score) AS total_score,
                    SUM(max_score) AS total_max_score,
                    ROUND(
                        SUM(final_score) * 100.0
                        / NULLIF(SUM(max_score), 0),
                        1
                    ) AS score_rate
                FROM practice_record
                WHERE user_id = %s
                  AND created_at >= %s
                GROUP BY subject
                ORDER BY score_rate ASC
            """

            params = (user_id, start_time)
            cursor.execute(sql, params)

            # 每个科目返回一条汇总记录
            progress_data = cursor.fetchall()
            return progress_data

    finally:
        connection.close()


def get_latest_complete_round_records(
    owner_email: str,
    thread_id: str,
    target_count: int = 10,
    round_id: str | None = None,
) -> list[dict]:
    """读取当前用户、当前会话中最近一轮完整训练的作答记录。"""

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            if not round_id:
                latest_sql = """
                    SELECT practice_record.round_id
                    FROM practice_record
                    INNER JOIN conversations
                        ON conversations.thread_id = practice_record.thread_id
                    WHERE conversations.owner_email = %s
                      AND practice_record.thread_id = %s
                      AND practice_record.round_id IS NOT NULL
                    GROUP BY practice_record.round_id
                    HAVING COUNT(*) = %s
                    ORDER BY MAX(practice_record.created_at) DESC
                    LIMIT 1
                """
                cursor.execute(latest_sql, (owner_email, thread_id, target_count))
                latest_round = cursor.fetchone()

                if latest_round is None:
                    return []

                round_id = latest_round["round_id"]

            records_sql = """
                SELECT
                    practice_record.round_id,
                    practice_record.question_id,
                    practice_record.subject,
                    practice_record.question_text,
                    practice_record.user_answer,
                    practice_record.base_score,
                    practice_record.max_score,
                    practice_record.hint_level,
                    practice_record.hint_deduction,
                    practice_record.final_score,
                    practice_record.evaluation_items,
                    practice_record.evaluation_feedback,
                    practice_record.created_at,
                    question_bank.rubric_json
                FROM practice_record
                INNER JOIN conversations
                    ON conversations.thread_id = practice_record.thread_id
                LEFT JOIN question_bank
                    ON question_bank.id = practice_record.question_id
                WHERE conversations.owner_email = %s
                  AND practice_record.thread_id = %s
                  AND practice_record.round_id = %s
                ORDER BY practice_record.created_at ASC, practice_record.id ASC
            """
            cursor.execute(records_sql, (owner_email, thread_id, round_id))
            records = cursor.fetchall()

            if len(records) != target_count:
                return []

            return records
    finally:
        connection.close()

def get_recent_progress_records(
    user_id: str = "local_user",
    days: int = 7,
    end_time: datetime | None = None,
    owner_email: str | None = None,
) -> list[dict]:
    """按本地用户或登录邮箱查询近期作答记录及评分点满分。"""

    if end_time is None:
        end_time = datetime.now()

    start_time = end_time - timedelta(days=days)
    connection = get_db_connection()

    if owner_email:
        user_filter = "conversations.owner_email = %s"
        user_value = owner_email
    else:
        user_filter = "practice_record.user_id = %s"
        user_value = user_id

    try:
        with connection.cursor() as cursor:
            # JWT 邮箱通过会话表关联作答记录，避免多个登录用户共享 local_user。
            sql = """
                SELECT
                    practice_record.question_id,
                    practice_record.subject,
                    practice_record.final_score,
                    practice_record.max_score,
                    practice_record.evaluation_items,
                    practice_record.created_at,
                    question_bank.rubric_json
                FROM practice_record
                LEFT JOIN question_bank
                    ON practice_record.question_id = question_bank.id
                LEFT JOIN conversations
                    ON conversations.thread_id = practice_record.thread_id
                WHERE """ + user_filter + """
                  AND practice_record.created_at >= %s
                  AND practice_record.created_at <= %s
                ORDER BY practice_record.created_at ASC
            """

            params = (user_value, start_time, end_time)
            cursor.execute(sql, params)
            records = cursor.fetchall()
            return records

    finally:
        connection.close()

