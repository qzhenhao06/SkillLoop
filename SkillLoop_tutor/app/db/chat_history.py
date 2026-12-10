"""保存和读取用户可见的会话列表与聊天消息。"""

import json

from app.db.mysql import get_db_connection


PROGRESS_CARD_MARKER = "\n\n<!--SKILLLOOP_PROGRESS_CARD_V1:"


def _encode_progress_card(assistant_message: str, analysis_card: dict) -> str:
    """把图表数据附在助手消息末尾，保存在已有 content 字段中。"""

    visible_message = assistant_message.replace(PROGRESS_CARD_MARKER, "")
    card_text = json.dumps(analysis_card, ensure_ascii=False)
    return visible_message + PROGRESS_CARD_MARKER + card_text + "-->"


def _restore_progress_card(message: dict) -> dict:
    """从历史助手消息中拆出分析卡片，恢复普通文本和图表数据。"""

    if message.get("role") != "assistant":
        return message

    content = message.get("content", "")
    if not isinstance(content, str):
        return message

    marker_position = content.rfind(PROGRESS_CARD_MARKER)
    if marker_position < 0:
        return message

    card_text = content[marker_position + len(PROGRESS_CARD_MARKER):]
    if not card_text.endswith("-->"):
        return message

    try:
        analysis_card = json.loads(card_text[:-3])
    except (json.JSONDecodeError, TypeError):
        return message

    if not isinstance(analysis_card, dict):
        return message
    if analysis_card.get("type") != "progress_analysis":
        return message

    message["content"] = content[:marker_position]
    message["analysis_card"] = analysis_card
    return message


def create_conversation(owner_email: str, thread_id: str) -> dict:
    """创建会话目录记录；训练状态由 LangGraph Checkpointer 另行保存。"""

    # 获取MySQL数据库链接
    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            sql = """
                INSERT INTO conversations (thread_id, owner_email, title)
                VALUES (%s, %s, %s)
            """
            cursor.execute(sql, (thread_id, owner_email, "新会话"))

            select_sql = """
                SELECT thread_id, title, created_at, updated_at
                FROM conversations
                WHERE thread_id = %s AND owner_email = %s
            """
            cursor.execute(select_sql, (thread_id, owner_email))
            conversation = cursor.fetchone()

        connection.commit()
        return conversation
    finally:
        connection.close()


def get_conversations(owner_email: str) -> list[dict]:
    """按更新时间倒序查询当前用户的会话列表。"""

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            sql = """
                SELECT thread_id, title, created_at, updated_at
                FROM conversations
                WHERE owner_email = %s
                ORDER BY updated_at DESC
                LIMIT 100
            """
            cursor.execute(sql, (owner_email,))
            conversations = cursor.fetchall()
            return conversations
    finally:
        connection.close()


def get_conversation(owner_email: str, thread_id: str) -> dict | None:
    """只有会话归属邮箱匹配时，才返回会话信息。"""

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            sql = """
                SELECT thread_id, title, created_at, updated_at
                FROM conversations
                WHERE owner_email = %s AND thread_id = %s
            """
            cursor.execute(sql, (owner_email, thread_id))
            conversation = cursor.fetchone()
            return conversation
    finally:
        connection.close()


def get_conversation_messages(
    owner_email: str,
    thread_id: str,
) -> list[dict]:
    """读取指定会话中实际展示过的用户和助手文字。"""

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            sql = """
                SELECT chat_messages.role, chat_messages.content,
                       chat_messages.created_at
                FROM chat_messages
                INNER JOIN conversations
                    ON conversations.thread_id = chat_messages.thread_id
                WHERE conversations.owner_email = %s
                  AND conversations.thread_id = %s
                ORDER BY chat_messages.id ASC
            """
            cursor.execute(sql, (owner_email, thread_id))
            messages = cursor.fetchall()
            restored_messages = []
            for original_message in messages:
                message = dict(original_message)
                message = _restore_progress_card(message)
                restored_messages.append(message)
            return restored_messages
    finally:
        connection.close()


def save_chat_turn(
    owner_email: str,
    thread_id: str,
    user_message: str,
    assistant_message: str,
    analysis_card: dict | None = None,
) -> None:
    """按顺序保存一轮可见对话，并更新会话标题和更新时间。"""

    connection = get_db_connection()

    try:
        with connection.cursor() as cursor:
            find_sql = """
                SELECT title
                FROM conversations
                WHERE owner_email = %s AND thread_id = %s
            """
            cursor.execute(find_sql, (owner_email, thread_id))
            conversation = cursor.fetchone()

            if conversation is None:
                raise ValueError("会话不存在或不属于当前用户")

            insert_sql = """
                INSERT INTO chat_messages (thread_id, role, content)
                VALUES (%s, %s, %s)
            """
            cursor.execute(insert_sql, (thread_id, "user", user_message))
            if analysis_card is not None:
                assistant_message = _encode_progress_card(
                    assistant_message,
                    analysis_card,
                )
            cursor.execute(insert_sql, (thread_id, "assistant", assistant_message))

            title = conversation["title"]
            if title == "新会话":
                title = user_message.strip()[:60]

            update_sql = """
                UPDATE conversations
                SET title = %s, updated_at = CURRENT_TIMESTAMP
                WHERE owner_email = %s AND thread_id = %s
            """
            cursor.execute(update_sql, (title, owner_email, thread_id))

        connection.commit()
    finally:
        connection.close()
