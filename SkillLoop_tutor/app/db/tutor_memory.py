'''保存和读取 Tutor 最近的对话消息。'''

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from redis import Redis


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
MAX_TUTOR_MESSAGES = 20

# 显式使用 RESP2，兼容本机 Redis 服务；连接在首次命令执行时建立。
redis_client = Redis.from_url(
    REDIS_URL,
    decode_responses=True,
    protocol=2,
    driver_info=None,
    socket_connect_timeout=2,
    socket_timeout=2,
)


def get_tutor_history(thread_id: str) -> list[dict]:
    '''读取指定会话最近的 Tutor 对话消息，按时间从旧到新返回。
    （会话隔离）
    '''

    redis_key = f"skillloop:tutor:{thread_id}:messages"
    # lrange:读取列表指定范围的命令
    saved_messages = redis_client.lrange(
        redis_key,
        -MAX_TUTOR_MESSAGES,
        -1,
    )

    # 将 Redis 数据转换为 python 数据
    history = []
    for saved_message in saved_messages:
        message = json.loads(saved_message)

        if not isinstance(message, dict):
            continue

        role = message.get("role")
        content = message.get("content")

        if role not in ["user", "assistant"]:
            continue
        if not isinstance(content, str):
            continue

        history.append({"role": role, "content": content})

    return history


def save_tutor_exchange(
    thread_id: str,
    user_message: str,
    assistant_message: str,
) -> None:
    '''把一轮 Tutor 问答追加到 Redis，并保留最近 20 条消息。'''

    redis_key = f"skillloop:tutor:{thread_id}:messages"
    user_record = {"role": "user", "content": user_message}
    assistant_record = {"role": "assistant", "content": assistant_message}

    user_record_text = json.dumps(user_record, ensure_ascii=False)
    assistant_record_text = json.dumps(assistant_record, ensure_ascii=False)

    redis_client.rpush(redis_key, user_record_text, assistant_record_text)
    redis_client.ltrim(redis_key, -MAX_TUTOR_MESSAGES, -1)
