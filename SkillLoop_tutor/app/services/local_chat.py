"""使用本机 Ollama 处理普通闲聊。"""

import os
from pathlib import Path

from dotenv import load_dotenv
from httpx2 import AsyncClient
from langchain_openai import ChatOpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[2]


async def generate_local_chat_reply(user_message: str) -> str:
    """调用本地 Ollama，为普通闲聊生成一段简短回复。"""

    load_dotenv(PROJECT_ROOT / ".env")

    local_url = os.getenv("LOCAL_URL", "").strip()
    model_name = os.getenv("MODEL_LOCAL_NAME", "").strip()
    if not local_url or not model_name:
        raise RuntimeError("请在 .env 中配置 LOCAL_URL 和 MODEL_LOCAL_NAME。")

    local_url = local_url.rstrip("/")

    system_message = "你是 SkillLoop 的本地闲聊助手。请用简短、自然的中文回应日常问候和简单交流，不要声称修改训练进度或完成业务操作。"

    async with AsyncClient(trust_env=False, timeout=45) as http_client:
        model = ChatOpenAI(
            model=model_name,
            base_url=local_url,
            api_key="ollama",
            temperature=0.7,
            max_retries=0,
            http_async_client=http_client,
        )
        response = await model.ainvoke(
            [
                ("system", system_message),
                ("human", user_message),
            ]
        )

    reply = response.content
    if not isinstance(reply, str):
        raise RuntimeError("本地模型返回内容格式不正确")

    reply = reply.strip()
    if not reply:
        raise RuntimeError("本地模型没有返回内容")

    return reply
