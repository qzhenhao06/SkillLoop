"""超时后使用本地 Ollama 处理普通聊天。"""

from fastapi import APIRouter, Depends, HTTPException

from app.api.auth_router import get_current_email
from app.services.local_chat import generate_local_chat_reply


fallback_router = APIRouter()


@fallback_router.post("/chat/fallback")
async def chat_fallback(
    payload: dict,
    owner_email: str = Depends(get_current_email),
) -> dict[str, str]:
    """校验登录身份后，调用本地模型回答普通聊天。"""

    message = payload.get("message", "")
    if not isinstance(message, str) or not message.strip():
        raise HTTPException(status_code=400, detail="请输入要发送的消息。")

    try:
        reply = await generate_local_chat_reply(message.strip())
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="本地助手暂时不可用，请稍后重试。",
        ) from exc

    return {"reply": reply}
