"""邮箱验证码和 JWT 的三个 FastAPI 接口。"""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from redis.asyncio import Redis

from app.services.auth_service import (
    CodeAttemptLimitError,
    CodeCooldownError,
    InvalidCodeError,
    JWTConfigurationError,
    login_with_code as authenticate_with_code,
    read_email_from_token,
    request_verification_code,
)


EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
BEARER_SCHEME = HTTPBearer(auto_error=False)
auth_router = APIRouter()


class SendCodeRequest(BaseModel):
    """发送验证码接口接收的邮箱。"""

    email: str = Field(pattern=EMAIL_PATTERN, max_length=254)


class LoginRequest(BaseModel):
    """登录接口接收邮箱和六位验证码。"""

    email: str = Field(pattern=EMAIL_PATTERN, max_length=254)
    code: str = Field(pattern=r"^\d{6}$")


class LoginResponse(BaseModel):
    """登录成功后返回给演示页面的 JWT。"""

    access_token: str
    token_type: str = "bearer"


@auth_router.post("/auth/code")
async def send_login_code(
    body: SendCodeRequest,
    request: Request,
) -> dict[str, str]:
    """接收邮箱，调用认证服务发送验证码，并转换成 HTTP 响应。"""

    redis_client: Redis = request.app.state.redis

    try:
        await request_verification_code(redis_client, body.email)
    except CodeCooldownError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="验证码发送过于频繁，请稍后再试。",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="验证码暂时无法发送，请检查 Redis 和邮件配置。",
        ) from exc

    return {"message": "验证码已发送，请查收邮件。"}


@auth_router.post("/auth/login", response_model=LoginResponse)
async def login_with_code(
    body: LoginRequest,
    request: Request,
) -> LoginResponse:
    """接收邮箱和验证码，调用认证服务并返回 JWT。"""

    redis_client: Redis = request.app.state.redis

    try:
        access_token = await authenticate_with_code(
            redis_client,
            body.email,
            body.code,
        )
    except CodeAttemptLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="验证码错误次数过多，请重新获取验证码。",
        ) from exc
    except InvalidCodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="验证码错误或已过期。",
        ) from exc
    except JWTConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="JWT 配置无效，请检查本地环境配置。",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="验证码服务暂时不可用。",
        ) from exc

    return LoginResponse(access_token=access_token)


def get_current_email(
    credentials: HTTPAuthorizationCredentials | None = Depends(BEARER_SCHEME),
) -> str:
    """校验 Bearer Token，供 /auth/me、聊天和历史会话接口复用。"""

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="请提供有效的 Bearer Token。",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        email = read_email_from_token(credentials.credentials)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token 无效或已过期。",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="JWT 配置无效。",
        ) from exc

    return email


@auth_router.get("/auth/me")
def get_current_user(
    email: str = Depends(get_current_email),
) -> dict[str, str]:
    """返回当前 JWT 对应的邮箱身份。"""

    return {"email": email}
