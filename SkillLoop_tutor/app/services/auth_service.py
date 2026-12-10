"""验证码、Redis 校验和 JWT 的普通业务函数。"""

import asyncio
import os
import secrets
from datetime import datetime, timedelta, timezone

import jwt
from redis.asyncio import Redis

from app.services.email_sender import send_text_email



#Redis保存验证码
#验证码有效期
CODE_TTL_SECONDS = 300
#验证码发送冷却时间
SEND_COOLDOWN_SECONDS = 60
#验证码错误次数
MAX_CODE_ATTEMPTS = 5


class CodeCooldownError(Exception):
    """发送验证码仍处于冷却时间。"""


class InvalidCodeError(Exception):
    """验证码错误、过期或不存在。"""


class CodeAttemptLimitError(Exception):
    """验证码错误次数达到上限。"""


class JWTConfigurationError(Exception):
    """JWT 密钥或过期时间配置无效。"""


def generate_verification_code() -> str:
    """生成六位数字验证码，允许验证码以 0 开头。"""

    return f"{secrets.randbelow(1_000_000):06d}"


def get_code_keys(email: str) -> tuple[str, str, str]:
    """按邮箱生成验证码、冷却和错误次数对应的 Redis Key。"""

    code_key = f"auth_demo:code:{email}"
    cooldown_key = f"auth_demo:cooldown:{email}"
    attempts_key = f"auth_demo:attempts:{email}"
    return code_key, cooldown_key, attempts_key


async def request_verification_code(
    redis_client: Redis,
    email: str,
) -> None:
    """设置 Redis 冷却与验证码，然后通过共享 SMTP 函数发送邮件。"""

    normalized_email = email.strip().lower()
    code_key, cooldown_key, attempts_key = get_code_keys(normalized_email)

    try:
        cooldown_created = await redis_client.set(
            cooldown_key,
            "1",
            #Redis Kye的过期时间
            ex=SEND_COOLDOWN_SECONDS,
            #只有key不存在时才设置成功
            nx=True,
        )
    except Exception as exc:
        raise RuntimeError("验证码服务暂时不可用") from exc

    if not cooldown_created:
        raise CodeCooldownError("验证码发送过于频繁")

    try:
        verification_code = generate_verification_code()
        await redis_client.set(
            code_key,
            verification_code,
            ex=CODE_TTL_SECONDS,
        )
        await redis_client.set(
            attempts_key,
            "0",
            ex=CODE_TTL_SECONDS,
        )

        # SMTP 是同步调用；to_thread 避免占住 FastAPI 异步事件循环。
        await asyncio.to_thread(
            send_text_email,
            normalized_email,
            "SkillLoop 登录验证码",
            f"你的 SkillLoop 登录验证码是：{verification_code}\n\n"
            "验证码 5 分钟内有效，请勿转发给他人。",
        )
    except Exception as exc:
        try:
            await redis_client.delete(code_key, cooldown_key, attempts_key)
        except Exception:
            pass

        raise RuntimeError("验证码暂时无法发送") from exc


async def verify_verification_code(
    redis_client: Redis,
    email: str,
    submitted_code: str,
) -> tuple[bool, bool]:
    """核对验证码；返回“是否正确”和“是否已达到尝试上限”。"""

    normalized_email = email.strip().lower()
    code_key, _, attempts_key = get_code_keys(normalized_email)
    saved_attempts = await redis_client.get(attempts_key)
    attempt_count = int(saved_attempts or 0)

    if attempt_count >= MAX_CODE_ATTEMPTS:
        return False, True

    saved_code = await redis_client.get(code_key)
    if saved_code is None:
        return False, False

    if not secrets.compare_digest(str(saved_code), submitted_code):
        attempt_count = await redis_client.incr(attempts_key)

        if attempt_count >= MAX_CODE_ATTEMPTS:
            await redis_client.delete(code_key)
            return False, True

        return False, False

    # 验证成功后立即删除验证码和错误次数，不能重复使用。
    await redis_client.delete(code_key, attempts_key)
    return True, False


def create_access_token(email: str) -> str:
    """签发只包含邮箱 sub 和过期时间 exp 的 HS256 JWT。
    创建 JWT
    """
    # 读取密钥
    jwt_secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if not jwt_secret:
        raise RuntimeError("JWT_SECRET_KEY 未配置")

    expires_in_minutes = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))
    if expires_in_minutes < 1:
        raise ValueError("JWT_EXPIRE_MINUTES 必须大于 0")

    #计算过期时间
    expires_at = datetime.now(timezone.utc) + timedelta(
        minutes=expires_in_minutes
    )
    payload = {
        #用户身份，这里使用登录邮箱
        "sub": email,
        #Token过期时间
        "exp": expires_at,
    }
    return jwt.encode(payload, jwt_secret, algorithm="HS256")


def read_email_from_token(token: str) -> str:
    """验证 JWT 签名和过期时间，并取出邮箱身份。"""

    jwt_secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if not jwt_secret:
        raise RuntimeError("JWT_SECRET_KEY 未配置")

    try:
        payload = jwt.decode(
            token,
            jwt_secret,
            algorithms=["HS256"],
        )
    except jwt.PyJWTError as exc:
        raise ValueError("JWT 无效或已过期") from exc

    email = payload.get("sub")
    if not isinstance(email, str) or not email:
        raise ValueError("JWT 缺少邮箱身份")

    return email


async def login_with_code(
    redis_client: Redis,
    email: str,
    submitted_code: str,
) -> str:
    """验证验证码并签发 JWT；失败时抛出对应业务异常。"""

    normalized_email = email.strip().lower()

    try:
        code_is_valid, attempt_limit_reached = await verify_verification_code(
            redis_client,
            normalized_email,
            submitted_code,
        )
    except Exception as exc:
        raise RuntimeError("验证码服务暂时不可用") from exc

    if attempt_limit_reached:
        raise CodeAttemptLimitError("验证码错误次数过多")

    if not code_is_valid:
        raise InvalidCodeError("验证码错误或已过期")

    try:
        return create_access_token(normalized_email)
    except (RuntimeError, ValueError) as exc:
        raise JWTConfigurationError("JWT 配置无效") from exc
