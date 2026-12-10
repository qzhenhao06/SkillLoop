"""验证码邮件和普通邮件共用的 QQ SMTP 纯文本发送函数。"""

import os
import smtplib
from email.header import Header
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path

from dotenv import load_dotenv


PROJECT_DIRECTORY = Path(__file__).resolve().parents[2]


def send_text_email(
    to: str,
    subject: str,
    content: str,
    attachment_path: str | Path | None = None,
) -> None:
    """通过 QQ SMTP SSL 发送 UTF-8 纯文本邮件，可选附加一个 Word 文件。"""

    load_dotenv(PROJECT_DIRECTORY / ".env")

    sender_email = os.getenv("QQ_EMAIL", "").strip()
    smtp_password = os.getenv("QQ_EMAIL_AUTH_CODE", "").strip()
    smtp_host = os.getenv("QQ_SMTP_HOST", "smtp.qq.com").strip()
    smtp_port_text = os.getenv("QQ_SMTP_PORT", "465").strip()

    if not sender_email or not smtp_password or not smtp_host or not smtp_port_text:
        raise ValueError("QQ SMTP 配置不完整")

    try:
        smtp_port = int(smtp_port_text)
    except ValueError as exc:
        raise ValueError("QQ_SMTP_PORT 必须是数字") from exc

    message = EmailMessage()
    message["From"] = formataddr(
        (str(Header("SkillLoop Demo", "utf-8")), sender_email)
    )
    message["To"] = to
    message["Subject"] = str(Header(subject, "utf-8"))
    message.set_content(content, subtype="plain", charset="utf-8")

    if attachment_path is not None:
        file_path = Path(attachment_path)
        if file_path.suffix.lower() != ".docx":
            raise ValueError("邮件附件必须是 .docx 文件")
        if not file_path.is_file():
            raise FileNotFoundError("邮件附件文件不存在")

        message.add_attachment(
            file_path.read_bytes(),
            maintype="application",
            subtype="vnd.openxmlformats-officedocument.wordprocessingml.document",
            filename=file_path.name,
        )

    try:
        with smtplib.SMTP_SSL(
            smtp_host,
            smtp_port,
            timeout=15,
        ) as smtp:
            smtp.login(sender_email, smtp_password)
            smtp.send_message(message)
    except (OSError, smtplib.SMTPException) as exc:
        raise RuntimeError("QQ SMTP 邮件发送失败") from exc
