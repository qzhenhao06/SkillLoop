"""需要演示者确认后才会执行的 LangChain 邮件 Tool。"""

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.services.email_sender import send_text_email


EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


class SendEmailInput(BaseModel):
    """邮件 Tool 的参数结构。"""

    to: str = Field(
        pattern=EMAIL_PATTERN,
        max_length=254,
        description="收件人邮箱",
    )
    subject: str = Field(
        min_length=1,
        max_length=200,
        description="邮件主题",
    )
    content: str = Field(
        min_length=1,
        max_length=20000,
        description="纯文本邮件正文",
    )


@tool("send_email_tool", args_schema=SendEmailInput)
def send_email_tool(to: str, subject: str, content: str) -> str:
    """发送一封普通纯文本邮件；调用前必须由演示者确认收件人和内容。"""

    send_text_email(to, subject, content)
    return "邮件发送成功。"


def run_manual_email_demo() -> None:
    """先展示收件人和主题，得到明确确认后再调用邮件 Tool。"""

    recipient = input("收件人邮箱：").strip()
    subject = input("邮件主题：").strip()
    content = input("邮件正文：").strip()

    print("即将发送给：", recipient)
    print("邮件主题：", subject)
    confirmation = input("确认发送这封邮件吗？输入 YES 才会发送：").strip()

    if confirmation != "YES":
        print("已取消发送。")
        return

    result = send_email_tool.invoke(
        {
            "to": recipient,
            "subject": subject,
            "content": content,
        }
    )
    print(result)


if __name__ == "__main__":
    run_manual_email_demo()
