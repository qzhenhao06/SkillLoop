"""SkillLoop_tutor 的 FastAPI 服务入口。"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from redis.asyncio import Redis

from app.api.auth_router import auth_router
from app.api.chat_router import chat_router
from app.api.fallback_router import fallback_router
from app.api.report_router import report_router
from app.middleware.simple_middleware import simple_middleware
from app.practice.graph.practice_graph import build_practice_graph


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
HTML_DIRECTORY = PROJECT_DIRECTORY / "app" / "html"
load_dotenv(PROJECT_DIRECTORY / ".env")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动时创建 Redis 客户端，关闭时释放连接。
    资源管理函数（指定服务启动和关闭是执行的）
    """

    redis_url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    redis_client = Redis.from_url(
        redis_url,
        decode_responses=True,
        protocol=2,
        driver_info=None,
    )
    app.state.redis = redis_client
    checkpoint_path = Path(
        os.getenv(
            "LANGGRAPH_CHECKPOINT_PATH",
            str(PROJECT_DIRECTORY / "data" / "skillloop_checkpoints.sqlite"),
        )
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        async with AsyncSqliteSaver.from_conn_string(str(checkpoint_path)) as checkpointer:
            await checkpointer.setup()
            app.state.graph = build_practice_graph(checkpointer)
            yield
    finally:
        await redis_client.aclose()


app = FastAPI(
    title="SkillLoop Tutor API",
    lifespan=lifespan,
)
app.middleware("http")(simple_middleware)
app.include_router(auth_router)
app.include_router(chat_router)
app.include_router(fallback_router)
app.include_router(report_router)

app.mount(
    "/static",
    StaticFiles(directory=HTML_DIRECTORY),
    name="static",
)


@app.get("/")  # 使用装饰器将 home_page 函数注册为处理根路径 "/" 的 GET 请求处理器
def home_page():  # 定义 home_page 函数，用于处理根路径的请求
    """打开 SkillLoop 聊天页面。"""  # 函数文档字符串，说明此函数的功能是打开 SkillLoop 聊天页面

    return FileResponse(HTML_DIRECTORY / "chat.html")  # 返回 chat.html 文件作为响应，HTML_DIRECTORY 是存放HTML文件的目录路径


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
