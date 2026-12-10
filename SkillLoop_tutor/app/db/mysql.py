import os
from pathlib import Path

import pymysql
from dotenv import load_dotenv


# mysql.py 位于 app/db 中；parents[2] 指向项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 加载.env
load_dotenv(PROJECT_ROOT / ".env")


def get_db_connection():
    """ 读取.env配置， 创建并返回一个 MySQL 连接。"""

    # 这些配置不能为空；密码允许为空，取决于你的 MySQL 设置
    required_keys = ["MYSQL_HOST", "MYSQL_USER", "MYSQL_DATABASE"]
    missing_keys = []
    for key in required_keys:
        if not os.getenv(key):
            missing_keys.append(key)

    if missing_keys:
        raise RuntimeError(
            f".env 缺少数据库配置：{', '.join(missing_keys)}"
        )

    # 没写端口时，默认使用 MySQL 常见端口 3306
    port = int(os.getenv("MYSQL_PORT", "3306"))

    connection = pymysql.connect(
        host=os.getenv("MYSQL_HOST"),
        port=port,
        user=os.getenv("MYSQL_USER"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DATABASE"),
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
    )

    return connection
