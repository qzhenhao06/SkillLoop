import time


async def simple_middleware(request, call_next):
    """记录 HTTP 请求路径、响应状态码和请求耗时。"""

    # 请求进入时记录开始时间和路径
    start_time = time.perf_counter()
    print("收到请求：", request.url.path)

    # 放行请求，让 FastAPI 继续执行路由和后续业务
    response = await call_next(request)

    # 路由返回响应后，计算并打印耗时
    elapsed = time.perf_counter() - start_time
    print("响应状态：", response.status_code)
    print("请求耗时：", round(elapsed, 3), "秒")

    return response