import operator
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AnyMessage


class PracticeState(TypedDict):
    """保存一次训练流程中各节点要读取和更新的信息。"""
    owner_email: str                   # 由 FastAPI 从已验证 JWT 注入的登录身份
    messages: Annotated[list[AnyMessage], operator.add]  # 由 LangGraph 累加用户和助手消息
    # 用户本轮输入相关
    subject: str
    last_user_input: str                 # 用户最新发来的文字
    intent: str                          # train_action/request_hint/ask_knowledge/query_progress/generate_report/other
    sub_intent: str                      # train_action 时为 start/answer，其余为 none
    slots: dict                          # 主题、答案、未支持功能或查询天数
    intent_notice: str                   # 对暂未支持请求的明确说明

    # 训练流程状态
    phase: str                           # 当前训练阶段，例如 idle、awaiting_answer 或 awaiting_next
    round_id: str                        # 当前训练轮次编号，与 MySQL 答题记录对应
    current_question: Optional[dict]     # 当前题目；没有题目时为空值 None
    hint_level: int                      # 当前题目已使用的提示级别
    asked_question_ids: list[int]        # 本轮已经出过的题目 ID
    answered_count: int                  # 已答题数
    target_count: int                    # 本轮计划完成的题目数
    round_records: list[dict]            # 本轮成功评分并保存的答题摘要
    round_end_reason: str                # 本轮结束的原因

    # 单体评分结果
    base_score: int                      # Qwen 按评分点给出的基础分
    hint_deduction: int                   # 根据提示等级计算的扣分
    final_score: int                      # 扣除提示分后的最终分
    evaluation_items: list[dict]         # 每个评分点的得分和理由
    evaluation_feedback: str             # 本题整体评价

    # 学习进度查询结果
    progress_data: dict                 # Progress 节点生成的结构化统计数据
    progress_query_failed: bool         # 标记进度查询是否因数据库错误失败

    # 最终返回给前端的话
    reply: str                           # 要展示给用户的回复


