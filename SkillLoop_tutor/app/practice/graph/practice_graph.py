from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph

from app.practice.nodes.intent import intent_node
from app.practice.nodes.evaluate import evaluate_node
from app.practice.nodes.question import question_node
from app.practice.nodes.hint import hint_node
from app.practice.nodes.review import review_node
from app.practice.nodes.tutor import tutor_node
from app.practice.nodes.progress import progress_node
from app.practice.state.practice_state import PracticeState
from app.practice.nodes.manager import (
    manager_node,
    manager_router,
    round_router,
    question_router,
)

def build_practice_graph(checkpointer=None):
    """构建刷题工作流；主服务传入持久化 Saver，独立测试默认用内存 Saver。"""

    builder = StateGraph(PracticeState)

    # 注册意图识别、Manager、取题、提示、评分和复盘节点
    builder.add_node("intent", intent_node)
    builder.add_node("manager", manager_node)
    builder.add_node("question", question_node)
    builder.add_node("hint", hint_node)
    builder.add_node("evaluate", evaluate_node)
    builder.add_node("review", review_node)
    builder.add_node("tutor", tutor_node)
    builder.add_node("progress", progress_node)

    # 用户消息先识别意图，再交给 Manager 分流
    builder.add_edge(START, "intent")
    builder.add_edge("intent", "manager")

    # 开始训练去 question，提交答案去 evaluate，其他请求结束本轮
    builder.add_conditional_edges("manager", manager_router)
    builder.add_edge("hint", "__end__")
    builder.add_edge("tutor", "__end__")
    builder.add_edge("progress", "__end__")
    builder.add_conditional_edges("question", question_router)
    builder.add_conditional_edges("evaluate", round_router)
    builder.add_edge("review", "__end__")

    # 没有传入 Saver 时保留原来的内存方式，方便单独运行和测试 Graph。
    if checkpointer is None:
        checkpointer = InMemorySaver()

    graph = builder.compile(checkpointer=checkpointer)

    return graph


if __name__ == "__main__":
    graph = build_practice_graph()

    # 同一个 thread_id 表示同一段对话，第二次调用会恢复第一次的 State
    config = {
        "configurable": {
            "thread_id": "skillloop-demo-001",
        }
    }

    # 第一轮：开始训练并从题库取题
    initial_state = {
        "owner_email": "",
        "subject": "",
        "last_user_input": "开始练习 LangGraph",
        "intent": "unknown",
        "sub_intent": "none",
        "slots": {},
        "intent_notice": "",
        "phase": "idle",
        "round_id": "",
        "current_question": None,
        "hint_level": 0,
        "asked_question_ids": [],
        "answered_count": 0,
        "round_records": [],
        "round_end_reason": "",
        "progress_data": {},
        "progress_query_failed": False,
        "reply": "",
        "target_count": 10,
        "base_score": 0,
        "hint_deduction": 0,
        "final_score": 0,
        "evaluation_items": [],
        "evaluation_feedback": "",
    }

    first_result = graph.invoke(initial_state, config=config)

    print("第一轮主题：", first_result["subject"])
    print("第一轮阶段：", first_result["phase"])
    print("第一轮题目：", first_result["reply"])

    # 第二轮：只传入新的用户消息；题目和阶段从同一个 thread_id 恢复
    second_input = {
        "last_user_input": "State 是 Graph 节点之间共享的数据。",
    }

    second_result = graph.invoke(second_input, config=config)

    print("第二轮阶段：", second_result["phase"])
    print("第二轮基础得分：", second_result["base_score"])
    print("第二轮最终得分：", second_result["final_score"])
    print("第二轮反馈：", second_result["reply"])
