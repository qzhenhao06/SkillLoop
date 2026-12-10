"""训练消息意图识别节点及本地识别示例。"""

import json
import logging
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from httpx2 import Client
from langchain_core.messages import AIMessage, HumanMessage

from app.prompts.prompt_loader import load_prompt
from app.practice.state.practice_state import PracticeState


PROJECT_ROOT = Path(__file__).resolve().parents[3]
logger = logging.getLogger(__name__)

# 读取意图识别提示词的分层内容
INTENT_PROMPT_DATA = load_prompt("intent.yaml")

# 按照角色、任务、规则、输出格式和示例的顺序，逐段拼接提示词
INTENT_PROMPT = "【角色】\n"
INTENT_PROMPT += INTENT_PROMPT_DATA["role"]
INTENT_PROMPT += "\n\n【任务】\n"
INTENT_PROMPT += INTENT_PROMPT_DATA["task"]
INTENT_PROMPT += "\n\n【规则】\n"

# 给每一条规则加上序号
rule_number = 1
for rule in INTENT_PROMPT_DATA["rule"]:
    INTENT_PROMPT += str(rule_number)
    INTENT_PROMPT += ". "
    INTENT_PROMPT += rule
    INTENT_PROMPT += "\n"
    rule_number += 1

# 添加模型需要遵守的输出格式和参考示例
INTENT_PROMPT += "\n【输出格式】\n"
INTENT_PROMPT += INTENT_PROMPT_DATA["output"]
INTENT_PROMPT += "\n\n【示例】\n"
INTENT_PROMPT += INTENT_PROMPT_DATA["example"]


def create_qwen_model(temperature: float = 0.0) -> ChatOpenAI:
    """从项目 .env 读取通义千问配置，并按指定温度创建模型客户端。"""

    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("QWEN_API_KEY", "")
    base_url = os.getenv("QWEN_BASE_URL", "")
    model_name = os.getenv("QWEN_MODEL_NAME", "")

    if not api_key or not base_url or not model_name:
        raise RuntimeError(
            "请先在 .env 中配置 QWEN_API_KEY、QWEN_BASE_URL 和 QWEN_MODEL_NAME。"
        )

    # 单独创建 http 客户端
    client = Client(
        trust_env=False, # 不信任环境变量中的代理配置
        timeout=15,      # 设置超时时间（15秒）
    )

    # 再创建模型客户端
    model = ChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        http_client=client,
    )

    return model

def _apply_phase_specific_intent(phase: str, message: str, intent: str, sub_intent: str, slots: dict) -> tuple[str, str, dict]:
    """只对表达明确的提示、下一题和评分后讲解请求做确定性校正。"""

    clean_message = re.sub(r"[\s，。！？!?、,.；;：:]", "", message)

    hint_phrases = ["给我提示", "给点提示", "给个提示", "提示一下", "再给一次提示", "给我线索", "给点线索"]
    next_phrases = ["下一题", "继续训练", "继续", "跳过这题", "跳过本题"]
    tutor_phrases = ["答案解析", "参考答案", "辅导一下", "讲一下这道题", "解释一下这道题", "我哪里答错", "答错在哪", "本题解析"]

    if phase == "awaiting_answer":
        for phrase in hint_phrases:
            if phrase in clean_message:
                return "request_hint", "none", slots

        if clean_message in next_phrases:
            return "train_action", "next", slots

        # 模型把普通解释误判为“下一题”时，只在用户没有明确发出操作命令时纠正为作答。
        if intent == "train_action" and sub_intent == "next":
            slots["answer_text"] = message
            return "train_action", "answer", slots

    if phase == "awaiting_next":
        for phrase in tutor_phrases:
            if phrase in clean_message:
                if intent not in ["query_progress", "generate_report", "send_report_email"]:
                    return "ask_knowledge", "none", slots

        if clean_message in next_phrases:
            return "train_action", "next", slots

        # 评分后的本轮已无待评分答案，避免再次提交进入评分节点。
        if intent == "train_action" and sub_intent == "answer":
            return "other", "none", slots

    return intent, sub_intent, slots


def intent_node(state: PracticeState) -> dict:
    """结合当前阶段识别用户意图，只返回识别结果，不推进训练状态。"""

    model = create_qwen_model(temperature=0.0)

    # 准备模型需要的当前训练上下文
    phase = state.get("phase", "idle")
    subject = state.get("subject", "")
    last_user_input = state.get("last_user_input", "")
    current_question = state.get("current_question")
    question_text = "当前没有正在作答的题目。"
    if isinstance(current_question, dict):
        question_text = current_question.get("question_text", question_text)

    state_context = f"当前阶段：{phase}\n"
    state_context += f"当前主题：{subject}\n"
    state_context += f"当前题目：{question_text}\n"
    state_context += "下面按时间顺序提供最近对话，最后一条是当前用户消息。"

    # 最近六条对话进入 Intent；用户当前消息已在 messages 中时不再重复添加。
    state_messages = state.get("messages", [])
    if not isinstance(state_messages, list):
        state_messages = []

    recent_messages = state_messages[-6:]
    current_message_is_last = False
    if recent_messages:
        last_message = recent_messages[-1]
        if isinstance(last_message, HumanMessage):
            if last_message.content == last_user_input:
                current_message_is_last = True

    if not current_message_is_last:
        recent_messages = state_messages[-5:]
        recent_messages.append(HumanMessage(content=last_user_input))

    model_messages = [
        ("system", INTENT_PROMPT + "\n\n【当前状态】\n" + state_context),
    ]
    for message in recent_messages:
        if isinstance(message, HumanMessage) or isinstance(message, AIMessage):
            model_messages.append(message)

    # 调用模型识别用户意图
    response = model.invoke(
        model_messages
    )

    # 去除模型可能附带的 JSON 代码块标记
    content = response.content
    content = content.replace("```json", "")
    content = content.replace("```", "")
    content = content.strip()

    # 将 JSON 文本转换成 Python 字典
    try:
        result = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        result = {}

    if not isinstance(result, dict):
        return {}

    raw_intent = result.get("intent", "other")
    raw_sub_intent = result.get("sub_intent", "none")

    # 只把提示词约定的意图字段写回 State。
    intent = result.get("intent", "other")
    if intent not in ["train_action", "request_hint", "ask_knowledge", "query_progress", "generate_report", "send_report_email", "other"]:
        intent = "other"

    sub_intent = result.get("sub_intent", "none")
    if intent != "train_action":
        sub_intent = "none"
    elif sub_intent not in ["start", "answer", "next"]:
        sub_intent = "none"

    slots = result.get("slots", {})
    if not isinstance(slots, dict):
        slots = {}

    subject = slots.get("subject", "")
    if not isinstance(subject, str):
        subject = ""

    answer_text = slots.get("answer_text", "")
    if not isinstance(answer_text, str):
        answer_text = ""

    unsupported_feature = slots.get(
        "unsupported_feature",
        result.get("unsupported_feature", "none"),
    )
    if unsupported_feature not in ["pause", "none"]:
        unsupported_feature = "none"

    intent_notice = result.get("intent_notice", "")
    if not isinstance(intent_notice, str):
        intent_notice = ""

    other_type = slots.get("other_type", "none")
    if other_type not in ["chat", "none"]:
        other_type = "none"
    if intent != "other" or unsupported_feature != "none" or intent_notice:
        other_type = "none"

    days = slots.get("days", 7)
    if type(days) is not int or days not in [3, 7, 30]:
        days = 7

    target_count = slots.get("target_count", 10)

    # 对阿拉伯数字题数以用户原话为准，避免模型把明确数字识别错。
    if intent == "train_action" and sub_intent == "start":
        user_message = state.get("last_user_input", "")
        count_match = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:道|个题|题)", user_message)

        if count_match:
            count_text = count_match.group(1)
            if "." in count_text:
                target_count = 0
            else:
                target_count = int(count_text)

        target_count_is_valid = type(target_count) is int
        if target_count_is_valid:
            target_count_is_valid = 1 <= target_count <= 30

        if not target_count_is_valid:
            intent_notice = "每轮训练题数需为1到30之间的整数，请重新输入。"
            target_count = 10
    elif type(target_count) is not int or target_count < 1 or target_count > 30:
        target_count = 10

    # 当前阶段和明确操作表达优先于模型可能混淆的标签。
    intent, sub_intent, slots = _apply_phase_specific_intent(
        phase,
        last_user_input,
        intent,
        sub_intent,
        {
            "subject": subject,
            "answer_text": answer_text,
            "unsupported_feature": unsupported_feature,
            "other_type": other_type,
            "days": days,
            "target_count": target_count,
        },
    )

    # 开发者显式开启时记录意图排查信息；答案文本和邮箱会脱敏。
    if os.getenv("SKILLLOOP_INTENT_DEBUG", "").lower() in ["1", "true", "yes"]:
        safe_input = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[EMAIL]", last_user_input)
        safe_input = safe_input[:160]
        safe_result = dict(result)
        safe_slots = safe_result.get("slots", {})
        if isinstance(safe_slots, dict) and safe_slots.get("answer_text"):
            safe_slots = dict(safe_slots)
            safe_slots["answer_text"] = "[REDACTED]"
            safe_result["slots"] = safe_slots
        logger.info(
            "Intent debug phase=%s input=%r qwen_json=%s normalized=%s/%s raw=%s/%s",
            phase,
            safe_input,
            json.dumps(safe_result, ensure_ascii=False),
            intent,
            sub_intent,
            raw_intent,
            raw_sub_intent,
        )

    return {
        "intent": intent,
        "sub_intent": sub_intent,
        "slots": slots,
        "intent_notice": intent_notice,
    }


def run_recognition_tests() -> None:
    """逐条调用通义千问，打印六种输入的识别结果。"""

    examples = [
        ("开始练习 LangGraph", "idle", "train_action", "start"),
        ("B", "awaiting_answer", "train_action", "answer"),
        ("给点提示", "awaiting_answer", "request_hint", "none"),
        ("checkpoint 是什么", "awaiting_answer", "ask_knowledge", "none"),
        ("我先不做了", "awaiting_answer", "other", "none"),
        ("查看最近一周进度", "awaiting_answer", "query_progress", "none"),
        ("看看最近一个月 LangGraph 学得怎么样", "awaiting_answer", "query_progress", "none"),
    ]

    for user_text, phase, expected_intent, expected_sub_intent in examples:
        state = {
            "subject": "LangGraph",
            "last_user_input": user_text,
            "intent": "unknown",
            "sub_intent": "none",
            "slots": {},
            "intent_notice": "",
            "phase": phase,
            "current_question": None,
            "answered_count": 0,
            "reply": "",
        }

        update = intent_node(state)

        if not isinstance(update, dict):
            raise AssertionError(f"{user_text} 的模型结果不是字典")

        print(f"输入：{user_text} | 识别结果：{update}")


if __name__ == "__main__":
    run_recognition_tests()
