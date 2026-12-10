from app.prompts.prompt_loader import load_prompt
from app.practice.nodes.intent import create_qwen_model
from app.practice.state.practice_state import PracticeState


HINT_PROMPT_DATA = load_prompt("hint.yaml")
HINT_RULES = "\n".join(HINT_PROMPT_DATA["rule"])

HINT_PROMPT = f"""【角色】
{HINT_PROMPT_DATA["role"]}

【任务】
{HINT_PROMPT_DATA["task"]}

【规则】
{HINT_RULES}

【输出要求】
{HINT_PROMPT_DATA["output"]}
"""


def hint_node(state: PracticeState) -> dict:
    """按当前提示等级给出线索，不改变答题进度。"""

    current_question = state.get("current_question")
    phase = state.get("phase", "idle")

    if phase != "awaiting_answer" or current_question is None:
        return {"reply": "当前没有待回答的题目，暂时无法提供提示。"}

    hint_level = state.get("hint_level", 0)

    # 已经给过三级提示时，直接拦截，不再调用模型。(提示上限)
    if hint_level >= 3:
        return {
            "phase": "awaiting_answer",
            "reply": "本题的三级提示已经给出，提示已达到上限。请尝试作答，或提出具体的知识问题。",
        }

    next_hint_level = hint_level + 1
    question_text = current_question["question_text"]
    rubric = current_question["rubric_json"]

    # 把评分点整理成模型容易阅读的文本。
    point_text = ""
    for rubric_item in rubric:
        point_name = rubric_item["key"]
        point_text += "- " + point_name + "\n"

    # 发给 Qwen 的消息增加了提示级别
    human_message = f"提示级别：{next_hint_level}\n题目：{question_text}\n本题考查点：\n{point_text}"

    try:
        model = create_qwen_model(temperature=0.3)
        response = model.invoke(
            [
                ("system", HINT_PROMPT),
                ("human", human_message),
            ]
        )
        hint_text = response.content.strip()
    except Exception:
        return {
            "phase": "awaiting_answer",
            "reply": "提示暂时生成失败，当前题目和答题进度没有变化。",
        }

    hint_text = hint_text.replace("```", "").strip()

    if not hint_text:
        return {
            "phase": "awaiting_answer",
            "reply": "暂时没有生成有效提示，当前题目和答题进度没有变化。",
        }

    reply = f"第{next_hint_level}级提示：" + hint_text

    return {
        "phase": "awaiting_answer",
        "hint_level": next_hint_level,
        "reply": reply,
    }
