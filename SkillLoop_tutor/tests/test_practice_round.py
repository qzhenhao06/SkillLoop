import asyncio
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from app.db.practice_record import save_practice_record
from app.practice.graph.practice_graph import build_practice_graph
from app.practice.nodes.manager import manager_node, manager_router
from app.practice.nodes.intent import intent_node
from app.practice.nodes.tutor import tutor_node
from app.practice.state.practice_state import PracticeState


def make_question(question_id: int) -> dict:
    return {
        "id": question_id,
        "subject": "LangGraph",
        "difficulty": "A",
        "question_text": f"测试题 {question_id}",
        "reference_answer": "State 用于节点间传递数据。",
        "rubric_json": [{"key": "State 作用", "max_score": 100}],
    }


def make_state(target_count: int = 2) -> dict:
    return {
        "subject": "",
        "last_user_input": "开始训练 LangGraph",
        "intent": "unknown",
        "sub_intent": "none",
        "slots": {},
        "intent_notice": "",
        "phase": "idle",
        "current_question": None,
        "hint_level": 0,
        "asked_question_ids": [],
        "answered_count": 0,
        "round_records": [],
        "round_end_reason": "",
        "reply": "",
        "target_count": target_count,
        "base_score": 0,
        "hint_deduction": 0,
        "final_score": 0,
        "evaluation_items": [],
        "evaluation_feedback": "",
    }


def fake_intent_node(state: dict) -> dict:
    message = state.get("last_user_input", "")

    if message.startswith("开始训练"):
        return {
            "intent": "train_action",
            "sub_intent": "start",
            "slots": {
                "subject": "LangGraph",
                "target_count": state.get("target_count", 10),
            },
            "intent_notice": "",
        }

    if message in ["下一题", "继续训练"]:
        return {
            "intent": "train_action",
            "sub_intent": "next",
            "slots": {},
            "intent_notice": "",
        }

    if message == "给点提示":
        return {
            "intent": "request_hint",
            "sub_intent": "none",
            "slots": {},
            "intent_notice": "",
        }

    if message in ["明白了", "谢谢", "好的"]:
        return {
            "intent": "other",
            "sub_intent": "none",
            "slots": {},
            "intent_notice": "",
        }

    knowledge_words = ["是什么", "什么是", "为什么", "解释", "讲讲", "知识点", "概念"]
    for word in knowledge_words:
        if word in message:
            return {
                "intent": "ask_knowledge",
                "sub_intent": "none",
                "slots": {},
                "intent_notice": "",
            }

    return {
        "intent": "train_action",
        "sub_intent": "answer",
        "slots": {},
        "intent_notice": "",
    }


class FakeModel:
    def __init__(self, content: str, error=None):
        self.content = content
        self.error = error
        self.call_count = 0
        self.messages = []

    def invoke(self, messages: list) -> SimpleNamespace:
        self.call_count += 1
        self.messages.append(messages)

        if self.error is not None:
            raise self.error

        return SimpleNamespace(content=self.content)


    async def astream(self, messages):
        self.call_count += 1
        self.messages.append(messages)

        if self.error is not None:
            raise self.error

        yield SimpleNamespace(content=self.content)


def invoke_async_graph(graph, graph_input, config):
    """在同步 unittest 中运行含异步 Tutor 的 Graph。"""

    return asyncio.run(graph.ainvoke(graph_input, config=config))


def build_tutor_test_graph():
    """建立只含实际 Tutor 节点的测试 Graph。"""

    builder = StateGraph(PracticeState)
    builder.add_node("tutor", tutor_node)
    builder.add_edge(START, "tutor")
    builder.add_edge("tutor", END)
    return builder.compile()


def valid_score_text(score: int = 80) -> str:
    result = {
        "items": [{
            "key": "State 作用",
            "score": score,
            "reason": "说明了 State 的用途。",
        }],
        "feedback": "核心概念回答正确。",
    }
    return json.dumps(result, ensure_ascii=False)


class PracticeRoundTests(unittest.TestCase):
    def make_graph(
        self,
        questions: list,
        score_text: str,
        save_error=None,
        tutor_error=None,
    ):
        patches = ExitStack()
        patches.enter_context(patch(
            "app.practice.graph.practice_graph.intent_node",
            new=fake_intent_node,
        ))
        patches.enter_context(patch(
            "app.practice.nodes.question.get_recent_weak_points",
            return_value=[],
        ))
        question_mock = patches.enter_context(patch(
            "app.practice.nodes.question.get_random_question",
            side_effect=questions,
        ))
        patches.enter_context(patch(
            "app.practice.nodes.evaluate.create_qwen_model",
            return_value=FakeModel(score_text),
        ))
        self.hint_model = FakeModel("想想 State 在节点之间负责传递什么信息。")
        patches.enter_context(patch(
            "app.practice.nodes.hint.create_qwen_model",
            return_value=self.hint_model,
        ))
        self.tutor_model = FakeModel(
            "State 是 Graph 节点之间共享的数据。",
            error=tutor_error,
        )
        patches.enter_context(patch(
            "app.practice.nodes.tutor.create_qwen_model",
            return_value=self.tutor_model,
        ))
        patches.enter_context(patch(
            "app.practice.nodes.tutor.get_tutor_history",
            return_value=[],
        ))
        patches.enter_context(patch(
            "app.practice.nodes.tutor.save_tutor_exchange",
        ))
        if save_error is None:
            save_mock = patches.enter_context(patch(
                "app.practice.nodes.evaluate.save_practice_record",
            ))
        else:
            save_mock = patches.enter_context(patch(
                "app.practice.nodes.evaluate.save_practice_record",
                side_effect=save_error,
            ))
        self.addCleanup(patches.close)
        return build_practice_graph(), question_mock, save_mock

    def test_async_graph_routes_small_talk_to_local_manager_call(self):
        state = make_state(2)
        state["phase"] = "awaiting_answer"
        state["last_user_input"] = "你好，你是谁？"
        state["answered_count"] = 1

        async def fake_intent(state):
            return {
                "intent": "other",
                "sub_intent": "none",
                "slots": {"other_type": "chat"},
                "intent_notice": "",
            }

        async def fake_local_reply(user_message):
            return "本地闲聊回复"

        with patch(
            "app.practice.graph.practice_graph.intent_node",
            new=fake_intent,
        ), patch(
            "app.practice.nodes.manager.generate_local_chat_reply",
            new_callable=AsyncMock,
            side_effect=fake_local_reply,
        ) as local_chat:
            graph = build_practice_graph()
            result = asyncio.run(
                graph.ainvoke(
                    state,
                    config={"configurable": {"thread_id": "small-talk-test"}},
                )
            )

        self.assertEqual(result["reply"], "本地闲聊回复")
        self.assertEqual(result["phase"], "awaiting_answer")
        self.assertEqual(result["answered_count"], 1)
        local_chat.assert_awaited_once_with("你好，你是谁？")

    def test_normal_round_resumes_same_thread_and_reviews(self):
        graph, question_mock, save_mock = self.make_graph(
            [make_question(1), make_question(2)], valid_score_text()
        )
        config = {"configurable": {"thread_id": "normal-round"}}

        first_result = graph.invoke(make_state(2), config=config)
        self.assertEqual(first_result["current_question"]["id"], 1)

        hint_result = graph.invoke(
            {"last_user_input": "给点提示"},
            config=config,
        )
        self.assertEqual(hint_result["hint_level"], 1)

        first_score = graph.invoke(
            {"last_user_input": "第一题答案"}, config=config
        )
        self.assertEqual(first_score["phase"], "awaiting_next")
        self.assertEqual(first_score["current_question"]["id"], 1)
        self.assertEqual(first_score["answered_count"], 1)
        self.assertEqual(len(first_score["round_records"]), 1)
        self.assertEqual(first_score["base_score"], 80)
        self.assertEqual(first_score["hint_deduction"], 5)
        self.assertEqual(first_score["final_score"], 75)
        self.assertEqual(first_score["round_records"][0]["final_score"], 75)
        self.assertEqual(question_mock.call_count, 1)

        second_question = graph.invoke(
            {"last_user_input": "下一题"}, config=config
        )
        self.assertEqual(second_question["current_question"]["id"], 2)
        self.assertEqual(second_question["answered_count"], 1)

        final_result = graph.invoke(
            {"last_user_input": "第二题答案"}, config=config
        )
        self.assertEqual(final_result["round_end_reason"], "target_count")
        self.assertEqual(final_result["answered_count"], 2)
        self.assertIn("最终总分：155/200", final_result["reply"])
        self.assertIn("平均得分：77.5/100", final_result["reply"])
        self.assertIn("基础总分：160/200", final_result["reply"])
        self.assertIn("提示总扣分：5", final_result["reply"])
        self.assertIn("完成题数：2/2", final_result["reply"])
        self.assertIn("得分率：77.5%", final_result["reply"])
        self.assertIn("核心概念回答正确。", final_result["reply"])
        self.assertEqual(question_mock.call_count, 2)
        self.assertEqual(save_mock.call_count, 2)

        first_saved_record = save_mock.call_args_list[0].kwargs
        self.assertEqual(first_saved_record["base_score"], 80)
        self.assertEqual(first_saved_record["max_score"], 100)
        self.assertEqual(first_saved_record["hint_level"], 1)
        self.assertEqual(first_saved_record["hint_deduction"], 5)
        self.assertEqual(first_saved_record["final_score"], 75)

    def test_question_bank_exhaustion_reviews_completed_answers(self):
        graph, question_mock, save_mock = self.make_graph(
            [make_question(1), None], valid_score_text()
        )
        config = {"configurable": {"thread_id": "short-bank"}}
        graph.invoke(make_state(2), config=config)

        scored_result = graph.invoke({"last_user_input": "答案"}, config=config)
        self.assertEqual(scored_result["phase"], "awaiting_next")
        self.assertEqual(question_mock.call_count, 1)

        result = graph.invoke({"last_user_input": "下一题"}, config=config)
        self.assertEqual(result["round_end_reason"], "question_bank_empty")
        self.assertEqual(result["answered_count"], 1)
        self.assertIn("完成题数：1/2", result["reply"])
        self.assertIn("题库中暂时没有更多题目。", result["reply"])
        self.assertIn("最终总分：80/100", result["reply"])
        self.assertIn("平均得分：80.0/100", result["reply"])
        self.assertIn("基础总分：80/100", result["reply"])
        self.assertIn("提示总扣分：0", result["reply"])
        self.assertIn("核心概念回答正确。", result["reply"])
        self.assertEqual(question_mock.call_count, 2)
        self.assertEqual(save_mock.call_count, 1)

    def test_ten_question_round_completes_without_repeating_questions(self):
        questions = []
        for question_id in range(1, 11):
            questions.append(make_question(question_id))

        graph, question_mock, save_mock = self.make_graph(
            questions,
            valid_score_text(),
        )
        config = {"configurable": {"thread_id": "ten-question-round"}}
        result = graph.invoke(make_state(10), config=config)
        asked_ids = [result["current_question"]["id"]]

        for answer_number in range(1, 11):
            result = graph.invoke(
                {"last_user_input": f"第 {answer_number} 题答案"},
                config=config,
            )

            self.assertEqual(result["answered_count"], answer_number)

            if answer_number < 10:
                result = graph.invoke(
                    {"last_user_input": "下一题"},
                    config=config,
                )
                asked_ids.append(result["current_question"]["id"])

        self.assertEqual(result["round_end_reason"], "target_count")
        self.assertEqual(result["answered_count"], 10)
        self.assertEqual(len(asked_ids), 10)
        self.assertEqual(len(set(asked_ids)), 10)
        self.assertEqual(question_mock.call_count, 10)
        self.assertEqual(save_mock.call_count, 10)

        for question_index, question_call in enumerate(question_mock.call_args_list):
            self.assertEqual(
                question_call.kwargs["exclude_ids"],
                asked_ids[:question_index],
            )

    def test_five_and_eight_question_rounds_use_the_selected_target(self):
        for target_count in [5, 8]:
            with self.subTest(target_count=target_count):
                questions = []
                for question_id in range(1, target_count + 1):
                    questions.append(make_question(question_id))

                graph, question_mock, save_mock = self.make_graph(
                    questions,
                    valid_score_text(),
                )
                config = {
                    "configurable": {
                        "thread_id": f"dynamic-round-{target_count}",
                    }
                }
                result = graph.invoke(make_state(target_count), config=config)

                for answer_number in range(1, target_count + 1):
                    result = graph.invoke(
                        {"last_user_input": f"第 {answer_number} 题答案"},
                        config=config,
                    )

                    if answer_number < target_count:
                        result = graph.invoke(
                            {"last_user_input": "下一题"},
                            config=config,
                        )

                self.assertEqual(result["answered_count"], target_count)
                self.assertEqual(result["target_count"], target_count)
                self.assertEqual(result["round_end_reason"], "target_count")
                self.assertIn(
                    f"完成题数：{target_count}/{target_count}",
                    result["reply"],
                )
                self.assertEqual(question_mock.call_count, target_count)
                self.assertEqual(save_mock.call_count, target_count)

    def test_intent_filters_output_and_recognizes_next_action(self):
        """Intent 仅返回约定字段，并能保留 next 子意图。"""

        state = make_state(2)
        state["phase"] = "awaiting_next"
        state["last_user_input"] = "下一题"
        model_output = {
            "intent": "train_action",
            "sub_intent": "next",
            "slots": {
                "subject": "",
                "answer_text": "",
                "unsupported_feature": "none",
            },
            "intent_notice": "",
            "answered_count": 999,
            "phase": "round_finished",
        }
        fake_model = FakeModel(json.dumps(model_output, ensure_ascii=False))
        with patch(
            "app.practice.nodes.intent.create_qwen_model",
            return_value=fake_model,
        ):
            result = intent_node(state)

        self.assertEqual(result["intent"], "train_action")
        self.assertEqual(result["sub_intent"], "next")
        self.assertEqual(set(result.keys()), {
            "intent", "sub_intent", "slots", "intent_notice",
        })
        self.assertNotIn("answered_count", result)
        self.assertNotIn("phase", result)

    def test_phase_specific_intent_corrections_and_manager_routes(self):
        """校正明确操作表达，并验证阶段保护对应的最终路由。"""

        cases = [
            ("普通 Edge 用于固定串行流转；条件 Edge 根据状态路由。", "awaiting_answer", "train_action", "next", "train_action", "answer", "evaluate"),
            ("给我提示", "awaiting_answer", "train_action", "answer", "request_hint", "none", "hint"),
            ("下一题", "awaiting_answer", "train_action", "answer", "train_action", "next", END),
            ("给我答案解析", "awaiting_next", "request_hint", "none", "ask_knowledge", "none", "tutor"),
            ("我哪里答错了", "awaiting_next", "train_action", "answer", "ask_knowledge", "none", "tutor"),
            ("下一题", "awaiting_next", "ask_knowledge", "none", "train_action", "next", "question"),
            ("生成本轮 Word 报告", "awaiting_next", "generate_report", "none", "generate_report", "none", END),
        ]

        for message, phase, model_intent, model_sub_intent, expected_intent, expected_sub_intent, expected_route in cases:
            state = make_state(5)
            state["phase"] = phase
            state["current_question"] = make_question(1)
            state["last_user_input"] = message

            model_output = {
                "intent": model_intent,
                "sub_intent": model_sub_intent,
                "slots": {
                    "subject": "",
                    "answer_text": "",
                    "unsupported_feature": "none",
                    "other_type": "none",
                    "days": 7,
                    "target_count": 10,
                },
                "intent_notice": "",
            }
            fake_model = FakeModel(json.dumps(model_output, ensure_ascii=False))

            with patch(
                "app.practice.nodes.intent.create_qwen_model",
                return_value=fake_model,
            ):
                intent_result = intent_node(state)

            state.update(intent_result)
            self.assertEqual(state["intent"], expected_intent, message)
            self.assertEqual(state["sub_intent"], expected_sub_intent, message)
            self.assertEqual(manager_router(state), expected_route, message)
            self.assertEqual(state["phase"], phase, message)

    def test_intent_phase_specific_answer_tutor_and_next_routes(self):
        """根据阶段和明确业务意图，将答案、辅导、下一题送到正确节点。"""

        cases = [
            (
                "Retriever 输入用户查询，输出检索到的相关文档片段。",
                "awaiting_answer",
                "train_action",
                "answer",
                "evaluate",
            ),
            (
                "我要参考答案，辅导一下这道题",
                "awaiting_next",
                "ask_knowledge",
                "none",
                "tutor",
            ),
            (
                "下一题",
                "awaiting_next",
                "train_action",
                "next",
                "question",
            ),
        ]

        for message, phase, expected_intent, expected_sub_intent, expected_route in cases:
            state = make_state(3)
            state["phase"] = phase
            state["current_question"] = make_question(1)
            state["last_user_input"] = message

            model_output = {
                "intent": expected_intent,
                "sub_intent": expected_sub_intent,
                "slots": {
                    "subject": "",
                    "answer_text": message if expected_sub_intent == "answer" else "",
                    "unsupported_feature": "none",
                    "other_type": "none",
                    "days": 7,
                    "target_count": 10,
                },
                "intent_notice": "",
            }
            fake_model = FakeModel(json.dumps(model_output, ensure_ascii=False))

            with patch(
                "app.practice.nodes.intent.create_qwen_model",
                return_value=fake_model,
            ):
                intent_result = intent_node(state)

            state.update(intent_result)
            manager_result = manager_node(state)
            state.update(manager_result)

            self.assertEqual(state["intent"], expected_intent)
            self.assertEqual(state["sub_intent"], expected_sub_intent)
            self.assertEqual(manager_router(state), expected_route)
            self.assertEqual(state["phase"], phase)

            system_message = fake_model.messages[0][0][1]
            self.assertIn("phase 是当前训练状态的唯一依据", system_message)

    def test_intent_uses_recent_six_messages_in_order_without_repeating_current(self):
        state = make_state(2)
        state["phase"] = "awaiting_answer"
        state["subject"] = "LangGraph"
        state["last_user_input"] = "还是不会，再给一次"
        state["current_question"] = {"question_text": "State 的作用是什么？"}
        state["messages"] = [
            HumanMessage(content="旧问题 1"),
            AIMessage(content="旧回答 1"),
            HumanMessage(content="旧问题 2"),
            AIMessage(content="旧回答 2"),
            HumanMessage(content="旧问题 3"),
            AIMessage(content="旧回答 3"),
            HumanMessage(content="还是不会，再给一次"),
        ]
        model_output = {
            "intent": "request_hint",
            "sub_intent": "none",
            "slots": {},
            "intent_notice": "",
        }
        fake_model = FakeModel(json.dumps(model_output, ensure_ascii=False))

        with patch(
            "app.practice.nodes.intent.create_qwen_model",
            return_value=fake_model,
        ):
            result = intent_node(state)

        model_messages = fake_model.messages[0]
        recent_messages = model_messages[1:]
        self.assertEqual(len(recent_messages), 6)
        self.assertEqual(
            [message.content for message in recent_messages],
            [
                "旧回答 1",
                "旧问题 2",
                "旧回答 2",
                "旧问题 3",
                "旧回答 3",
                "还是不会，再给一次",
            ],
        )
        self.assertEqual(recent_messages[0].type, "ai")
        self.assertEqual(recent_messages[1].type, "human")
        self.assertEqual(
            sum(
                1
                for message in recent_messages
                if message.type == "human"
                and message.content == "还是不会，再给一次"
            ),
            1,
        )
        self.assertIn("awaiting_answer", model_messages[0][1])
        self.assertIn("State 的作用是什么？", model_messages[0][1])
        self.assertEqual(result["intent"], "request_hint")

    def test_intent_context_includes_previous_hint_for_a_followup_request(self):
        state = make_state(2)
        state["phase"] = "awaiting_answer"
        state["last_user_input"] = "还是不会，再给一次"
        state["messages"] = [
            HumanMessage(content="给我提示"),
            AIMessage(content="第一级提示：先想想 State 保存什么。"),
            HumanMessage(content="还是不会，再给一次"),
        ]
        model_output = {
            "intent": "request_hint",
            "sub_intent": "none",
            "slots": {},
            "intent_notice": "",
        }
        fake_model = FakeModel(json.dumps(model_output, ensure_ascii=False))

        with patch(
            "app.practice.nodes.intent.create_qwen_model",
            return_value=fake_model,
        ):
            result = intent_node(state)

        model_messages = fake_model.messages[0]
        self.assertEqual(
            [(message.type, message.content) for message in model_messages[1:]],
            [
                ("human", "给我提示"),
                ("ai", "第一级提示：先想想 State 保存什么。"),
                ("human", "还是不会，再给一次"),
            ],
        )
        self.assertEqual(result["intent"], "request_hint")

    def test_intent_context_includes_concept_for_a_referential_question(self):
        state = make_state(2)
        state["phase"] = "awaiting_next"
        state["last_user_input"] = "它和刚才那个有什么区别？"
        state["messages"] = [
            HumanMessage(content="解释一下 State"),
            AIMessage(content="State 保存 Graph 节点间共享的数据。"),
            HumanMessage(content="它和刚才那个有什么区别？"),
        ]
        model_output = {
            "intent": "ask_knowledge",
            "sub_intent": "none",
            "slots": {},
            "intent_notice": "",
        }
        fake_model = FakeModel(json.dumps(model_output, ensure_ascii=False))

        with patch(
            "app.practice.nodes.intent.create_qwen_model",
            return_value=fake_model,
        ):
            result = intent_node(state)

        model_messages = fake_model.messages[0]
        self.assertEqual(
            [(message.type, message.content) for message in model_messages[1:]],
            [
                ("human", "解释一下 State"),
                ("ai", "State 保存 Graph 节点间共享的数据。"),
                ("human", "它和刚才那个有什么区别？"),
            ],
        )
        self.assertEqual(result["intent"], "ask_knowledge")

    def test_tutor_stream_writer_emits_qwen_chunks(self):
        class StreamModel:
            async def astream(self, messages):
                yield SimpleNamespace(content="State ")
                yield SimpleNamespace(content="可以在节点间共享。")

        graph = build_tutor_test_graph()
        state = make_state(2)
        state["last_user_input"] = "State 是什么？"
        config = {"configurable": {"thread_id": "tutor-stream-test"}}

        async def collect_events():
            events = []
            async for event in graph.astream(
                state,
                config=config,
                stream_mode="custom",
            ):
                events.append(event)
            return events

        with patch(
            "app.practice.nodes.tutor.create_qwen_model",
            return_value=StreamModel(),
        ), patch(
            "app.practice.nodes.tutor.get_tutor_history",
            return_value=[],
        ), patch(
            "app.practice.nodes.tutor.save_tutor_exchange",
        ) as save_tutor_exchange:
            events = asyncio.run(collect_events())

        token_texts = []
        for event in events:
            if event.get("type") == "tutor_token":
                token_texts.append(event["content"])

        self.assertEqual(token_texts, ["State ", "可以在节点间共享。"])
        save_tutor_exchange.assert_called_once_with(
            "tutor-stream-test",
            "State 是什么？",
            "State 可以在节点间共享。",
        )

    def test_cancelled_tutor_stream_does_not_save_partial_memory(self):
        class CancelledModel:
            async def astream(self, messages):
                yield SimpleNamespace(content="不完整片段")
                raise asyncio.CancelledError()

        state = make_state(2)
        state["last_user_input"] = "解释 State"
        config = {"configurable": {"thread_id": "tutor-cancel-test"}}

        with patch(
            "app.practice.nodes.tutor.create_qwen_model",
            return_value=CancelledModel(),
        ), patch(
            "app.practice.nodes.tutor.get_tutor_history",
            return_value=[],
        ), patch(
            "app.practice.nodes.tutor.save_tutor_exchange",
        ) as save_tutor_exchange, patch(
            "app.practice.nodes.tutor.get_stream_writer",
            return_value=lambda event: None,
        ):
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(tutor_node(state, config=config))

        save_tutor_exchange.assert_not_called()

    def test_tutor_in_idle_does_not_start_training(self):
        """空闲阶段可以答疑，但不会创建训练题目。"""

        graph, question_mock, save_mock = self.make_graph(
            [make_question(1)], valid_score_text()
        )
        state = make_state(2)
        state["last_user_input"] = "什么是 LangGraph State？"
        config = {"configurable": {"thread_id": "tutor-idle"}}

        result = invoke_async_graph(graph, state, config=config)

        self.assertEqual(result["phase"], "idle")
        self.assertIsNone(result["current_question"])
        self.assertIn("State", result["reply"])
        self.assertEqual(self.tutor_model.call_count, 1)
        self.assertEqual(question_mock.call_count, 0)
        save_mock.assert_not_called()

    def test_tutor_and_acknowledgement_wait_for_explicit_next(self):
        """评分后可连续答疑；普通回应不跳题，明确下一题才取题。"""

        graph, question_mock, save_mock = self.make_graph(
            [make_question(1), make_question(2)], valid_score_text()
        )
        config = {"configurable": {"thread_id": "tutor-between-questions"}}
        invoke_async_graph(graph, make_state(3), config=config)

        scored_result = invoke_async_graph(
            graph,
            {"last_user_input": "第一题答案"},
            config=config,
        )
        self.assertEqual(scored_result["phase"], "awaiting_next")
        self.assertEqual(scored_result["current_question"]["id"], 1)
        self.assertEqual(scored_result["answered_count"], 1)
        self.assertEqual(question_mock.call_count, 1)
        self.assertEqual(save_mock.call_count, 1)

        saved_values = {
            "base_score": scored_result["base_score"],
            "hint_deduction": scored_result["hint_deduction"],
            "final_score": scored_result["final_score"],
            "hint_level": scored_result["hint_level"],
            "answered_count": scored_result["answered_count"],
            "round_records": scored_result["round_records"],
        }

        first_tutor = invoke_async_graph(
            graph,
            {"last_user_input": "为什么 State 会在节点之间共享？"},
            config=config,
        )
        self.assertEqual(first_tutor["phase"], "awaiting_next")
        self.assertEqual(first_tutor["current_question"]["id"], 1)
        self.assertEqual(self.tutor_model.call_count, 1)

        acknowledgement = invoke_async_graph(
            graph,
            {"last_user_input": "明白了"},
            config=config,
        )
        self.assertEqual(acknowledgement["phase"], "awaiting_next")
        self.assertEqual(acknowledgement["current_question"]["id"], 1)
        self.assertEqual(self.tutor_model.call_count, 1)

        second_tutor = invoke_async_graph(
            graph,
            {"last_user_input": "再解释一下这个知识点"},
            config=config,
        )
        self.assertEqual(second_tutor["phase"], "awaiting_next")
        self.assertEqual(second_tutor["current_question"]["id"], 1)
        self.assertEqual(self.tutor_model.call_count, 2)
        self.assertEqual(question_mock.call_count, 1)
        for field_name, expected_value in saved_values.items():
            self.assertEqual(second_tutor[field_name], expected_value)

        next_question = invoke_async_graph(
            graph,
            {"last_user_input": "下一题"},
            config=config,
        )
        self.assertEqual(next_question["phase"], "awaiting_answer")
        self.assertEqual(next_question["current_question"]["id"], 2)
        self.assertEqual(next_question["hint_level"], 0)
        self.assertEqual(next_question["answered_count"], 1)
        self.assertEqual(question_mock.call_count, 2)
        self.assertEqual(save_mock.call_count, 1)

    def test_tutor_after_round_finished_keeps_review_state(self):
        """本轮结束后答疑不会重开训练或清空复盘数据。"""

        graph, question_mock, save_mock = self.make_graph(
            [make_question(1)], valid_score_text()
        )
        config = {"configurable": {"thread_id": "tutor-after-review"}}
        invoke_async_graph(graph, make_state(1), config=config)
        finished_result = invoke_async_graph(
            graph,
            {"last_user_input": "答案"},
            config=config,
        )
        self.assertEqual(finished_result["phase"], "round_finished")
        records_before_tutor = finished_result["round_records"]

        tutor_result = invoke_async_graph(
            graph,
            {"last_user_input": "State 是什么？"},
            config=config,
        )

        self.assertEqual(tutor_result["phase"], "round_finished")
        self.assertEqual(tutor_result["answered_count"], 1)
        self.assertEqual(tutor_result["round_records"], records_before_tutor)
        self.assertEqual(self.tutor_model.call_count, 1)
        self.assertEqual(question_mock.call_count, 1)
        self.assertEqual(save_mock.call_count, 1)

    def test_tutor_model_failure_preserves_training_progress(self):
        """Tutor 模型失败只改变回复，不改成绩或本轮进度。"""

        graph, question_mock, save_mock = self.make_graph(
            [make_question(1)],
            valid_score_text(),
            tutor_error=RuntimeError("模拟答疑模型失败"),
        )
        config = {"configurable": {"thread_id": "tutor-model-failure"}}
        invoke_async_graph(graph, make_state(2), config=config)
        scored_result = invoke_async_graph(
            graph,
            {"last_user_input": "答案"},
            config=config,
        )

        tutor_result = invoke_async_graph(
            graph,
            {"last_user_input": "为什么 State 共享数据？"},
            config=config,
        )

        self.assertEqual(tutor_result["phase"], "awaiting_next")
        self.assertEqual(tutor_result["current_question"]["id"], 1)
        for field_name in [
            "base_score", "hint_deduction", "final_score", "hint_level",
            "answered_count", "round_records",
        ]:
            self.assertEqual(tutor_result[field_name], scored_result[field_name])
        self.assertIn("答疑暂时失败", tutor_result["reply"])
        self.assertEqual(self.tutor_model.call_count, 1)
        self.assertEqual(question_mock.call_count, 1)
        self.assertEqual(save_mock.call_count, 1)

    def test_knowledge_question_during_answer_wait_does_not_call_tutor(self):
        """答题中知识问题不会切到 Tutor 或改变题目状态。"""

        graph, question_mock, save_mock = self.make_graph(
            [make_question(1)], valid_score_text()
        )
        config = {"configurable": {"thread_id": "tutor-not-during-answer"}}
        graph.invoke(make_state(2), config=config)

        result = graph.invoke(
            {"last_user_input": "State 是什么？"},
            config=config,
        )

        self.assertEqual(result["phase"], "awaiting_answer")
        self.assertEqual(result["current_question"]["id"], 1)
        self.assertEqual(result["answered_count"], 0)
        self.assertEqual(result["asked_question_ids"], [1])
        self.assertIn("答题过程中暂不开放知识答疑", result["reply"])
        self.assertEqual(self.tutor_model.call_count, 0)
        self.assertEqual(question_mock.call_count, 1)
        save_mock.assert_not_called()

    def test_rubric_must_sum_to_100_points(self):
        """题库评分点满分不等于 100 时，不保存也不推进训练。"""

        question = make_question(1)
        question["rubric_json"][0]["max_score"] = 99
        graph, question_mock, save_mock = self.make_graph(
            [question], valid_score_text(80)
        )
        config = {"configurable": {"thread_id": "invalid-rubric-total"}}
        graph.invoke(make_state(2), config=config)

        result = graph.invoke({"last_user_input": "答案"}, config=config)

        self.assertEqual(result["phase"], "awaiting_answer")
        self.assertEqual(result["answered_count"], 0)
        self.assertEqual(result["round_records"], [])
        self.assertIn("评分点满分合计不是 100", result["reply"])
        self.assertEqual(question_mock.call_count, 1)
        save_mock.assert_not_called()

    def test_invalid_score_and_save_failure_do_not_advance(self):
        cases = [
            ("bad-json", "这不是 JSON", None, "评分结果格式无效"),
            ("db-error", valid_score_text(), RuntimeError("模拟写入失败"), "保存失败"),
        ]
        for thread_id, score_text, save_error, expected_reply in cases:
            with self.subTest(thread_id=thread_id):
                graph, question_mock, save_mock = self.make_graph(
                    [make_question(1)], score_text, save_error
                )
                config = {"configurable": {"thread_id": thread_id}}
                graph.invoke(make_state(2), config=config)

                result = graph.invoke({"last_user_input": "答案"}, config=config)
                self.assertEqual(result["phase"], "awaiting_answer")
                self.assertEqual(result["current_question"]["id"], 1)
                self.assertEqual(result["answered_count"], 0)
                self.assertEqual(result["round_records"], [])
                self.assertEqual(result["hint_deduction"], 0)
                self.assertEqual(result["final_score"], 0)
                self.assertIn(expected_reply, result["reply"])
                self.assertEqual(question_mock.call_count, 1)
                if save_error is None:
                    save_mock.assert_not_called()
                else:
                    save_mock.assert_called_once()

    def test_hint_deduction_uses_highest_hint_level_once(self):
        """0 到 3 级提示分别扣 0、5、10、15 分。"""

        deduction_cases = [(0, 0), (1, 5), (2, 10), (3, 15)]

        for hint_level, expected_deduction in deduction_cases:
            with self.subTest(hint_level=hint_level):
                graph, _, save_mock = self.make_graph(
                    [make_question(1)], valid_score_text()
                )
                config = {
                    "configurable": {
                        "thread_id": f"hint-deduction-{hint_level}",
                    }
                }
                graph.invoke(make_state(1), config=config)

                for level in range(hint_level):
                    hint_result = graph.invoke(
                        {"last_user_input": "给点提示"},
                        config=config,
                    )
                    self.assertEqual(hint_result["hint_level"], level + 1)

                result = graph.invoke(
                    {"last_user_input": "答案"},
                    config=config,
                )
                expected_final_score = 80 - expected_deduction

                self.assertEqual(result["base_score"], 80)
                self.assertEqual(result["hint_deduction"], expected_deduction)
                self.assertEqual(result["final_score"], expected_final_score)
                self.assertEqual(result["round_records"][0]["hint_level"], hint_level)
                self.assertEqual(
                    result["round_records"][0]["hint_deduction"],
                    expected_deduction,
                )
                self.assertEqual(
                    result["round_records"][0]["final_score"],
                    expected_final_score,
                )

                saved_record = save_mock.call_args.kwargs
                self.assertEqual(saved_record["hint_level"], hint_level)
                self.assertEqual(saved_record["hint_deduction"], expected_deduction)
                self.assertEqual(saved_record["final_score"], expected_final_score)
                save_mock.assert_called_once()

    def test_final_score_cannot_be_negative(self):
        """三级提示扣分超过基础分时，最终分最低为零。"""

        graph, _, save_mock = self.make_graph(
            [make_question(1)], valid_score_text(10)
        )
        config = {"configurable": {"thread_id": "hint-score-floor"}}
        graph.invoke(make_state(1), config=config)

        for _ in range(3):
            graph.invoke({"last_user_input": "给点提示"}, config=config)

        result = graph.invoke({"last_user_input": "答案"}, config=config)

        self.assertEqual(result["base_score"], 10)
        self.assertEqual(result["hint_deduction"], 15)
        self.assertEqual(result["final_score"], 0)
        self.assertEqual(result["round_records"][0]["final_score"], 0)
        self.assertIn("最终总分：0/100", result["reply"])
        self.assertEqual(save_mock.call_args.kwargs["final_score"], 0)

    def test_practice_record_saves_hint_score_fields(self):
        """答题记录的 SQL 参数中包含基础分、提示扣分和最终分。"""

        connection = MagicMock()
        cursor = MagicMock()
        connection.cursor.return_value.__enter__.return_value = cursor

        with patch(
            "app.db.practice_record.get_db_connection",
            return_value=connection,
        ):
            save_practice_record(
                thread_id="record-score-fields",
                question=make_question(1),
                user_answer="答案",
                base_score=80,
                max_score=100,
                hint_level=2,
                hint_deduction=10,
                final_score=70,
                evaluation_items=[{"key": "State 作用", "score": 80}],
                evaluation_feedback="回答正确。",
            )

        sql_text, params = cursor.execute.call_args.args
        self.assertIn("base_score", sql_text)
        self.assertIn("max_score", sql_text)
        self.assertIn("hint_level", sql_text)
        self.assertIn("hint_deduction", sql_text)
        self.assertIn("final_score", sql_text)
        self.assertEqual(params[8:13], (80, 100, 2, 10, 70))
        connection.commit.assert_called_once()
        connection.close.assert_called_once()

    def test_three_level_hint_progression_keeps_question_and_progress(self):
        """连续请求三级提示后，第四次请求应拦截且不改答题进度。"""

        graph, question_mock, save_mock = self.make_graph(
            [make_question(1)], valid_score_text()
        )
        config = {"configurable": {"thread_id": "three-level-hint"}}
        graph.invoke(make_state(2), config=config)

        for expected_level in range(1, 4):
            result = graph.invoke(
                {"last_user_input": "给点提示"},
                config=config,
            )

            self.assertEqual(result["phase"], "awaiting_answer")
            self.assertEqual(result["current_question"]["id"], 1)
            self.assertEqual(result["hint_level"], expected_level)
            self.assertEqual(result["answered_count"], 0)
            self.assertEqual(result["asked_question_ids"], [1])
            self.assertEqual(result["round_records"], [])
            self.assertIn(f"第{expected_level}级提示：", result["reply"])

            latest_messages = self.hint_model.messages[-1]
            self.assertIn(f"提示级别：{expected_level}", latest_messages[1][1])
            self.assertNotIn("State 用于节点间传递数据。", latest_messages[1][1])

        fourth_result = graph.invoke(
            {"last_user_input": "给点提示"},
            config=config,
        )

        self.assertEqual(fourth_result["hint_level"], 3)
        self.assertIn("达到上限", fourth_result["reply"])
        self.assertEqual(self.hint_model.call_count, 3)
        self.assertEqual(question_mock.call_count, 1)
        self.assertEqual(fourth_result["answered_count"], 0)
        self.assertEqual(fourth_result["asked_question_ids"], [1])
        self.assertEqual(fourth_result["round_records"], [])
        save_mock.assert_not_called()

    def test_hint_failure_and_empty_response_do_not_advance_level(self):
        """模型异常或空提示都不能提高提示级别。"""

        cases = [
            ("model-error", FakeModel("", error=RuntimeError("模拟模型失败"))),
            ("empty-response", FakeModel("")),
        ]

        for thread_id, model in cases:
            with self.subTest(thread_id=thread_id):
                graph, question_mock, save_mock = self.make_graph(
                    [make_question(1)], valid_score_text()
                )
                config = {"configurable": {"thread_id": thread_id}}
                graph.invoke(make_state(2), config=config)

                first_hint = graph.invoke(
                    {"last_user_input": "给点提示"},
                    config=config,
                )
                self.assertEqual(first_hint["hint_level"], 1)

                with patch(
                    "app.practice.nodes.hint.create_qwen_model",
                    return_value=model,
                ):
                    result = graph.invoke(
                        {"last_user_input": "给点提示"},
                        config=config,
                    )

                self.assertEqual(result["hint_level"], 1)
                self.assertEqual(result["current_question"]["id"], 1)
                self.assertEqual(result["answered_count"], 0)
                self.assertEqual(result["asked_question_ids"], [1])
                self.assertEqual(result["round_records"], [])
                self.assertEqual(model.call_count, 1)
                self.assertEqual(question_mock.call_count, 1)
                save_mock.assert_not_called()

    def test_next_question_resets_hint_level(self):
        """切换到下一道题后，提示等级从零重新开始。"""

        graph, question_mock, save_mock = self.make_graph(
            [make_question(1), make_question(2)], valid_score_text()
        )
        config = {"configurable": {"thread_id": "hint-reset-on-next-question"}}
        graph.invoke(make_state(2), config=config)

        graph.invoke({"last_user_input": "给点提示"}, config=config)
        second_hint = graph.invoke(
            {"last_user_input": "给点提示"},
            config=config,
        )
        self.assertEqual(second_hint["hint_level"], 2)

        scored_result = graph.invoke(
            {"last_user_input": "答案"},
            config=config,
        )
        self.assertEqual(scored_result["phase"], "awaiting_next")
        self.assertEqual(question_mock.call_count, 1)

        next_question = graph.invoke(
            {"last_user_input": "下一题"},
            config=config,
        )

        self.assertEqual(next_question["current_question"]["id"], 2)
        self.assertEqual(next_question["hint_level"], 0)
        self.assertEqual(next_question["answered_count"], 1)
        self.assertEqual(question_mock.call_count, 2)
        save_mock.assert_called_once()

    def test_hint_without_active_question_does_not_call_question_bank(self):
        """没有当前题时不能进入 Hint，也不能推进训练状态。"""

        graph, question_mock, save_mock = self.make_graph(
            [make_question(1)], valid_score_text()
        )
        state = make_state(2)
        state["last_user_input"] = "给点提示"
        config = {"configurable": {"thread_id": "hint-without-question"}}

        result = graph.invoke(state, config=config)

        self.assertEqual(result["phase"], "idle")
        self.assertIsNone(result["current_question"])
        self.assertEqual(result["hint_level"], 0)
        self.assertIn("当前没有待回答的题目", result["reply"])
        self.assertEqual(question_mock.call_count, 0)
        save_mock.assert_not_called()

    def test_start_during_active_round_preserves_current_question(self):
        """答题中再次开始训练时，当前题和本轮进度应保留。"""

        graph, question_mock, _ = self.make_graph(
            [make_question(1)], valid_score_text()
        )
        config = {"configurable": {"thread_id": "active-start"}}
        graph.invoke(make_state(2), config=config)

        result = graph.invoke(
            {"last_user_input": "开始训练 LangGraph"},
            config=config,
        )

        self.assertEqual(result["phase"], "awaiting_answer")
        self.assertEqual(result["current_question"]["id"], 1)
        self.assertEqual(result["asked_question_ids"], [1])
        self.assertEqual(result["answered_count"], 0)
        self.assertEqual(result["round_records"], [])
        self.assertIn("题目和进度已保留", result["reply"])
        self.assertEqual(question_mock.call_count, 1)

    def test_start_after_round_finished_clears_old_round(self):
        """上一轮已经结束时，新的开始请求仍可正常重置 State。"""

        state = make_state(2)
        state.update({
            "intent": "train_action",
            "sub_intent": "start",
            "slots": {"subject": "FastAPI", "target_count": 5},
            "subject": "LangGraph",
            "phase": "round_finished",
            "current_question": make_question(1),
            "asked_question_ids": [1],
            "answered_count": 1,
            "round_records": [{
                "question_id": 1,
                "subject": "LangGraph",
                "base_score": 80,
                "max_score": 100,
                "hint_level": 2,
                "hint_deduction": 10,
                "final_score": 70,
                "evaluation_feedback": "答对了。",
            }],
            "round_end_reason": "question_bank_empty",
            "hint_deduction": 10,
            "final_score": 70,
        })

        update = manager_node(state)
        state_after_manager = state.copy()
        state_after_manager.update(update)

        self.assertEqual(manager_router(state_after_manager), "question")
        self.assertEqual(state_after_manager["subject"], "FastAPI")
        self.assertEqual(state_after_manager["target_count"], 5)
        self.assertEqual(state_after_manager["current_question"], None)
        self.assertEqual(state_after_manager["asked_question_ids"], [])
        self.assertEqual(state_after_manager["answered_count"], 0)
        self.assertEqual(state_after_manager["round_records"], [])
        self.assertEqual(state_after_manager["round_end_reason"], "")
        self.assertEqual(state_after_manager["hint_deduction"], 0)
        self.assertEqual(state_after_manager["final_score"], 0)


class SqliteCheckpointTests(unittest.TestCase):
    def test_state_is_restored_after_saver_is_reopened(self):
        """SQLite Checkpointer 关闭后重开，仍能按 thread_id 读取训练 State。"""

        def mark_training_state(state: dict) -> dict:
            return {
                "phase": "awaiting_answer",
                "subject": "LangGraph",
                "answered_count": 2,
            }

        builder = StateGraph(PracticeState)
        builder.add_node("mark_training_state", mark_training_state)
        builder.add_edge(START, "mark_training_state")

        config = {"configurable": {"thread_id": "sqlite-persistence-test"}}

        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "checkpoints.sqlite"

            with SqliteSaver.from_conn_string(str(database_path)) as checkpointer:
                checkpointer.setup()
                graph = builder.compile(checkpointer=checkpointer)
                graph.invoke({"phase": "idle"}, config=config)

            with SqliteSaver.from_conn_string(str(database_path)) as checkpointer:
                checkpointer.setup()
                graph = builder.compile(checkpointer=checkpointer)
                saved_state = graph.get_state(config)

        self.assertEqual(saved_state.values["phase"], "awaiting_answer")
        self.assertEqual(saved_state.values["subject"], "LangGraph")
        self.assertEqual(saved_state.values["answered_count"], 2)


class AsyncSqliteMessageCheckpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_messages_are_saved_once_isolated_and_restored_by_thread_id(self):
        """异步 SQLite Checkpointer 按 thread_id 保存并恢复 Human/AI 消息。"""

        def finish_message(state: dict) -> dict:
            return {"reply": "处理完成"}

        builder = StateGraph(PracticeState)
        builder.add_node("finish_message", finish_message)
        builder.add_edge(START, "finish_message")

        thread_a = {"configurable": {"thread_id": "message-thread-a"}}
        thread_b = {"configurable": {"thread_id": "message-thread-b"}}

        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "messages.sqlite"

            async with AsyncSqliteSaver.from_conn_string(str(database_path)) as checkpointer:
                await checkpointer.setup()
                graph = builder.compile(checkpointer=checkpointer)

                await graph.ainvoke(
                    {"messages": [HumanMessage(content="会话 A 问题")]},
                    config=thread_a,
                )
                await graph.aupdate_state(
                    thread_a,
                    {"messages": [AIMessage(content="会话 A 回答")]},
                )
                await graph.ainvoke(
                    {"messages": [HumanMessage(content="会话 A 追问")]},
                    config=thread_a,
                )
                await graph.aupdate_state(
                    thread_a,
                    {"messages": [AIMessage(content="会话 A 追问回答")]},
                )

                await graph.ainvoke(
                    {"messages": [HumanMessage(content="会话 B 问题")]},
                    config=thread_b,
                )

            async with AsyncSqliteSaver.from_conn_string(str(database_path)) as checkpointer:
                await checkpointer.setup()
                graph = builder.compile(checkpointer=checkpointer)
                state_a = await graph.aget_state(thread_a)
                state_b = await graph.aget_state(thread_b)

        messages_a = state_a.values["messages"]
        messages_b = state_b.values["messages"]
        self.assertEqual(
            [(message.type, message.content) for message in messages_a],
            [
                ("human", "会话 A 问题"),
                ("ai", "会话 A 回答"),
                ("human", "会话 A 追问"),
                ("ai", "会话 A 追问回答"),
            ],
        )
        self.assertEqual(
            [(message.type, message.content) for message in messages_b],
            [("human", "会话 B 问题")],
        )


if __name__ == "__main__":
    unittest.main()
