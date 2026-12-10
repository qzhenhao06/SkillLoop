import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.db import tutor_memory
from app.practice.nodes import tutor as tutor_module


class FakeRedisLists:
    """用普通字典模拟测试需要的 Redis List 命令。"""

    def __init__(self):
        self.lists = {}

    def rpush(self, key, *values):
        if key not in self.lists:
            self.lists[key] = []
        self.lists[key].extend(values)
        return len(self.lists[key])

    def lrange(self, key, start, end):
        values = self.lists.get(key, [])
        value_count = len(values)

        if start < 0:
            start = max(value_count + start, 0)
        if end < 0:
            end = value_count + end

        if end < start:
            return []

        return values[start:end + 1]

    def ltrim(self, key, start, end):
        self.lists[key] = self.lrange(key, start, end)
        return True


class FakeSummaryAgent:
    """模拟摘要 Agent 的 Checkpointer 和逐块输出。"""

    def __init__(self, replies):
        self.replies = replies
        self.calls = []
        self.saved_messages = {}

    def get_state(self, config):
        thread_id = config["configurable"]["thread_id"]
        messages = self.saved_messages.get(thread_id, [])
        return SimpleNamespace(values={"messages": messages})

    async def astream(self, agent_input, config=None, stream_mode=None):
        thread_id = config["configurable"]["thread_id"]
        incoming_messages = agent_input["messages"]
        existing_messages = self.saved_messages.get(thread_id, [])
        self.calls.append(
            {
                "thread_id": thread_id,
                "messages": incoming_messages,
                "stream_mode": stream_mode,
            }
        )

        reply_index = len(self.calls) - 1
        reply = self.replies[reply_index]

        split_point = max(len(reply) // 2, 1)
        first_part = reply[:split_point]
        second_part = reply[split_point:]
        yield SimpleNamespace(content=first_part), {"langgraph_node": "model"}
        if second_part:
            yield SimpleNamespace(content=second_part), {"langgraph_node": "model"}

        saved_messages = list(existing_messages)
        saved_messages.extend(incoming_messages)
        saved_messages.append({"role": "assistant", "content": reply})
        self.saved_messages[thread_id] = saved_messages


class TutorMemoryTests(unittest.TestCase):
    def make_tutor_state(self, user_question):
        return {
            "owner_email": "learner@example.com",
            "subject": "LangGraph",
            "last_user_input": user_question,
            "phase": "awaiting_next",
            "current_question": None,
            "hint_level": 0,
            "answered_count": 1,
            "round_records": [],
            "evaluation_items": [],
            "evaluation_feedback": "",
            "base_score": 0,
            "hint_deduction": 0,
            "final_score": 0,
        }

    def test_tutor_seeds_redis_history_once_then_uses_child_checkpoint(self):
        """首轮将 Redis 历史作为种子，后续只传新问题给摘要 Agent。"""

        fake_redis = FakeRedisLists()
        fake_agent = FakeSummaryAgent(
            [
                "它是 Graph 中共享的业务状态。",
                "例如可以保存当前题目和答题进度。",
            ]
        )
        graph_config = {"configurable": {"thread_id": "follow-up-thread"}}

        stream_events = []

        def collect_stream_event(event):
            stream_events.append(event)

        with patch.object(tutor_memory, "redis_client", fake_redis):
            tutor_memory.save_tutor_exchange(
                "follow-up-thread",
                "State 是什么？",
                "State 是节点共享的数据。",
            )
            with patch.object(
                tutor_module,
                "get_summary_agent",
                return_value=fake_agent,
            ), patch.object(
                tutor_module,
                "get_stream_writer",
                return_value=collect_stream_event,
            ):
                first_result = asyncio.run(
                    tutor_module.tutor_node(
                        self.make_tutor_state("它是什么意思？"),
                        config=graph_config,
                    )
                )
                second_result = asyncio.run(
                    tutor_module.tutor_node(
                        self.make_tutor_state("再举个例子"),
                        config=graph_config,
                    )
                )
            saved_history = tutor_memory.get_tutor_history("follow-up-thread")

        first_input = fake_agent.calls[0]["messages"]
        second_input = fake_agent.calls[1]["messages"]

        self.assertEqual(first_input[0]["content"], "State 是什么？")
        self.assertEqual(first_input[1]["content"], "State 是节点共享的数据。")
        self.assertIn("用户问题：它是什么意思？", first_input[-1]["content"])
        self.assertEqual(len(second_input), 1)
        self.assertIn("用户问题：再举个例子", second_input[0]["content"])
        self.assertEqual(first_result["reply"], "它是 Graph 中共享的业务状态。")
        self.assertEqual(second_result["reply"], "例如可以保存当前题目和答题进度。")

        streamed_parts = []
        for event in stream_events:
            if event.get("type") == "tutor_token":
                streamed_parts.append(event.get("content", ""))
        expected_streamed_reply = (
            "它是 Graph 中共享的业务状态。"
            "例如可以保存当前题目和答题进度。"
        )
        self.assertEqual("".join(streamed_parts), expected_streamed_reply)

        self.assertEqual(len(saved_history), 6)
        self.assertEqual(fake_agent.calls[0]["thread_id"], fake_agent.calls[1]["thread_id"])

    def test_only_latest_twenty_messages_are_kept(self):
        """Redis List 超过二十条后只保留最近二十条。"""

        fake_redis = FakeRedisLists()

        with patch.object(tutor_memory, "redis_client", fake_redis):
            for number in range(11):
                tutor_memory.save_tutor_exchange(
                    "window-thread",
                    "用户问题 {}".format(number),
                    "Tutor 回复 {}".format(number),
                )

            history = tutor_memory.get_tutor_history("window-thread")

        self.assertEqual(len(history), 20)
        self.assertEqual(history[0]["content"], "用户问题 1")
        self.assertEqual(history[-1]["content"], "Tutor 回复 10")

    def test_different_thread_ids_have_separate_history(self):
        """不同 thread_id 的 Redis List 互相隔离。"""

        fake_redis = FakeRedisLists()

        with patch.object(tutor_memory, "redis_client", fake_redis):
            tutor_memory.save_tutor_exchange("thread-a", "问题 A", "回答 A")
            tutor_memory.save_tutor_exchange("thread-b", "问题 B", "回答 B")

            history_a = tutor_memory.get_tutor_history("thread-a")
            history_b = tutor_memory.get_tutor_history("thread-b")

        self.assertEqual(len(history_a), 2)
        self.assertEqual(history_a[0]["content"], "问题 A")
        self.assertEqual(history_b[0]["content"], "问题 B")

    def test_redis_failure_does_not_stop_tutor_answer(self):
        """Redis 读取或写入失败时，Tutor 仍可返回摘要 Agent 的答疑结果。"""

        class UnavailableRedis:
            def lrange(self, *args):
                raise OSError("Redis is unavailable")

            def rpush(self, *args):
                raise OSError("Redis is unavailable")

            def ltrim(self, *args):
                raise OSError("Redis is unavailable")

        fake_agent = FakeSummaryAgent(["State 是 Graph 节点共享的数据。"])
        state = self.make_tutor_state("State 是什么？")
        state_before = state.copy()
        graph_config = {"configurable": {"thread_id": "offline-thread"}}

        def ignore_stream_event(event):
            return None

        with patch.object(tutor_memory, "redis_client", UnavailableRedis()):
            with patch.object(
                tutor_module,
                "get_summary_agent",
                return_value=fake_agent,
            ), patch.object(
                tutor_module,
                "get_stream_writer",
                return_value=ignore_stream_event,
            ):
                result = asyncio.run(
                    tutor_module.tutor_node(state, config=graph_config)
                )

        self.assertEqual(result, {"reply": "State 是 Graph 节点共享的数据。"})
        self.assertEqual(state, state_before)
        self.assertEqual(fake_agent.calls[0]["stream_mode"], "messages")


if __name__ == "__main__":
    unittest.main()
