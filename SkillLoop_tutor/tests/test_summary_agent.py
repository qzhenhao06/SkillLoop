import asyncio
import unittest

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver

from app.services.summary_agent import (
    SUMMARY_KEEP,
    SUMMARY_TRIGGER,
    create_summary_agent,
    get_summary_thread_id,
)


class SummaryAgentTests(unittest.TestCase):
    def make_agent(self, response_texts, summary_texts, checkpointer=None):
        answer_model = FakeListChatModel(responses=response_texts)
        summary_model = FakeListChatModel(responses=summary_texts)
        if checkpointer is None:
            checkpointer = InMemorySaver()
        return create_summary_agent(
            system_prompt="你是学习辅导老师。",
            model=answer_model,
            checkpointer=checkpointer,
            summary_model=summary_model,
        )

    def test_old_messages_are_summarized_and_recent_messages_remain(self):
        """达到消息阈值后，摘要替代较早对话，最近消息仍保留。"""

        agent = self.make_agent(
            ["答复 {}".format(number) for number in range(8)],
            ["摘要保留了 State 和 Conditional Edge 的学习背景"],
        )
        config = {"configurable": {"thread_id": "summary-test"}}

        for number in range(5):
            agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "学习问题 {}".format(number),
                        }
                    ]
                },
                config=config,
            )

        saved_state = agent.get_state(config)
        saved_messages = saved_state.values["messages"]
        message_text = []
        for message in saved_messages:
            message_text.append(str(message.content))

        combined_text = "\n".join(message_text)

        self.assertIn("摘要保留了 State", combined_text)
        self.assertIn("学习问题 4", combined_text)
        self.assertNotIn("学习问题 0", combined_text)
        self.assertEqual(len(saved_messages), 6)
        self.assertEqual(SUMMARY_TRIGGER, ("messages", 8))
        self.assertEqual(SUMMARY_KEEP, ("messages", 4))

    def test_same_agent_keeps_different_thread_states_separate(self):
        """同一个摘要 Agent 使用不同 thread_id 时，会话内容彼此隔离。"""

        agent = self.make_agent(["回答 A", "回答 B"], ["摘要"])
        config_a = {"configurable": {"thread_id": "thread-a"}}
        config_b = {"configurable": {"thread_id": "thread-b"}}

        agent.invoke(
            {"messages": [{"role": "user", "content": "会话 A 问题"}]},
            config=config_a,
        )
        agent.invoke(
            {"messages": [{"role": "user", "content": "会话 B 问题"}]},
            config=config_b,
        )

        state_a = agent.get_state(config_a)
        state_b = agent.get_state(config_b)

        text_a = str(state_a.values["messages"])
        text_b = str(state_b.values["messages"])

        self.assertIn("会话 A 问题", text_a)
        self.assertNotIn("会话 B 问题", text_a)
        self.assertIn("会话 B 问题", text_b)
        self.assertNotIn("会话 A 问题", text_b)

    def test_summary_thread_id_is_stable_and_user_scoped(self):
        """摘要会话 ID 稳定，并且会区分登录用户和父会话。"""

        first_id = get_summary_thread_id("user-a@example.com", "thread-1")
        same_id = get_summary_thread_id("user-a@example.com", "thread-1")
        other_user_id = get_summary_thread_id("user-b@example.com", "thread-1")
        other_thread_id = get_summary_thread_id("user-a@example.com", "thread-2")

        self.assertEqual(first_id, same_id)
        self.assertNotEqual(first_id, other_user_id)
        self.assertNotEqual(first_id, other_thread_id)
        self.assertNotIn("user-a@example.com", first_id)

    def test_async_streaming_still_emits_tutor_chunks(self):
        """异步 astream 仍然逐块返回模型输出。"""

        agent = self.make_agent(["流式答复"], ["摘要"])
        config = {"configurable": {"thread_id": "stream-test"}}

        async def collect_chunks():
            received_chunks = []
            async for chunk, metadata in agent.astream(
                {"messages": [{"role": "user", "content": "请解释 State"}]},
                config=config,
                stream_mode="messages",
            ):
                if metadata.get("langgraph_node") == "model":
                    if isinstance(chunk.content, str):
                        received_chunks.append(chunk.content)
            return received_chunks

        chunks = asyncio.run(collect_chunks())
        self.assertEqual("".join(chunks), "流式答复")


if __name__ == "__main__":
    unittest.main()
