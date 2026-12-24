"""Agent 执行与流式输出。

每次请求：
    build_tools(user_id, on_thinking) 绑定工具 → build_agent(tools) 建 AgentExecutor
    → 后台任务执行 astream → 思考事件经 asyncio.Queue 实时以 SSE 推给前端 → 回答逐字推送
"""
import asyncio
import json
import os
from contextlib import suppress
from typing import AsyncGenerator

from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app.agent.agent_tools import build_tools
from app.core.logger_handler import logger
from app.services import session_store
from app.utils.factory import build_chat_model
from app.utils.prompt_loader import load_prompt


def build_agent(tools: list) -> AgentExecutor:
    """创建绑定当前工具集的 AgentExecutor。"""
    llm = build_chat_model(streaming=True)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_prompt}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True, return_intermediate_steps=True)


def _to_messages(history: list[tuple[str, str]]) -> list:
    messages = []
    for user_msg, assistant_msg in history or []:
        messages.append(HumanMessage(content=user_msg))
        messages.append(AIMessage(content=assistant_msg))
    return messages


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


async def get_agent_stream_response(query: str, session_id: str, user_id: str) -> AsyncGenerator[str, None]:
    """Agent 流式响应：SSE 事件 type 为 response / thinking / error / done。"""
    thinking_queue: asyncio.Queue = asyncio.Queue()
    result = {"response": None, "error": None}
    done = asyncio.Event()

    async def on_thinking(event: dict):
        logger.info(f"【思考过程】{event.get('stage', 'unknown')}: {event.get('content', '')}")
        await thinking_queue.put(event)

    async def run_agent():
        try:
            history = await session_store.get_history(session_id, user_id)
            logger.info(f"【Agent】历史消息轮数: {len(history)}")
            executor = build_agent(build_tools(user_id, on_thinking))
            full_response = []
            async for chunk in executor.astream({
                "input": query,
                "chat_history": _to_messages(history),
                "system_prompt": load_prompt("main_prompt"),
            }):
                if "output" in chunk:
                    full_response.append(chunk["output"])
                for action, observation in chunk.get("intermediate_steps", []):
                    logger.info(
                        f"\n🧠 [Agent 思考] {action.log}\n🛠️ [调用工具] {action.tool}\n"
                        f"📥 [工具输入] {action.tool_input}\n📤 [工具结果] {observation}\n"
                    )
            result["response"] = "".join(full_response) or "抱歉，我无法理解您的请求。"
        except Exception as e:
            logger.error(f"【Agent】执行失败: {e}", exc_info=True)
            result["error"] = str(e)
        finally:
            done.set()

    task = asyncio.create_task(run_agent())
    try:
        yield _sse({"type": "response", "content": "", "session_id": session_id})

        # 持续把思考事件推给前端，直到 Agent 完成
        while not done.is_set():
            try:
                event = await asyncio.wait_for(thinking_queue.get(), timeout=0.1)
                yield _sse(event)
            except asyncio.TimeoutError:
                continue
        while not thinking_queue.empty():
            yield _sse(thinking_queue.get_nowait())

        await task
        if result["error"]:
            yield _sse({"type": "error", "content": f"错误: {result['error']}", "session_id": session_id})
            yield _sse({"type": "done"})
            return

        response = result["response"]
        await session_store.add_message(session_id, user_id, query, response)
        for char in response:
            yield _sse({"type": "response", "content": char})
            await asyncio.sleep(0.02)
        yield _sse({"type": "done", "session_id": session_id})
        logger.info(f"【Agent】处理完成，会话ID: {session_id}")
    except Exception as e:
        logger.error(f"【Agent】请求处理失败: {e}", exc_info=True)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        yield _sse({"type": "error", "content": f"错误: {e}", "session_id": session_id})
        yield _sse({"type": "done"})
