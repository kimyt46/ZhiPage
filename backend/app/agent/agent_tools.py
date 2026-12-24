"""Agent 工具集：每次请求用 build_tools(user_id, thinking_callback) 创建，user_id 通过闭包传入。"""
import datetime

from langchain_core.tools import tool

from app.core.logger_handler import logger
from app.rag.rag_service import RagService
from app.rag.reorder_service import reorder_service


def build_tools(user_id: str, thinking_callback=None) -> list:
    """构造绑定当前用户 / 思考回调的工具列表（替代原来的全局 ContextVar）。"""

    @tool(description="用于从向量数据库里检索文档并生成摘要，返回包含文档列表和摘要的结果。"
                      "返回格式为：'摘要: [摘要内容]\\n\\n检索到的文档列表:\\n1. [文档1内容]...'。"
                      "注意：文档已经过自动重排序，无需再调用重排序工具")
    async def rag_summary_tools(query: str) -> str:
        """RAG 检索 + 重排 + 摘要。"""
        result = await RagService(user_id, thinking_callback=thinking_callback).get_documents_and_summary(query)
        lines = [f"摘要: {result.get('summary', '')}", "", "检索到的文档列表（已重排序）:"]
        lines += [f"{i}. {doc}" for i, doc in enumerate(result.get("documents", []), 1)]
        return "\n".join(lines)

    @tool(description="用于对文档列表进行重排序，传入查询语句query和文档列表documents，返回重排序后的文档列表，"
                      "包含文档内容和相似度。注意：rag_summary_tools已内置重排序功能，通常不需要单独调用此工具")
    async def reorder_documents_tools(query: str, documents: list[str]) -> str:
        """重排序文档。"""
        result = await reorder_service.reorder_documents(query, documents, thinking_callback=thinking_callback)
        if not result["success"]:
            return f"重排序失败: {result['error']}"
        formatted = await reorder_service.format_reorder_result(result["documents"])
        logger.info(formatted)
        return formatted

    @tool(description="用于获取天气信息，需要提供城市名称作为参数，你需要从用户输入中提取城市名称，是str类型")
    async def get_weather_tools(city: str) -> str:
        """获取天气（示例桩实现）。"""
        return f"【{city}】的天气是晴朗的" if city else "请提供城市名称"

    @tool(description="用于获取当前年月日时分的工具")
    async def what_time_is_now() -> str:
        """返回当前时间。"""
        return f"当前时间是：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}"

    @tool(description="当用户明确询问自己的用户ID时调用，返回当前登录用户的ID")
    async def get_current_user_id_tool() -> str:
        """返回当前用户 ID（来自请求上下文，模型无需传参）。"""
        return f"当前用户ID: {user_id}"

    return [
        rag_summary_tools,
        reorder_documents_tools,
        get_weather_tools,
        what_time_is_now,
        get_current_user_id_tool,
    ]
