"""RAG 核心链路：HyDE 假设文档 → 混合检索 → CrossEncoder 重排 → 分批总结。

思考过程通过 thinking_callback 回调推送（stage: retrieval / hyde / reorder / summarize）。
"""
import asyncio

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from app.core.logger_handler import logger
from app.rag.reorder_service import reorder_service
from app.rag.retrievers import HybridRetriever
from app.rag.vector_store import get_vector_store
from app.utils.factory import chat_model
from app.utils.prompt_loader import load_prompt

HYDE_PROMPT = PromptTemplate.from_template(
    "基于以下问题，生成一个详细的假设性回答，我会根据你的这个假设性回答在向量数据库里检索文档：\n\n"
    "问题：{query}\n\n假设性回答："
)


class RagService:
    def __init__(self, user_id: str = None, thinking_callback=None):
        self.user_id = user_id
        self.thinking_callback = thinking_callback
        self.store = get_vector_store()
        self.retriever = None
        prompt_template = PromptTemplate.from_template(load_prompt("rag_summary_prompt"))
        self.chain = prompt_template | chat_model | StrOutputParser()

    async def _think(self, stage: str, content: str, details: dict = None):
        if not self.thinking_callback:
            return
        event = {"type": "thinking", "stage": stage, "content": content}
        if details:
            event["details"] = details
        await self.thinking_callback(event)

    async def _get_retriever(self, query: str):
        if self.retriever is None:
            weights = await HybridRetriever.get_dynamic_weights(query)
            await self._think(
                "retrieval",
                f"初始化检索器（向量权重: {weights[0]:.1f}, BM25权重: {weights[1]:.1f}）",
                {"vector_weight": weights[0], "bm25_weight": weights[1]},
            )
            self.retriever = await self.store.get_retriever(query, self.user_id)
        return self.retriever

    async def _generate_hypothetical_doc(self, query: str) -> str:
        """HyDE：让模型先写一段假设性回答，再用它去检索；失败时退回原问题。"""
        try:
            chain = HYDE_PROMPT | chat_model | StrOutputParser()
            doc = await chain.ainvoke({"query": query})
            logger.info(f"【HyDE】生成的假设性文档:\n{doc}")
            return doc
        except Exception as e:
            logger.error(f"【HyDE】生成假设性文档失败: {e}")
            return query

    async def retrieve_document(self, query: str) -> list:
        if not self.user_id:
            logger.warning("【HyDE】user_id为空，不进行任何检索")
            return []
        try:
            retriever = await self._get_retriever(query)
            await self._think("hyde", f"正在基于查询「{query}」生成假设性文档...")
            hypothetical_doc = await self._generate_hypothetical_doc(query)
            preview = hypothetical_doc[:200] + "..." if len(hypothetical_doc) > 200 else hypothetical_doc
            await self._think("hyde", "假设性文档生成完成", {"hypothetical_doc_preview": preview})

            await self._think("retrieval", "正在向量数据库中检索相关文档...")
            documents = await retriever.ainvoke(hypothetical_doc)
            logger.info(f"【HyDE】检索到 {len(documents)} 个相关文档")
            doc_previews = [
                {
                    "index": i,
                    "preview": doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content,
                    "source": doc.metadata.get("original_filename", doc.metadata.get("source", "unknown")),
                }
                for i, doc in enumerate(documents, 1)
            ]
            await self._think("retrieval", f"检索到 {len(documents)} 个相关文档", {"documents": doc_previews})
            return documents
        except Exception as e:
            logger.error(f"【HyDE】检索文档失败: {e}")
            return []

    async def rerank_documents(self, query: str, documents: list[str]) -> list[str]:
        if not documents:
            return []
        await self._think("reorder", f"正在对 {len(documents)} 个文档进行重排序...")
        result = await reorder_service.reorder_documents(query, documents)
        if not result["success"]:
            logger.warning(f"【RAG】重排序失败，保留原顺序: {result['error']}")
            return documents

        ranked = result["documents"]
        logger.info(f"【RAG】文档重排序成功，返回 {len(ranked)} 个文档")
        await self._think(
            "reorder",
            f"重排序完成，返回 {len(ranked)} 个文档",
            {"scores": [
                {
                    "rank": i,
                    "score": round(d.get("similarity", 0), 4),
                    "preview": d.get("document", "")[:100] + "..."
                    if len(d.get("document", "")) > 100 else d.get("document", ""),
                }
                for i, d in enumerate(ranked, 1)
            ]},
        )
        return [d.get("document", "") for d in ranked]

    async def _summarize_document(self, index: int, doc: str, query: str) -> str:
        await self._think("summarize", f"正在总结第 {index} 个文档...")
        return await asyncio.wait_for(
            self.chain.ainvoke({"input": query, "context": f"【参考资料{index}】:{doc}\n"}),
            timeout=30.0,
        )

    async def get_documents_and_summary(self, query: str) -> dict:
        """检索 + 重排 + 取前 3 篇分别总结，再合并成最终回答。"""
        if not self.user_id:
            return {"documents": [], "summary": "抱歉，我没有找到相关的信息。"}

        try:
            documents = await self.retrieve_document(query)
            contents = [doc.page_content for doc in documents]
            reordered = await self.rerank_documents(query, contents)
            if not reordered:
                return {"documents": [], "summary": "抱歉，我没有找到相关的信息。"}

            top_docs = reordered[:3]
            await self._think("summarize", f"正在对前 {len(top_docs)} 个最相关文档进行总结...")
            try:
                summaries = await asyncio.gather(
                    *[self._summarize_document(i, doc, query) for i, doc in enumerate(top_docs, 1)]
                )
            except asyncio.TimeoutError:
                logger.error("【RAG】生成摘要超时")
                return {"documents": reordered, "summary": "抱歉，生成摘要超时，请稍后再试。"}

            if len(summaries) == 1:
                return {"documents": reordered, "summary": summaries[0]}

            combined_context = "以下是多个文档的摘要，请综合这些信息生成最终的回答：\n\n" + "".join(
                f"【文档{i}摘要】:{summary}\n\n" for i, summary in enumerate(summaries, 1)
            )
            await self._think("summarize", "正在综合多个文档生成最终回答...")
            try:
                final_summary = await asyncio.wait_for(
                    self.chain.ainvoke({"input": query, "context": combined_context}), timeout=30.0
                )
            except asyncio.TimeoutError:
                logger.error("【RAG】生成摘要超时")
                return {"documents": reordered, "summary": "抱歉，生成摘要超时，请稍后再试。"}
            return {"documents": reordered, "summary": final_summary}
        except Exception as e:
            logger.error(f"【RAG】生成摘要失败: {e}", exc_info=True)
            return {"documents": [], "summary": "抱歉，处理您的请求时出现了错误。"}

    async def rag_summary(self, query: str) -> str:
        result = await self.get_documents_and_summary(query)
        return result.get("summary", "抱歉，处理您的请求时出现了错误。")
