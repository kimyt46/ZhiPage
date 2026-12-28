"""重排序服务：启动时检查/下载 bge-reranker-v2-m3，首次使用时懒加载 CrossEncoder。"""
import os
from pathlib import Path

import torch
from dotenv import load_dotenv
from modelscope import snapshot_download
from sentence_transformers import CrossEncoder
from tqdm import tqdm

from app.core.logger_handler import logger

load_dotenv()

DEFAULT_MODEL_PATH = r"D:\Hugging_Face\models\bge-reranker-v2-m3"
MODELSCOPE_MODEL_NAME = "BAAI/bge-reranker-v2-m3"


def find_model_path(base_path: str) -> str:
    """模型目录可能被 snapshot_download 多套一层，向下找到真正含 config.json 的目录。"""
    if (Path(base_path) / "config.json").exists():
        return base_path
    for root, _, files in os.walk(base_path):
        if "config.json" in files:
            return root
    return base_path


def check_and_download_reranker_model() -> None:
    """FastAPI 启动时调用：本地没有就从 ModelScope 下载。"""
    local_path = os.getenv("RERANKER_MODEL_PATH", DEFAULT_MODEL_PATH)
    try:
        if Path(local_path).is_dir():
            logger.info(f"✅ 检测到本地重排序模型：{local_path}")
            return
        logger.warning(f"⚠️  本地模型未找到：{local_path}，开始从魔搭社区下载：{MODELSCOPE_MODEL_NAME}")
        os.makedirs(local_path, exist_ok=True)
        with tqdm(total=100, desc="下载模型", leave=True, bar_format="{l_bar}{bar}| {n_fmt}%") as pbar:
            pbar.update(10)
            snapshot_download(model_id=MODELSCOPE_MODEL_NAME, cache_dir=local_path, revision="master")
            pbar.update(90)
        logger.info(f"✅ 模型下载完成，保存路径：{local_path}")
    except Exception as e:
        logger.error(f"❌ 模型检查失败: {e}")
        raise RuntimeError(f"重排序模型检查失败: {e}")


class ReorderService:
    def __init__(self):
        self.model_path = os.getenv("RERANKER_MODEL_PATH", DEFAULT_MODEL_PATH)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = None

    async def _get_model(self):
        if self._model is None:
            actual_path = find_model_path(self.model_path)
            logger.info(f"✅ 加载重排序模型：{actual_path}（device={self.device}）")
            self._model = CrossEncoder(actual_path, max_length=512, device=self.device, local_files_only=True)
            self._model.eval()
        return self._model

    async def reorder_documents(self, query: str, documents: list[str], thinking_callback=None) -> dict:
        """返回 {"success", "documents": [{"document", "similarity"}], "error"}，按相似度降序。"""
        try:
            if not documents:
                return {"success": True, "documents": [], "error": ""}

            if thinking_callback:
                await thinking_callback({
                    "type": "thinking", "stage": "reorder",
                    "content": f"正在计算 {len(documents)} 个文档的相关性分数...",
                })

            pairs = [(query, doc) for doc in documents]
            model = await self._get_model()
            with torch.no_grad():
                scores = model.predict(pairs, batch_size=3)

            scored = [{"document": doc, "similarity": float(score)} for doc, score in zip(documents, scores)]
            scored.sort(key=lambda item: item["similarity"], reverse=True)

            if thinking_callback:
                await thinking_callback({
                    "type": "thinking", "stage": "reorder",
                    "content": f"已计算完成 {len(documents)} 个文档的相关性分数，按分数降序排序",
                    "details": {"scores": [
                        {
                            "index": i,
                            "score": round(item["similarity"], 4),
                            "preview": item["document"][:100] + "..."
                            if len(item["document"]) > 100 else item["document"],
                        }
                        for i, item in enumerate(scored, 1)
                    ]},
                })
            return {"success": True, "documents": scored, "error": ""}
        except Exception as e:
            logger.error(f"【重排序服务】重排序失败: {e}")
            return {"success": False, "documents": [], "error": str(e)}

    @staticmethod
    async def format_reorder_result(sorted_docs: list[dict]) -> str:
        lines = ["重排序后的文档列表："]
        for i, doc in enumerate(sorted_docs, 1):
            lines.append(f"{i}. 相似度: {doc.get('similarity', 0):.4f}")
            lines.append(f"   内容: {doc.get('document', '')}")
            lines.append("")
        return "\n".join(lines)


reorder_service = ReorderService()
