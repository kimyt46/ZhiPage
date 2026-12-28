"""视觉模型服务：把 PDF 页面截图批量发给视觉模型（OpenAI 兼容协议），返回每页文字描述。"""
import base64
import re
from pathlib import Path

from langchain_core.messages import HumanMessage

from app.core.logger_handler import logger
from app.utils.factory import vision_model as default_vision_model

_BATCH_PROMPT = """请逐页描述以下多张文档页面图片。

每张图片对应一个页面，请严格按照以下格式输出每个页面的描述：

--- Page [页码] ---
[该页的详细描述，包括文字内容、图片/图表/表格、布局结构等]

确保每个页面的描述前都有 "--- Page N ---" 标记（N为页码），不同页面的描述之间用空行隔开。"""

_TEXT_REF_TEMPLATE = "以下是一些页面已有的文本内容（仅供参考，图片中的文字更优先）:\n{refs}"
_PAGE_PATTERN = re.compile(r"--- Page (\d+) ---\s*(.*?)(?=--- Page \d+ ---|\Z)", re.DOTALL)


class VisionService:
    def __init__(self, model=None):
        self.model = model or default_vision_model

    @staticmethod
    def _encode_image(image_path: str) -> tuple[str, str]:
        mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".tiff": "image/tiff",
                    ".tif": "image/tiff", ".bmp": "image/bmp", ".gif": "image/gif", ".webp": "image/webp"}
        mime = mime_map.get(Path(image_path).suffix.lower(), "image/png")
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
        return img_b64, mime

    @staticmethod
    def _build_batch_prompt(pages: list[dict]) -> str:
        refs = [
            f"--- Page {p['page']} 已有文本 ---\n{p['text'][:800]}"
            for p in pages if p.get("text", "").strip()
        ]
        if not refs:
            return _BATCH_PROMPT
        return f"{_BATCH_PROMPT}\n\n{_TEXT_REF_TEMPLATE.format(refs='\n\n'.join(refs))}"

    @staticmethod
    def _parse_batch_response(response_text: str, expected_pages: list[int]) -> dict[int, str]:
        """优先按 --- Page N --- 标记解析，失败时退化为按行平均切分。"""
        result = {int(num): desc.strip() for num, desc in _PAGE_PATTERN.findall(response_text.strip())}
        if result and all(p in result for p in expected_pages):
            return result
        if not result:
            if len(expected_pages) == 1:
                return {expected_pages[0]: response_text.strip()}
            lines = response_text.strip().split("\n")
            per_page = max(1, len(lines) // len(expected_pages))
            for i, page in enumerate(expected_pages):
                start = i * per_page
                end = start + per_page if i < len(expected_pages) - 1 else len(lines)
                result[page] = "\n".join(lines[start:end]).strip()
            return result
        # 部分页面缺失：用第一个解析结果的文本填充
        fallback = result[next(iter(result))]
        for page in expected_pages:
            result.setdefault(page, fallback)
        return result

    async def describe_pages_batch(self, image_paths: list[str], page_numbers: list[int],
                                   existing_texts: list[str]) -> dict[int, str]:
        """批量描述多页：把多张图片以 data URL 形式放进同一条 user 消息发给视觉模型。"""
        for path in image_paths:
            if not Path(path).exists():
                logger.error(f"【视觉服务·批量】图片文件不存在: {path}")
                return {page: "" for page in page_numbers}
        try:
            images_info = []
            for path, text in zip(image_paths, existing_texts):
                img_b64, mime = self._encode_image(path)
                images_info.append((img_b64, mime, text))

            prompt = self._build_batch_prompt([
                {"page": page, "text": text} for page, (_, _, text) in zip(page_numbers, images_info)
            ])
            content = [{"type": "text", "text": prompt}] + [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{img_b64}"}}
                for img_b64, mime, _ in images_info
            ]
            response = await self.model.ainvoke([HumanMessage(content=content)])
            raw_text = str(response.content)

            result = self._parse_batch_response(raw_text, page_numbers)
            logger.info(f"【视觉服务·批量】成功解析 {len(result)} 页（页: {page_numbers}）")
            return result
        except Exception as e:
            logger.error(f"【视觉服务·批量】调用失败: {e}")
            return {
                page: (existing_texts[i] if existing_texts[i].strip() else "")
                for i, page in enumerate(page_numbers)
            }

    def compute_image_hash(self, image_path: str) -> str:
        """图片感知哈希（pHash），用于页面去重。"""
        try:
            from PIL import Image
            import imagehash
            with Image.open(image_path) as img:
                return str(imagehash.phash(img))
        except Exception as e:
            logger.warning(f"【视觉服务】计算图片哈希失败: {e}")
            return ""

    @staticmethod
    def hamming_distance(hash1: str, hash2: str) -> int:
        if not hash1 or not hash2:
            return 999
        try:
            import imagehash
            return imagehash.hex_to_hash(hash1) - imagehash.hex_to_hash(hash2)
        except Exception:
            return 999
