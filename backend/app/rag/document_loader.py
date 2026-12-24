"""按文件扩展名选择加载器，返回 LangChain Document 列表。"""
from app.utils.file_handler import markdown_loader, pdf_loader, ppt_loader, txt_loader, word_loader
from app.utils.pdf_multimodal_loader import pdf_multimodal_loader


async def load_document(path: str, md5: str = None, user_id: str = None) -> list:
    """PDF 有 md5 与 user_id 时走多模态加载（提图 + 视觉描述），否则走纯文本加载。"""
    if path.endswith(".txt"):
        return await txt_loader(path)
    if path.endswith(".pdf"):
        if md5 and user_id:
            return await pdf_multimodal_loader(path, md5, user_id)
        return await pdf_loader(path)
    if path.endswith(".md"):
        return await markdown_loader(path)
    if path.endswith(".pptx"):
        return await ppt_loader(path)
    if path.endswith(".docx"):
        return await word_loader(path)
    return []
