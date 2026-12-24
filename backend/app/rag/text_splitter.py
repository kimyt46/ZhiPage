"""文本切片：直接封装 RecursiveCharacterTextSplitter，参数来自 chroma.yaml。"""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.utils.config import chroma_config

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=chroma_config["chunk_size"],
    chunk_overlap=chroma_config["chunk_overlap"],
    separators=chroma_config["separators"],
)


def split_documents(documents) -> list:
    """把加载后的 Document 列表切成 chunk 列表。"""
    return _splitter.split_documents(documents)
