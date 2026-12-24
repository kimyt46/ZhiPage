"""模型工厂：统一通过 OpenAI 兼容协议创建聊天 / 嵌入 / 视觉模型。

- ALIYUN：base_url 指向百炼 OpenAI 兼容端点（.../compatible-mode/v1），api_key 为百炼 API Key
- OLLAMA：base_url 指向 Ollama 的 OpenAI 兼容端点（.../v1），api_key 随便填（如 "ollama"）

模块级实例在导入时创建（chat_model / embed_model / vision_model），
需要按次创建（如 Agent）时调用 build_chat_model()。
"""
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.core.logger_handler import logger

load_dotenv()

DASHSCOPE_COMPAT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def _aliyun_base_url() -> str:
    return os.getenv("ALIYUN_BASE_URL", DASHSCOPE_COMPAT_BASE_URL).rstrip("/")


def _ollama_v1() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/") + "/v1"


def build_chat_model(streaming: bool = True, model_name: str = None) -> ChatOpenAI:
    """根据 LLM_TYPE 创建聊天模型（ALIYUN=阿里云百炼 / OLLAMA=本地）。"""
    llm_type = os.getenv("LLM_TYPE", "ALIYUN").upper()
    if llm_type == "ALIYUN":
        name = model_name or os.getenv("ALIYUN_MODEL_NAME", os.getenv("CHAT_MODEL_NAME", "qwen-max"))
        logger.info(f"📦 ChatModel 使用阿里云百炼(OpenAI兼容): {name}")
        return ChatOpenAI(
            model=name,
            api_key=os.getenv("ALIYUN_ACCESS_KEY_SECRET"),
            base_url=_aliyun_base_url(),
            streaming=streaming,
            top_p=0.7,
        )
    if llm_type == "OLLAMA":
        name = model_name or os.getenv("OLLAMA_MODEL_NAME", "qwen3:7b")
        logger.info(f"📦 ChatModel 使用 Ollama(OpenAI兼容): {name}")
        return ChatOpenAI(
            model=name,
            api_key="ollama",
            base_url=_ollama_v1(),
            streaming=streaming,
            top_p=0.7,
        )
    raise ValueError(f"不支持的 LLM_TYPE: {llm_type}，可选值: ALIYUN, OLLAMA")


def build_embed_model():
    """根据 EMBED_MODEL_TYPE 创建嵌入模型（OpenAIEmbeddings）。"""
    embed_type = os.getenv("EMBED_MODEL_TYPE", "ALIYUN").upper()
    if embed_type == "ALIYUN":
        name = os.getenv("ALIYUN_EMBED_MODEL_NAME", "qwen3.7-text-embedding")
        logger.info(f"📦 EmbedModel 使用阿里云(OpenAI兼容): {name}")
        return OpenAIEmbeddings(
            model=name,
            api_key=os.getenv("ALIYUN_ACCESS_KEY_SECRET"),
            base_url=_aliyun_base_url(),
            check_embedding_ctx_length=False,
        )
    if embed_type == "OLLAMA":
        name = os.getenv("TEXT_EMBEDDING_MODEL_NAME", "qwen3-embedding:0.6b")
        logger.info(f"📦 EmbedModel 使用 Ollama(OpenAI兼容): {name}")
        return OpenAIEmbeddings(
            model=name,
            api_key="ollama",
            base_url=_ollama_v1(),
            check_embedding_ctx_length=False,
        )
    raise ValueError(f"不支持的 EMBED_MODEL_TYPE: {embed_type}，可选值: OLLAMA, ALIYUN")


def build_vision_model() -> ChatOpenAI:
    """视觉模型（用于 PDF 页面理解），未配置 VISION_MODEL_TYPE 时跟随 LLM_TYPE。"""
    vision_type = os.getenv("VISION_MODEL_TYPE", "").upper() or os.getenv("LLM_TYPE", "ALIYUN").upper()
    if vision_type == "ALIYUN":
        name = os.getenv("VISION_CHAT_MODEL_NAME") or os.getenv("CHAT_MODEL_NAME") or "qwen3-vl-plus"
        logger.info(f"🎨 VisionModel 使用阿里云百炼(OpenAI兼容): {name}")
        return ChatOpenAI(
            model=name,
            api_key=os.getenv("ALIYUN_ACCESS_KEY_SECRET"),
            base_url=_aliyun_base_url(),
            streaming=False,
            top_p=0.7,
        )
    if vision_type == "OLLAMA":
        name = os.getenv("VISION_OLLAMA_MODEL_NAME") or os.getenv("OLLAMA_MODEL_NAME") or "qwen-vl:7b"
        logger.info(f"🎨 VisionModel 使用 Ollama(OpenAI兼容): {name}")
        return ChatOpenAI(
            model=name,
            api_key="ollama",
            base_url=_ollama_v1(),
            streaming=False,
            top_p=0.7,
        )
    raise ValueError(f"不支持的 VISION_MODEL_TYPE: {vision_type}，可选值: ALIYUN, OLLAMA")


chat_model = build_chat_model()
embed_model = build_embed_model()
vision_model = build_vision_model()
