"""按 prompt.yaml 中的键名读取 app/prompt/ 下的提示词文本。"""
from app.core.logger_handler import logger
from app.utils.config import prompt_config
from app.utils.path_tool import get_abstract_path


def load_prompt(prompt_type: str = "main_prompt") -> str:
    """prompt_type 取值见 app/config/prompt.yaml（main_prompt / rag_summary_prompt）。"""
    if prompt_type not in prompt_config:
        logger.error(f"【加载提示词模板】配置中不存在 {prompt_type} 类型的提示词")
        raise KeyError(f"配置中不存在 {prompt_type} 类型的提示词")
    prompt_path = get_abstract_path(prompt_config[prompt_type])
    with open(prompt_path, encoding="utf-8") as f:
        return f.read()
