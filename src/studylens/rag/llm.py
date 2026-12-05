"""
DeepSeek 聊天模型初始化

配置全部来自环境变量，不硬编码任何密钥：
- DEEPSEEK_API_KEY   必填
- DEEPSEEK_BASE_URL  可选，默认 https://api.deepseek.com
- DEEPSEEK_MODEL     可选，默认 deepseek-chat
"""
import os

from dotenv import load_dotenv

from studylens.paths import PROJECT_ROOT

# 与项目现有配置方式保持一致：加载根目录 .env
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"


def get_chat_model(temperature=0.2, timeout=60, max_retries=2):
    """
    创建 DeepSeek 聊天模型（OpenAI 兼容接口）。

    Args:
        temperature: 生成随机性，0 更稳定
        timeout: 单次请求超时时间（秒）
        max_retries: 请求失败重试次数
    """

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError(
            "没有找到 DEEPSEEK_API_KEY，请在 .env 中配置后再使用问答功能"
        )

    base_url = os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)
    model_name = os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL)

    # 延迟导入：缺少 langchain-openai 时，不影响其他模块导入和 Mock 测试，
    # 只有真正创建模型时才给出明确的依赖提示
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ImportError(
            "缺少依赖 langchain-openai，请先安装后再使用问答功能"
        ) from exc

    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model_name,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
    )
