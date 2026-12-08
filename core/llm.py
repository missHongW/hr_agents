"""HelloAgents 统一 LLM 接口（对应书中 7.2.3 节：自动检测机制）

设计原则：约定优于配置。
- 用户不必显式指定 provider，框架根据环境变量 / base_url / API Key 格式自动推断
- 推断出 provider 后，由 _resolve_credentials 完成差异化的参数配置
- 所有服务商都走 OpenAI 兼容接口，因此对外只有 think / invoke 两个入口
"""

import os
from typing import Iterator, Literal, Optional

from openai import OpenAI

# 支持的服务商
SUPPORTED_PROVIDERS = Literal[
    "openai", "deepseek", "qwen", "modelscope", "kimi", "zhipu",
    "ollama", "vllm", "local", "datagrand", "auto"
]


class HelloAgentsLLM:
    """
    为 HelloAgents 定制的 LLM 客户端。

    特性：
    - 参数优先，环境变量兜底
    - provider 自动检测（环境变量 > base_url > API Key 格式 > auto）
    - 流式响应为默认，提供更好的用户体验
    - 统一接口，兼容任何 OpenAI 协议的服务
    """

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        provider: Optional[SUPPORTED_PROVIDERS] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        timeout: Optional[int] = None,
        **kwargs
    ):
        # 通用参数：参数优先，环境变量兜底
        self.model = model or os.getenv("LLM_MODEL_ID")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout or int(os.getenv("LLM_TIMEOUT", "60"))
        self.kwargs = kwargs

        # 1. 显式指定优先，否则自动推断
        self.provider = provider or self._auto_detect_provider(api_key, base_url)

        # 2. 根据 provider 解析出该服务商专属的凭证与默认地址
        self.api_key, self.base_url = self._resolve_credentials(api_key, base_url)

        # 3. 模型未提供时按 provider 补默认值
        if not self.model:
            self.model = self._get_default_model()

        # 4. 校验必要参数
        if not all([self.api_key, self.base_url]):
            raise ValueError("API密钥和服务地址必须被提供或在.env文件中定义。")

        # 5. 所有服务商共用 OpenAI 客户端
        self._client = self._create_client()

    def _auto_detect_provider(self, api_key: Optional[str], base_url: Optional[str]) -> str:
        """
        自动检测 LLM 提供商，按优先级：

        1. 特定服务商的环境变量 —— 最直接、最可靠的判断依据
        2. base_url 的域名 / 端口 —— 识别云服务商与本地部署方案
        3. API Key 的格式 —— 辅助手段（存在多个服务商格式相似的可能）
        4. 默认返回 'auto'，使用通用 LLM_* 配置
        """
        # 1. 特定服务商的环境变量（最高优先级）
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        if os.getenv("DEEPSEEK_API_KEY"):
            return "deepseek"
        if os.getenv("DASHSCOPE_API_KEY"):
            return "qwen"
        if os.getenv("MODELSCOPE_API_KEY"):
            return "modelscope"
        if os.getenv("KIMI_API_KEY") or os.getenv("MOONSHOT_API_KEY"):
            return "kimi"
        if os.getenv("ZHIPU_API_KEY") or os.getenv("GLM_API_KEY"):
            return "zhipu"
        if os.getenv("OLLAMA_API_KEY") or os.getenv("OLLAMA_HOST"):
            return "ollama"
        if os.getenv("VLLM_API_KEY") or os.getenv("VLLM_HOST"):
            return "vllm"
        if os.getenv("DATAGRAND_API_KEY"):
            return "datagrand"

        actual_api_key = api_key or os.getenv("LLM_API_KEY")
        actual_base_url = base_url or os.getenv("LLM_BASE_URL")

        # 2. 根据 base_url 判断
        if actual_base_url:
            base_url_lower = actual_base_url.lower()

            # 域名匹配：云端服务商
            if "api.openai.com" in base_url_lower:
                return "openai"
            if "api.deepseek.com" in base_url_lower:
                return "deepseek"
            if "dashscope.aliyuncs.com" in base_url_lower:
                return "qwen"
            if "api-inference.modelscope.cn" in base_url_lower:
                return "modelscope"
            if "api.moonshot.cn" in base_url_lower:
                return "kimi"
            if "open.bigmodel.cn" in base_url_lower:
                return "zhipu"
            if "model-api.datagrand.com" in base_url_lower:
                return "datagrand"

            # 端口匹配：本地部署方案
            if "localhost" in base_url_lower or "127.0.0.1" in base_url_lower:
                if ":11434" in base_url_lower or "ollama" in base_url_lower:
                    return "ollama"
                if ":8000" in base_url_lower:
                    return "vllm"
                if ":8080" in base_url_lower or ":7860" in base_url_lower:
                    return "local"
                return "local"  # 其他本地端口

        # 3. 根据 API Key 格式辅助判断
        if actual_api_key:
            key_lower = actual_api_key.lower()
            if actual_api_key.startswith("ms-"):
                return "modelscope"
            if key_lower in ("ollama", "vllm", "local"):
                return key_lower
            # 智谱的密钥通常带有点号分隔的段
            if actual_api_key.endswith(".") or "." in actual_api_key[-20:]:
                return "zhipu"

        # 4. 默认使用通用配置
        return "auto"

    def _resolve_credentials(self, api_key: Optional[str], base_url: Optional[str]) -> tuple[str, str]:
        """根据 provider 解析 API Key 与 base_url，并补上各服务商的默认地址"""
        if self.provider == "openai":
            return (
                api_key or os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY"),
                base_url or os.getenv("LLM_BASE_URL") or "https://api.openai.com/v1",
            )

        if self.provider == "deepseek":
            return (
                api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv("LLM_API_KEY"),
                base_url or os.getenv("LLM_BASE_URL") or "https://api.deepseek.com",
            )

        if self.provider == "qwen":
            return (
                api_key or os.getenv("DASHSCOPE_API_KEY") or os.getenv("LLM_API_KEY"),
                base_url or os.getenv("LLM_BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1",
            )

        if self.provider == "modelscope":
            return (
                api_key or os.getenv("MODELSCOPE_API_KEY") or os.getenv("LLM_API_KEY"),
                base_url or os.getenv("LLM_BASE_URL") or "https://api-inference.modelscope.cn/v1/",
            )

        if self.provider == "kimi":
            return (
                api_key or os.getenv("KIMI_API_KEY") or os.getenv("MOONSHOT_API_KEY") or os.getenv("LLM_API_KEY"),
                base_url or os.getenv("LLM_BASE_URL") or "https://api.moonshot.cn/v1",
            )

        if self.provider == "zhipu":
            return (
                api_key or os.getenv("ZHIPU_API_KEY") or os.getenv("GLM_API_KEY") or os.getenv("LLM_API_KEY"),
                base_url or os.getenv("LLM_BASE_URL") or "https://open.bigmodel.cn/api/paas/v4",
            )

        if self.provider == "ollama":
            return (
                api_key or os.getenv("OLLAMA_API_KEY") or os.getenv("LLM_API_KEY") or "ollama",
                base_url or os.getenv("OLLAMA_HOST") or os.getenv("LLM_BASE_URL") or "http://localhost:11434/v1",
            )

        if self.provider == "vllm":
            return (
                api_key or os.getenv("VLLM_API_KEY") or os.getenv("LLM_API_KEY") or "vllm",
                base_url or os.getenv("VLLM_HOST") or os.getenv("LLM_BASE_URL") or "http://localhost:8000/v1",
            )

        if self.provider == "local":
            return (
                api_key or os.getenv("LLM_API_KEY") or "local",
                base_url or os.getenv("LLM_BASE_URL") or "http://localhost:8000/v1",
            )

        if self.provider == "datagrand":
            # Datagrand 内网网关，OpenAI 协议兼容
            return (
                api_key or os.getenv("DATAGRAND_API_KEY") or os.getenv("MODELSCOPE_API_KEY") or os.getenv("LLM_API_KEY"),
                base_url or os.getenv("DATAGRAND_BASE_URL") or os.getenv("LLM_BASE_URL") or "https://model-api.datagrand.com/v1",
            )

        # auto：完全使用通用配置，支持任何 OpenAI 兼容的服务
        return api_key or os.getenv("LLM_API_KEY"), base_url or os.getenv("LLM_BASE_URL")

    def _get_default_model(self) -> str:
        """provider 未配置模型时的默认值"""
        defaults = {
            "openai": "gpt-3.5-turbo",
            "deepseek": "deepseek-chat",
            "qwen": "qwen-plus",
            "modelscope": "Qwen/Qwen2.5-72B-Instruct",
            "kimi": "moonshot-v1-8k",
            "zhipu": "glm-4",
            "ollama": "llama3.2",
            "vllm": "meta-llama/Llama-2-7b-chat-hf",
            "local": "local-model",
            "datagrand": "deepseek-v4-flash",
        }
        if self.provider in defaults:
            return defaults[self.provider]

        # auto：根据 base_url 智能推断
        base_url_lower = (os.getenv("LLM_BASE_URL") or "").lower()
        if "modelscope" in base_url_lower:
            return "Qwen/Qwen2.5-72B-Instruct"
        if "datagrand" in base_url_lower:
            return "deepseek-v4-flash"
        if "deepseek" in base_url_lower:
            return "deepseek-chat"
        if "dashscope" in base_url_lower:
            return "qwen-plus"
        if "moonshot" in base_url_lower:
            return "moonshot-v1-8k"
        if "bigmodel" in base_url_lower:
            return "glm-4"
        if "ollama" in base_url_lower or ":11434" in base_url_lower:
            return "llama3.2"
        if ":8000" in base_url_lower or "vllm" in base_url_lower:
            return "meta-llama/Llama-2-7b-chat-hf"
        if "localhost" in base_url_lower or "127.0.0.1" in base_url_lower:
            return "local-model"
        return "gpt-3.5-turbo"

    def _create_client(self) -> OpenAI:
        """创建 OpenAI 客户端（所有服务商共用同一套协议）"""
        return OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)

    def think(self, messages: list[dict[str, str]], temperature: Optional[float] = None) -> Iterator[str]:
        """
        调用大语言模型进行思考，返回流式响应。

        Args:
            messages: 消息列表
            temperature: 温度参数，未提供时使用初始化时的值

        Yields:
            str: 流式响应的文本片段
        """
        print(f"🧠 正在调用 {self.model} 模型...")
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature if temperature is not None else self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
            )

            print("✅ 大语言模型响应成功:")
            for chunk in response:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content or ""
                if content:
                    print(content, end="", flush=True)
                    yield content
            print()  # 流式输出结束后换行

        except Exception as e:
            print(f"❌ 调用LLM API时发生错误: {e}")
            raise

    def invoke(self, messages: list[dict[str, str]], **kwargs) -> str:
        """非流式调用，返回完整响应"""
        response = self._client.chat.completions.create(
            model=kwargs.pop("model", self.model),
            messages=messages,
            temperature=kwargs.pop("temperature", self.temperature),
            max_tokens=kwargs.pop("max_tokens", self.max_tokens),
            **kwargs,
        )
        return response.choices[0].message.content

    def stream_invoke(self, messages: list[dict[str, str]], **kwargs) -> Iterator[str]:
        """think 的别名，保持向后兼容"""
        yield from self.think(messages, kwargs.get("temperature"))

    def __repr__(self) -> str:
        masked = f"{self.api_key[:6]}***" if self.api_key else "None"
        return f"HelloAgentsLLM(provider={self.provider!r}, model={self.model!r}, base_url={self.base_url!r}, api_key={masked})"


class MyLLM(HelloAgentsLLM):
    """
    自定义 Provider 示例：在自动检测之上，把 modelscope / datagrand 统一指向内网网关。

    这是 7.2.2 节「子类覆写」思路的保留版本——父类已具备自动检测能力，
    这里只演示如何为某个 provider 钉死一套私有配置。
    """

    CUSTOM_PROVIDERS = ("modelscope", "datagrand")

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        provider: Optional[str] = "auto",
        **kwargs
    ):
        if provider in self.CUSTOM_PROVIDERS:
            print("正在使用自定义的 ModelScope Provider")
            self.provider = provider
            self.model = model or os.getenv("LLM_MODEL_ID") or "deepseek-v4-flash"
            self.temperature = kwargs.pop("temperature", 0.7)
            self.max_tokens = kwargs.pop("max_tokens", None)
            self.timeout = kwargs.pop("timeout", int(os.getenv("LLM_TIMEOUT", "60")))
            self.kwargs = kwargs

            self.api_key = (
                api_key
                or os.getenv("DATAGRAND_API_KEY")
                or os.getenv("MODELSCOPE_API_KEY")
                or os.getenv("LLM_API_KEY")
            )
            self.base_url = (
                base_url
                or os.getenv("DATAGRAND_BASE_URL")
                or os.getenv("LLM_BASE_URL")
                or "https://model-api.datagrand.com/v1"
            )
            if not self.api_key:
                raise ValueError("ModelScope API key not found. Please set MODELSCOPE_API_KEY environment variable.")

            self._client = self._create_client()
        else:
            # 其余 provider 完全交给父类的自动检测逻辑
            super().__init__(
                model=model, api_key=api_key, base_url=base_url,
                provider=provider, **kwargs
            )


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    # 无需传入 provider，框架会自动检测
    llm = HelloAgentsLLM()
    print(llm)  # 观察检测到的 provider

    for chunk in llm.think([{"role": "user", "content": "你好！"}]):
        pass
