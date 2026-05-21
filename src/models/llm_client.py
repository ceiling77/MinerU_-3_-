"""
本地 LLM 调用客户端
支持 vLLM (高吞吐) 和 Ollama (易部署) 两种后端
"""
import os
import json
import requests
from abc import ABC, abstractmethod
from typing import Optional


class BaseLLMClient(ABC):
    @abstractmethod
    def chat(self, messages: list[dict], temperature: float = 0.1,
             max_tokens: int = 4096) -> str:
        pass

    def structured_chat(self, messages: list[dict], schema: dict,
                        temperature: float = 0.1) -> dict:
        """要求模型输出符合 schema 的 JSON"""
        system_inject = (
            f"\n\n请严格按照以下 JSON Schema 输出结果，不要输出任何其他内容：\n"
            f"```json\n{json.dumps(schema, ensure_ascii=False, indent=2)}\n```"
        )
        messages = list(messages)
        messages[0]["content"] += system_inject
        raw = self.chat(messages, temperature=temperature)
        # 提取 JSON 块
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw.strip())


class OllamaClient(BaseLLMClient):
    """通过 Ollama REST API 调用本地模型"""

    def __init__(self, model: str = "qwen2.5:14b",
                 base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url

    def chat(self, messages: list[dict], temperature: float = 0.1,
             max_tokens: int = 4096) -> str:
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            },
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


class VLLMClient(BaseLLMClient):
    """通过 vLLM OpenAI 兼容接口调用"""

    def __init__(self, model: str = "Qwen/Qwen2.5-14B-Instruct",
                 base_url: str = "http://localhost:8000/v1"):
        self.model = model
        self.base_url = base_url

    def chat(self, messages: list[dict], temperature: float = 0.1,
             max_tokens: int = 4096) -> str:
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def create_llm_client(backend: str = "ollama", **kwargs) -> BaseLLMClient:
    if backend == "ollama":
        return OllamaClient(**kwargs)
    elif backend == "vllm":
        return VLLMClient(**kwargs)
    raise ValueError(f"不支持的后端: {backend}")
