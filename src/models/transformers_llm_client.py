"""
基于 transformers 的本地 LLM 客户端
适用于竞赛平台「大语言模型基础镜像」
直接加载模型权重，无需 Ollama 服务
"""
import json
import os
import re
from src.models.llm_client import BaseLLMClient
from src.models.device_utils import get_device, get_torch_dtype
from src.config import find_model, get_model_config


def _resolve_model_path() -> str:
    cfg = get_model_config()
    candidates = cfg.get("llm", {}).get("candidates", [
        "Qwen2.5-14B-Instruct",
        "Qwen2.5-7B-Instruct",
        "Qwen2-7B-Instruct",
    ])
    return find_model(candidates)


class TransformersLLMClient(BaseLLMClient):
    """
    单例式加载：首次 chat() 调用时初始化模型，后续复用。
    支持 Qwen2.5 系列（含 chat template）。
    """

    def __init__(self, model_path: str = None):
        self.model_path = model_path or _resolve_model_path()
        self._device = get_device()
        self._model = None
        self._tokenizer = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"[LLM] 加载中: {self.model_path}  设备: {self._device}")
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=get_torch_dtype(),
            device_map="auto",
            trust_remote_code=True,
        )
        self._model.eval()
        print("[LLM] 加载完成")

    def chat(self, messages: list[dict], temperature: float = 0.1,
             max_tokens: int = 4096) -> str:
        self._load()
        import torch

        text = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer([text], return_tensors="pt").to(self._device)

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=max(temperature, 1e-6),
                do_sample=(temperature > 0.05),
                pad_token_id=self._tokenizer.eos_token_id,
                repetition_penalty=1.05,
            )
        generated = output_ids[:, inputs["input_ids"].shape[1]:]
        return self._tokenizer.batch_decode(generated, skip_special_tokens=True)[0]

    def structured_chat(self, messages: list[dict], schema: dict = None,
                        temperature: float = 0.05) -> dict:
        """
        覆盖基类实现：更健壮的 JSON 提取，处理模型多余输出。
        """
        # 注入 JSON 输出要求
        msgs = list(messages)
        if msgs and msgs[0]["role"] == "user":
            msgs[0] = dict(msgs[0])
            msgs[0]["content"] = msgs[0]["content"].rstrip() + (
                "\n\n【重要】请只输出纯 JSON，不要任何解释性文字。"
            )

        raw = self.chat(msgs, temperature=temperature, max_tokens=2048)
        return self._extract_json(raw)

    @staticmethod
    def _extract_json(text: str) -> dict:
        """从模型输出中提取第一个完整 JSON 对象"""
        text = text.strip()
        # 去掉 markdown 代码块
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        # 找 { ... } 范围
        start = text.find("{")
        if start == -1:
            raise ValueError(f"输出中未找到 JSON: {text[:200]}")
        # 找匹配的结束括号
        depth, i = 0, start
        for i, ch in enumerate(text[start:], start=start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
        try:
            return json.loads(text[start:i + 1])
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON 解析失败: {e}\n原文: {text[:500]}")


class VLLMOpenAIClient(BaseLLMClient):
    """若平台已启动 vLLM 服务，直接调用 OpenAI 兼容接口"""

    def __init__(self, base_url: str = None, model: str = "Qwen2.5-14B-Instruct"):
        self.base_url = base_url or os.environ.get("LLM_API_BASE", "http://localhost:8001/v1")
        self.model = model

    def chat(self, messages: list[dict], temperature: float = 0.1,
             max_tokens: int = 4096) -> str:
        import requests
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            json={"model": self.model, "messages": messages,
                  "temperature": temperature, "max_tokens": max_tokens},
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def create_llm_client(backend: str = "auto", **kwargs) -> BaseLLMClient:
    """
    backend:
      "auto"         — 有 LLM_API_BASE 环境变量用 vllm，否则 transformers
      "transformers" — 直接加载权重（大语言模型基础镜像）
      "vllm"         — 调用 vLLM OpenAI 兼容接口
    """
    if backend == "auto":
        backend = "vllm" if os.environ.get("LLM_API_BASE") else "transformers"
    if backend == "transformers":
        return TransformersLLMClient(**kwargs)
    if backend == "vllm":
        return VLLMOpenAIClient(**kwargs)
    raise ValueError(f"未知后端: {backend}")
