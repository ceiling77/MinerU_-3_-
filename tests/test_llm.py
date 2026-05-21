"""
LLM 客户端测试
运行：python tests/test_llm.py
"""
import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_basic_chat():
    from src.models.transformers_llm_client import create_llm_client
    llm = create_llm_client(backend="auto")

    print("[测试1] 基础对话...")
    resp = llm.chat([{"role": "user", "content": "你好，请用一句话介绍你自己。"}],
                    max_tokens=128)
    print(f"  回复: {resp}")
    assert len(resp) > 5, "回复太短"
    print("  ✓ 通过")


def test_structured_output():
    from src.models.transformers_llm_client import create_llm_client, TransformersLLMClient
    llm = create_llm_client(backend="auto")

    print("\n[测试2] 结构化 JSON 输出...")
    prompt = """请对以下文本进行简单分析，以JSON格式输出：
文本：本作业指导书适用于管道焊接作业，安全等级为A级。

请输出：{"topic": "主题", "safety_level": "安全等级", "has_scope": true或false}"""

    result = llm.structured_chat([{"role": "user", "content": prompt}])
    print(f"  结果: {json.dumps(result, ensure_ascii=False)}")
    assert isinstance(result, dict), "应返回字典"
    print("  ✓ 通过")


def test_json_extraction():
    """单元测试：JSON 提取逻辑，不需要模型"""
    from src.models.transformers_llm_client import TransformersLLMClient
    print("\n[测试3] JSON 提取单元测试...")

    cases = [
        ('{"a": 1, "b": "hello"}', {"a": 1, "b": "hello"}),
        ('```json\n{"score": 8.5}\n```', {"score": 8.5}),
        ('好的，结果如下：\n{"status": "ok"}\n以上。', {"status": "ok"}),
    ]
    for text, expected in cases:
        result = TransformersLLMClient._extract_json(text)
        assert result == expected, f"提取失败: {result} != {expected}"
    print("  ✓ 通过")


if __name__ == "__main__":
    test_json_extraction()   # 无需模型，先跑

    # 以下需要模型环境
    import os
    if os.environ.get("MODEL_ROOT") or Path("/mnt/models").exists():
        test_basic_chat()
        test_structured_output()
    else:
        print("\n提示：设置 MODEL_ROOT 或在竞赛平台上运行以测试真实模型调用")
