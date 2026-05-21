"""
视觉语言模型 (VLM) 客户端
用于路线示意图、影像资料等图像审核
支持 Qwen2-VL 和 InternVL2
"""
import base64
from pathlib import Path
from PIL import Image
import io


def image_to_base64(image_path: str, max_size: int = 1024) -> str:
    """压缩图片并转为 base64，控制推理成本"""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


class Qwen2VLClient:
    """
    通过 transformers 直接加载 Qwen2-VL，适合单机部署。
    首次调用时加载模型，后续复用。
    """

    def __init__(self, model_path: str = "Qwen/Qwen2-VL-7B-Instruct",
                 device: str = None):
        from src.models.device_utils import get_device
        self.model_path = model_path
        self.device = device or get_device()
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        import torch
        self._model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_path, torch_dtype=torch.float16, device_map="auto"
        )
        self._processor = AutoProcessor.from_pretrained(self.model_path)

    def analyze_image(self, image_path: str, prompt: str,
                      max_new_tokens: int = 1024) -> str:
        self._load()
        from qwen_vl_utils import process_vision_info
        import torch

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        }]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text], images=image_inputs, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, max_new_tokens=max_new_tokens)
        generated = output_ids[:, inputs["input_ids"].shape[1]:]
        return self._processor.batch_decode(generated, skip_special_tokens=True)[0]

    def analyze_route_diagram(self, image_path: str) -> dict:
        """专用于路线示意图审核，返回结构化分析结果"""
        prompt = """请对这张路线示意图进行专业审核，分析以下几点并以JSON格式返回：
1. route_crosses_river: 路线是否跨越河流（true/false）
2. route_crosses_mountain: 路线是否穿越山体（true/false）
3. escape_routes_count: 逃生出口数量
4. escape_routes_compliant: 逃生路线是否规范（true/false）
5. influence_radius_marked: 是否标注了潜在影响半径（true/false）
6. diagram_completeness_score: 图示元素完整性评分（0-10）
7. issues: 发现的问题列表
8. suggestions: 改进建议列表

请确保输出纯JSON，不要包含其他文字。"""
        raw = self.analyze_image(image_path, prompt)
        import json
        try:
            return json.loads(raw.strip())
        except json.JSONDecodeError:
            return {"raw_analysis": raw, "parse_error": True}
