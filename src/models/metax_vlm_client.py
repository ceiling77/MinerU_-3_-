"""
VLM 客户端（沐曦 MetaX / NVIDIA 双适配）
适用于竞赛平台 vlm-metax 镜像，自动识别 maca/cuda 设备
"""
import json
import os
import re
from pathlib import Path
from src.models.device_utils import get_device, get_torch_dtype
from src.config import find_model, get_model_config


def _resolve_vlm_path() -> str:
    cfg = get_model_config()
    candidates = cfg.get("vlm", {}).get("candidates", [
        "Qwen2-VL-7B-Instruct",
        "InternVL2-8B",
        "Qwen2-VL-2B-Instruct",
        "InternVL2-4B",
    ])
    return find_model(candidates)


def _preprocess_image(image_path: str, max_size: int = 1024) -> str:
    """缩放图片至 max_size 长边，返回处理后路径（若无需缩放返回原路径）"""
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if max(w, h) <= max_size:
        return image_path
    ratio = max_size / max(w, h)
    img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    out = Path(image_path).parent / f"_resized_{Path(image_path).name}"
    img.save(str(out), quality=85)
    return str(out)


class MetaXVLMClient:
    """
    统一 VLM 接口，自动选择 Qwen2-VL 或 InternVL2 加载。
    device_map="auto" 可正确分配到 maca 或 cuda。
    """

    def __init__(self, model_path: str = None):
        self.model_path = model_path or _resolve_vlm_path()
        self._device = get_device()
        self._model = None
        self._processor = None
        self._model_type: str = None    # "qwen2vl" | "internvl"

    # ── 延迟加载 ─────────────────────────────────────────────────

    def _load(self):
        if self._model is not None:
            return
        name = Path(self.model_path).name.lower()
        if "qwen2-vl" in name or "qwen2vl" in name:
            self._load_qwen2vl()
        elif "internvl" in name:
            self._load_internvl()
        else:
            self._load_qwen2vl()    # 默认

    def _load_qwen2vl(self):
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        print(f"[VLM] 加载 Qwen2-VL: {self.model_path}  设备: {self._device}")
        self._model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_path, torch_dtype=get_torch_dtype(),
            device_map="auto", trust_remote_code=True,
        )
        self._processor = AutoProcessor.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        self._model_type = "qwen2vl"
        print("[VLM] Qwen2-VL 加载完成")

    def _load_internvl(self):
        from transformers import AutoModel, AutoTokenizer
        print(f"[VLM] 加载 InternVL2: {self.model_path}  设备: {self._device}")
        self._model = AutoModel.from_pretrained(
            self.model_path, torch_dtype=get_torch_dtype(),
            device_map="auto", trust_remote_code=True,
        )
        self._processor = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        self._model_type = "internvl"
        print("[VLM] InternVL2 加载完成")

    # ── 公共推理接口 ─────────────────────────────────────────────

    def analyze_image(self, image_path: str, prompt: str,
                      max_new_tokens: int = 1024) -> str:
        self._load()
        img_path = _preprocess_image(image_path)
        if self._model_type == "qwen2vl":
            return self._infer_qwen2vl(img_path, prompt, max_new_tokens)
        return self._infer_internvl(img_path, prompt, max_new_tokens)

    def _infer_qwen2vl(self, image_path: str, prompt: str, max_new_tokens: int) -> str:
        import torch
        # vlm-metax 镜像中工具包名可能不同，做双重尝试
        try:
            from qwen_vl_utils import process_vision_info
        except ImportError:
            try:
                from qwen_vl_utils_metax import process_vision_info
            except ImportError:
                # 最后回退：手动处理图片
                return self._infer_qwen2vl_fallback(image_path, prompt, max_new_tokens)

        messages = [{"role": "user", "content": [
            {"type": "image", "image": f"file://{os.path.abspath(image_path)}"},
            {"type": "text", "text": prompt},
        ]}]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, _ = process_vision_info(messages)
        inputs = self._processor(
            text=[text], images=image_inputs, return_tensors="pt"
        ).to(self._device)

        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=max_new_tokens)
        generated = out[:, inputs["input_ids"].shape[1]:]
        return self._processor.batch_decode(generated, skip_special_tokens=True)[0]

    def _infer_qwen2vl_fallback(self, image_path: str, prompt: str,
                                 max_new_tokens: int) -> str:
        """不依赖 qwen_vl_utils 的回退推理"""
        import torch
        from PIL import Image as PILImage
        img = PILImage.open(image_path)
        inputs = self._processor(
            text=prompt, images=img, return_tensors="pt"
        ).to(self._device)
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self._processor.batch_decode(out, skip_special_tokens=True)[0]

    def _infer_internvl(self, image_path: str, prompt: str, max_new_tokens: int) -> str:
        import torch
        from PIL import Image
        from torchvision import transforms

        img = Image.open(image_path).convert("RGB")
        tfm = transforms.Compose([
            transforms.Resize((448, 448)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
        ])
        pixel_values = tfm(img).unsqueeze(0).to(self._device, dtype=get_torch_dtype())
        question = f"<image>\n{prompt}"
        with torch.no_grad():
            resp = self._model.chat(
                self._processor, pixel_values, question,
                generation_config={"max_new_tokens": max_new_tokens},
            )
        return resp

    # ── 专用分析方法 ─────────────────────────────────────────────

    def analyze_route_diagram(self, image_path: str) -> dict:
        """路线示意图（疏散/进场/高后果区）专项审核"""
        prompt = (
            "请对这张路线/区域示意图进行安全合规审核，"
            "严格按以下JSON格式输出（不要输出任何其他文字）：\n"
            '{"route_crosses_river":true或false,'
            '"route_crosses_mountain":true或false,'
            '"escape_routes_count":数字,'
            '"escape_routes_compliant":true或false,'
            '"influence_radius_marked":true或false,'
            '"assembly_point_marked":true或false,'
            '"north_arrow_present":true或false,'
            '"scale_present":true或false,'
            '"diagram_completeness_score":0到10的数字,'
            '"issues":["问题1","问题2"],'
            '"suggestions":["建议1","建议2"]}'
        )
        raw = self.analyze_image(image_path, prompt)
        return self._parse_json_safe(raw, {
            "diagram_completeness_score": 5.0,
            "issues": [f"解析失败，原始输出: {raw[:100]}"],
            "suggestions": [],
        })

    def analyze_signature_page(self, image_path: str) -> dict:
        """签章/审批页 OCR"""
        prompt = (
            "请识别这张审批签章图片中的信息，"
            "严格按以下JSON格式输出：\n"
            '{"has_signature":true或false,'
            '"has_stamp":true或false,'
            '"signature_date":"YYYY-MM-DD或未识别",'
            '"approver_name":"姓名或未识别",'
            '"is_clear":true或false,'
            '"is_valid":true或false}'
        )
        raw = self.analyze_image(image_path, prompt)
        return self._parse_json_safe(raw, {
            "has_signature": False, "has_stamp": False,
            "signature_date": "未识别", "approver_name": "未识别",
            "is_clear": False, "is_valid": False,
        })

    def classify_image(self, image_path: str) -> str:
        """图像类型快速分类，返回类型字符串"""
        prompt = (
            "请判断这张图片的类型，只输出以下选项之一（不要其他文字）：\n"
            "evacuation_route | entry_route | area_overview | signature_page | table | other"
        )
        raw = self.analyze_image(image_path, prompt, max_new_tokens=20)
        raw = raw.strip().lower()
        for t in ("evacuation_route", "entry_route", "area_overview",
                   "signature_page", "table"):
            if t in raw:
                return t
        return "other"

    @staticmethod
    def _parse_json_safe(text: str, default: dict) -> dict:
        text = text.strip()
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
        return {**default, "raw_output": text[:200]}
