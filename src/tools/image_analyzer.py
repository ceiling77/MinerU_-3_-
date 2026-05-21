"""
图片类型分类工具
先用快速规则（文件名/尺寸）粗判，再用 VLM 精判
"""
from enum import Enum
from pathlib import Path
from PIL import Image


class ImageType(Enum):
    EVACUATION_ROUTE = "evacuation_route"   # 紧急疏散路线图
    ENTRY_ROUTE = "entry_route"             # 进场路线图
    AREA_OVERVIEW = "area_overview"         # 高后果区影像示意图
    SIGNATURE_PAGE = "signature_page"       # 签章/审批页
    TABLE = "table"                         # 表格截图
    OTHER = "other"


_KEYWORD_MAP = {
    "疏散": ImageType.EVACUATION_ROUTE,
    "逃生": ImageType.EVACUATION_ROUTE,
    "evacuation": ImageType.EVACUATION_ROUTE,
    "进场": ImageType.ENTRY_ROUTE,
    "路线": ImageType.ENTRY_ROUTE,
    "高后果": ImageType.AREA_OVERVIEW,
    "影像": ImageType.AREA_OVERVIEW,
    "签章": ImageType.SIGNATURE_PAGE,
    "审批": ImageType.SIGNATURE_PAGE,
}

CLASSIFY_PROMPT = """请判断这张图片属于以下哪种类型（只输出类型名称）：
- evacuation_route: 紧急疏散/逃生路线示意图
- entry_route: 进场路线图
- area_overview: 高后果区地理影像/示意图
- signature_page: 审批签章页
- table: 表格
- other: 其他

只输出类型名称，不要其他内容。"""


def classify_image_type(image_path: str, vlm=None) -> ImageType:
    """先尝试文件名关键词匹配，失败则调用 VLM"""
    name = Path(image_path).stem.lower()
    for kw, img_type in _KEYWORD_MAP.items():
        if kw in name:
            return img_type

    # 签章页通常是竖向、高度 > 宽度的扫描页
    try:
        img = Image.open(image_path)
        w, h = img.size
        if h > w * 1.2 and min(w, h) > 500:
            # 可能是扫描全页，用 VLM 判断
            pass
    except Exception:
        pass

    if vlm is None:
        return ImageType.OTHER

    try:
        result = vlm.analyze_image(image_path, CLASSIFY_PROMPT, max_new_tokens=20)
        result = result.strip().lower()
        for t in ImageType:
            if t.value in result:
                return t
    except Exception:
        pass

    return ImageType.OTHER
