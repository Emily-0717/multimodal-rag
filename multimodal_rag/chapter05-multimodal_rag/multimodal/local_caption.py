"""本地图片描述（不依赖 Vision API）。"""
from pathlib import Path

# 常见样例图片的内置描述（无 OCR 时也能检索）
_BUILTIN_CAPTIONS: dict[str, str] = {
    "请假流程图": (
        "员工请假审批流程图：员工提交《请假申请单》→ 部门负责人审批 → "
        "人力资源部备案 → 审批通过后开始休假。"
        "病假需附医院诊断证明；事假须提前一天申请；3 天以上假期需分管副总审批。"
    ),
    "组织架构图": (
        "公司组织架构图：总经理下设人力资源部、财务部、技术部、市场部、行政部。"
        "人力资源部负责招聘、考勤、薪酬、绩效考核；财务部负责预算、报销、税务、工资发放；"
        "技术部负责产品研发、技术支持、系统维护；市场部负责品牌推广、客户拓展；"
        "行政部负责办公环境、采购、后勤保障。"
    ),
}

_ocr = None


def _caption_from_sidecar(image_path: str) -> str | None:
    sidecar = Path(image_path).with_suffix(".caption.txt")
    if sidecar.exists():
        text = sidecar.read_text(encoding="utf-8").strip()
        return text if text else None
    return None


def _caption_from_builtin(image_path: str) -> str | None:
    stem = Path(image_path).stem
    for key, caption in _BUILTIN_CAPTIONS.items():
        if key in stem:
            return f"图片「{Path(image_path).name}」内容描述：{caption}"
    return None


def _caption_from_ocr(image_path: str) -> str | None:
    global _ocr
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None

    if _ocr is None:
        _ocr = RapidOCR()

    result, _ = _ocr(image_path)
    if not result:
        return None

    lines = [item[1].strip() for item in result if item[1].strip()]
    if not lines:
        return None
    return f"图片「{Path(image_path).name}」内容描述：{' '.join(lines)}"


def generate_local_caption(image_path: str) -> str:
    """生成可检索的中文图片描述。"""
    name = Path(image_path).name

    for fn in (_caption_from_sidecar, _caption_from_builtin, _caption_from_ocr):
        caption = fn(image_path)
        if caption:
            return caption

    return (
        f"图片文件「{name}」。"
        "未能自动识别文字内容，请安装 rapidocr-onnxruntime 或手动补充 .caption.txt 描述文件。"
    )
