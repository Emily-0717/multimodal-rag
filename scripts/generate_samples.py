"""生成公司制度教学样例资源：PDF、流程图与组织架构图"""
from pathlib import Path

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def _write_caption_sidecar(image_path: Path, text: str) -> None:
    sidecar = image_path.with_suffix(".caption.txt")
    sidecar.write_text(text, encoding="utf-8")


def _get_chinese_font(size: int = 16):
    from PIL import ImageFont

    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def create_leave_flowchart_png():
    from PIL import Image, ImageDraw

    path = SAMPLES_DIR / "请假流程图.png"
    w, h = 720, 480
    img = Image.new("RGB", (w, h), "#F8FAFC")
    draw = ImageDraw.Draw(img)
    font = _get_chinese_font(15)
    font_title = _get_chinese_font(20)

    draw.text((220, 16), "员工请假审批流程图", fill="#1E293B", font=font_title)

    boxes = [
        (260, 60, 460, 110, "员工提交\n《请假申请单》"),
        (260, 140, 460, 190, "部门负责人\n审批"),
        (260, 220, 460, 270, "人力资源部\n备案"),
        (260, 300, 460, 350, "审批通过\n开始休假"),
    ]
    for x1, y1, x2, y2, label in boxes:
        draw.rounded_rectangle([x1, y1, x2, y2], radius=8, outline="#2563EB", width=2, fill="#EFF6FF")
        draw.multiline_text((x1 + 16, y1 + 12), label, fill="#1E293B", font=font, spacing=4)

    for y in (110, 190, 270):
        draw.line([(360, y), (360, y + 30)], fill="#64748B", width=2)
        draw.polygon([(360, y + 30), (354, y + 22), (366, y + 22)], fill="#64748B")

    draw.text((40, 400), "说明：病假需附医院诊断证明；事假须提前一天申请；", fill="#475569", font=font)
    draw.text((40, 430), "      3 天以上假期需分管副总审批。", fill="#475569", font=font)

    img.save(path)
    print(f"[INFO] 创建请假流程图: {path}")
    _write_caption_sidecar(
        path,
        "员工请假审批流程图：员工提交《请假申请单》→ 部门负责人审批 → "
        "人力资源部备案 → 审批通过后开始休假。"
        "病假需附医院诊断证明；事假须提前一天申请；3 天以上假期需分管副总审批。",
    )


def create_org_chart_png():
    from PIL import Image, ImageDraw

    path = SAMPLES_DIR / "组织架构图.png"
    w, h = 800, 520
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    font = _get_chinese_font(14)
    font_title = _get_chinese_font(20)

    draw.text((300, 16), "公司组织架构图", fill="#1E293B", font=font_title)

    def box(x, y, text, color="#2563EB"):
        bw, bh = 140, 44
        draw.rounded_rectangle([x, y, x + bw, y + bh], radius=6, outline=color, width=2, fill="#EFF6FF")
        draw.text((x + 12, y + 12), text, fill="#1E293B", font=font)

    box(330, 60, "总经理")
    for i, dept in enumerate(["人力资源部", "财务部", "技术部", "市场部", "行政部"]):
        x = 40 + i * 150
        box(x, 180, dept)
        draw.line([(400, 104), (x + 70, 180)], fill="#94A3B8", width=2)

    draw.text((40, 280), "各部门职责概要：", fill="#334155", font=font)
    notes = [
        "人力资源部：招聘、考勤、薪酬、绩效考核",
        "财务部：预算、报销、税务、工资发放",
        "技术部：产品研发、技术支持、系统维护",
        "市场部：品牌推广、客户拓展、商务合作",
        "行政部：办公环境、采购、后勤保障",
    ]
    for i, note in enumerate(notes):
        draw.text((40, 310 + i * 28), f"• {note}", fill="#475569", font=font)

    img.save(path)
    print(f"[INFO] 创建组织架构图: {path}")
    _write_caption_sidecar(
        path,
        "公司组织架构图：总经理下设人力资源部、财务部、技术部、市场部、行政部。"
        "人力资源部负责招聘、考勤、薪酬、绩效考核；财务部负责预算、报销、税务、工资发放；"
        "技术部负责产品研发、技术支持、系统维护；市场部负责品牌推广、客户拓展；"
        "行政部负责办公环境、采购、后勤保障。",
    )


def create_benefits_pdf():
    from fpdf import FPDF

    path = SAMPLES_DIR / "员工福利手册.pdf"
    font_path = "C:/Windows/Fonts/msyh.ttc"
    if not Path(font_path).exists():
        font_path = "C:/Windows/Fonts/simhei.ttf"

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=20)

    # 封面
    pdf.add_page()
    pdf.add_font("cn", "", font_path)
    pdf.set_font("cn", size=28)
    pdf.ln(80)
    pdf.cell(0, 16, "员工福利手册", align="C")
    pdf.ln(20)
    pdf.set_font("cn", size=14)
    pdf.cell(0, 10, "2026 年度版", align="C")
    pdf.ln(10)
    pdf.cell(0, 10, "人力资源部 编制", align="C")

    # 内容页
    pdf.add_page()
    pdf.set_left_margin(20)
    pdf.set_right_margin(20)
    pdf.set_font("cn", size=12)
    sections = [
        ("第一章 节日福利", [
            "公司在春节、端午节、中秋节等传统节日向全体员工发放节日礼品或礼金，具体标准由人力资源部另行通知。",
        ]),
        ("第二章 健康体检", [
            "正式员工每年享受一次免费健康体检，体检机构及时间由行政部统一安排，员工也可选择指定合作医院。",
        ]),
        ("第三章 培训与发展", [
            "公司提供内外部培训机会，包括：新员工入职培训（入职首周内完成）、",
            "专业技能提升课程、管理能力培训（面向骨干员工）、外部行业会议及认证考试补贴。",
        ]),
        ("第四章 团建与关怀", [
            "各部门每季度可组织一次团队建设活动，费用由公司承担。",
            "员工生日当月可领取生日礼金 200 元。女员工享受三八妇女节半天假期及礼品。",
        ]),
        ("第五章 联系方式", [
            "福利咨询：hr-benefits@company.com",
            "行政后勤：admin@company.com",
            "内线电话：8001（人力资源部）",
        ]),
    ]
    for title, lines in sections:
        pdf.set_font("cn", size=14)
        pdf.ln(6)
        pdf.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("cn", size=12)
        for line in lines:
            pdf.multi_cell(0, 8, line, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    pdf.output(str(path))
    print(f"[INFO] 创建福利手册 PDF: {path}")


def cleanup_old_samples():
    old_files = [
        "rag_intro.md",
        "chunking_demo.md",
        "optimization_notes.md",
        "sample.pdf",
        "architecture.png",
        "bike.png",
    ]
    for name in old_files:
        p = SAMPLES_DIR / name
        if p.exists():
            p.unlink()
            print(f"[INFO] 删除旧样例: {p}")


if __name__ == "__main__":
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_old_samples()
    create_leave_flowchart_png()
    create_org_chart_png()
    create_benefits_pdf()
