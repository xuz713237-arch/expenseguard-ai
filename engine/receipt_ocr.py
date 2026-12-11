"""Receipt / claim-form photo recognition: image -> expense rows.

Two recognition paths:
  * Local OCR (RapidOCR, runs on the server, free, no API key) + rule-based field parsing.
    Handles two layouts:
      - a single receipt/invoice  -> one expense row
      - a claim form with a table (报销单) -> one row per table line
  * Vision LLM (when an API key for a vision-capable model is configured) -> reads the
    image directly and returns structured JSON. Falls back to local OCR on failure.

Output columns match engine.compliance.standardize(), so recognised rows go straight
into the compliance engine.
"""  # 模块说明结束：本文件把收据 / 报销单图片识别成报销表格的行
from __future__ import annotations  # 让类型注解延迟解析

import base64  # base64：把图片编码成文字，发给 AI 看图模型
import io  # io：在内存里读写图片数据
import re  # re：正则表达式，用来找日期、金额等
from datetime import date  # date：日期类型
from typing import Dict, List, Optional, Tuple  # 类型注解用的类型

import pandas as pd  # pandas：生成表格

from .llm import LLMConfig, extract_json  # 从同包导入：大模型配置、提取 JSON 函数

EXPENSE_COLUMNS = ["claim_id", "employee", "department", "date", "submission_date", "category", "amount",  # 输出表格的列名，和 compliance.py 的标准字段一致
                   "description", "receipt", "preapproved", "attendees", "nights", "justification", "source"]  # （续）最后的 source 记录来自哪张图片

# Guessing an expense category from receipt text (first match wins)；根据单据上的文字猜类别（按顺序匹配，先匹配到的优先）；Guessing an expense category from receipt text
CATEGORY_HINTS = [  # 猜类别的提示词表开始
    ("Accommodation", ["hotel", "resort", "nights", "check-in", "酒店", "宾馆", "住宿", "客房"]),  # 住宿：hotel、酒店……
    ("Airfare", ["airline", "airways", "flight", "boarding", "机票", "航空", "航班"]),  # 机票：flight、航空……
    ("Local Transportation", ["taxi", "uber", "mtr", "fare", "toll", "的士", "出租", "打车", "地铁", "车费"]),  # 市内交通：taxi、的士……
    ("Client Entertainment", ["entertainment", "招待", "宴请"]),  # 客户招待
    ("Office Supplies", ["stationery", "office", "printer", "文具", "办公", "打印"]),  # 办公用品
    ("Meals", ["restaurant", "cafe", "café", "kitchen", "dining", "meal", "food", "lunch", "dinner",  # 餐费：restaurant、餐厅、茶……
               "餐厅", "餐", "饭", "茶", "食", "咖啡"]),  # （续：中文关键词）
]  # 提示词表结束

TOTAL_WORDS = ["合计", "总计", "总额", "总金额", "实付", "应付", "实收", "价税合计", "小计",  # 表示“总金额”的词，用来找出单据的总价
               "grand total", "total", "amount due", "balance due", "amount paid"]  # （续：英文写法）

# Claim-form table headers -> standard fields；报销单表格的表头词 → 标准字段；Claim-form table headers -> standard fields
HEADER_WORDS = {  # 表头词表开始
    "date": ["日期", "date"],  # 日期列
    "category": ["费用类别", "类别", "费用类型", "项目", "category", "type"],  # 类别列
    "description": ["事由", "说明", "用途", "摘要", "description", "details", "purpose"],  # 事由列
    "amount": ["金额", "amount", "total"],  # 金额列
    "receipt": ["发票", "收据", "单据", "receipt", "invoice"],  # 发票列
    "attendees": ["人数", "attendees", "pax"],  # 人数列
}  # 表头词表结束

META_PATTERNS = {  # 从报销单抬头读取信息的正则（冒号后面的内容）
    "employee": r"(?:报销人|申请人|姓名|员工|claimant|employee|name)\s*[:：]\s*(\S+)",  # 报销人
    "department": r"(?:部门|department|dept)\s*[:：]\s*(\S+)",  # 部门
    "submission_date": r"(?:提交日期|报销日期|申请日期|submission date|date submitted)\s*[:：]\s*([\d/\-.年月日]+)",  # 提交日期
}  # 正则表结束

DATE_RES = [  # 两种日期写法的正则
    re.compile(r"(20\d{2})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})"),      # 2026-10-15, 2026年10月15日；年在前：2026-10-15、2026年10月15日
    re.compile(r"(\d{1,2})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(20\d{2})"),        # 16/10/2026 (day first)；日在前：16/10/2026
]  # 列表结束
AMOUNT_RE = re.compile(r"(?<![\d])(\d{1,3}(?:[,.\s]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)(?![\d])")  # 金额的正则：支持千分位（1,580.00）和普通数字（238.50）


# --------------------------------------------------------------------------；分隔线
# Image helpers；第一部分：图片处理；Image helpers
# --------------------------------------------------------------------------；分隔线
def prepare_image(data: bytes, max_side: int = 1800) -> Tuple[bytes, "object"]:  # 预处理图片：转正方向、缩小尺寸；返回 JPEG 数据和图片对象
    """Fix phone-photo rotation (EXIF) and downscale very large photos. Returns (jpeg_bytes, PIL image)."""  # 说明：按手机照片的方向信息（EXIF）转正，太大的照片先缩小
    from PIL import Image, ImageOps  # PIL（Pillow）：Python 的图片处理库

    img = Image.open(io.BytesIO(data))  # 从内存数据打开图片
    img = ImageOps.exif_transpose(img).convert("RGB")  # 按 EXIF 方向转正，并统一转成 RGB 彩色
    if max(img.size) > max_side:  # 最长边超过 1800 像素
        img.thumbnail((max_side, max_side))  # 按比例缩小
    buf = io.BytesIO()  # 准备内存文件
    img.save(buf, format="JPEG", quality=90)  # 存成 JPEG 格式（质量 90）
    return buf.getvalue(), img  # 返回 JPEG 数据和图片对象


_ENGINE = None  # 文字识别引擎（全局只加载一次）


def get_ocr_engine():  # 取得文字识别引擎
    global _ENGINE  # 声明要修改全局变量
    if _ENGINE is None:  # 还没加载过
        from rapidocr_onnxruntime import RapidOCR  # 导入 RapidOCR（中英文文字识别库）

        _ENGINE = RapidOCR()  # 加载模型（第一次较慢，之后直接复用）
    return _ENGINE  # 返回引擎


def run_ocr(img) -> List[Dict]:  # 对图片做文字识别，返回每段文字及其位置
    """Returns OCR items: {text, conf, x0, x1, y0, y1, cx, cy, h, slope}."""  # 说明：每项包括文字、可信度、左右上下边界、中心点、高度、倾斜斜率
    import numpy as np  # numpy：把图片转成数字矩阵

    result, _ = get_ocr_engine()(np.asarray(img))  # 运行识别，result 是“文字框、文字、可信度”的列表
    items = []  # 结果列表
    for box, text, conf in result or []:  # 逐个识别出的文字框
        xs, ys = [p[0] for p in box], [p[1] for p in box]  # 文字框四个角的 x 坐标和 y 坐标
        dx = box[1][0] - box[0][0]  # 上边缘的水平距离
        items.append({  # 添加一项
            "text": str(text).strip(), "conf": float(conf),  # 文字内容和可信度
            "x0": min(xs), "x1": max(xs), "y0": min(ys), "y1": max(ys),  # 左、右、上、下边界
            "cx": sum(xs) / 4, "cy": sum(ys) / 4, "h": max(ys) - min(ys),  # 中心点坐标和高度
            "slope": (box[1][1] - box[0][1]) / dx if dx > 0 else 0.0,  # 上边缘的斜率（用来估计照片倾斜角度）
        })  # 添加结束
    return [i for i in items if i["text"]]  # 去掉空文字后返回


def group_rows(items: List[Dict], tol_factor: float = 0.55) -> List[List[Dict]]:  # 把文字框按“同一行”分组
    """Cluster OCR boxes into visual lines. Photos are often slightly tilted, so first estimate the
    tilt from the text boxes' top edges and straighten the vertical positions before clustering."""  # 把位置校正后再分行
    if not items:  # 没有识别出任何文字
        return []  # 返回空列表
    wide = sorted(i["slope"] for i in items if i["x1"] - i["x0"] > 2 * max(i["h"], 1))  # 取比较宽的文字框（宽度大于 2 倍高度）的斜率，排序
    tilt = wide[len(wide) // 2] if wide else 0.0  # 取中位数作为整张照片的倾斜度（中位数不容易被个别错误影响）
    for i in items:  # 逐个文字框
        i["cy_adj"] = i["cy"] - tilt * i["cx"]  # 校正后的纵坐标 = 原纵坐标 − 倾斜度 × 横坐标
    med_h = sorted(i["h"] for i in items)[len(items) // 2] or 20  # 文字框高度的中位数，作为“一行”的参考高度
    rows: List[List[Dict]] = []  # 分好的行
    for it in sorted(items, key=lambda i: i["cy_adj"]):  # 按校正后的纵坐标从上到下处理
        if rows and abs(it["cy_adj"] - sum(r["cy_adj"] for r in rows[-1]) / len(rows[-1])) <= med_h * tol_factor:  # 和上一行的平均高度相差不超过 0.55 个行高
            rows[-1].append(it)  # 归入上一行
        else:  # 否则
            rows.append([it])  # 开始新的一行
    return [sorted(r, key=lambda i: i["x0"]) for r in rows]  # 每行内按从左到右排序后返回


# --------------------------------------------------------------------------；分隔线
# Field parsing helpers；第二部分：读字段的小工具；Field parsing helpers
# --------------------------------------------------------------------------；分隔线
def parse_amount(text: str) -> Optional[float]:  # 从文字里读出金额
    """'HK$1,580.00' -> 1580.0 ; '2.350.00' (OCR read comma as dot) -> 2350.0 ; '3,476' -> 3476."""  # 说明：HK$1,580.00 → 1580；识别把逗号看成点的 2.350.00 → 2350
    cands = []  # 候选金额列表
    for m in AMOUNT_RE.finditer(text.replace(" ", "")):  # 去掉空格后，逐个匹配金额正则
        raw = m.group(1)  # 匹配到的数字文字
        seps = [i for i, ch in enumerate(raw) if ch in ",."]  # 找出所有逗号和点的位置
        if seps and len(raw) - seps[-1] - 1 in (1, 2):  # last separator is the decimal point；最后一个分隔符后面只有 1-2 位数字，说明它是小数点
            whole = re.sub(r"[,.]", "", raw[: seps[-1]])  # 小数点前面的部分去掉所有逗号和点
            num = f"{whole}.{raw[seps[-1] + 1:]}"  # 拼成标准的小数
        else:  # 否则没有小数
            num = re.sub(r"[,.]", "", raw)  # 去掉所有逗号和点
        try:  # 尝试转换
            cands.append(float(num))  # 转成小数加入候选
        except ValueError:  # 转换失败
            pass  # 忽略
    return max(cands) if cands else None  # 返回最大的金额（通常是总价）；没有则返回 None


def parse_date(text: str) -> Optional[str]:  # 从文字里读出日期，返回 YYYY-MM-DD 格式
    m = DATE_RES[0].search(text)  # 先试“年在前”的写法
    if m:  # 如果找到
        y, mo, d = map(int, m.groups())  # 依次是年、月、日
    else:  # 否则
        m = DATE_RES[1].search(text)  # 试“日在前”的写法
        if not m:  # 也没找到
            return None  # 返回 None
        d, mo, y = map(int, m.groups())  # 依次是日、月、年
    try:  # 尝试生成日期
        return date(y, mo, d).isoformat()  # 返回标准格式的日期文字
    except ValueError:  # 日期不合法（例如 13 月）
        return None  # 返回 None


def detect_currency(text: str) -> str:  # 判断单据的币种
    t = text.upper()  # 转大写
    if "HK$" in t or "HKD" in t or "港币" in text or "港幣" in text:  # 出现 HK$、HKD、港币
        return "HKD"  # 港币
    if "RMB" in t or "CNY" in t or "¥" in text or "元" in text or "人民币" in text:  # 出现 RMB、CNY、¥、元、人民币
        return "CNY"  # 人民币
    if "US$" in t or "USD" in t:  # 出现 US$、USD
        return "USD"  # 美元
    return ""  # 看不出来


def guess_category(text: str) -> str:  # 根据单据文字猜测报销类别
    low = text.lower()  # 转小写
    for cat, words in CATEGORY_HINTS:  # 按顺序检查每个类别
        if any(w in low for w in words):  # 出现了这个类别的任意一个提示词
            return cat  # 返回这个类别
    return ""  # 猜不出来，返回空（需要人工补上）


def _int_after(pattern: str, text: str) -> Optional[int]:  # 按正则找出一个整数（例如人数、晚数）
    m = re.search(pattern, text, re.I)  # 不区分大小写查找
    return int(m.group(1)) if m else None  # 找到则转成整数，否则返回 None


def _has_total_word(text: str) -> bool:  # 判断一行文字里有没有“合计 / 总计 / TOTAL”等词
    low = text.lower().replace(" ", "")  # 转小写并去掉空格
    return any(w.replace(" ", "") in low for w in TOTAL_WORDS)  # 任意一个总金额词出现即为 True


# --------------------------------------------------------------------------；分隔线
# Layout 1: claim form with a table；第三部分：解析报销单（带表格）；Layout 1: claim form with a table
# --------------------------------------------------------------------------；分隔线
def _find_header(rows: List[List[Dict]]) -> Tuple[Optional[int], Dict[str, Dict]]:  # 找出表格的表头行，返回（行号, 字段 → 表头文字框）
    for idx, row in enumerate(rows):  # 逐行检查
        found: Dict[str, Dict] = {}  # 这一行找到的表头
        for it in row:  # 逐个文字框
            low = it["text"].lower()  # 转小写
            for field, words in HEADER_WORDS.items():  # 逐个字段的表头词
                if field not in found and any(low.startswith(w) or w in low for w in words) and len(low) <= 12:  # 这个字段还没找到、文字以表头词开头或包含它，并且文字不长（表头一般很短）
                    found[field] = it  # 记下这个字段的表头位置
                    break  # 一个文字框只对应一个字段
        if len(found) >= 3 and "amount" in found:  # 至少找到 3 个表头，并且包含“金额”
            return idx, found  # 认定这一行是表头
    return None, {}  # 没找到表头，说明不是报销单


def parse_claim_form(rows: List[List[Dict]], full_text: str) -> Optional[Dict]:  # 解析报销单：每行明细生成一笔报销
    h_idx, header = _find_header(rows)  # 先找表头
    if h_idx is None:  # 没有表头
        return None  # 不是报销单，返回 None（改按收据处理）
    cols = sorted(header.items(), key=lambda kv: kv[1]["x0"])  # 表头按从左到右排序
    meta = {k: (re.search(p, full_text, re.I).group(1) if re.search(p, full_text, re.I) else "")  # 从全文里读出报销人、部门、提交日期
            for k, p in META_PATTERNS.items()}  # （对每个抬头字段做一次）
    lines, form_total = [], None  # 明细列表、单据合计
    for row in rows[h_idx + 1:]:  # 从表头下一行开始逐行处理
        row_text = " ".join(i["text"] for i in row)  # 这一行的完整文字
        if _has_total_word(row_text):  # 这一行有“合计”
            form_total = parse_amount(row_text)  # 记下合计金额
            break  # 明细到此结束
        cells: Dict[str, str] = {}  # 这一行各列的内容
        for it in row:  # 逐个文字框
            # assign each box to the header column whose left edge is nearest on its left side；把每个文字框归到左边缘最接近的表头所在的列
            field = min(cols, key=lambda kv: abs(it["x0"] - kv[1]["x0"]))[0]  # 找左边缘距离最近的表头
            cells[field] = (cells.get(field, "") + " " + it["text"]).strip()  # 把文字加到这一列（同一格有多段文字时用空格连接）
        amount = parse_amount(cells.get("amount", ""))  # 读出这一行的金额
        if amount is None:  # 没有金额
            continue  # 跳过（可能是空行）
        if not any(cells.get(f) for f in ("date", "category", "description")):  # 只有金额、没有日期 / 类别 / 事由
            form_total = amount  # an amount with nothing else on the line is the form's total；说明这是合计行（没写“合计”二字）
            break  # 结束
        rec = cells.get("receipt", "")  # 发票列的内容
        lines.append({  # 添加一笔明细
            "date": parse_date(cells.get("date", "")) or "",  # 日期
            "category": cells.get("category", ""),  # 类别
            "description": cells.get("description", ""),  # 事由
            "amount": amount,  # 金额
            "receipt": None if not rec else rec.strip().lower() in {"有", "是", "y", "yes", "√", "✓", "attached"},  # 发票：有 / 是 / √ 为 True，其他为 False，空为 None
            "attendees": _int_after(r"(\d+)", cells.get("attendees", "")) if cells.get("attendees") else None,  # 人数（如果有这一列）
            "conf": min(i["conf"] for i in row),  # 这一行识别的最低可信度
        })  # 添加结束
    if not lines:  # 一行明细都没有
        return None  # 不当作报销单
    return {"layout": "Claim form", "meta": meta, "lines": lines, "form_total": form_total}  # 返回：单据类型、抬头信息、明细、合计


# --------------------------------------------------------------------------；分隔线
# Layout 2: single receipt / invoice；第四部分：解析单张收据；Layout 2: single receipt / invoice
# --------------------------------------------------------------------------；分隔线
def parse_receipt(rows: List[List[Dict]], full_text: str) -> Dict:  # 解析收据：整张收据生成一笔报销
    row_texts = [" ".join(i["text"] for i in r) for r in rows]  # 每一行的文字
    merchant = row_texts[0] if row_texts else ""  # 第一行通常是商家名
    amount = None  # 总金额，先设为空
    for k, t in enumerate(row_texts):  # prefer the last "total" line (subtotal comes before total)；逐行查找，取最后一个“合计 / TOTAL”行的金额（小计通常在合计前面）
        if _has_total_word(t):  # 这一行有总金额词
            a = parse_amount(t) or (parse_amount(row_texts[k + 1]) if k + 1 < len(row_texts) else None)  # 读这一行的金额；这一行没有数字时读下一行
            if a is not None:  # 读到了
                amount = a  # 记为总金额
    if amount is None:  # 没找到总金额
        amounts = [a for a in (parse_amount(t) for t in row_texts if not parse_date(t)) if a is not None]  # 退而求其次：取所有非日期行里的金额
        amount = max(amounts) if amounts else None  # 用最大的那个
    route = ""  # 行程说明（的士收据用），默认为空
    m_from = re.search(r"from\s*[:：]\s*(.+)", full_text, re.I)  # 找 “From: 起点”
    m_to = re.search(r"\bto\s*[:：]\s*(.+)", full_text, re.I)  # 找 “To: 终点”
    if m_from and m_to:  # 起点终点都有
        route = f" ({m_from.group(1).splitlines()[0].strip()} → {m_to.group(1).splitlines()[0].strip()})"  # 拼成“（起点 → 终点）”
    return {  # 返回解析结果
        "layout": "Receipt",  # 单据类型：收据
        "meta": {k: (re.search(p, full_text, re.I).group(1) if re.search(p, full_text, re.I) else "")  # 抬头信息（收据一般没有报销人）
                 for k, p in META_PATTERNS.items() if k != "employee"},  # （对部门、提交日期各找一次）
        "lines": [{  # 明细（收据只有一行）
            "date": parse_date(full_text) or "",  # 日期：全文中第一个日期
            "category": guess_category(full_text),  # 类别：根据关键词猜测
            "description": (merchant + route).strip(),  # 描述：商家名加行程
            "amount": amount,  # 金额：总金额
            "receipt": True,  # the photo itself is the receipt；收据本身就是凭证，所以“有收据”
            "attendees": _int_after(r"(?:人数|pax|guests?|covers?)\s*[:：]?\s*(\d+)", full_text),  # 人数：找“人数 / pax / guests”后面的数字
            "nights": _int_after(r"(?:nights?|晚数|入住天数)\s*[:：]?\s*(\d+)", full_text),  # 晚数：找“nights / 晚数”后面的数字
            "conf": min((i["conf"] for r in rows for i in r), default=0),  # 整张收据识别的最低可信度
        }],  # 明细结束
        "currency": detect_currency(full_text),  # 币种
    }  # 返回结束


def recognise_ocr(img) -> Dict:  # 本地识别的总流程
    items = run_ocr(img)  # 识别文字
    rows = group_rows(items)  # 分行
    full_text = "\n".join(" ".join(i["text"] for i in r) for r in rows)  # 把所有行拼成全文
    parsed = parse_claim_form(rows, full_text) or parse_receipt(rows, full_text)  # 先按报销单解析，不是报销单就按收据解析
    parsed["raw_text"] = full_text  # 附上识别出的原文（网页上显示给用户核对）
    parsed["method"] = "Local OCR"  # 记录识别方式
    parsed.setdefault("currency", detect_currency(full_text))  # 没有币种时补上
    return parsed  # 返回结果


# --------------------------------------------------------------------------；分隔线
# Vision LLM path；第五部分：AI 看图识别；Vision LLM path
# --------------------------------------------------------------------------；分隔线
VISION_PROMPT = """You read photos of receipts, invoices and employee expense claim forms (English or Chinese).
Return ONLY a JSON object:
{"layout": "Receipt" | "Claim form",
 "employee": str, "department": str, "submission_date": "YYYY-MM-DD" | "",
 "currency": "HKD" | "CNY" | "USD" | ...,
 "lines": [ {"date": "YYYY-MM-DD", "category": str, "description": str, "amount": number,
             "receipt": true|false|null, "attendees": int|null, "nights": int|null} ],
 "raw_text": str (all text you can read, line by line)}
For a single receipt return exactly one line whose amount is the final total paid, description = merchant name,
receipt = true. For a claim form return one line per table row (exclude the total row).
Dates on Hong Kong / Chinese documents are day-first (16/10/2026 = 2026-10-16). Use "" or null when unreadable."""  # 上面这段多行字符串是给 AI 看图模型的提示词：说明要返回的 JSON 格式、收据和报销单分别怎么处理、日期按日在前理解


def recognise_llm(jpeg: bytes, cfg: LLMConfig) -> Dict:  # 用 AI 看图模型识别图片
    from openai import OpenAI  # 导入 openai

    client = OpenAI(api_key=cfg.api_key.strip(), base_url=cfg.base_url.strip() or None)  # 创建客户端
    b64 = base64.b64encode(jpeg).decode()  # 把图片编码成 base64 文字
    resp = client.chat.completions.create(  # 发送请求
        model=cfg.model.strip() or "gpt-4o-mini",  # 模型名
        temperature=0,  # temperature=0：结果最稳定
        messages=[  # 消息列表
            {"role": "system", "content": VISION_PROMPT},  # 系统提示词
            {"role": "user", "content": [  # 用户消息：文字 + 图片
                {"type": "text", "text": "Extract the expense data from this image."},  # 文字部分：要求提取报销数据
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},  # 图片部分：用 data URL 的形式附上图片
            ]},  # 用户消息结束
        ],  # 消息列表结束
    )  # 请求结束
    data = extract_json(resp.choices[0].message.content or "")  # 从回复里提取 JSON
    if not isinstance(data, dict) or not data.get("lines"):  # 不是字典或没有明细
        raise ValueError("Vision model did not return expense lines")  # 报错（外层会改用本地识别）
    return {  # 整理成和本地识别相同的格式
        "layout": data.get("layout", "Receipt"),  # 单据类型
        "meta": {k: data.get(k, "") or "" for k in ("employee", "department", "submission_date")},  # 抬头信息
        "lines": [{**ln, "amount": parse_amount(str(ln.get("amount", ""))), "conf": None} for ln in data["lines"]],  # 明细：金额再用 parse_amount 统一格式
        "currency": data.get("currency", ""),  # 币种
        "raw_text": data.get("raw_text", ""),  # 模型读出的原文
        "method": f"AI vision ({cfg.model})",  # 识别方式：AI 看图 + 模型名
    }  # 返回结束


# --------------------------------------------------------------------------；分隔线
# Public entry point；第六部分：对外入口；Public entry point
# --------------------------------------------------------------------------；分隔线
def recognise(data: bytes, filename: str, cfg: Optional[LLMConfig] = None, use_llm: bool = False) -> Dict:  # 总入口：识别一张图片
    jpeg, img = prepare_image(data)  # 先预处理图片
    result = None  # 结果先设为空
    if use_llm and cfg and cfg.enabled:  # 选择了 AI 看图并且填了 key
        try:  # 尝试 AI 识别
            result = recognise_llm(jpeg, cfg)  # 调用 AI 看图
        except Exception as e:  # fall back to local OCR；AI 识别出错时
            result = recognise_ocr(img)  # 改用本地识别
            result["method"] = f"Local OCR (AI vision failed: {e})"  # 并注明 AI 失败的原因
    if result is None:  # 没有用 AI（或者没设置）
        result = recognise_ocr(img)  # 用本地识别
    result["filename"] = filename  # 记录图片文件名
    return result  # 返回识别结果


def to_expense_rows(result: Dict, start_index: int, employee: str = "", department: str = "",  # 把识别结果转成报销表格的行
                    submission_date: Optional[str] = None) -> pd.DataFrame:  # （续参数）网页上填的员工、部门，以及默认提交日期
    meta = result.get("meta", {})  # 抬头信息
    sub = parse_date(meta.get("submission_date", "") or "") or submission_date or date.today().isoformat()  # 提交日期：优先用单据上的，其次用传入的，最后用今天
    rows = []  # 行列表
    for k, ln in enumerate(result["lines"]):  # 逐笔明细
        rows.append({  # 添加一行
            "claim_id": f"IMG-{start_index + k:03d}",  # 报销单号：IMG-001、IMG-002……
            "employee": meta.get("employee") or employee,  # 员工：优先用单据上读到的，否则用网页上填的
            "department": meta.get("department") or department,  # 部门：同上
            "date": ln.get("date") or "",  # 消费日期
            "submission_date": sub,  # 提交日期
            "category": ln.get("category") or "",  # 类别
            "amount": ln.get("amount"),  # 金额
            "description": ln.get("description") or "",  # 描述
            "receipt": ln.get("receipt"),  # 是否有收据
            "preapproved": None,  # 事前审批：单据上看不出来，设为未知
            "attendees": ln.get("attendees"),  # 人数
            "nights": ln.get("nights"),  # 晚数
            "justification": "",  # 业务理由：空
            "source": result.get("filename", ""),  # 来自哪张图片
        })  # 添加结束
    return pd.DataFrame(rows, columns=EXPENSE_COLUMNS)  # 生成表格返回（列顺序固定）
