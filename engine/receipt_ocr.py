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
"""
from __future__ import annotations

import base64
import io
import re
from datetime import date
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .llm import LLMConfig, extract_json

EXPENSE_COLUMNS = ["claim_id", "employee", "department", "date", "submission_date", "category", "amount",
                   "description", "receipt", "preapproved", "attendees", "nights", "justification", "source"]

# Guessing an expense category from receipt text (first match wins)
CATEGORY_HINTS = [
    ("Accommodation", ["hotel", "resort", "nights", "check-in", "酒店", "宾馆", "住宿", "客房"]),
    ("Airfare", ["airline", "airways", "flight", "boarding", "机票", "航空", "航班"]),
    ("Local Transportation", ["taxi", "uber", "mtr", "fare", "toll", "的士", "出租", "打车", "地铁", "车费"]),
    ("Client Entertainment", ["entertainment", "招待", "宴请"]),
    ("Office Supplies", ["stationery", "office", "printer", "文具", "办公", "打印"]),
    ("Meals", ["restaurant", "cafe", "café", "kitchen", "dining", "meal", "food", "lunch", "dinner",
               "餐厅", "餐", "饭", "茶", "食", "咖啡"]),
]

TOTAL_WORDS = ["合计", "总计", "总额", "总金额", "实付", "应付", "实收", "价税合计", "小计",
               "grand total", "total", "amount due", "balance due", "amount paid"]

# Claim-form table headers -> standard fields
HEADER_WORDS = {
    "date": ["日期", "date"],
    "category": ["费用类别", "类别", "费用类型", "项目", "category", "type"],
    "description": ["事由", "说明", "用途", "摘要", "description", "details", "purpose"],
    "amount": ["金额", "amount", "total"],
    "receipt": ["发票", "收据", "单据", "receipt", "invoice"],
    "attendees": ["人数", "attendees", "pax"],
}

META_PATTERNS = {
    "employee": r"(?:报销人|申请人|姓名|员工|claimant|employee|name)\s*[:：]\s*(\S+)",
    "department": r"(?:部门|department|dept)\s*[:：]\s*(\S+)",
    "submission_date": r"(?:提交日期|报销日期|申请日期|submission date|date submitted)\s*[:：]\s*([\d/\-.年月日]+)",
}

DATE_RES = [
    re.compile(r"(20\d{2})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})"),      # 2026-10-15, 2026年10月15日
    re.compile(r"(\d{1,2})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(20\d{2})"),        # 16/10/2026 (day first)
]
AMOUNT_RE = re.compile(r"(?<![\d])(\d{1,3}(?:[,.\s]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)(?![\d])")


# --------------------------------------------------------------------------
# Image helpers
# --------------------------------------------------------------------------
def prepare_image(data: bytes, max_side: int = 1800) -> Tuple[bytes, "object"]:
    """Fix phone-photo rotation (EXIF) and downscale very large photos. Returns (jpeg_bytes, PIL image)."""
    from PIL import Image, ImageOps

    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue(), img


_ENGINE = None


def get_ocr_engine():
    global _ENGINE
    if _ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _ENGINE = RapidOCR()
    return _ENGINE


def run_ocr(img) -> List[Dict]:
    """Returns OCR items: {text, conf, x0, x1, y0, y1, cx, cy, h, slope}."""
    import numpy as np

    result, _ = get_ocr_engine()(np.asarray(img))
    items = []
    for box, text, conf in result or []:
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        dx = box[1][0] - box[0][0]
        items.append({
            "text": str(text).strip(), "conf": float(conf),
            "x0": min(xs), "x1": max(xs), "y0": min(ys), "y1": max(ys),
            "cx": sum(xs) / 4, "cy": sum(ys) / 4, "h": max(ys) - min(ys),
            "slope": (box[1][1] - box[0][1]) / dx if dx > 0 else 0.0,
        })
    return [i for i in items if i["text"]]


def group_rows(items: List[Dict], tol_factor: float = 0.55) -> List[List[Dict]]:
    """Cluster OCR boxes into visual lines. Photos are often slightly tilted, so first estimate the
    tilt from the text boxes' top edges and straighten the vertical positions before clustering."""
    if not items:
        return []
    wide = sorted(i["slope"] for i in items if i["x1"] - i["x0"] > 2 * max(i["h"], 1))
    tilt = wide[len(wide) // 2] if wide else 0.0
    for i in items:
        i["cy_adj"] = i["cy"] - tilt * i["cx"]
    med_h = sorted(i["h"] for i in items)[len(items) // 2] or 20
    rows: List[List[Dict]] = []
    for it in sorted(items, key=lambda i: i["cy_adj"]):
        if rows and abs(it["cy_adj"] - sum(r["cy_adj"] for r in rows[-1]) / len(rows[-1])) <= med_h * tol_factor:
            rows[-1].append(it)
        else:
            rows.append([it])
    return [sorted(r, key=lambda i: i["x0"]) for r in rows]


# --------------------------------------------------------------------------
# Field parsing helpers
# --------------------------------------------------------------------------
def parse_amount(text: str) -> Optional[float]:
    """'HK$1,580.00' -> 1580.0 ; '2.350.00' (OCR read comma as dot) -> 2350.0 ; '3,476' -> 3476."""
    cands = []
    for m in AMOUNT_RE.finditer(text.replace(" ", "")):
        raw = m.group(1)
        seps = [i for i, ch in enumerate(raw) if ch in ",."]
        if seps and len(raw) - seps[-1] - 1 in (1, 2):  # last separator is the decimal point
            whole = re.sub(r"[,.]", "", raw[: seps[-1]])
            num = f"{whole}.{raw[seps[-1] + 1:]}"
        else:
            num = re.sub(r"[,.]", "", raw)
        try:
            cands.append(float(num))
        except ValueError:
            pass
    return max(cands) if cands else None


def parse_date(text: str) -> Optional[str]:
    m = DATE_RES[0].search(text)
    if m:
        y, mo, d = map(int, m.groups())
    else:
        m = DATE_RES[1].search(text)
        if not m:
            return None
        d, mo, y = map(int, m.groups())
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


def detect_currency(text: str) -> str:
    t = text.upper()
    if "HK$" in t or "HKD" in t or "港币" in text or "港幣" in text:
        return "HKD"
    if "RMB" in t or "CNY" in t or "¥" in text or "元" in text or "人民币" in text:
        return "CNY"
    if "US$" in t or "USD" in t:
        return "USD"
    return ""


def guess_category(text: str) -> str:
    low = text.lower()
    for cat, words in CATEGORY_HINTS:
        if any(w in low for w in words):
            return cat
    return ""


def _int_after(pattern: str, text: str) -> Optional[int]:
    m = re.search(pattern, text, re.I)
    return int(m.group(1)) if m else None


def _has_total_word(text: str) -> bool:
    low = text.lower().replace(" ", "")
    return any(w.replace(" ", "") in low for w in TOTAL_WORDS)


# --------------------------------------------------------------------------
# Layout 1: claim form with a table
# --------------------------------------------------------------------------
def _find_header(rows: List[List[Dict]]) -> Tuple[Optional[int], Dict[str, Dict]]:
    for idx, row in enumerate(rows):
        found: Dict[str, Dict] = {}
        for it in row:
            low = it["text"].lower()
            for field, words in HEADER_WORDS.items():
                if field not in found and any(low.startswith(w) or w in low for w in words) and len(low) <= 12:
                    found[field] = it
                    break
        if len(found) >= 3 and "amount" in found:
            return idx, found
    return None, {}


def parse_claim_form(rows: List[List[Dict]], full_text: str) -> Optional[Dict]:
    h_idx, header = _find_header(rows)
    if h_idx is None:
        return None
    cols = sorted(header.items(), key=lambda kv: kv[1]["x0"])
    meta = {k: (re.search(p, full_text, re.I).group(1) if re.search(p, full_text, re.I) else "")
            for k, p in META_PATTERNS.items()}
    lines, form_total = [], None
    for row in rows[h_idx + 1:]:
        row_text = " ".join(i["text"] for i in row)
        if _has_total_word(row_text):
            form_total = parse_amount(row_text)
            break
        cells: Dict[str, str] = {}
        for it in row:
            # assign each box to the header column whose left edge is nearest on its left side
            field = min(cols, key=lambda kv: abs(it["x0"] - kv[1]["x0"]))[0]
            cells[field] = (cells.get(field, "") + " " + it["text"]).strip()
        amount = parse_amount(cells.get("amount", ""))
        if amount is None:
            continue
        if not any(cells.get(f) for f in ("date", "category", "description")):
            form_total = amount  # an amount with nothing else on the line is the form's total
            break
        rec = cells.get("receipt", "")
        lines.append({
            "date": parse_date(cells.get("date", "")) or "",
            "category": cells.get("category", ""),
            "description": cells.get("description", ""),
            "amount": amount,
            "receipt": None if not rec else rec.strip().lower() in {"有", "是", "y", "yes", "√", "✓", "attached"},
            "attendees": _int_after(r"(\d+)", cells.get("attendees", "")) if cells.get("attendees") else None,
            "conf": min(i["conf"] for i in row),
        })
    if not lines:
        return None
    return {"layout": "Claim form", "meta": meta, "lines": lines, "form_total": form_total}


# --------------------------------------------------------------------------
# Layout 2: single receipt / invoice
# --------------------------------------------------------------------------
def parse_receipt(rows: List[List[Dict]], full_text: str) -> Dict:
    row_texts = [" ".join(i["text"] for i in r) for r in rows]
    merchant = row_texts[0] if row_texts else ""
    amount = None
    for k, t in enumerate(row_texts):  # prefer the last "total" line (subtotal comes before total)
        if _has_total_word(t):
            a = parse_amount(t) or (parse_amount(row_texts[k + 1]) if k + 1 < len(row_texts) else None)
            if a is not None:
                amount = a
    if amount is None:
        amounts = [a for a in (parse_amount(t) for t in row_texts if not parse_date(t)) if a is not None]
        amount = max(amounts) if amounts else None
    route = ""
    m_from = re.search(r"from\s*[:：]\s*(.+)", full_text, re.I)
    m_to = re.search(r"\bto\s*[:：]\s*(.+)", full_text, re.I)
    if m_from and m_to:
        route = f" ({m_from.group(1).splitlines()[0].strip()} → {m_to.group(1).splitlines()[0].strip()})"
    return {
        "layout": "Receipt",
        "meta": {k: (re.search(p, full_text, re.I).group(1) if re.search(p, full_text, re.I) else "")
                 for k, p in META_PATTERNS.items() if k != "employee"},
        "lines": [{
            "date": parse_date(full_text) or "",
            "category": guess_category(full_text),
            "description": (merchant + route).strip(),
            "amount": amount,
            "receipt": True,  # the photo itself is the receipt
            "attendees": _int_after(r"(?:人数|pax|guests?|covers?)\s*[:：]?\s*(\d+)", full_text),
            "nights": _int_after(r"(?:nights?|晚数|入住天数)\s*[:：]?\s*(\d+)", full_text),
            "conf": min((i["conf"] for r in rows for i in r), default=0),
        }],
        "currency": detect_currency(full_text),
    }


def recognise_ocr(img) -> Dict:
    items = run_ocr(img)
    rows = group_rows(items)
    full_text = "\n".join(" ".join(i["text"] for i in r) for r in rows)
    parsed = parse_claim_form(rows, full_text) or parse_receipt(rows, full_text)
    parsed["raw_text"] = full_text
    parsed["method"] = "Local OCR"
    parsed.setdefault("currency", detect_currency(full_text))
    return parsed


# --------------------------------------------------------------------------
# Vision LLM path
# --------------------------------------------------------------------------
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
Dates on Hong Kong / Chinese documents are day-first (16/10/2026 = 2026-10-16). Use "" or null when unreadable."""


def recognise_llm(jpeg: bytes, cfg: LLMConfig) -> Dict:
    from openai import OpenAI

    client = OpenAI(api_key=cfg.api_key.strip(), base_url=cfg.base_url.strip() or None)
    b64 = base64.b64encode(jpeg).decode()
    resp = client.chat.completions.create(
        model=cfg.model.strip() or "gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": VISION_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": "Extract the expense data from this image."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]},
        ],
    )
    data = extract_json(resp.choices[0].message.content or "")
    if not isinstance(data, dict) or not data.get("lines"):
        raise ValueError("Vision model did not return expense lines")
    return {
        "layout": data.get("layout", "Receipt"),
        "meta": {k: data.get(k, "") or "" for k in ("employee", "department", "submission_date")},
        "lines": [{**ln, "amount": parse_amount(str(ln.get("amount", ""))), "conf": None} for ln in data["lines"]],
        "currency": data.get("currency", ""),
        "raw_text": data.get("raw_text", ""),
        "method": f"AI vision ({cfg.model})",
    }


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------
def recognise(data: bytes, filename: str, cfg: Optional[LLMConfig] = None, use_llm: bool = False) -> Dict:
    jpeg, img = prepare_image(data)
    result = None
    if use_llm and cfg and cfg.enabled:
        try:
            result = recognise_llm(jpeg, cfg)
        except Exception as e:  # fall back to local OCR
            result = recognise_ocr(img)
            result["method"] = f"Local OCR (AI vision failed: {e})"
    if result is None:
        result = recognise_ocr(img)
    result["filename"] = filename
    return result


def to_expense_rows(result: Dict, start_index: int, employee: str = "", department: str = "",
                    submission_date: Optional[str] = None) -> pd.DataFrame:
    meta = result.get("meta", {})
    sub = parse_date(meta.get("submission_date", "") or "") or submission_date or date.today().isoformat()
    rows = []
    for k, ln in enumerate(result["lines"]):
        rows.append({
            "claim_id": f"IMG-{start_index + k:03d}",
            "employee": meta.get("employee") or employee,
            "department": meta.get("department") or department,
            "date": ln.get("date") or "",
            "submission_date": sub,
            "category": ln.get("category") or "",
            "amount": ln.get("amount"),
            "description": ln.get("description") or "",
            "receipt": ln.get("receipt"),
            "preapproved": None,
            "attendees": ln.get("attendees"),
            "nights": ln.get("nights"),
            "justification": "",
            "source": result.get("filename", ""),
        })
    return pd.DataFrame(rows, columns=EXPENSE_COLUMNS)
