"""Policy ingestion: PDF -> text -> structured JSON rules.

Two extraction paths:
  * LLM (when an API key is configured) – most flexible.
  * Rule-based regex parser – always available, works well on policies that
    state limits as "<category> ... HKD 300 per person" style sentences.
"""
from __future__ import annotations

import copy
import json
import re
from typing import Dict, List, Optional, Tuple

from .llm import LLMConfig, chat, extract_json

# --------------------------------------------------------------------------
# Rule schema
# --------------------------------------------------------------------------
LIMIT_BASES = ["per_claim", "per_person", "per_night", "per_day", "per_month"]

CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "Meals": ["meal", "meals", "lunch", "dinner", "breakfast", "food", "餐费", "餐饮", "午餐", "晚餐", "早餐", "用餐"],
    "Local Transportation": ["taxi", "local transport", "ground transport", "uber", "mtr", "transportation",
                             "交通", "市内交通", "出租车", "的士", "打车", "地铁"],
    "Accommodation": ["hotel", "accommodation", "lodging", "住宿", "酒店"],
    "Airfare": ["airfare", "air ticket", "air travel", "flight", "机票", "航班"],
    "Client Entertainment": ["entertainment", "招待", "业务招待", "客户招待", "应酬"],
    "Office Supplies": ["office supplies", "stationery", "办公用品", "文具"],
    "Training": ["training", "course", "conference", "seminar", "培训", "会议", "课程"],
    "Telecommunications": ["mobile phone", "telecommunication", "phone bill", "roaming", "telecom",
                           "电话费", "话费", "通讯", "手机费"],
}

VAGUE_TERMS = [
    "reasonable", "appropriate", "where necessary", "as needed", "at the discretion",
    "discretion", "normally", "generally", "customary", "exceptional circumstances",
    "modest", "where possible", "may be", "should be kept to a minimum", "on a case-by-case",
]

GENERIC_WORDS = {"expenses", "expense", "items", "costs", "following", "claims", "the following", "any"}

DEFAULT_RULES: Dict = {
    "policy_name": "Untitled policy",
    "currency": "HKD",
    "receipt_required_over": None,
    "submission_deadline_days": None,
    "preapproval_required_over": None,
    "tolerance_pct": 0.0,
    "weekend_requires_justification": False,
    "prohibited_items": [],
    "categories": [],
    "vague_clauses": [],
}

CURRENCY_RE = r"(?:HK\$|US\$|HKD|USD|RMB|CNY|SGD|EUR|GBP|\$|¥)"
AMOUNT_RE = re.compile(
    rf"{CURRENCY_RE}\s?([\d,]+(?:\.\d+)?)|([\d,]+(?:\.\d+)?)\s?(?:HKD|USD|RMB|CNY|SGD|EUR|GBP|dollars)",
    re.I,
)


def new_category(name: str, aliases: Optional[List[str]] = None) -> Dict:
    return {
        "category": name,
        "aliases": ", ".join(aliases or []),
        "max_amount": None,
        "limit_basis": "per_claim",
        "receipt_required_over": None,
        "preapproval_required": False,
        "allowed": True,
        "clause": "",
    }


def normalize_rules(rules: Dict) -> Dict:
    out = copy.deepcopy(DEFAULT_RULES)
    out.update({k: v for k, v in (rules or {}).items() if k in DEFAULT_RULES})
    cats = []
    for c in out.get("categories") or []:
        base = new_category(str(c.get("category", "")).strip() or "Unnamed")
        base.update({k: v for k, v in c.items() if k in base})
        if isinstance(base["aliases"], list):
            base["aliases"] = ", ".join(base["aliases"])
        if base["limit_basis"] not in LIMIT_BASES:
            base["limit_basis"] = "per_claim"
        for key in ("max_amount", "receipt_required_over"):
            base[key] = _to_float(base[key])
        base["preapproval_required"] = bool(base["preapproval_required"])
        base["allowed"] = bool(base["allowed"]) if base["allowed"] is not None else True
        cats.append(base)
    out["categories"] = cats
    for key in ("receipt_required_over", "preapproval_required_over"):
        out[key] = _to_float(out[key])
    out["submission_deadline_days"] = (
        int(out["submission_deadline_days"]) if _to_float(out["submission_deadline_days"]) else None
    )
    out["tolerance_pct"] = _to_float(out["tolerance_pct"]) or 0.0
    out["prohibited_items"] = [str(p).strip() for p in out["prohibited_items"] if str(p).strip()]
    return out


def _to_float(v) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(str(v).replace(",", ""))
    except ValueError:
        return None
    if f != f:  # NaN
        return None
    return f


# --------------------------------------------------------------------------
# PDF -> text
# --------------------------------------------------------------------------
def pdf_to_text(data: bytes) -> str:
    import fitz  # PyMuPDF

    with fitz.open(stream=data, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc)


def split_clauses(text: str) -> List[str]:
    text = re.sub(r"[ \t]+", " ", text)
    # join hard-wrapped lines inside paragraphs
    text = re.sub(r"(?<![.:;\n])\n(?=[a-z(])", " ", text)
    parts = re.split(r"(?<=[.;])\s+|\n+", text)
    return [p.strip(" -••") for p in parts if len(p.strip()) > 3]


# --------------------------------------------------------------------------
# Rule-based extraction
# --------------------------------------------------------------------------
def _amounts(s: str) -> List[float]:
    vals = []
    for m in AMOUNT_RE.finditer(s):
        raw = m.group(1) or m.group(2)
        f = _to_float(raw)
        if f is not None:
            vals.append(f)
    return vals


def _basis(s: str) -> str:
    s = s.lower()
    if re.search(r"per (person|head|attendee|guest)", s):
        return "per_person"
    if re.search(r"per night|per room night|nightly", s):
        return "per_night"
    if re.search(r"per (calendar )?month|monthly", s):
        return "per_month"
    if re.search(r"per day|daily|per diem", s):
        return "per_day"
    return "per_claim"


def _match_category(s: str) -> Optional[str]:
    low = s.lower()
    for cat, kws in CATEGORY_KEYWORDS.items():
        for kw in kws:
            if re.search(rf"\b{re.escape(kw)}\b", low):
                return cat
    return None


def parse_rules_regex(text: str) -> Dict:
    rules = copy.deepcopy(DEFAULT_RULES)
    cats: Dict[str, Dict] = {}
    cur = re.search(r"\b(HKD|USD|RMB|CNY|SGD|EUR|GBP)\b", text)
    if cur:
        rules["currency"] = cur.group(1).upper()
    first_line = next((l.strip() for l in text.splitlines() if l.strip()), "")
    if first_line:
        rules["policy_name"] = first_line[:80]

    for clause in split_clauses(text):
        low = clause.lower()
        amts = _amounts(clause)
        cat = _match_category(clause)

        # prohibited / non-reimbursable items
        if re.search(r"not (be )?reimburs|non-reimbursable|prohibited|will not be (paid|covered)|excluded", low):
            tail = clause.split(":", 1)[1] if ":" in clause else clause
            items = re.split(r",|;|\band\b|\bor\b", tail)
            for it in items:
                it = re.sub(r"(?i)the following|are|is|not reimbursable|non-reimbursable|will not be reimbursed|prohibited|expenses? (for|on)?", "", it)
                it = it.strip(" .:")
                if 2 < len(it) < 60 and it.lower() not in GENERIC_WORDS and not re.match(r"^\d", it):
                    rules["prohibited_items"].append(it.lower())
            continue

        # submission deadline
        m = re.search(r"within (\d+) (?:calendar |working |business )?days", low)
        if m and re.search(r"submit|claim|submission", low):
            rules["submission_deadline_days"] = int(m.group(1))
            continue

        # tolerance band
        m = re.search(r"(\d+(?:\.\d+)?)\s?% (?:tolerance|above|over)", low)
        if m and re.search(r"tolerance|manual review|referred", low):
            rules["tolerance_pct"] = float(m.group(1))
            continue

        # weekend / holiday
        if re.search(r"weekend|public holiday", low) and re.search(r"justif|explanation|reason", low):
            rules["weekend_requires_justification"] = True
            continue

        # receipts
        if "receipt" in low and amts:
            if cat:
                cats.setdefault(cat, new_category(cat, CATEGORY_KEYWORDS[cat]))["receipt_required_over"] = amts[0]
            else:
                rules["receipt_required_over"] = amts[0]
            continue

        # pre-approval
        if re.search(r"pre-?approv|prior (written )?approval|approved in advance", low):
            if cat and not amts:
                cats.setdefault(cat, new_category(cat, CATEGORY_KEYWORDS[cat]))["preapproval_required"] = True
            elif amts and not cat:
                rules["preapproval_required_over"] = amts[0]
            elif cat and amts:
                cats.setdefault(cat, new_category(cat, CATEGORY_KEYWORDS[cat]))["preapproval_required"] = True
            continue

        # category limits
        if cat and amts and re.search(r"up to|maximum|max\.?|not exceed|capped|limit|ceiling|no more than", low):
            c = cats.setdefault(cat, new_category(cat, CATEGORY_KEYWORDS[cat]))
            c["max_amount"] = amts[0]
            c["limit_basis"] = _basis(clause)
            c["clause"] = clause
            continue

        if cat:
            c = cats.setdefault(cat, new_category(cat, CATEGORY_KEYWORDS[cat]))
            if re.search(r"not (be )?(allowed|permitted|covered)", low):
                c["allowed"] = False
            if not c["clause"]:
                c["clause"] = clause

    rules["prohibited_items"] = sorted(set(rules["prohibited_items"]))
    rules["categories"] = list(cats.values())
    rules["vague_clauses"] = find_vague_clauses(text)
    return normalize_rules(rules)


def find_vague_clauses(text: str) -> List[Dict]:
    found = []
    for clause in split_clauses(text):
        low = clause.lower()
        hits = [t for t in VAGUE_TERMS if re.search(rf"\b{re.escape(t)}\b", low)]
        if hits:
            found.append({"clause": clause, "terms": hits})
    return found


# --------------------------------------------------------------------------
# LLM extraction
# --------------------------------------------------------------------------
LLM_SYSTEM = """You convert corporate expense reimbursement policies into machine-readable JSON rules.
Return ONLY a JSON object with exactly these keys:
{
 "policy_name": str,
 "currency": str (ISO code),
 "receipt_required_over": number|null   (general threshold above which a receipt is required),
 "submission_deadline_days": int|null    (days after the expense date within which claims must be submitted),
 "preapproval_required_over": number|null (general amount above which pre-approval is needed),
 "tolerance_pct": number                 (percentage above a limit that is referred to manual review instead of rejected; 0 if not stated),
 "weekend_requires_justification": bool,
 "prohibited_items": [str]               (short lowercase keywords of non-reimbursable items),
 "categories": [ {
    "category": str, "aliases": str (comma-separated keywords that identify this category in claim data),
    "max_amount": number|null,
    "limit_basis": "per_claim"|"per_person"|"per_night"|"per_day"|"per_month",
    "receipt_required_over": number|null, "preapproval_required": bool, "allowed": bool,
    "clause": str (verbatim policy sentence)
 } ]
}
Use null when the policy does not state something. Do not invent limits."""


def parse_rules_llm(text: str, cfg: LLMConfig) -> Dict:
    reply = chat(cfg, LLM_SYSTEM, f"POLICY TEXT:\n\n{text[:24000]}")
    data = extract_json(reply)
    if not isinstance(data, dict):
        raise ValueError("LLM did not return valid JSON rules")
    data["vague_clauses"] = find_vague_clauses(text)
    return normalize_rules(data)


def extract_rules(text: str, cfg: Optional[LLMConfig] = None) -> Tuple[Dict, str]:
    """Returns (rules, method_used)."""
    if cfg and cfg.enabled:
        try:
            return parse_rules_llm(text, cfg), "LLM"
        except Exception as e:  # fall back gracefully
            rules = parse_rules_regex(text)
            return rules, f"Rule-based (LLM failed: {e})"
    return parse_rules_regex(text), "Rule-based"


def rules_to_json(rules: Dict) -> str:
    return json.dumps(rules, indent=2, ensure_ascii=False)
