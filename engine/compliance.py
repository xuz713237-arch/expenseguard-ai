"""Decision engine: evaluates expense claims against structured policy rules.

Outcome per claim:
  * Approved       – no issues found
  * Rejected       – at least one clear policy violation
  * Manual Review  – ambiguous / incomplete / suspicious, needs a human
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

import pandas as pd

APPROVED, REJECTED, MANUAL = "Approved", "Rejected", "Manual Review"

COLUMN_SYNONYMS = {
    "claim_id": ["claim_id", "claim id", "id", "claim no", "claim number", "ref", "reference",
                 "报销单号", "单号", "编号", "序号", "单据号"],
    "employee": ["employee", "employee name", "name", "staff", "claimant", "employee_id",
                 "员工", "员工姓名", "姓名", "报销人", "申请人"],
    "department": ["department", "dept", "team", "部门", "所属部门"],
    "submission_date": ["submission_date", "submission date", "submitted", "submitted on", "claim date",
                        "提交日期", "报销日期", "申请日期", "提交时间"],
    "date": ["date", "expense date", "expense_date", "transaction date", "txn date",
             "日期", "消费日期", "发生日期", "费用日期", "交易日期"],
    "category": ["category", "expense type", "type", "expense category", "expense_type",
                 "类别", "费用类别", "报销类别", "费用类型", "类型", "科目"],
    "amount": ["amount", "total", "amount (hkd)", "cost", "value", "amount_hkd",
               "金额", "报销金额", "总额", "费用金额", "合计"],
    "description": ["description", "details", "purpose", "memo", "remarks", "note",
                    "描述", "说明", "事由", "用途", "备注", "摘要", "费用说明"],
    "receipt": ["receipt", "has_receipt", "receipt attached", "receipt_attached", "has receipt",
                "收据", "发票", "是否有发票", "是否有收据", "附发票", "票据"],
    "preapproved": ["preapproved", "pre-approved", "pre_approved", "preapproval", "approved in advance",
                    "事前审批", "是否事前审批", "预审批", "事先审批"],
    "attendees": ["attendees", "headcount", "pax", "people", "no. of attendees", "participants",
                  "人数", "参与人数", "用餐人数"],
    "nights": ["nights", "no. of nights", "night", "room nights", "晚数", "住宿晚数", "入住晚数"],
    "justification": ["justification", "reason", "business reason", "explanation", "理由", "业务理由", "原因"],
}

VAGUE_DESCRIPTIONS = {"misc", "miscellaneous", "other", "others", "various", "expense", "n/a", "na", "-", "sundry",
                      "其他", "杂费", "费用", "无"}


# --------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------
def load_expenses(file_bytes: bytes, filename: str) -> pd.DataFrame:
    import io

    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        # .xls (Excel 97-2003) needs the xlrd engine; .xlsx uses openpyxl
        df = pd.read_excel(io.BytesIO(file_bytes), engine="xlrd" if name.endswith(".xls") else None)
    else:
        df = None
        # UTF-8 (incl. BOM), then GB18030 (superset of GBK, used by Chinese Excel), then Big5 / Latin-1
        for enc in ("utf-8-sig", "gb18030", "big5", "latin-1"):
            try:
                df = pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
                break
            except UnicodeDecodeError:
                continue
    return standardize(df)


def _is_cjk(s: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in s)


def _parse_dates(col: pd.Series) -> pd.Series:
    """Day-first parsing (HK / mainland convention): 07/10/2026 -> 7 Oct 2026.
    ISO dates (2026-10-07) and real Excel date cells are unaffected."""
    if pd.api.types.is_datetime64_any_dtype(col):
        return col
    return pd.to_datetime(col.astype("string").str.strip(), errors="coerce", dayfirst=True, format="mixed")


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for std, syns in COLUMN_SYNONYMS.items():
        for s in syns:
            if s in lower_map and lower_map[s] not in rename:
                rename[lower_map[s]] = std
                break
    # second pass for Chinese headers with extra words, e.g. "金额（港币）", "消费日期(年/月/日)"
    for std, syns in COLUMN_SYNONYMS.items():
        if std in rename.values():
            continue
        for s in sorted((x for x in syns if _is_cjk(x)), key=len, reverse=True):
            hit = next((orig for low, orig in lower_map.items() if s in low and orig not in rename), None)
            if hit is not None:
                rename[hit] = std
                break
    df = df.rename(columns=rename).copy()
    for col in COLUMN_SYNONYMS:
        if col not in df.columns:
            df[col] = None
    if df["claim_id"].isna().all():
        df["claim_id"] = [f"C{i + 1:04d}" for i in range(len(df))]
    df["amount"] = pd.to_numeric(df["amount"].astype(str).str.replace(r"[^\d.\-]", "", regex=True), errors="coerce")
    for c in ("date", "submission_date"):
        df[c] = _parse_dates(df[c])
    for c in ("attendees", "nights"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("receipt", "preapproved"):
        df[c] = df[c].map(_to_bool)
    for c in ("employee", "department", "category", "description", "justification"):
        df[c] = df[c].fillna("").astype(str).str.strip()
    return df


def _to_bool(v) -> Optional[bool]:
    if v is None or (isinstance(v, float) and v != v):
        return None
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"y", "yes", "true", "1", "1.0", "t", "attached", "是", "有", "已附", "已审批", "√", "✓"}:
        return True
    if s in {"n", "no", "false", "0", "0.0", "f", "missing", "none", "否", "无", "没有", "未附", "未审批", "×", "✗"}:
        return False
    return None


# --------------------------------------------------------------------------
# Rule lookup
# --------------------------------------------------------------------------
def find_category_rule(category: str, description: str, rules: Dict) -> Optional[Dict]:
    cat = (category or "").strip().lower()
    if not cat:
        return None
    for c in rules["categories"]:
        if cat == c["category"].lower():
            return c
    for c in rules["categories"]:
        aliases = [a.strip().lower() for a in str(c.get("aliases", "")).split(",") if a.strip()]
        # Chinese has no word boundaries, so CJK aliases match as substrings ("午餐费" contains "午餐")
        if any(a == cat or (a in cat if _is_cjk(a) else re.search(rf"\b{re.escape(a)}\b", cat)) for a in aliases):
            return c
    return None


def fmt(v: float, rules: Dict) -> str:
    return f"{rules.get('currency', '')} {v:,.2f}".strip()


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def evaluate(df: pd.DataFrame, rules: Dict, heuristics: bool = True) -> pd.DataFrame:
    """Evaluate all claims. `heuristics=False` checks the written policy only
    (no duplicate/split/vague-description detection) – used by the stress test."""
    df = standardize(df)  # idempotent; also cleans rows added from photos or the editor
    df = df.reset_index(drop=True)
    findings: List[List[Dict]] = [[] for _ in range(len(df))]

    def add(i, level, check, msg):
        findings[i].append({"level": level, "check": check, "msg": msg})

    cat_rules = [find_category_rule(r.category, r.description, rules) for r in df.itertuples()]
    prohibited = [p.lower() for p in rules.get("prohibited_items", [])]
    tol = float(rules.get("tolerance_pct") or 0)

    for i, r in enumerate(df.itertuples()):
        cr = cat_rules[i]
        amount = r.amount
        # -------- data completeness
        if amount is None or pd.isna(amount):
            add(i, MANUAL, "Data", "Amount missing or unreadable")
            continue
        if amount <= 0:
            add(i, MANUAL, "Data", "Zero or negative amount (refund/credit?)")
        if pd.isna(r.date):
            add(i, MANUAL, "Data", "Expense date missing or invalid")
        if not r.category:
            add(i, MANUAL, "Category", "Category missing")
        elif cr is None:
            add(i, MANUAL, "Category", f"Category '{r.category}' is not covered by the policy")
        elif not cr.get("allowed", True):
            add(i, REJECTED, "Category", f"Category '{cr['category']}' is not reimbursable under the policy")

        # -------- prohibited items
        text = f"{r.description} {r.category}".lower()
        hit = [p for p in prohibited if p and _mentions(text, p)]
        if hit:
            add(i, REJECTED, "Prohibited item", f"Description mentions non-reimbursable item: {', '.join(hit)}")

        # -------- limits (per_claim / per_person / per_night; aggregate bases handled below)
        if cr and cr.get("max_amount") and amount > 0:
            limit = float(cr["max_amount"])
            basis = cr.get("limit_basis", "per_claim")
            compare, unit = None, ""
            if basis == "per_claim":
                compare = amount
            elif basis == "per_person":
                if pd.isna(r.attendees) or r.attendees <= 0:
                    add(i, MANUAL, "Limit", "Per-person limit applies but number of attendees is missing")
                else:
                    compare, unit = amount / r.attendees, " per person"
            elif basis == "per_night":
                nights = 1 if pd.isna(r.nights) or r.nights <= 0 else r.nights
                compare, unit = amount / nights, " per night"
            if compare is not None and compare > limit:
                _limit_breach(add, i, compare, limit, tol, unit, rules)

        # -------- receipt
        thr = (cr or {}).get("receipt_required_over")
        thr = thr if thr is not None else rules.get("receipt_required_over")
        if thr is not None and amount > thr:
            if r.receipt is False:
                add(i, REJECTED, "Receipt", f"Receipt required above {fmt(thr, rules)} but not provided")
            elif r.receipt is None:
                add(i, MANUAL, "Receipt", "Receipt status unknown")

        # -------- pre-approval
        need_pre = bool((cr or {}).get("preapproval_required"))
        pre_thr = rules.get("preapproval_required_over")
        if pre_thr is not None and amount > pre_thr:
            need_pre = True
        if need_pre:
            if r.preapproved is False:
                why = f"category '{cr['category']}'" if (cr or {}).get("preapproval_required") else f"amounts above {fmt(pre_thr, rules)}"
                add(i, REJECTED, "Pre-approval", f"Pre-approval required for {why} but not obtained")
            elif r.preapproved is None:
                add(i, MANUAL, "Pre-approval", "Pre-approval required; status unknown")

        # -------- submission deadline
        dl = rules.get("submission_deadline_days")
        if not pd.isna(r.date) and not pd.isna(r.submission_date):
            lag = (r.submission_date - r.date).days
            if lag < 0:
                add(i, MANUAL, "Deadline", "Submitted before the expense date")
            elif dl and lag > dl:
                add(i, REJECTED, "Deadline", f"Submitted {lag} days after expense (limit {dl} days)")

        # -------- weekend
        if rules.get("weekend_requires_justification") and not pd.isna(r.date) and r.date.weekday() >= 5:
            if not r.justification:
                add(i, MANUAL, "Weekend", "Weekend expense without business justification")

        # -------- heuristics (anomaly detection beyond the written policy)
        if heuristics:
            d = (r.description or "").strip().lower()
            if not d or d in VAGUE_DESCRIPTIONS or len(d) < (2 if _is_cjk(d) else 4):
                add(i, MANUAL, "Description", "Description missing or too vague to verify business purpose")

    # -------- aggregate limits (per_day / per_month)
    _aggregate_limits(df, rules, cat_rules, add, tol)

    # -------- duplicate & split detection
    if heuristics:
        _duplicates_and_splits(df, cat_rules, add, rules)

    decisions, reasons, checks = [], [], []
    for f in findings:
        levels = {x["level"] for x in f}
        decision = REJECTED if REJECTED in levels else MANUAL if MANUAL in levels else APPROVED
        decisions.append(decision)
        ordered = sorted(f, key=lambda x: 0 if x["level"] == REJECTED else 1)
        reasons.append("; ".join(x["msg"] for x in ordered) or "Complies with all applicable rules")
        checks.append(", ".join(dict.fromkeys(x["check"] for x in ordered)))
    out = df.copy()
    out["policy_category"] = [c["category"] if c else "—" for c in cat_rules]
    out["decision"] = decisions
    out["issues"] = checks
    out["reasons"] = reasons
    out["_findings"] = findings
    return out


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


# Chinese equivalents of common English prohibited-item keywords, so an English policy
# still catches Chinese claim descriptions (e.g. "traffic fines" -> 交通罚款).
PROHIBITED_ZH = {
    "fine": ["罚款", "罚单", "罚金"], "spa": ["水疗", "按摩", "spa"], "alcohol": ["酒水", "洋酒", "啤酒", "红酒", "白酒"],
    "gift card": ["礼品卡", "购物卡", "礼券"], "minibar": ["迷你吧"], "gym": ["健身"], "tobacco": ["香烟", "烟草"],
}


def _mentions(text: str, item: str) -> bool:
    """True when every word of a prohibited item (singular/plural-insensitive) appears in the text.
    Chinese items match as substrings; English items also match their Chinese equivalents."""
    item_low = item.lower()
    if _is_cjk(item_low):
        return item_low in text
    if any(k in item_low and any(z in text for z in zh) for k, zh in PROHIBITED_ZH.items()):
        return True
    words = {_stem(w) for w in re.findall(r"[a-z]+", text)}
    need = [_stem(w) for w in re.findall(r"[a-z]+", item_low)]
    return bool(need) and all(w in words for w in need)


def _limit_breach(add, i, value, limit, tol, unit, rules):
    over_pct = (value - limit) / limit * 100
    msg = f"{fmt(value, rules)}{unit} exceeds limit of {fmt(limit, rules)}{unit} by {over_pct:.1f}%"
    if tol > 0 and over_pct <= tol:
        add(i, MANUAL, "Limit", msg + f" (within {tol:g}% tolerance band)")
    else:
        add(i, REJECTED, "Limit", msg)


def _aggregate_limits(df, rules, cat_rules, add, tol):
    for basis, keyfn, label in (
        ("per_day", lambda d: d.strftime("%Y-%m-%d"), "daily"),
        ("per_month", lambda d: d.strftime("%Y-%m"), "monthly"),
    ):
        running: Dict = {}
        order = df.sort_values(["date", "claim_id"]).index
        for i in order:
            cr = cat_rules[i]
            r = df.loc[i]
            if not cr or cr.get("limit_basis") != basis or not cr.get("max_amount") or pd.isna(r["date"]) or pd.isna(r["amount"]):
                continue
            key = (r["employee"], cr["category"], keyfn(r["date"]))
            running[key] = running.get(key, 0) + r["amount"]
            if running[key] > cr["max_amount"]:
                _limit_breach(add, i, running[key], float(cr["max_amount"]), tol, f" ({label} total)", rules)


def _duplicates_and_splits(df, cat_rules, add, rules):
    valid = df[~df["date"].isna() & ~df["amount"].isna()]
    dup_cols = ["employee", "date", "category", "amount"]
    dups = valid[valid.duplicated(dup_cols, keep="first")]
    for i in dups.index:
        first = valid[(valid[dup_cols] == valid.loc[i, dup_cols]).all(axis=1)].iloc[0]
        add(i, MANUAL, "Duplicate", f"Possible duplicate of claim {first['claim_id']}")
    for (emp, date, cat), g in valid.groupby(["employee", "date", "category"]):
        if len(g) < 2:
            continue
        cr = cat_rules[g.index[0]]
        if not cr or not cr.get("max_amount") or cr.get("limit_basis") != "per_claim":
            continue
        if (g["amount"] <= cr["max_amount"]).all() and g["amount"].sum() > cr["max_amount"]:
            ids = ", ".join(g["claim_id"].astype(str))
            for i in g.index:
                add(i, MANUAL, "Split claim",
                    f"Possible split claim: {len(g)} same-day '{cat}' claims ({ids}) total {fmt(g['amount'].sum(), rules)} > limit")


def summary(results: pd.DataFrame) -> Dict:
    n = len(results)
    counts = results["decision"].value_counts().to_dict()
    return {
        "total": n,
        "approved": counts.get(APPROVED, 0),
        "rejected": counts.get(REJECTED, 0),
        "manual": counts.get(MANUAL, 0),
        "auto_rate": (counts.get(APPROVED, 0) + counts.get(REJECTED, 0)) / n * 100 if n else 0,
        "amount_total": results["amount"].sum(),
        "amount_approved": results.loc[results["decision"] == APPROVED, "amount"].sum(),
        "amount_rejected": results.loc[results["decision"] == REJECTED, "amount"].sum(),
    }
