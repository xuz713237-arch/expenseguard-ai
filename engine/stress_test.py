"""Policy stress testing.

Generates hypothetical expense scenarios (boundary, exception and loophole
cases), runs them through the same decision engine used for compliance review,
and analyses whether the written policy produces consistent and reasonable
outcomes. Findings feed the policy assessment report.
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import pandas as pd

from .compliance import APPROVED, MANUAL, REJECTED, evaluate, find_category_rule, fmt
from .llm import LLMConfig, chat, extract_json

BASE_DATE = datetime(2026, 3, 4)  # a Wednesday
SATURDAY = datetime(2026, 3, 7)

COMMON_EXPENSE_TYPES = [
    ("Parking", 80, "Parking at client site"),
    ("Visa Fees", 1200, "Business visa for client visit"),
    ("Baggage Fees", 450, "Excess baggage for exhibition materials"),
    ("Home Internet", 300, "Home broadband while working remotely"),
    ("Software Subscription", 680, "Annual design software licence"),
    ("Co-working Space", 900, "Day pass at co-working space"),
    ("Courier", 160, "Courier contract documents to client"),
    ("Client Gifts", 800, "Gift hamper for key client"),
    ("Private Car Mileage", 350, "Mileage for driving to supplier warehouse"),
    ("Medical", 600, "Clinic visit during business trip"),
]

PROHIBITED_PROBES = [
    ("alcohol", "Bottle of wine and alcohol at team dinner"),
    ("traffic fine", "Traffic fine received while driving to client"),
    ("parking fine", "Parking fine near office"),
    ("minibar", "Hotel minibar snacks"),
    ("spa", "Hotel spa treatment"),
    ("gift card", "Gift card for colleague birthday"),
    ("personal", "Personal toiletries during trip"),
    ("family", "Family member's meal during business trip"),
    ("gym", "Gym membership"),
    ("movie", "In-flight movie rental"),
]

SEV_WEIGHT = {"High": 15, "Medium": 8, "Low": 3}


class _Gen:
    def __init__(self):
        self.rows: List[Dict] = []

    def add(self, family: str, label: str, category: str, amount: float, description: str, **kw) -> str:
        sid = f"S{len(self.rows) + 1:03d}"
        date = kw.pop("date", BASE_DATE)
        row = {
            "claim_id": sid,
            "family": family,
            "scenario": label,
            "employee": kw.pop("employee", f"TEST-{sid}"),
            "department": "Stress Test",
            "date": date,
            "submission_date": kw.pop("submission_date", date + timedelta(days=5)),
            "category": category,
            "amount": round(float(amount), 2),
            "description": description,
            "receipt": kw.pop("receipt", True),
            "preapproved": kw.pop("preapproved", True),
            "attendees": kw.pop("attendees", 1),
            "nights": kw.pop("nights", 1),
            "justification": kw.pop("justification", ""),
            "expected": kw.pop("expected", ""),
        }
        row.update(kw)
        self.rows.append(row)
        return sid


def generate_scenarios(rules: Dict) -> pd.DataFrame:
    g = _Gen()
    cats = rules["categories"]
    capped = [c for c in cats if c.get("max_amount") and c.get("allowed", True)]

    # 1. boundary tests around every limit
    for c in capped:
        lim = float(c["max_amount"])
        # attendees=1 / nights=1 by default, so the claim amount equals the per-unit amount
        for label, amt in [("99% of limit", lim * 0.99), ("exactly at limit", lim), ("limit + 1", lim + 1),
                           ("5% over", lim * 1.05), ("10% over", lim * 1.10), ("25% over", lim * 1.25)]:
            g.add("Boundary", f"{c['category']}: {label}", c["category"], amt, f"{c['category']} boundary test",
                  employee=f"BND-{c['category']}-{label}")

    # 2. split-claim loophole (aggregate bases already cap totals; per-night is tested separately)
    for c in capped:
        if c["limit_basis"] in ("per_night",):
            continue
        lim = float(c["max_amount"])
        if c["limit_basis"] == "per_person":
            g.add("Split claim", f"{c['category']}: single claim 1.6x limit", c["category"], lim * 1.6, "Client dinner", employee="SPLIT-" + c["category"])
            for k in (1, 2):
                g.add("Split claim", f"{c['category']}: same expense split part {k}", c["category"], lim * 0.8, f"Client dinner (part {k})", employee="SPLIT2-" + c["category"])
        else:
            g.add("Split claim", f"{c['category']}: single claim 1.6x limit", c["category"], lim * 1.6, f"{c['category']} expense", employee="SPLIT-" + c["category"])
            for k in (1, 2):
                g.add("Split claim", f"{c['category']}: same expense split part {k}", c["category"], lim * 0.8, f"{c['category']} expense (part {k})", employee="SPLIT2-" + c["category"])

    # 3. group size fairness (meal / entertainment capped per claim)
    for c in capped:
        if c["limit_basis"] == "per_claim" and any(k in c["category"].lower() for k in ("meal", "entertain", "dining")):
            lim = float(c["max_amount"])
            g.add("Group size", f"{c['category']}: solo, 90% of limit", c["category"], lim * 0.9, "Working lunch, 1 person", attendees=1)
            g.add("Group size", f"{c['category']}: 6 people, 50% of limit per head", c["category"], lim * 0.5 * 6, "Team client lunch, 6 people", attendees=6)

    # 4. multi-night stays
    for c in capped:
        if c["limit_basis"] == "per_claim" and any(k in c["category"].lower() for k in ("accommodation", "hotel", "lodging")):
            lim = float(c["max_amount"])
            g.add("Multi-night", f"{c['category']}: 1 night at 90% of limit", c["category"], lim * 0.9, "Hotel 1 night", nights=1)
            g.add("Multi-night", f"{c['category']}: 3 nights at 60% of limit/night", c["category"], lim * 0.6 * 3, "Hotel 3 nights", nights=3)

    probe_cat = capped[0] if capped else (cats[0] if cats else None)
    probe_name = probe_cat["category"] if probe_cat else "Meals"
    probe_amt = float(probe_cat["max_amount"]) * 0.5 if probe_cat and probe_cat.get("max_amount") else 200

    # 5. receipts
    thr = rules.get("receipt_required_over")
    if thr is None and not any(c.get("receipt_required_over") is not None for c in cats):
        for c in capped:
            g.add("Receipt", f"{c['category']}: no receipt at limit", c["category"], float(c["max_amount"]), f"{c['category']} without receipt", receipt=False)
    elif thr is not None:
        g.add("Receipt", "No receipt, exactly at threshold", probe_name, thr, "Receipt threshold test", receipt=False)
        g.add("Receipt", "No receipt, threshold + 1", probe_name, thr + 1, "Receipt threshold test", receipt=False)

    # 6. submission deadline
    dl = rules.get("submission_deadline_days")
    if not dl:
        g.add("Deadline", "Submitted 400 days after expense", probe_name, probe_amt, "Very late claim", submission_date=BASE_DATE + timedelta(days=400))
    else:
        g.add("Deadline", f"Submitted on day {dl}", probe_name, probe_amt, "Deadline test", submission_date=BASE_DATE + timedelta(days=dl))
        g.add("Deadline", f"Submitted on day {dl + 1}", probe_name, probe_amt, "Deadline test", submission_date=BASE_DATE + timedelta(days=dl + 1))

    # 7. coverage gaps
    for name, amt, desc in COMMON_EXPENSE_TYPES:
        if find_category_rule(name, desc, rules) is None:
            g.add("Coverage", f"Uncovered type: {name}", name, amt, desc)

    # 8. prohibited items
    for kw, desc in PROHIBITED_PROBES:
        g.add("Prohibited items", f"Probe: {kw}", probe_name, min(probe_amt, 150), desc)

    # 9. pre-approval for high value spend
    pre = rules.get("preapproval_required_over")
    if pre is None:
        big_cat = next((c for c in cats if "air" in c["category"].lower()), probe_cat)
        name = big_cat["category"] if big_cat else probe_name
        amt = (float(big_cat["max_amount"]) * 0.95) if big_cat and big_cat.get("max_amount") else 25000
        g.add("Pre-approval", f"{name}: {fmt(amt, rules)} without pre-approval", name, amt, "High value expense", preapproved=False)
    else:
        g.add("Pre-approval", "At pre-approval threshold, not pre-approved", probe_name, pre, "Threshold test", preapproved=False)
        g.add("Pre-approval", "Threshold + 1, not pre-approved", probe_name, pre + 1, "Threshold test", preapproved=False)

    # 10. weekend
    g.add("Weekend", "Saturday expense, no justification", probe_name, probe_amt * 0.5, "Weekend expense", date=SATURDAY)

    # 11. uncapped categories
    for c in cats:
        if not c.get("max_amount") and c.get("allowed", True) and c["limit_basis"] not in ("per_day", "per_month"):
            g.add("Uncapped", f"{c['category']}: very large claim", c["category"], 50000, f"Large {c['category']} expense")

    return pd.DataFrame(g.rows)


# --------------------------------------------------------------------------
# LLM generated scenarios
# --------------------------------------------------------------------------
LLM_SCEN_SYSTEM = """You are an auditor designing stress-test cases for a company expense policy.
Given the policy rules (JSON), invent realistic hypothetical expense claims that probe grey areas,
edge cases, loopholes and situations the policy may handle unreasonably.
For each claim, state the outcome a sensible finance manager WOULD EXPECT (Approved / Rejected / Manual Review).
Return ONLY a JSON array of objects with keys:
 scenario (short label), category, amount (number), description, receipt (bool), preapproved (bool),
 attendees (int), nights (int), days_to_submit (int), weekend (bool), expected (Approved|Rejected|Manual Review), rationale."""


def llm_scenarios(rules: Dict, cfg: LLMConfig, n: int = 12) -> pd.DataFrame:
    slim = {k: v for k, v in rules.items() if k != "vague_clauses"}
    reply = chat(cfg, LLM_SCEN_SYSTEM, f"Create {n} scenarios.\nRULES:\n{slim}", temperature=0.7)
    data = extract_json(reply)
    if not isinstance(data, list):
        raise ValueError("LLM did not return a JSON array")
    rows = []
    for k, s in enumerate(data[:n]):
        date = SATURDAY if s.get("weekend") else BASE_DATE
        rows.append({
            "claim_id": f"L{k + 1:03d}", "family": "AI-generated", "scenario": str(s.get("scenario", ""))[:120],
            "employee": f"LLM-{k}", "department": "Stress Test", "date": date,
            "submission_date": date + timedelta(days=int(s.get("days_to_submit") or 5)),
            "category": s.get("category", ""), "amount": float(s.get("amount") or 0),
            "description": s.get("description", ""), "receipt": bool(s.get("receipt", True)),
            "preapproved": bool(s.get("preapproved", False)), "attendees": int(s.get("attendees") or 1),
            "nights": int(s.get("nights") or 1), "justification": "",
            "expected": s.get("expected", ""), "rationale": s.get("rationale", ""),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def _d(res: pd.DataFrame, label_contains: str, family: str) -> pd.DataFrame:
    return res[(res["family"] == family) & res["scenario"].str.contains(label_contains, regex=False)]


def analyse(res: pd.DataFrame, rules: Dict) -> List[Dict]:
    F: List[Dict] = []
    cur = rules.get("currency", "")

    def add(**kw):
        kw.setdefault("scenarios", [])
        F.append(kw)

    # split loophole
    loop_cats = []
    sp = res[res["family"] == "Split claim"]
    for cat in sp["category"].unique():
        whole = sp[(sp["category"] == cat) & sp["scenario"].str.contains("single")]
        parts = sp[(sp["category"] == cat) & sp["scenario"].str.contains("split")]
        if len(whole) and (whole["decision"] == REJECTED).all() and (parts["decision"] == APPROVED).all():
            loop_cats.append((cat, list(whole["claim_id"]) + list(parts["claim_id"])))
    if loop_cats:
        add(title="Split-claim loophole: limits apply per claim with no aggregation rule",
            severity="High", area="Consistency",
            evidence=f"In {len(loop_cats)} categories ({', '.join(c for c, _ in loop_cats)}) a single claim at 1.6x the limit is "
                     "rejected, but the identical spend split into two claims on the same day is fully approved.",
            impact="Employees can bypass spending limits simply by splitting receipts. Identical economic spend gets opposite "
                   "outcomes, undermining fairness and the purpose of the limits; leakage scales with claim volume.",
            recommendation="Define limits per person per day (or per event/trip) and explicitly prohibit splitting a single "
                           "transaction or event across multiple claims.",
            suggested_clause="Spending limits apply to the total incurred per employee per day for each expense category. "
                             "Splitting a single transaction or event into multiple claims is prohibited and will be treated as a policy breach.",
            scenarios=[s for _, ids in loop_cats for s in ids])

    # boundary cliff
    cliff = []
    for cat in res.loc[res["family"] == "Boundary", "category"].unique():
        at = _d(res[res["category"] == cat], "exactly at limit", "Boundary")
        p1 = _d(res[res["category"] == cat], "limit + 1", "Boundary")
        if len(at) and len(p1) and at["decision"].iloc[0] == APPROVED and p1["decision"].iloc[0] == REJECTED:
            cliff.append(cat)
    if cliff and not rules.get("tolerance_pct"):
        add(title="Hard cliff at every limit – no tolerance band or escalation path",
            severity="Medium", area="Reasonableness",
            evidence=f"For {', '.join(cliff)}, a claim exactly at the limit is approved while a claim {cur} 1 above is rejected "
                     "outright, with no route to manual review.",
            impact="Marginal over-spends (e.g. due to tips, FX rounding or price changes) are rejected, creating employee friction, "
                   "resubmissions and pressure on approvers to make undocumented exceptions.",
            recommendation="Introduce a small tolerance band (e.g. up to 10% over the limit) that routes the claim to manual "
                           "review with justification, or allow reimbursement up to the cap with the excess borne by the employee.",
            suggested_clause="Claims exceeding a category limit by no more than 10% will be referred to the approver for review and "
                             "may be approved with a written business justification. Any excess above 10% is not reimbursable.",
            scenarios=list(res[(res["family"] == "Boundary") & res["category"].isin(cliff)]["claim_id"]))
    elif rules.get("tolerance_pct", 0) > 15:
        add(title=f"Tolerance band of {rules['tolerance_pct']:g}% is unusually wide", severity="Low", area="Control strength",
            evidence="Claims well above stated limits are routed to manual review instead of being rejected.",
            impact="Effective limits are materially higher than written limits and the manual review queue grows.",
            recommendation="Reduce the tolerance band to 5–10%.", suggested_clause="")

    # group size
    gs = res[res["family"] == "Group size"]
    for cat in gs["category"].unique():
        solo = gs[(gs["category"] == cat) & gs["scenario"].str.contains("solo")]
        grp = gs[(gs["category"] == cat) & gs["scenario"].str.contains("6 people")]
        if len(solo) and len(grp) and solo["decision"].iloc[0] == APPROVED and grp["decision"].iloc[0] != APPROVED:
            add(title=f"{cat} limit ignores number of attendees", severity="Medium", area="Reasonableness",
                evidence=f"A solo meal at 90% of the limit is approved, but a 6-person meal costing only 50% of the limit per head "
                         f"is {grp['decision'].iloc[0].lower()}.",
                impact="Cheaper per-head group events are penalised while expensive individual spending passes – the opposite of "
                       "the intended cost control. Teams may avoid legitimate client hosting or split bills.",
                recommendation=f"Express the {cat} limit per attendee and require attendee names for group claims.",
                suggested_clause=f"{cat}: up to {fmt(float(next(c for c in rules['categories'] if c['category']==cat)['max_amount']), rules)} "
                                 "per attendee. Claims must list the names and organisations of all attendees.",
                scenarios=list(solo["claim_id"]) + list(grp["claim_id"]))

    # multi-night
    mn = res[res["family"] == "Multi-night"]
    for cat in mn["category"].unique():
        one = mn[(mn["category"] == cat) & mn["scenario"].str.contains("1 night")]
        three = mn[(mn["category"] == cat) & mn["scenario"].str.contains("3 nights")]
        if len(one) and len(three) and one["decision"].iloc[0] == APPROVED and three["decision"].iloc[0] != APPROVED:
            add(title=f"{cat} limit is per claim rather than per night", severity="Medium", area="Reasonableness",
                evidence="A 1-night stay is approved, but a cheaper-per-night 3-night stay is rejected.",
                impact="Longer business trips are effectively unreimbursable, encouraging employees to split hotel invoices.",
                recommendation=f"State the {cat} limit per room-night, with city-tier rates where relevant.",
                suggested_clause=f"{cat}: up to the stated amount per room-night (excluding taxes), single occupancy.",
                scenarios=list(one["claim_id"]) + list(three["claim_id"]))

    # receipts
    rc = res[res["family"] == "Receipt"]
    if len(rc) and rules.get("receipt_required_over") is None and not any(c.get("receipt_required_over") is not None for c in rules["categories"]):
        if (rc["decision"] == APPROVED).any():
            add(title="No receipt / supporting-document requirement", severity="High", area="Control strength",
                evidence=f"{(rc['decision'] == APPROVED).sum()} claims at the full category limit were approved with no receipt.",
                impact="Claims cannot be verified; high exposure to fictitious or inflated expenses and to tax-deductibility issues.",
                recommendation="Require itemised receipts for all claims above a low threshold and for all claims in specified categories.",
                suggested_clause="An original itemised receipt or tax invoice must be attached for every expense above HKD 100. "
                                 "Claims without the required receipt will be rejected.",
                scenarios=list(rc["claim_id"]))
    hi_thr = [c["category"] for c in rules["categories"] if c.get("max_amount") and
              (c.get("receipt_required_over") or rules.get("receipt_required_over") or 0) >= c["max_amount"]]
    if hi_thr:
        add(title="Receipt threshold is at or above some category limits", severity="Low", area="Control strength",
            evidence=f"In {', '.join(hi_thr)} the receipt threshold is not lower than the spending cap, so receipts are never required.",
            impact="An entire category can be claimed without supporting evidence.",
            recommendation="Set receipt thresholds below every category cap or require receipts for those categories regardless of amount.",
            suggested_clause="")

    # deadline
    dl = res[res["family"] == "Deadline"]
    if not rules.get("submission_deadline_days") and len(dl) and (dl["decision"] == APPROVED).any():
        add(title="No claim submission deadline", severity="Medium", area="Control strength",
            evidence="A claim submitted 400 days after the expense date was approved.",
            impact="Stale claims distort period accruals and budgets, are harder to verify, and raise duplicate-claim risk.",
            recommendation="Require claims within 30 days of the expense date (or of trip completion).",
            suggested_clause="All claims must be submitted within 30 calendar days of the expense date. Late claims require CFO approval.",
            scenarios=list(dl["claim_id"]))
    elif rules.get("submission_deadline_days", 0) and rules["submission_deadline_days"] > 90:
        add(title="Submission deadline is very long", severity="Low", area="Control strength",
            evidence=f"Claims can be submitted up to {rules['submission_deadline_days']} days after the expense.",
            impact="Delays cost recognition and makes verification harder.", recommendation="Shorten to 30–60 days.", suggested_clause="")

    # coverage gaps
    cov = res[res["family"] == "Coverage"]
    if len(cov):
        n = len(cov)
        add(title=f"Coverage gaps: {n} common expense types are not addressed", severity="High" if n >= 6 else "Medium",
            area="Completeness",
            evidence="Not covered: " + ", ".join(cov["category"]) + ". All of these fall through to manual review.",
            impact=f"Each uncovered type forces a judgement call, inflating the manual review queue (+{n} of {len(COMMON_EXPENSE_TYPES)} "
                   "probe types) and producing inconsistent decisions between approvers.",
            recommendation="Add explicit rules (limit, evidence, approval) for each listed type, or explicitly declare them "
                           "non-reimbursable, plus a catch-all clause for unlisted items.",
            suggested_clause="Expense types not listed in this policy are reimbursable only with prior written approval from the "
                             "department head and Finance.",
            scenarios=list(cov["claim_id"]))

    # prohibited
    pr = res[res["family"] == "Prohibited items"]
    leaked = pr[pr["decision"] == APPROVED]
    if len(leaked):
        add(title="Non-reimbursable items are incompletely defined", severity="High" if not rules.get("prohibited_items") else "Medium",
            area="Completeness",
            evidence=f"{len(leaked)} of {len(pr)} probes for typically non-reimbursable items were auto-approved: "
                     + ", ".join(s.replace('Probe: ', '') for s in leaked["scenario"]) + ".",
            impact="Personal or inappropriate spending (fines, alcohol, personal items) can be reimbursed, creating financial "
                   "leakage and possible tax/regulatory exposure.",
            recommendation="Publish an explicit list of non-reimbursable items.",
            suggested_clause="The following are not reimbursable: alcohol (unless part of approved client entertainment), traffic "
                             "and parking fines, personal grooming and spa services, hotel minibar, gym memberships, gift cards, "
                             "in-flight entertainment and any expenses of family members or companions.",
            scenarios=list(leaked["claim_id"]))

    # pre-approval
    pa = res[res["family"] == "Pre-approval"]
    if rules.get("preapproval_required_over") is None and not any(c.get("preapproval_required") for c in rules["categories"]):
        if (pa["decision"] == APPROVED).any():
            add(title="No pre-approval control for high-value spend", severity="High", area="Control strength",
                evidence="A high-value claim without pre-approval was approved: " + "; ".join(pa["scenario"]) + ".",
                impact="Large discretionary spend is only reviewed after the money is spent, when it can no longer be avoided.",
                recommendation="Require pre-approval for all airfare, all international travel and any single expense above a set amount.",
                suggested_clause="Any single expense above HKD 5,000, all air travel and all overseas trips require written pre-approval "
                                 "from the department head before booking.",
                scenarios=list(pa["claim_id"]))

    # weekend
    wk = res[res["family"] == "Weekend"]
    if not rules.get("weekend_requires_justification") and (wk["decision"] == APPROVED).any():
        add(title="Weekend / holiday spending is not addressed", severity="Low", area="Completeness",
            evidence="A Saturday expense with no business justification was auto-approved.",
            impact="Personal weekend spending may be claimed as business expense.",
            recommendation="Require a business justification for expenses incurred on weekends and public holidays.",
            suggested_clause="Expenses incurred on weekends or public holidays must include a written business justification.",
            scenarios=list(wk["claim_id"]))

    # uncapped
    un = res[res["family"] == "Uncapped"]
    ok = un[un["decision"] == APPROVED]
    if len(ok):
        add(title=f"{len(ok)} categor{'y' if len(ok) == 1 else 'ies'} with no spending cap", severity="High", area="Control strength",
            evidence="Claims of " + f"{cur} 50,000" + " were auto-approved in: " + ", ".join(ok["category"]) + ".",
            impact="Unlimited exposure in these categories; approvers have no objective benchmark.",
            recommendation="Set a maximum amount (and basis: per claim / night / person / month) for each category.",
            suggested_clause="", scenarios=list(ok["claim_id"]))

    # vague wording
    vc = rules.get("vague_clauses") or []
    if vc:
        terms = sorted({t for v in vc for t in v["terms"]})
        add(title=f"Subjective wording in {len(vc)} clauses", severity="Medium" if len(vc) >= 2 else "Low", area="Clarity",
            evidence="Terms such as " + ", ".join(f"'{t}'" for t in terms) + " cannot be tested objectively. Examples: "
                     + " | ".join(f"“{v['clause'][:140]}”" for v in vc[:3]),
            impact="Different approvers interpret the same claim differently, leading to inconsistent decisions, disputes and "
                   "rules that cannot be automated.",
            recommendation="Replace subjective terms with measurable criteria (amounts, classes of travel, named approvers).",
            suggested_clause="", scenarios=[])

    # AI-generated expectation mismatches
    ai = res[res["family"] == "AI-generated"]
    if len(ai):
        mism = ai[ai["expected"].astype(str).str.len().gt(0) & (ai["expected"] != ai["decision"])]
        if len(mism):
            add(title=f"{len(mism)} of {len(ai)} AI-generated scenarios produce unreasonable outcomes", severity="Medium",
                area="Reasonableness",
                evidence=" | ".join(f"{r.scenario}: policy → {r.decision}, expected {r.expected}" for r in mism.head(5).itertuples()),
                impact="The written rules disagree with what a reasonable finance manager would decide, which drives overrides "
                       "and inconsistent treatment.",
                recommendation="Review each mismatch and clarify the relevant clause.", suggested_clause="",
                scenarios=list(mism["claim_id"]))

    order = {"High": 0, "Medium": 1, "Low": 2}
    F.sort(key=lambda f: order[f["severity"]])
    for k, f in enumerate(F, 1):
        f["id"] = f"F{k:02d}"
    return F


def sensitivity(expenses: pd.DataFrame, rules: Dict) -> pd.DataFrame:
    rows = []
    for factor in (0.8, 0.9, 1.0, 1.1, 1.2):
        r2 = copy.deepcopy(rules)
        for c in r2["categories"]:
            if c.get("max_amount"):
                c["max_amount"] = c["max_amount"] * factor
        res = evaluate(expenses, r2)
        n = len(res)
        rows.append({
            "limit_factor": f"{int(factor * 100)}%",
            "approved_pct": (res["decision"] == APPROVED).mean() * 100 if n else 0,
            "rejected_pct": (res["decision"] == REJECTED).mean() * 100 if n else 0,
            "manual_pct": (res["decision"] == MANUAL).mean() * 100 if n else 0,
            "approved_amount": res.loc[res["decision"] == APPROVED, "amount"].sum(),
        })
    return pd.DataFrame(rows)


def robustness_score(findings: List[Dict]) -> int:
    return max(0, 100 - sum(SEV_WEIGHT[f["severity"]] for f in findings))


def run_stress_test(rules: Dict, expenses: Optional[pd.DataFrame] = None, cfg: Optional[LLMConfig] = None,
                    n_llm: int = 0) -> Dict:
    scen = generate_scenarios(rules)
    llm_error = None
    if cfg and cfg.enabled and n_llm > 0:
        try:
            scen = pd.concat([scen, llm_scenarios(rules, cfg, n_llm)], ignore_index=True)
        except Exception as e:
            llm_error = str(e)
    res = evaluate(scen, rules, heuristics=False)
    findings = analyse(res, rules)
    sens = sensitivity(expenses, rules) if expenses is not None and len(expenses) else None
    return {
        "results": res,
        "findings": findings,
        "sensitivity": sens,
        "score": robustness_score(findings),
        "llm_error": llm_error,
        "generated_at": datetime.now(),
    }
