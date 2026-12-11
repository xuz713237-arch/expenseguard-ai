"""ExpenseGuard AI – AI-powered expense compliance review & policy stress testing for SMEs.

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from engine.compliance import APPROVED, MANUAL, REJECTED, evaluate, load_expenses, standardize, summary
from engine.llm import LLMConfig
from engine.receipt_ocr import prepare_image, recognise, to_expense_rows
from engine.policy import LIMIT_BASES, extract_rules, normalize_rules, pdf_to_text, rules_to_json
from engine.report import build_html, build_markdown, html_to_pdf, llm_summary, template_summary
from engine.stress_test import run_stress_test

SAMPLES = Path(__file__).parent / "samples"
DECISION_COLORS = {APPROVED: "#12b76a", REJECTED: "#f04438", MANUAL: "#f79009"}
SEV_COLORS = {"High": "#f04438", "Medium": "#f79009", "Low": "#2e90fa"}

st.set_page_config(page_title="ExpenseGuard AI", page_icon="🛡️", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 2rem;}
.badge {display:inline-block;padding:2px 10px;border-radius:12px;font-size:0.8rem;font-weight:600;color:white}
.hero {padding:1.4rem 1.6rem;border-radius:14px;background:linear-gradient(120deg,#0b3b60,#1570ef);color:white;margin-bottom:1rem}
.hero h1 {color:white;margin:0;font-size:2rem} .hero p {margin:.3rem 0 0;opacity:.9}
.card {border:1px solid rgba(128,128,128,.25);border-radius:12px;padding:1rem 1.2rem;height:100%}
.step {font-weight:700;color:#1570ef}
</style>
""",
    unsafe_allow_html=True,
)

ss = st.session_state
for key, default in {
    "policy_text": "", "policy_name": "", "rules": None, "rules_method": "", "expenses": None,
    "expenses_name": "", "review": None, "overrides": {}, "stress": None, "report_summary": "",
    "model": "gpt-4o-mini", "flash": "", "ocr_results": [], "ocr_done": set(), "img_counter": 1,
}.items():
    ss.setdefault(key, default)


def badge(text: str, color: str) -> str:
    return f"<span class='badge' style='background:{color}'>{text}</span>"


def llm_cfg() -> LLMConfig:
    return LLMConfig(ss.get("api_key", ""), ss.get("base_url", ""), ss.get("model", "gpt-4o-mini"))


def set_policy(data: bytes, name: str):
    text = pdf_to_text(data) if name.lower().endswith(".pdf") else data.decode("utf-8", errors="ignore")
    ss.policy_text, ss.policy_name = text, name
    with st.spinner("Extracting policy rules…"):
        ss.rules, ss.rules_method = extract_rules(text, llm_cfg())
    ss.review = ss.stress = None


def set_expenses(data: bytes, name: str):
    ss.expenses = load_expenses(data, name)
    ss.expenses_name = name
    ss.review = ss.stress = None
    ss.overrides = {}


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ ExpenseGuard AI")
    page = st.radio(
        "Navigate",
        ["🏠 Home & Upload", "📜 Policy Rules", "✅ Compliance Review", "🧪 Policy Stress Test"],
        label_visibility="collapsed",
    )
    st.divider()
    status_box = st.empty()  # filled after the page renders so it reflects the latest state
    st.divider()
    with st.expander("⚙️ AI model settings", expanded=False):
        st.text_input("API key", type="password", key="api_key", help="Any OpenAI-compatible API (OpenAI, DeepSeek, Qwen…). Leave blank to use the built-in rule-based engine.")
        st.text_input("Base URL (optional)", key="base_url", placeholder="https://api.openai.com/v1")
        st.text_input("Model", key="model")
        st.caption("🤖 LLM enabled" if llm_cfg().enabled else "Rule-based mode (no API key)")


# ---------------------------------------------------------------------------
# Page: Home & Upload
# ---------------------------------------------------------------------------
def page_home():
    st.markdown(
        "<div class='hero'><h1>🛡️ ExpenseGuard AI</h1>"
        "<p>AI-powered expense compliance review and policy stress testing for SME finance teams.</p></div>",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    c1.markdown("<div class='card'><span class='step'>1 · Upload</span><br>Reimbursement policy (PDF), then <b>photograph receipts or "
                "claim forms</b> (or upload Excel / CSV). Text is recognised and turned into a claims table.</div>", unsafe_allow_html=True)
    c2.markdown("<div class='card'><span class='step'>2 · Compliance review</span><br>Every claim is checked against the applicable rules and "
                "automatically <b>approved</b>, <b>rejected</b> or referred for <b>manual review</b>.</div>", unsafe_allow_html=True)
    c3.markdown("<div class='card'><span class='step'>3 · Policy stress test</span><br>Dozens of hypothetical boundary and exception scenarios expose "
                "policy weaknesses, summarised in a downloadable assessment report.</div>", unsafe_allow_html=True)
    st.write("")

    b1, b2, _ = st.columns([1.7, 1.3, 1.4])
    if b1.button("✨ Load sample data (demo policy + 47 claims)", type="primary"):
        set_policy((SAMPLES / "sample_policy.pdf").read_bytes(), "sample_policy.pdf")
        set_expenses((SAMPLES / "sample_expenses.csv").read_bytes(), "sample_expenses.csv")
        ss.flash = "Sample data loaded. Continue to **Policy Rules**, **Compliance Review** or **Policy Stress Test** in the sidebar."
        st.rerun()
    if b2.button("📜 Load sample policy only"):
        set_policy((SAMPLES / "sample_policy.pdf").read_bytes(), "sample_policy.pdf")
        ss.flash = "Sample policy loaded. Now add claims below, e.g. by photographing receipts."
        st.rerun()
    if ss.flash:
        st.success(ss.flash)
        ss.flash = ""

    left, right = st.columns(2)
    with left:
        st.subheader("📜 Reimbursement policy")
        f = st.file_uploader("Upload policy (PDF or TXT)", type=["pdf", "txt"], key="policy_upl")
        if f is not None and f.name != ss.policy_name:
            set_policy(f.getvalue(), f.name)
            st.rerun()
        if ss.policy_text:
            st.caption(f"**{ss.policy_name}** · rules extracted by: {ss.rules_method}")
            with st.expander("View extracted policy text"):
                st.text(ss.policy_text[:8000])
        with st.expander("Or upload a saved rules JSON"):
            jf = st.file_uploader("Rules JSON", type=["json"], key="rules_upl")
            if jf is not None and st.button("Use these rules"):
                ss.rules = normalize_rules(json.loads(jf.getvalue()))
                ss.rules_method, ss.policy_name = "Imported JSON", jf.name
                ss.review = ss.stress = None
                st.rerun()
    with right:
        st.subheader("🧾 Current expense claims")
        if ss.expenses is None or ss.expenses.empty:
            st.info("No claims yet. Add them below by **photographing receipts / claim forms** or uploading a spreadsheet.")
        else:
            st.caption(f"**{ss.expenses_name}** · {len(ss.expenses)} claims")
            show = ss.expenses.drop(columns=[c for c in ss.expenses.columns if ss.expenses[c].isna().all()])
            st.dataframe(show.head(200), use_container_width=True, height=260)
            if st.button("🗑️ Clear all claims"):
                ss.expenses, ss.expenses_name, ss.review, ss.stress, ss.overrides = None, "", None, None, {}
                st.rerun()

    st.divider()
    st.subheader("➕ Add expense claims")
    tab_photo, tab_cam, tab_file = st.tabs(["📷 Upload receipt / claim-form photos", "📸 Take a photo", "📄 Excel / CSV"])
    with tab_photo:
        photo_tab()
    with tab_cam:
        camera_tab()
    with tab_file:
        file_tab()
    if ss.ocr_results:
        ocr_review_panel()


# ---------------------------------------------------------------------------
# Photo recognition (receipts & claim forms)
# ---------------------------------------------------------------------------
def recognise_and_store(data: bytes, name: str):
    use_llm = ss.get("ocr_use_llm", False)
    with st.spinner(f"Reading {name}…"):
        res = recognise(data, name, llm_cfg(), use_llm)
    thumb, _ = prepare_image(data, max_side=900)
    rows = to_expense_rows(res, ss.img_counter, ss.get("ocr_employee", ""), ss.get("ocr_department", ""))
    ss.img_counter += len(rows)
    ss.ocr_results.append({"name": name, "image": thumb, "result": res, "rows": rows})
    ss.ocr_done.add(name)


def ocr_options():
    c1, c2, c3 = st.columns([1, 1, 1.4])
    c1.text_input("Employee (if not on the document)", key="ocr_employee")
    c2.text_input("Department", key="ocr_department")
    cfg = llm_cfg()
    c3.checkbox("Use AI vision model", key="ocr_use_llm", disabled=not cfg.enabled,
                help="Needs an API key for a vision model (e.g. gpt-4o-mini, qwen-vl) in the sidebar. "
                     "Without it, the built-in OCR engine runs on the server for free.")


def photo_tab():
    st.caption("Photograph a **receipt / invoice** (one claim) or a filled-in **expense claim form** with a table "
               "(one claim per row). Chinese and English are both supported. On a phone, the upload button also offers the camera.")
    ocr_options()
    files = st.file_uploader("Receipt or claim-form images", type=["jpg", "jpeg", "png", "webp"],
                             accept_multiple_files=True, key="img_upl")
    b1, b2, _ = st.columns([1, 1.3, 2])
    if b1.button("🔍 Recognise", type="primary", disabled=not files):
        for f in files:
            if f.name not in ss.ocr_done:
                recognise_and_store(f.getvalue(), f.name)
        st.rerun()
    if b2.button("🧪 Try 4 sample photos"):
        for p in sorted((SAMPLES / "receipts").glob("*.jpg")):
            if p.name not in ss.ocr_done:
                recognise_and_store(p.read_bytes(), p.name)
        st.rerun()


def camera_tab():
    st.caption("Uses this device's camera. Hold the receipt flat, fill the frame, avoid glare.")
    ocr_options_cam = st.toggle("Open camera", key="cam_on")
    if ocr_options_cam:
        shot = st.camera_input("Take a photo of the receipt or claim form")
        if shot is not None:
            key = f"camera-{hash(shot.getvalue())}"
            if key not in ss.ocr_done and st.button("🔍 Recognise this photo", type="primary"):
                recognise_and_store(shot.getvalue(), key)
                st.rerun()


def file_tab():
    f = st.file_uploader("Upload expenses (Excel or CSV)", type=["csv", "xlsx", "xls"], key="exp_upl")
    if f is not None and f.name != ss.expenses_name:
        set_expenses(f.getvalue(), f.name)
        st.rerun()
    with st.expander("Expected columns"):
        st.markdown(
            "Column names are matched flexibly. Recognised fields: **Claim ID, Employee, Department, Expense Date, "
            "Submission Date, Category, Amount, Description, Receipt (Y/N), Pre-approved (Y/N), Attendees, Nights, "
            "Justification**. Only *Category*, *Amount* and *Expense Date* are essential.\n\n"
            "- Chinese headers work too (类别 / 金额 / 消费日期 / 是否有发票 / 事由 …), and Chinese category names "
            "such as 午餐费, 出租车, 酒店 are mapped to policy categories.\n"
            "- Formats: .xlsx, .xls, CSV in UTF-8 or GBK. Only the first sheet is read; headers must be in row 1.\n"
            "- Dates are read **day-first**: `07/10/2026` = 7 Oct 2026. ISO `2026-10-07` is always safe.\n"
            "- Yes/No columns accept Y/N, Yes/No, TRUE/FALSE, 1/0, 是/否, 有/无."
        )
        st.download_button("Download CSV template", (SAMPLES / "sample_expenses.csv").read_bytes(), "expense_template.csv")


def ocr_review_panel():
    st.markdown("#### 🔎 Recognised from photos — check and correct before adding")
    for k, item in enumerate(ss.ocr_results):
        res = item["result"]
        n = len(item["rows"])
        title = f"{item['name']} · {res['layout']} · {n} claim{'s' if n != 1 else ''} · {res['method']}"
        with st.expander(title, expanded=False):
            a, b = st.columns([1, 1.3])
            a.image(item["image"], use_container_width=True)
            with b:
                if res.get("form_total") is not None:
                    s = item["rows"]["amount"].sum()
                    ok = abs(s - res["form_total"]) < 0.01
                    (st.success if ok else st.warning)(
                        f"Line items sum to {s:,.2f}; form total reads {res['form_total']:,.2f}"
                        + ("" if ok else " — please check the amounts."))
                if res.get("currency") and ss.rules and res["currency"] != ss.rules.get("currency"):
                    st.warning(f"Receipt currency looks like {res['currency']}, policy currency is {ss.rules['currency']}. "
                               "Amounts are not converted.")
                st.caption("Text read from the image")
                st.text(res.get("raw_text", "")[:3000])

    table = pd.concat([i["rows"] for i in ss.ocr_results], ignore_index=True)
    table["date"] = pd.to_datetime(table["date"], errors="coerce")
    table["submission_date"] = pd.to_datetime(table["submission_date"], errors="coerce")
    table["receipt"] = table["receipt"].map({True: "Yes", False: "No"}).fillna("")
    table["preapproved"] = table["preapproved"].map({True: "Yes", False: "No"}).fillna("")
    cats = sorted({c["category"] for c in (ss.rules or {}).get("categories", [])})
    edited = st.data_editor(
        table, num_rows="dynamic", use_container_width=True, hide_index=True, key=f"ocr_editor_{ss.img_counter}",
        column_config={
            "claim_id": st.column_config.TextColumn("Claim ID"),
            "date": st.column_config.DateColumn("Expense date", format="YYYY-MM-DD"),
            "submission_date": st.column_config.DateColumn("Submitted", format="YYYY-MM-DD"),
            "category": st.column_config.TextColumn("Category", help="Policy categories: " + ", ".join(cats) if cats else None),
            "amount": st.column_config.NumberColumn("Amount", format="%.2f"),
            "description": st.column_config.TextColumn("Description", width="medium"),
            "receipt": st.column_config.SelectboxColumn("Receipt", options=["Yes", "No", ""]),
            "preapproved": st.column_config.SelectboxColumn("Pre-approved", options=["Yes", "No", ""]),
            "attendees": st.column_config.NumberColumn("Attendees", format="%d"),
            "nights": st.column_config.NumberColumn("Nights", format="%d"),
            "source": st.column_config.TextColumn("From image", disabled=True),
        },
    )
    c1, c2, c3, _ = st.columns([1.2, 1.2, 1, 2])
    if c1.button("➕ Add to claims", type="primary"):
        new = standardize(edited.copy())
        ss.expenses = new if ss.expenses is None else pd.concat([ss.expenses, new], ignore_index=True)
        ss.expenses_name = "photos" if ss.expenses_name in ("", "photos") else f"{ss.expenses_name} + photos"
        finish_ocr(f"Added {len(new)} claims from photos.")
    if c2.button("Replace all claims"):
        ss.expenses, ss.expenses_name, ss.overrides = standardize(edited.copy()), "photos", {}
        finish_ocr(f"Claims replaced with {len(edited)} rows from photos.")
    if c3.button("Discard"):
        finish_ocr("")


def finish_ocr(msg: str):
    ss.ocr_results, ss.ocr_done = [], set()
    ss.review = ss.stress = None
    ss.flash = msg + (" Go to **Compliance Review** to check them." if msg else "")
    st.rerun()


# ---------------------------------------------------------------------------
# Page: Policy rules
# ---------------------------------------------------------------------------
def page_rules():
    st.title("📜 Policy Rules")
    if not ss.rules:
        st.info("Upload a policy on the **Home & Upload** page first (or load the sample data).")
        return
    r = ss.rules
    st.caption(f"Source: **{ss.policy_name}** · extracted by {ss.rules_method}. Review and correct the rules below — "
               "both compliance review and stress testing use exactly these rules.")

    with st.form("rules_form"):
        st.subheader("General rules")
        c1, c2, c3, c4 = st.columns(4)
        name = c1.text_input("Policy name", r["policy_name"])
        currency = c2.text_input("Currency", r["currency"])
        receipt = c3.number_input("Receipt required above (0 = none)", min_value=0.0, value=float(r["receipt_required_over"] or 0), step=50.0)
        deadline = c4.number_input("Submission deadline, days (0 = none)", min_value=0, value=int(r["submission_deadline_days"] or 0))
        c1, c2, c3 = st.columns(3)
        pre = c1.number_input("Pre-approval required above (0 = none)", min_value=0.0, value=float(r["preapproval_required_over"] or 0), step=500.0)
        tol = c2.number_input("Tolerance band % (over-limit → manual review)", min_value=0.0, max_value=100.0, value=float(r["tolerance_pct"] or 0))
        weekend = c3.checkbox("Weekend expenses need justification", r["weekend_requires_justification"])
        prohibited = st.text_area("Non-reimbursable items (one per line)", "\n".join(r["prohibited_items"]), height=100)

        st.subheader("Category limits")
        cat_df = pd.DataFrame(r["categories"] or [], columns=["category", "aliases", "max_amount", "limit_basis",
                                                             "receipt_required_over", "preapproval_required", "allowed", "clause"])
        edited = st.data_editor(
            cat_df, num_rows="dynamic", use_container_width=True, hide_index=True,
            column_config={
                "category": st.column_config.TextColumn("Category", required=True),
                "aliases": st.column_config.TextColumn("Aliases (match claim categories)", width="medium"),
                "max_amount": st.column_config.NumberColumn("Max amount", format="%.0f"),
                "limit_basis": st.column_config.SelectboxColumn("Limit basis", options=LIMIT_BASES, default="per_claim"),
                "receipt_required_over": st.column_config.NumberColumn("Receipt above", format="%.0f"),
                "preapproval_required": st.column_config.CheckboxColumn("Pre-approval"),
                "allowed": st.column_config.CheckboxColumn("Reimbursable", default=True),
                "clause": st.column_config.TextColumn("Source clause", width="large"),
            },
        )
        if st.form_submit_button("💾 Save rules", type="primary"):
            cats = [{k: (None if pd.isna(v) else v) for k, v in row.items()} for row in edited.to_dict("records") if row.get("category")]
            ss.rules = normalize_rules({
                "policy_name": name, "currency": currency, "receipt_required_over": receipt or None,
                "submission_deadline_days": deadline or None, "preapproval_required_over": pre or None,
                "tolerance_pct": tol, "weekend_requires_justification": weekend,
                "prohibited_items": [p for p in prohibited.splitlines() if p.strip()],
                "categories": cats, "vague_clauses": r.get("vague_clauses", []),
            })
            ss.review = ss.stress = None
            st.success("Rules saved. Re-run the review / stress test to apply them.")

    if r.get("vague_clauses"):
        st.subheader("⚠️ Subjective clauses detected")
        st.caption("These clauses use wording that cannot be checked objectively; they are flagged in the stress test.")
        for v in r["vague_clauses"]:
            st.markdown(f"- “{v['clause']}” — " + ", ".join(f"`{t}`" for t in v["terms"]))
    with st.expander("JSON rules"):
        st.code(rules_to_json(ss.rules), language="json")
    st.download_button("⬇️ Download rules JSON", rules_to_json(ss.rules), "policy_rules.json", "application/json")


# ---------------------------------------------------------------------------
# Page: Compliance review
# ---------------------------------------------------------------------------
def color_decision(v):
    c = DECISION_COLORS.get(v)
    return f"color: {c}; font-weight: 600" if c else ""


def page_review():
    st.title("✅ Automated Compliance Review")
    if not ss.rules or ss.expenses is None:
        st.info("Load both a policy and expense records on the **Home & Upload** page first.")
        return
    c1, c2 = st.columns([1, 3])
    run = c1.button("▶️ Run compliance review", type="primary", use_container_width=True)
    c2.caption("Checks: category coverage, spending limits (per claim / person / night / day / month), receipts, pre-approval, "
               "submission deadline, prohibited items, weekend rules, duplicates, split claims and vague descriptions.")
    if run or ss.review is None:
        with st.spinner("Reviewing claims…"):
            ss.review = evaluate(ss.expenses, ss.rules)
    res = ss.review.copy()
    for cid, ov in ss.overrides.items():
        m = res["claim_id"].astype(str) == cid
        if ov.get("final"):
            res.loc[m, "final_decision"] = ov["final"]
    if "final_decision" not in res:
        res["final_decision"] = None
    res["final_decision"] = res["final_decision"].fillna(res["decision"])

    s = summary(ss.review)
    cur = ss.rules["currency"]
    m = st.columns(5)
    m[0].metric("Claims reviewed", s["total"])
    m[1].metric("Auto-approved", s["approved"], f"{cur} {s['amount_approved']:,.0f}", delta_color="off")
    m[2].metric("Auto-rejected", s["rejected"], f"{cur} {s['amount_rejected']:,.0f}", delta_color="off")
    m[3].metric("Manual review", s["manual"])
    m[4].metric("Automation rate", f"{s['auto_rate']:.0f}%", help="Share of claims decided without human intervention")

    g1, g2 = st.columns([3, 2])
    with g1:
        chart_df = res.assign(cat=res["category"].replace("", "(blank)")).groupby(["cat", "decision"]).size().reset_index(name="claims")
        st.altair_chart(
            alt.Chart(chart_df).mark_bar().encode(
                y=alt.Y("cat:N", title=None, sort="-x"), x=alt.X("claims:Q", title="Claims"),
                color=alt.Color("decision:N", scale=alt.Scale(domain=list(DECISION_COLORS), range=list(DECISION_COLORS.values())), legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["cat", "decision", "claims"],
            ).properties(height=260, title="Decisions by expense category"),
            use_container_width=True,
        )
    with g2:
        issues = res["issues"].str.split(", ").explode()
        issues = issues[issues.str.len() > 0].value_counts().reset_index()
        issues.columns = ["check", "claims"]
        if len(issues):
            st.altair_chart(
                alt.Chart(issues).mark_bar(color="#1570ef").encode(
                    y=alt.Y("check:N", sort="-x", title=None), x=alt.X("claims:Q", title="Claims flagged"), tooltip=["check", "claims"]
                ).properties(height=260, title="Most frequent issues"),
                use_container_width=True,
            )

    tab_all, tab_manual, tab_detail = st.tabs(["📋 All decisions", f"🧑‍⚖️ Manual review queue ({s['manual']})", "🔍 Claim detail"])
    cols = ["claim_id", "employee", "date", "category", "policy_category", "amount", "decision", "final_decision", "reasons"]
    with tab_all:
        f1, f2 = st.columns([2, 2])
        sel = f1.multiselect("Filter by decision", [APPROVED, REJECTED, MANUAL], default=[APPROVED, REJECTED, MANUAL])
        q = f2.text_input("Search (employee, category, description)")
        view = res[res["decision"].isin(sel)]
        if q:
            mask = view[["employee", "category", "description", "claim_id"]].astype(str).apply(lambda c: c.str.contains(q, case=False)).any(axis=1)
            view = view[mask]
        st.dataframe(
            view[cols].style.map(color_decision, subset=["decision", "final_decision"]).format({"amount": "{:,.2f}"}, na_rep="—"),
            use_container_width=True, hide_index=True, height=420,
            column_config={"date": st.column_config.DateColumn("Date"), "reasons": st.column_config.TextColumn("Reasons", width="large")},
        )
    with tab_manual:
        q = res[res["decision"] == MANUAL].copy()
        if q.empty:
            st.success("No claims require manual review.")
        else:
            st.caption("Ambiguous claims are referred to an approver. Record the final decision and a note; they are included in the export.")
            q["approver_note"] = [ss.overrides.get(str(c), {}).get("note", "") for c in q["claim_id"]]
            ed = st.data_editor(
                q[["claim_id", "employee", "category", "amount", "reasons", "final_decision", "approver_note"]],
                hide_index=True, use_container_width=True, disabled=["claim_id", "employee", "category", "amount", "reasons"],
                column_config={
                    "final_decision": st.column_config.SelectboxColumn("Final decision", options=[MANUAL, APPROVED, REJECTED], required=True),
                    "approver_note": st.column_config.TextColumn("Approver note", width="medium"),
                    "reasons": st.column_config.TextColumn("Why referred", width="large"),
                },
                key="manual_editor",
            )
            if st.button("💾 Save approver decisions"):
                for row in ed.itertuples():
                    ss.overrides[str(row.claim_id)] = {"final": row.final_decision, "note": row.approver_note}
                st.success("Saved.")
                st.rerun()
    with tab_detail:
        cid = st.selectbox("Select claim", res["claim_id"].astype(str))
        row = res[res["claim_id"].astype(str) == cid].iloc[0]
        a, b = st.columns([2, 3])
        with a:
            st.markdown(f"### {cid} &nbsp; {badge(row['decision'], DECISION_COLORS[row['decision']])}", unsafe_allow_html=True)
            info = {k: row[k] for k in ["employee", "department", "date", "submission_date", "category", "policy_category", "amount",
                                        "description", "receipt", "preapproved", "attendees", "nights", "justification"]}
            st.table(pd.DataFrame({"field": list(info), "value": [("—" if pd.isna(v) or v == "" else str(v)) for v in info.values()]}).set_index("field"))
        with b:
            st.markdown("#### Rule checks")
            if not row["_findings"]:
                st.success("All applicable rules satisfied.")
            for fnd in row["_findings"]:
                icon = "❌" if fnd["level"] == REJECTED else "⚠️"
                st.markdown(f"{icon} **{fnd['check']}** — {fnd['msg']}")
            pc = next((c for c in ss.rules["categories"] if c["category"] == row["policy_category"]), None)
            if pc and pc.get("clause"):
                st.markdown("#### Applicable policy clause")
                st.info(pc["clause"])

    export = res.drop(columns=["_findings"]).copy()
    export["approver_note"] = [ss.overrides.get(str(c), {}).get("note", "") for c in export["claim_id"]]
    buf = io.BytesIO()
    export.to_excel(buf, index=False)
    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("⬇️ Export Excel", buf.getvalue(), "compliance_review.xlsx", use_container_width=True)
    d2.download_button("⬇️ Export CSV", export.to_csv(index=False), "compliance_review.csv", use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Stress test
# ---------------------------------------------------------------------------
def page_stress():
    st.title("🧪 Policy Stress Test")
    if not ss.rules:
        st.info("Upload a policy on the **Home & Upload** page first (or load the sample data).")
        return
    st.caption("Generates boundary, loophole and exception scenarios, processes them through the same decision engine and "
               "identifies where the policy produces inconsistent or unreasonable outcomes.")
    cfg = llm_cfg()
    c1, c2, c3 = st.columns([1.2, 1.5, 2])
    n_llm = c2.slider("Extra AI-generated scenarios", 0, 30, 12 if cfg.enabled else 0, disabled=not cfg.enabled,
                      help="Requires an API key in the sidebar")
    use_llm_report = c3.checkbox("AI-written executive summary", value=cfg.enabled, disabled=not cfg.enabled)
    if c1.button("▶️ Run stress test", type="primary", use_container_width=True) or ss.stress is None:
        with st.spinner("Generating scenarios and testing the policy…"):
            ss.stress = run_stress_test(ss.rules, ss.expenses, cfg, n_llm)
            ss.report_summary = template_summary(ss.stress, ss.rules)
            if use_llm_report and cfg.enabled:
                try:
                    ss.report_summary = llm_summary(ss.stress, ss.rules, cfg)
                except Exception as e:
                    st.warning(f"AI summary failed, using template: {e}")
    stt = ss.stress
    if stt.get("llm_error"):
        st.warning(f"AI scenario generation failed: {stt['llm_error']}")
    res, F = stt["results"], stt["findings"]

    m = st.columns(5)
    m[0].metric("Robustness score", f"{stt['score']}/100")
    m[1].metric("Scenarios tested", len(res))
    m[2].metric("High-severity", sum(f["severity"] == "High" for f in F))
    m[3].metric("Medium-severity", sum(f["severity"] == "Medium" for f in F))
    m[4].metric("Low-severity", sum(f["severity"] == "Low" for f in F))

    t1, t2, t3, t4 = st.tabs(["🚩 Weaknesses", "🧾 Scenarios", "📈 Sensitivity", "📄 Assessment report"])
    with t1:
        if not F:
            st.success("No weaknesses found.")
        for f in F:
            with st.expander(f"{f['id']} · {f['title']}", expanded=f["severity"] == "High"):
                st.markdown(badge(f["severity"], SEV_COLORS[f["severity"]]) + f" &nbsp; <small>{f['area']}</small>", unsafe_allow_html=True)
                st.markdown(f"**Evidence.** {f['evidence']}")
                st.markdown(f"**Business impact.** {f['impact']}")
                st.markdown(f"**Recommendation.** {f['recommendation']}")
                if f.get("suggested_clause"):
                    st.success(f"**Suggested clause:** {f['suggested_clause']}")
                if f.get("scenarios"):
                    st.dataframe(res[res["claim_id"].isin(f["scenarios"])][["claim_id", "scenario", "amount", "decision", "reasons"]]
                                 .style.map(color_decision, subset=["decision"]), hide_index=True, use_container_width=True)
    with t2:
        fam = res.groupby(["family", "decision"]).size().reset_index(name="n")
        st.altair_chart(
            alt.Chart(fam).mark_bar().encode(
                y=alt.Y("family:N", title=None), x=alt.X("n:Q", title="Scenarios", stack="normalize", axis=alt.Axis(format="%")),
                color=alt.Color("decision:N", scale=alt.Scale(domain=list(DECISION_COLORS), range=list(DECISION_COLORS.values())), legend=alt.Legend(orient="bottom", title=None)),
                tooltip=["family", "decision", "n"],
            ).properties(height=320, title="Outcome mix by scenario family"),
            use_container_width=True,
        )
        fams = st.multiselect("Scenario families", list(res["family"].unique()), default=list(res["family"].unique()))
        show = ["claim_id", "family", "scenario", "category", "amount", "attendees", "nights", "receipt", "preapproved", "decision", "reasons"]
        if "expected" in res and res["expected"].astype(str).str.len().gt(0).any():
            show.insert(-1, "expected")
        st.dataframe(res[res["family"].isin(fams)][show].style.map(color_decision, subset=["decision"]).format({"amount": "{:,.2f}"}),
                     hide_index=True, use_container_width=True, height=420)
    with t3:
        sens = stt.get("sensitivity")
        if sens is None:
            st.info("Upload expense records to see how approval rates on your real claims change when limits move ±20%.")
        else:
            st.caption("How the outcome mix of your uploaded claims changes if all category limits are scaled.")
            long = sens.melt(id_vars="limit_factor", value_vars=["approved_pct", "rejected_pct", "manual_pct"], var_name="outcome", value_name="pct")
            long["outcome"] = long["outcome"].map({"approved_pct": APPROVED, "rejected_pct": REJECTED, "manual_pct": MANUAL})
            st.altair_chart(
                alt.Chart(long).mark_line(point=True).encode(
                    x=alt.X("limit_factor:N", title="Limits as % of current", sort=None), y=alt.Y("pct:Q", title="% of claims"),
                    color=alt.Color("outcome:N", scale=alt.Scale(domain=list(DECISION_COLORS), range=list(DECISION_COLORS.values())), legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["limit_factor", "outcome", alt.Tooltip("pct:Q", format=".1f")],
                ).properties(height=320),
                use_container_width=True,
            )
            st.dataframe(sens.style.format({"approved_pct": "{:.1f}%", "rejected_pct": "{:.1f}%", "manual_pct": "{:.1f}%", "approved_amount": "{:,.0f}"}),
                         hide_index=True, use_container_width=True)
    with t4:
        summary_text = st.text_area("Executive summary (editable)", ss.report_summary, height=160)
        ss.report_summary = summary_text
        md = build_markdown(stt, ss.rules, summary_text)
        html_str = build_html(stt, ss.rules, summary_text)
        d1, d2, d3, _ = st.columns([1, 1, 1, 2])
        try:
            d1.download_button("⬇️ PDF report", html_to_pdf(html_str), "policy_assessment_report.pdf", "application/pdf", use_container_width=True)
        except Exception as e:
            d1.caption(f"PDF unavailable: {e}")
        d2.download_button("⬇️ Markdown", md, "policy_assessment_report.md", use_container_width=True)
        d3.download_button("⬇️ HTML", html_str, "policy_assessment_report.html", "text/html", use_container_width=True)
        with st.container(border=True):
            st.markdown(md)


def render_status():
    with status_box.container():
        st.caption("STATUS")
        st.write(("🟢" if ss.rules else "⚪️") + " Policy " + (f"· {len(ss.rules['categories'])} categories" if ss.rules else "not loaded"))
        st.write(("🟢" if ss.expenses is not None else "⚪️") + " Expenses " + (f"· {len(ss.expenses)} claims" if ss.expenses is not None else "not loaded"))
        st.write(("🟢" if ss.review is not None else "⚪️") + " Compliance review")
        st.write(("🟢" if ss.stress else "⚪️") + " Stress test & report")


{
    "🏠 Home & Upload": page_home,
    "📜 Policy Rules": page_rules,
    "✅ Compliance Review": page_review,
    "🧪 Policy Stress Test": page_stress,
}[page]()
render_status()
