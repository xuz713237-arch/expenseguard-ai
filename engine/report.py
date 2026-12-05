"""Policy assessment report: Markdown, HTML and PDF renderings."""
from __future__ import annotations

import html
import io
import json
from typing import Dict, List, Optional

import pandas as pd

from .llm import LLMConfig, chat

SEV_COLOR = {"High": "#b42318", "Medium": "#b54708", "Low": "#175cd3"}


def template_summary(st: Dict, rules: Dict) -> str:
    f = st["findings"]
    n_hi = sum(x["severity"] == "High" for x in f)
    n_md = sum(x["severity"] == "Medium" for x in f)
    n_lo = sum(x["severity"] == "Low" for x in f)
    res = st["results"]
    s = (f"{len(res)} hypothetical expense scenarios were generated and processed through the automated decision engine "
         f"to test whether “{rules.get('policy_name', 'the policy')}” produces consistent and reasonable outcomes. "
         f"The analysis identified {len(f)} policy weaknesses ({n_hi} high, {n_md} medium, {n_lo} low severity), "
         f"giving a policy robustness score of {st['score']}/100. ")
    if f:
        s += "The most significant issues are: " + "; ".join(x["title"].lower() for x in f[:3]) + ". "
    s += ("Addressing the recommended revisions below would close the identified loopholes, reduce the share of claims "
          "requiring manual review, and make approval decisions more consistent across approvers.")
    return s


def llm_summary(st: Dict, rules: Dict, cfg: LLMConfig) -> str:
    payload = {
        "policy": rules.get("policy_name"),
        "score": st["score"],
        "scenarios": len(st["results"]),
        "findings": [{k: v for k, v in f.items() if k != "scenarios"} for f in st["findings"]],
    }
    return chat(
        cfg,
        "You are a senior internal-audit consultant writing for the finance team of an SME. "
        "Write a concise executive summary (2 short paragraphs, plain prose, no headings, no bullet points) of a "
        "policy stress test, covering overall robustness, the most material weaknesses and their business impact, "
        "and the priority revisions.",
        json.dumps(payload, default=str),
        temperature=0.3,
    ).strip()


def build_markdown(st: Dict, rules: Dict, summary_text: str) -> str:
    res = st["results"]
    lines = [
        f"# Policy Assessment Report",
        f"**Policy:** {rules.get('policy_name', '')}  ",
        f"**Generated:** {st['generated_at']:%Y-%m-%d %H:%M} by ExpenseGuard AI  ",
        f"**Robustness score:** {st['score']}/100  ",
        f"**Scenarios tested:** {len(res)}",
        "",
        "## 1. Executive summary",
        summary_text,
        "",
        "## 2. Stress-test outcomes by scenario family",
        "",
        "| Family | Scenarios | Approved | Rejected | Manual review |",
        "|---|---|---|---|---|",
    ]
    for fam, g in res.groupby("family", sort=False):
        vc = g["decision"].value_counts()
        lines.append(f"| {fam} | {len(g)} | {vc.get('Approved', 0)} | {vc.get('Rejected', 0)} | {vc.get('Manual Review', 0)} |")
    lines += ["", "## 3. Identified weaknesses and recommended revisions", ""]
    for f in st["findings"]:
        lines += [
            f"### {f['id']} · {f['title']}",
            f"*Severity:* **{f['severity']}** · *Area:* {f['area']}",
            "",
            f"**Evidence.** {f['evidence']}",
            "",
            f"**Business impact.** {f['impact']}",
            "",
            f"**Recommendation.** {f['recommendation']}",
        ]
        if f.get("suggested_clause"):
            lines += ["", f"> **Suggested clause:** {f['suggested_clause']}"]
        if f.get("scenarios"):
            lines += ["", f"*Scenarios:* {', '.join(f['scenarios'][:20])}{' …' if len(f['scenarios']) > 20 else ''}"]
        lines.append("")
    sens: Optional[pd.DataFrame] = st.get("sensitivity")
    if sens is not None:
        lines += ["## 4. Sensitivity of approval rates to limit changes (uploaded claims)", "",
                  "| Limits at | Approved % | Rejected % | Manual % | Approved amount |", "|---|---|---|---|---|"]
        for r in sens.itertuples():
            lines.append(f"| {r.limit_factor} | {r.approved_pct:.1f} | {r.rejected_pct:.1f} | {r.manual_pct:.1f} | {r.approved_amount:,.0f} |")
        lines.append("")
    return "\n".join(lines)


def build_html(st: Dict, rules: Dict, summary_text: str) -> str:
    e = html.escape
    res = st["results"]
    fam_rows = "".join(
        f"<tr><td>{e(str(fam))}</td><td>{len(g)}</td><td>{(g['decision']=='Approved').sum()}</td>"
        f"<td>{(g['decision']=='Rejected').sum()}</td><td>{(g['decision']=='Manual Review').sum()}</td></tr>"
        for fam, g in res.groupby("family", sort=False)
    )
    items = []
    for f in st["findings"]:
        clause = (f"<p style='background:#f4f6f8;padding:6px 8px;border-left:3px solid #475467'><b>Suggested clause:</b> "
                  f"{e(f['suggested_clause'])}</p>") if f.get("suggested_clause") else ""
        items.append(
            f"<h3>{e(f['id'])} · {e(f['title'])}</h3>"
            f"<p><b style='color:{SEV_COLOR[f['severity']]}'>{e(f['severity'])} severity</b> · {e(f['area'])}</p>"
            f"<p><b>Evidence.</b> {e(f['evidence'])}</p>"
            f"<p><b>Business impact.</b> {e(f['impact'])}</p>"
            f"<p><b>Recommendation.</b> {e(f['recommendation'])}</p>{clause}"
        )
    sens_html = ""
    sens = st.get("sensitivity")
    if sens is not None:
        sens_html = ("<h2>4. Sensitivity of approval rates to limit changes</h2><table><tr><th>Limits at</th><th>Approved %</th>"
                     "<th>Rejected %</th><th>Manual %</th><th>Approved amount</th></tr>" +
                     "".join(f"<tr><td>{r.limit_factor}</td><td>{r.approved_pct:.1f}</td><td>{r.rejected_pct:.1f}</td>"
                             f"<td>{r.manual_pct:.1f}</td><td>{r.approved_amount:,.0f}</td></tr>" for r in sens.itertuples())
                     + "</table>")
    paras = "".join(f"<p>{e(p)}</p>" for p in summary_text.split("\n") if p.strip())
    return f"""<html><head><meta charset="utf-8"><title>Policy Assessment Report</title>
<style>
body{{font-family:Helvetica,Arial,sans-serif;font-size:10pt;color:#101828;line-height:1.45;max-width:820px;margin:auto}}
h1{{font-size:18pt;margin-bottom:2px}} h2{{font-size:13pt;margin-top:16px;border-bottom:1px solid #d0d5dd}}
h3{{font-size:11pt;margin-bottom:2px;margin-top:12px}} table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #d0d5dd;padding:3px 6px;text-align:left;font-size:9pt}} th{{background:#f2f4f7}}
.meta{{color:#475467}}
</style></head><body>
<h1>Policy Assessment Report</h1>
<p class="meta">{e(rules.get('policy_name',''))}<br>Generated {st['generated_at']:%Y-%m-%d %H:%M} by ExpenseGuard AI ·
Robustness score <b>{st['score']}/100</b> · {len(res)} scenarios tested</p>
<h2>1. Executive summary</h2>{paras}
<h2>2. Stress-test outcomes by scenario family</h2>
<table><tr><th>Family</th><th>Scenarios</th><th>Approved</th><th>Rejected</th><th>Manual review</th></tr>{fam_rows}</table>
<h2>3. Identified weaknesses and recommended revisions</h2>{''.join(items) or '<p>No weaknesses identified.</p>'}
{sens_html}
</body></html>"""


def html_to_pdf(html_str: str) -> bytes:
    import fitz

    buf = io.BytesIO()
    story = fitz.Story(html=html_str)
    writer = fitz.DocumentWriter(buf)
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (48, 48, -48, -48)
    more = 1
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return buf.getvalue()
