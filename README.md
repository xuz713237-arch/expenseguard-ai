# ExpenseGuard AI

AI-powered expense compliance review & policy stress testing for SME finance teams (Team 14 project).

## Run

```bash
cd ~/Desktop/ExpenseGuardAI
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # first time only
.venv/bin/streamlit run app.py
```

Open http://localhost:8501 and click **Load sample data** for a demo.

## Features

| Page | What it does |
|---|---|
| Home & Upload | Upload policy (PDF/TXT). Add claims by **photographing receipts or claim forms** (upload or device camera; built-in Chinese/English OCR or an AI vision model), or by uploading .xlsx/.xls/CSV. Recognised rows can be corrected before they are added |
| Policy Rules | Policy text → structured JSON rules (LLM or rule-based parser); editable table; subjective-clause detection; JSON import/export |
| Compliance Review | Each claim → **Approved / Rejected / Manual Review** with reasons. Checks limits (per claim/person/night/day/month), receipts, pre-approval, deadline, prohibited items, weekend, duplicates, split claims, vague descriptions. Manual-review queue with approver decisions; Excel/CSV export |
| Policy Stress Test | Generates boundary, loophole and exception scenarios (+ optional LLM scenarios), runs them through the same engine, finds inconsistent/unreasonable outcomes, sensitivity of approval rates to limit changes, robustness score |
| Assessment Report | Executive summary (template or LLM), weaknesses, business impact, suggested policy clauses — download PDF / Markdown / HTML |

## LLM (optional)

Enter an API key in the sidebar → *AI model settings*. Any OpenAI-compatible endpoint works (OpenAI, DeepSeek, Qwen… set Base URL and model).
Without a key everything still runs on the built-in rule-based engine.

## Structure

```
app.py                 Streamlit UI
engine/policy.py       PDF → text (PyMuPDF) → JSON rules
engine/compliance.py   decision engine (pandas)
engine/stress_test.py  scenario generation + weakness analysis
engine/report.py       report (Markdown / HTML / PDF)
engine/receipt_ocr.py  receipt / claim-form photo → expense rows (RapidOCR or vision LLM)
engine/llm.py          OpenAI-compatible client
make_samples.py        regenerates samples/ (incl. samples/receipts/ demo photos)
packages.txt           system libraries for Streamlit Cloud (needed by the OCR engine)
```
