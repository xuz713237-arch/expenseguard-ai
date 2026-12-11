"""ExpenseGuard AI – AI-powered expense compliance review & policy stress testing for SMEs.

Run:  streamlit run app.py
"""  # 说明结束：本文件是网站界面，运行方法是 streamlit run app.py
from __future__ import annotations  # 让类型注解延迟解析

import io  # io：在内存里生成 Excel 文件用于下载
import json  # json：读取上传的规则 JSON
from pathlib import Path  # Path：处理文件路径

import altair as alt  # altair：画图表
import pandas as pd  # pandas：表格
import streamlit as st  # streamlit：用 Python 写网页的框架，简称 st

from engine.compliance import APPROVED, MANUAL, REJECTED, evaluate, load_expenses, standardize, summary  # 从判定引擎导入：三种结论、判定、读文件、清洗、统计
from engine.llm import LLMConfig  # 大模型配置
from engine.receipt_ocr import prepare_image, recognise, to_expense_rows  # 凭证图片识别：预处理图片、识别、转成表格行
from engine.policy import LIMIT_BASES, extract_rules, normalize_rules, pdf_to_text, rules_to_json  # 政策解析：限额口径、抽取规则、清洗规则、PDF 转文字、规则转 JSON
from engine.report import build_html, build_markdown, html_to_pdf, llm_summary, template_summary  # 报告：HTML、Markdown、PDF、AI 摘要、模板摘要
from engine.stress_test import run_stress_test  # 压力测试总入口

SAMPLES = Path(__file__).parent / "samples"  # 示例文件所在的文件夹
DECISION_COLORS = {APPROVED: "#12b76a", REJECTED: "#f04438", MANUAL: "#f79009"}  # 三种结论的颜色：绿、红、橙
SEV_COLORS = {"High": "#f04438", "Medium": "#f79009", "Low": "#2e90fa"}  # 三种严重度的颜色

st.set_page_config(page_title="ExpenseGuard AI", page_icon="🛡️", layout="wide")  # 网页设置：标签页标题、图标、宽屏布局

st.markdown(  # 插入一段 CSS 样式
    """
<style>
.block-container {padding-top: 2rem;}
.badge {display:inline-block;padding:2px 10px;border-radius:12px;font-size:0.8rem;font-weight:600;color:white}
.hero {padding:1.4rem 1.6rem;border-radius:14px;background:linear-gradient(120deg,#0b3b60,#1570ef);color:white;margin-bottom:1rem}
.hero h1 {color:white;margin:0;font-size:2rem} .hero p {margin:.3rem 0 0;opacity:.9}
.card {border:1px solid rgba(128,128,128,.25);border-radius:12px;padding:1rem 1.2rem;height:100%}
.step {font-weight:700;color:#1570ef} [data-testid="stToolbar"], [data-testid="stMainMenu"], #MainMenu, .stAppDeployButton {display:none !important;}
</style>
""",  # 上面是 CSS：页面上边距、彩色标签、蓝色横幅、卡片等样式；最后一条隐藏右上角的工具栏（Fork、GitHub 图标、⋮ 菜单）
    unsafe_allow_html=True,  # 允许插入 HTML / CSS
)  # 插入结束

ss = st.session_state  # 给“会话状态”起个短名字 ss（Streamlit 每次操作都会重跑整个脚本，数据要存在这里才不会丢）
for key, default in {  # 逐个设置默认值
    "policy_text": "", "policy_name": "", "rules": None, "rules_method": "", "expenses": None,  # 政策原文、文件名、规则、抽取方法、报销数据
    "expenses_name": "", "review": None, "overrides": {}, "stress": None, "report_summary": "",  # 报销文件名、审查结果、人工复核决定、压力测试结果、报告摘要
    "model": "gpt-4o-mini", "flash": "", "ocr_results": [], "ocr_done": set(), "img_counter": 1,  # 模型名、提示信息、图片识别结果、已识别的文件、图片报销编号计数器
}.items():  # 默认值字典结束
    ss.setdefault(key, default)  # 只在还没有值时才设置（不会覆盖已有数据）


def badge(text: str, color: str) -> str:  # 生成一个彩色圆角标签的 HTML
    return f"<span class='badge' style='background:{color}'>{text}</span>"  # 返回 HTML 文字


def llm_cfg() -> LLMConfig:  # 从侧边栏读取 AI 设置，生成大模型配置
    return LLMConfig(ss.get("api_key", ""), ss.get("base_url", ""), ss.get("model", "gpt-4o-mini"))  # API key、接口地址、模型名


def set_policy(data: bytes, name: str):  # 处理上传的政策文件
    text = pdf_to_text(data) if name.lower().endswith(".pdf") else data.decode("utf-8", errors="ignore")  # PDF 转文字；TXT 直接解码成文字
    ss.policy_text, ss.policy_name = text, name  # 保存政策原文和文件名
    with st.spinner("Extracting policy rules…"):  # 显示“正在抽取规则”的转圈动画
        ss.rules, ss.rules_method = extract_rules(text, llm_cfg())  # 抽取规则，并记下用的是哪种方法
    ss.review = ss.stress = None  # 政策变了，清空旧的审查和压力测试结果


def set_expenses(data: bytes, name: str):  # 处理上传的报销文件
    ss.expenses = load_expenses(data, name)  # 读取并清洗
    ss.expenses_name = name  # 记下文件名
    ss.review = ss.stress = None  # 清空旧结果
    ss.overrides = {}  # 清空人工复核决定


# ---------------------------------------------------------------------------；分隔线
# Sidebar；侧边栏；Sidebar
# ---------------------------------------------------------------------------；分隔线
with st.sidebar:  # 以下内容放在左侧边栏
    st.markdown("## 🛡️ ExpenseGuard AI")  # 标题
    page = st.radio(  # 页面导航（单选按钮）
        "Navigate",  # 标签（被隐藏）
        ["🏠 Home & Upload", "📜 Policy Rules", "✅ Compliance Review", "🧪 Policy Stress Test"],  # 四个页面
        label_visibility="collapsed",  # 隐藏标签文字
    )  # 导航结束
    st.divider()  # 分隔线
    status_box = st.empty()  # filled after the page renders so it reflects the latest state；先占一个位置放状态灯，等页面运行完再填（这样显示的是最新状态）；filled after the page renders so it reflects the latest state
    st.divider()  # 分隔线
    with st.expander("⚙️ AI model settings", expanded=False):  # 可折叠的“AI 模型设置”
        st.text_input("API key", type="password", key="api_key", help="Any OpenAI-compatible API (OpenAI, DeepSeek, Qwen…). Leave blank to use the built-in rule-based engine.")  # API key 输入框（密码形式显示）
        st.text_input("Base URL (optional)", key="base_url", placeholder="https://api.openai.com/v1")  # 接口地址输入框
        st.text_input("Model", key="model")  # 模型名输入框
        st.caption("🤖 LLM enabled" if llm_cfg().enabled else "Rule-based mode (no API key)")  # 显示当前是 AI 模式还是规则模式


# ---------------------------------------------------------------------------；分隔线
# Page: Home & Upload；页面一：首页和上传；Page: Home & Upload
# ---------------------------------------------------------------------------；分隔线
def page_home():  # 首页
    st.markdown(  # 顶部蓝色横幅
        "<div class='hero'><h1>🛡️ ExpenseGuard AI</h1>"  # 标题
        "<p>AI-powered expense compliance review and policy stress testing for SME finance teams.</p></div>",  # 副标题
        unsafe_allow_html=True,  # 允许 HTML
    )  # 横幅结束
    c1, c2, c3 = st.columns(3)  # 分成三栏
    c1.markdown("<div class='card'><span class='step'>1 · Upload</span><br>Reimbursement policy (PDF), then <b>upload images of receipts or "  # 第一张卡片：上传
                "claim forms</b> (or upload Excel / CSV). Text is recognised and turned into a claims table.</div>", unsafe_allow_html=True)  # （续）
    c2.markdown("<div class='card'><span class='step'>2 · Compliance review</span><br>Every claim is checked against the applicable rules and "  # 第二张卡片：合规审查
                "automatically <b>approved</b>, <b>rejected</b> or referred for <b>manual review</b>.</div>", unsafe_allow_html=True)  # （续）
    c3.markdown("<div class='card'><span class='step'>3 · Policy stress test</span><br>Dozens of hypothetical boundary and exception scenarios expose "  # 第三张卡片：压力测试
                "policy weaknesses, summarised in a downloadable assessment report.</div>", unsafe_allow_html=True)  # （续）
    st.write("")  # 空一行

    b1, b2, _ = st.columns([1.7, 1.3, 1.4])  # 放两个按钮的三栏
    if b1.button("✨ Load sample data (demo policy + 47 claims)", type="primary"):  # 按钮：加载示例数据（政策 + 47 笔报销）
        set_policy((SAMPLES / "sample_policy.pdf").read_bytes(), "sample_policy.pdf")  # 读取示例政策
        set_expenses((SAMPLES / "sample_expenses.csv").read_bytes(), "sample_expenses.csv")  # 读取示例报销
        ss.flash = "Sample data loaded. Continue to **Policy Rules**, **Compliance Review** or **Policy Stress Test** in the sidebar."  # 设置提示信息
        st.rerun()  # 重新运行页面，刷新显示
    if b2.button("📜 Load sample policy only"):  # 按钮：只加载示例政策
        set_policy((SAMPLES / "sample_policy.pdf").read_bytes(), "sample_policy.pdf")  # 读取示例政策
        ss.flash = "Sample policy loaded. Now add claims below, e.g. by uploading receipt images."  # 设置提示信息
        st.rerun()  # 重新运行页面
    if ss.flash:  # 如果有提示信息
        st.success(ss.flash)  # 显示绿色提示框
        ss.flash = ""  # 显示一次后清空

    left, right = st.columns(2)  # 分成左右两栏
    with left:  # 左栏
        st.subheader("📜 Reimbursement policy")  # 小标题：报销政策
        f = st.file_uploader("Upload policy (PDF or TXT)", type=["pdf", "txt"], key="policy_upl")  # 政策上传框（PDF 或 TXT）
        if f is not None and f.name != ss.policy_name:  # 上传了新文件
            set_policy(f.getvalue(), f.name)  # 处理政策
            st.rerun()  # 刷新页面
        if ss.policy_text:  # 如果已有政策
            st.caption(f"**{ss.policy_name}** · rules extracted by: {ss.rules_method}")  # 显示文件名和抽取方法
            with st.expander("View extracted policy text"):  # 可展开查看政策原文
                st.text(ss.policy_text[:8000])  # 显示前 8000 个字
        with st.expander("Or upload a saved rules JSON"):  # 可展开：上传之前保存的规则 JSON
            jf = st.file_uploader("Rules JSON", type=["json"], key="rules_upl")  # JSON 上传框
            if jf is not None and st.button("Use these rules"):  # 上传了并点了“使用这些规则”
                ss.rules = normalize_rules(json.loads(jf.getvalue()))  # 读取 JSON 并清洗
                ss.rules_method, ss.policy_name = "Imported JSON", jf.name  # 记录来源
                ss.review = ss.stress = None  # 清空旧结果
                st.rerun()  # 刷新页面
    with right:  # 右栏
        st.subheader("🧾 Current expense claims")  # 小标题：当前的报销记录
        if ss.expenses is None or ss.expenses.empty:  # 还没有报销记录
            st.info("No claims yet. Add them below by **uploading receipt / claim-form images** or a spreadsheet.")  # 提示如何添加
        else:  # 否则
            st.caption(f"**{ss.expenses_name}** · {len(ss.expenses)} claims")  # 显示来源和笔数
            show = ss.expenses.drop(columns=[c for c in ss.expenses.columns if ss.expenses[c].isna().all()])  # 去掉全部为空的列，方便查看
            st.dataframe(show.head(200), use_container_width=True, height=260)  # 显示表格（最多 200 行）
            if st.button("🗑️ Clear all claims"):  # 按钮：清空所有报销
                ss.expenses, ss.expenses_name, ss.review, ss.stress, ss.overrides = None, "", None, None, {}  # 清空报销数据和相关结果
                st.rerun()  # 刷新页面

    st.divider()  # 分隔线
    st.subheader("➕ Add expense claims")  # 小标题：添加报销
    tab_photo, tab_file = st.tabs(["🧾 Upload receipts / vouchers", "📄 Excel / CSV"])  # 两个标签：上传凭证图片、上传 Excel/CSV
    with tab_photo:  # 第一个标签的内容
        photo_tab()  # 凭证上传界面
    with tab_file:  # 第二个标签的内容
        file_tab()  # 表格上传界面
    if ss.ocr_results:  # 如果有识别结果
        ocr_review_panel()  # 显示识别结果核对区


# ---------------------------------------------------------------------------；分隔线
# Photo recognition (receipts & claim forms)；凭证图片识别；Photo recognition (receipts & claims forms)
# ---------------------------------------------------------------------------；分隔线
def recognise_and_store(data: bytes, name: str):  # 识别一张图片并保存结果
    use_llm = ss.get("ocr_use_llm", False)  # 是否勾选了“用 AI 看图”
    with st.spinner(f"Reading {name}…"):  # 显示“正在识别”的转圈动画
        res = recognise(data, name, llm_cfg(), use_llm)  # 调用识别
    thumb, _ = prepare_image(data, max_side=900)  # 生成缩略图（网页上显示原图用）
    rows = to_expense_rows(res, ss.img_counter, ss.get("ocr_employee", ""), ss.get("ocr_department", ""))  # 识别结果转成报销表格的行（附上网页上填的员工、部门）
    ss.img_counter += len(rows)  # 编号计数器往后加
    ss.ocr_results.append({"name": name, "image": thumb, "result": res, "rows": rows})  # 保存这张图片的识别结果
    ss.ocr_done.add(name)  # 记下这个文件已识别，避免重复识别


def ocr_options():  # 识别选项：员工、部门、是否用 AI
    c1, c2, c3 = st.columns([1, 1, 1.4])  # 分成三栏
    c1.text_input("Employee (if not on the document)", key="ocr_employee")  # 员工输入框（单据上没写时使用）
    c2.text_input("Department", key="ocr_department")  # 部门输入框
    cfg = llm_cfg()  # 当前大模型配置
    c3.checkbox("Use AI vision model", key="ocr_use_llm", disabled=not cfg.enabled,  # 勾选框：用 AI 看图（没填 key 时不能勾选）
                help="Needs an API key for a vision model (e.g. gpt-4o-mini, qwen-vl) in the sidebar. "  # 鼠标悬停提示
                     "Without it, the built-in OCR engine runs on the server for free.")  # （续）


def photo_tab():  # “上传凭证”标签的内容
    st.caption("Upload images or scans of **receipts / invoices** (one claim each) or a filled-in **expense claim form** "  # 说明文字
               "with a table (one claim per row). Chinese and English are both supported.")  # （续）
    ocr_options()  # 显示识别选项
    files = st.file_uploader("Receipt or claim-form images", type=["jpg", "jpeg", "png", "webp"],  # 图片上传框，可以一次选多张
                             accept_multiple_files=True, key="img_upl")  # （续）
    b1, b2, _ = st.columns([1, 1.3, 2])  # 放两个按钮
    if b1.button("🔍 Recognise", type="primary", disabled=not files):  # 按钮：开始识别（没选文件时不能点）
        for f in files:  # 逐个上传的文件
            if f.name not in ss.ocr_done:  # 还没识别过的
                recognise_and_store(f.getvalue(), f.name)  # 识别并保存
        st.rerun()  # 刷新页面，显示结果
    if b2.button("🧪 Try 4 sample images"):  # 按钮：用 4 张示例图片试一试
        for p in sorted((SAMPLES / "receipts").glob("*.jpg")):  # 逐个示例图片
            if p.name not in ss.ocr_done:  # 还没识别过的
                recognise_and_store(p.read_bytes(), p.name)  # 识别并保存
        st.rerun()  # 刷新页面


def file_tab():  # “Excel / CSV”标签的内容
    f = st.file_uploader("Upload expenses (Excel or CSV)", type=["csv", "xlsx", "xls"], key="exp_upl")  # 表格上传框
    if f is not None and f.name != ss.expenses_name:  # 上传了新文件
        set_expenses(f.getvalue(), f.name)  # 读取报销数据
        st.rerun()  # 刷新页面
    with st.expander("Expected columns"):  # 可展开：需要哪些列
        st.markdown(  # 说明文字
            "Column names are matched flexibly. Recognised fields: **Claim ID, Employee, Department, Expense Date, "  # （续）
            "Submission Date, Category, Amount, Description, Receipt (Y/N), Pre-approved (Y/N), Attendees, Nights, "  # （续）
            "Justification**. Only *Category*, *Amount* and *Expense Date* are essential.\n\n"  # （续）
            "- Chinese headers work too (类别 / 金额 / 消费日期 / 是否有发票 / 事由 …), and Chinese category names "  # （续）支持中文列名
            "such as 午餐费, 出租车, 酒店 are mapped to policy categories.\n"  # （续）
            "- Formats: .xlsx, .xls, CSV in UTF-8 or GBK. Only the first sheet is read; headers must be in row 1.\n"  # （续）支持的格式
            "- Dates are read **day-first**: `07/10/2026` = 7 Oct 2026. ISO `2026-10-07` is always safe.\n"  # （续）日期按日在前理解
            "- Yes/No columns accept Y/N, Yes/No, TRUE/FALSE, 1/0, 是/否, 有/无."  # （续）是 / 否的写法
        )  # 说明结束
        st.download_button("Download CSV template", (SAMPLES / "sample_expenses.csv").read_bytes(), "expense_template.csv")  # 下载 CSV 模板按钮


def ocr_review_panel():  # 识别结果核对区：看原图、看识别文字、改表格、确认加入
    st.markdown("#### 🔎 Recognised from receipt images — check and correct before adding")  # 小标题
    for k, item in enumerate(ss.ocr_results):  # 逐张图片
        res = item["result"]  # 识别结果
        n = len(item["rows"])  # 识别出几笔
        title = f"{item['name']} · {res['layout']} · {n} claim{'s' if n != 1 else ''} · {res['method']}"  # 折叠框标题：文件名、单据类型、笔数、识别方式
        with st.expander(title, expanded=False):  # 可展开的折叠框
            a, b = st.columns([1, 1.3])  # 左右两栏
            a.image(item["image"], use_container_width=True)  # 左边显示原图
            with b:  # 右边
                if res.get("form_total") is not None:  # 如果是报销单，有合计金额
                    s = item["rows"]["amount"].sum()  # 各行金额相加
                    ok = abs(s - res["form_total"]) < 0.01  # 是否和单据合计一致
                    (st.success if ok else st.warning)(  # 一致显示绿色，不一致显示黄色警告
                        f"Line items sum to {s:,.2f}; form total reads {res['form_total']:,.2f}"  # 提示文字
                        + ("" if ok else " — please check the amounts."))  # （续）
                if res.get("currency") and ss.rules and res["currency"] != ss.rules.get("currency"):  # 单据币种和政策币种不同
                    st.warning(f"Receipt currency looks like {res['currency']}, policy currency is {ss.rules['currency']}. "  # 显示警告：金额不会换算
                               "Amounts are not converted.")  # （续）
                st.caption("Text read from the image")  # 小字说明
                st.text(res.get("raw_text", "")[:3000])  # 显示识别出的原文（最多 3000 字）

    table = pd.concat([i["rows"] for i in ss.ocr_results], ignore_index=True)  # 把所有图片的识别行合成一个表格
    table["date"] = pd.to_datetime(table["date"], errors="coerce")  # 消费日期转成日期类型（表格编辑器需要）
    table["submission_date"] = pd.to_datetime(table["submission_date"], errors="coerce")  # 提交日期转成日期类型
    table["receipt"] = table["receipt"].map({True: "Yes", False: "No"}).fillna("")  # 收据：True/False 转成 Yes/No（方便在下拉框里选）
    table["preapproved"] = table["preapproved"].map({True: "Yes", False: "No"}).fillna("")  # 事前审批：同上
    cats = sorted({c["category"] for c in (ss.rules or {}).get("categories", [])})  # 政策里所有类别名（给类别列做提示）
    edited = st.data_editor(  # 可编辑表格
        table, num_rows="dynamic", use_container_width=True, hide_index=True, key=f"ocr_editor_{ss.img_counter}",  # 可以增删行；key 随编号变化，新识别后会重置
        column_config={  # 各列的显示设置
            "claim_id": st.column_config.TextColumn("Claim ID"),  # 报销单号
            "date": st.column_config.DateColumn("Expense date", format="YYYY-MM-DD"),  # 消费日期
            "submission_date": st.column_config.DateColumn("Submitted", format="YYYY-MM-DD"),  # 提交日期
            "category": st.column_config.TextColumn("Category", help="Policy categories: " + ", ".join(cats) if cats else None),  # 类别（悬停提示政策里有哪些类别）
            "amount": st.column_config.NumberColumn("Amount", format="%.2f"),  # 金额
            "description": st.column_config.TextColumn("Description", width="medium"),  # 描述
            "receipt": st.column_config.SelectboxColumn("Receipt", options=["Yes", "No", ""]),  # 收据：下拉选择
            "preapproved": st.column_config.SelectboxColumn("Pre-approved", options=["Yes", "No", ""]),  # 事前审批：下拉选择
            "attendees": st.column_config.NumberColumn("Attendees", format="%d"),  # 人数
            "nights": st.column_config.NumberColumn("Nights", format="%d"),  # 晚数
            "source": st.column_config.TextColumn("From image", disabled=True),  # 来自哪张图片（不可编辑）
        },  # 列设置结束
    )  # 表格结束
    c1, c2, c3, _ = st.columns([1.2, 1.2, 1, 2])  # 放三个按钮
    if c1.button("➕ Add to claims", type="primary"):  # 按钮：加入报销记录
        new = standardize(edited.copy())  # 清洗编辑后的表格
        ss.expenses = new if ss.expenses is None else pd.concat([ss.expenses, new], ignore_index=True)  # 没有报销就直接用，有就追加到后面
        ss.expenses_name = "receipt images" if ss.expenses_name in ("", "receipt images") else f"{ss.expenses_name} + receipt images"  # 更新来源名称
        finish_ocr(f"Added {len(new)} claims from receipt images.")  # 收尾并提示
    if c2.button("Replace all claims"):  # 按钮：替换全部报销
        ss.expenses, ss.expenses_name, ss.overrides = standardize(edited.copy()), "receipt images", {}  # 用识别结果替换原有报销
        finish_ocr(f"Claims replaced with {len(edited)} rows from receipt images.")  # 收尾并提示
    if c3.button("Discard"):  # 按钮：放弃识别结果
        finish_ocr("")  # 收尾，不提示


def finish_ocr(msg: str):  # 识别流程收尾
    ss.ocr_results, ss.ocr_done = [], set()  # 清空识别结果
    ss.review = ss.stress = None  # 报销变了，清空旧的审查和压力测试结果
    ss.flash = msg + (" Go to **Compliance Review** to check them." if msg else "")  # 设置提示信息
    st.rerun()  # 刷新页面


# ---------------------------------------------------------------------------；分隔线
# Page: Policy rules；页面二：政策规则；Page: Policy rules
# ---------------------------------------------------------------------------；分隔线
def page_rules():  # 规则页
    st.title("📜 Policy Rules")  # 页面标题
    if not ss.rules:  # 还没有规则
        st.info("Upload a policy on the **Home & Upload** page first (or load the sample data).")  # 提示先上传政策
        return  # 结束这个页面
    r = ss.rules  # 当前规则（起个短名字）
    st.caption(f"Source: **{ss.policy_name}** · extracted by {ss.rules_method}. Review and correct the rules below — "  # 说明：规则来源和抽取方法，提醒用户检查修改
               "both compliance review and stress testing use exactly these rules.")  # （续）审查和压力测试都使用这里的规则

    with st.form("rules_form"):  # 表单：里面的修改要点“保存”才会生效
        st.subheader("General rules")  # 小标题：通用规则
        c1, c2, c3, c4 = st.columns(4)  # 分成四栏
        name = c1.text_input("Policy name", r["policy_name"])  # 政策名称
        currency = c2.text_input("Currency", r["currency"])  # 货币
        receipt = c3.number_input("Receipt required above (0 = none)", min_value=0.0, value=float(r["receipt_required_over"] or 0), step=50.0)  # 收据门槛（0 表示没有）
        deadline = c4.number_input("Submission deadline, days (0 = none)", min_value=0, value=int(r["submission_deadline_days"] or 0))  # 提交期限天数（0 表示没有）
        c1, c2, c3 = st.columns(3)  # 再分成三栏
        pre = c1.number_input("Pre-approval required above (0 = none)", min_value=0.0, value=float(r["preapproval_required_over"] or 0), step=500.0)  # 事前审批门槛（0 表示没有）
        tol = c2.number_input("Tolerance band % (over-limit → manual review)", min_value=0.0, max_value=100.0, value=float(r["tolerance_pct"] or 0))  # 容忍区间百分比
        weekend = c3.checkbox("Weekend expenses need justification", r["weekend_requires_justification"])  # 周末消费是否需要理由
        prohibited = st.text_area("Non-reimbursable items (one per line)", "\n".join(r["prohibited_items"]), height=100)  # 禁止项目（每行一个）

        st.subheader("Category limits")  # 小标题：类别限额
        cat_df = pd.DataFrame(r["categories"] or [], columns=["category", "aliases", "max_amount", "limit_basis",  # 把类别规则转成表格
                                                             "receipt_required_over", "preapproval_required", "allowed", "clause"])  # （续）指定列的顺序
        edited = st.data_editor(  # 可编辑表格
            cat_df, num_rows="dynamic", use_container_width=True, hide_index=True,  # 可以增删行
            column_config={  # 各列的显示设置
                "category": st.column_config.TextColumn("Category", required=True),  # 类别名（必填）
                "aliases": st.column_config.TextColumn("Aliases (match claim categories)", width="medium"),  # 别名
                "max_amount": st.column_config.NumberColumn("Max amount", format="%.0f"),  # 上限金额
                "limit_basis": st.column_config.SelectboxColumn("Limit basis", options=LIMIT_BASES, default="per_claim"),  # 限额口径：下拉选择
                "receipt_required_over": st.column_config.NumberColumn("Receipt above", format="%.0f"),  # 类别单独的收据门槛
                "preapproval_required": st.column_config.CheckboxColumn("Pre-approval"),  # 是否需要事前审批：勾选框
                "allowed": st.column_config.CheckboxColumn("Reimbursable", default=True),  # 是否可报销：勾选框
                "clause": st.column_config.TextColumn("Source clause", width="large"),  # 政策原文
            },  # 列设置结束
        )  # 表格结束
        if st.form_submit_button("💾 Save rules", type="primary"):  # 点击“保存规则”
            cats = [{k: (None if pd.isna(v) else v) for k, v in row.items()} for row in edited.to_dict("records") if row.get("category")]  # 表格转成字典列表，空值转成 None，去掉没有类别名的行
            ss.rules = normalize_rules({  # 组合成新规则并清洗
                "policy_name": name, "currency": currency, "receipt_required_over": receipt or None,  # 政策名称、货币、收据门槛（0 转成 None）
                "submission_deadline_days": deadline or None, "preapproval_required_over": pre or None,  # 提交期限、事前审批门槛
                "tolerance_pct": tol, "weekend_requires_justification": weekend,  # 容忍区间、周末规则
                "prohibited_items": [p for p in prohibited.splitlines() if p.strip()],  # 禁止项目：按行拆开，去掉空行
                "categories": cats, "vague_clauses": r.get("vague_clauses", []),  # 类别规则；主观条款保持不变
            })  # 规则组合结束
            ss.review = ss.stress = None  # 规则变了，清空旧结果
            st.success("Rules saved. Re-run the review / stress test to apply them.")  # 提示保存成功

    if r.get("vague_clauses"):  # 如果有主观措辞条款
        st.subheader("⚠️ Subjective clauses detected")  # 小标题
        st.caption("These clauses use wording that cannot be checked objectively; they are flagged in the stress test.")  # 说明
        for v in r["vague_clauses"]:  # 逐条
            st.markdown(f"- “{v['clause']}” — " + ", ".join(f"`{t}`" for t in v["terms"]))  # 显示条款原文和出现的主观词
    with st.expander("JSON rules"):  # 可展开查看规则 JSON
        st.code(rules_to_json(ss.rules), language="json")  # 以 JSON 代码格式显示
    st.download_button("⬇️ Download rules JSON", rules_to_json(ss.rules), "policy_rules.json", "application/json")  # 下载规则 JSON 按钮


# ---------------------------------------------------------------------------；分隔线
# Page: Compliance review；页面三：合规审查；Page: Compliance review
# ---------------------------------------------------------------------------；分隔线
def color_decision(v):  # 给表格里的结论上色
    c = DECISION_COLORS.get(v)  # 找到这个结论对应的颜色
    return f"color: {c}; font-weight: 600" if c else ""  # 返回 CSS 样式（加粗并上色）；不是结论则不改样式


def page_review():  # 合规审查页
    st.title("✅ Automated Compliance Review")  # 页面标题
    if not ss.rules or ss.expenses is None:  # 缺少政策或报销数据
        st.info("Load both a policy and expense records on the **Home & Upload** page first.")  # 提示先上传
        return  # 结束这个页面
    c1, c2 = st.columns([1, 3])  # 分成两栏
    run = c1.button("▶️ Run compliance review", type="primary", use_container_width=True)  # 按钮：运行合规审查
    c2.caption("Checks: category coverage, spending limits (per claim / person / night / day / month), receipts, pre-approval, "  # 说明检查了哪些项目
               "submission deadline, prohibited items, weekend rules, duplicates, split claims and vague descriptions.")  # （续）
    if run or ss.review is None:  # 点了按钮，或者还没审查过
        with st.spinner("Reviewing claims…"):  # 显示转圈动画
            ss.review = evaluate(ss.expenses, ss.rules)  # 调用判定引擎（核心只有这一行）
    res = ss.review.copy()  # 复制一份结果用于显示
    for cid, ov in ss.overrides.items():  # 逐个人工复核的决定
        m = res["claim_id"].astype(str) == cid  # 找到这笔报销
        if ov.get("final"):  # 如果填了最终决定
            res.loc[m, "final_decision"] = ov["final"]  # 写进“最终结论”列
    if "final_decision" not in res:  # 如果还没有最终结论列
        res["final_decision"] = None  # 先建一列空值
    res["final_decision"] = res["final_decision"].fillna(res["decision"])  # 没有人工决定的，最终结论 = 系统结论

    s = summary(ss.review)  # 统计汇总
    cur = ss.rules["currency"]  # 政策货币
    m = st.columns(5)  # 五个指标卡
    m[0].metric("Claims reviewed", s["total"])  # 审查笔数
    m[1].metric("Auto-approved", s["approved"], f"{cur} {s['amount_approved']:,.0f}", delta_color="off")  # 自动批准笔数和金额
    m[2].metric("Auto-rejected", s["rejected"], f"{cur} {s['amount_rejected']:,.0f}", delta_color="off")  # 自动拒绝笔数和金额
    m[3].metric("Manual review", s["manual"])  # 转人工笔数
    m[4].metric("Automation rate", f"{s['auto_rate']:.0f}%", help="Share of claims decided without human intervention")  # 自动化率

    g1, g2 = st.columns([3, 2])  # 图表区分成两栏
    with g1:  # 左栏
        chart_df = res.assign(cat=res["category"].replace("", "(blank)")).groupby(["cat", "decision"]).size().reset_index(name="claims")  # 按类别和结论统计笔数（空类别显示为 (blank)）
        st.altair_chart(  # 显示 Altair 图表
            alt.Chart(chart_df).mark_bar().encode(  # 条形图
                y=alt.Y("cat:N", title=None, sort="-x"), x=alt.X("claims:Q", title="Claims"),  # 纵轴是类别，横轴是笔数
                color=alt.Color("decision:N", scale=alt.Scale(domain=list(DECISION_COLORS), range=list(DECISION_COLORS.values())), legend=alt.Legend(orient="bottom", title=None)),  # 颜色按结论区分，用固定的绿 / 红 / 橙
                tooltip=["cat", "decision", "claims"],  # 鼠标悬停显示的内容
            ).properties(height=260, title="Decisions by expense category"),  # 图表高度和标题
            use_container_width=True,  # 宽度占满
        )  # 图表结束
    with g2:  # 右栏
        issues = res["issues"].str.split(", ").explode()  # 把“问题类别”拆开，一行一个
        issues = issues[issues.str.len() > 0].value_counts().reset_index()  # 去掉空值，统计每种问题出现次数
        issues.columns = ["check", "claims"]  # 设置列名
        if len(issues):  # 如果有问题
            st.altair_chart(  # 显示图表
                alt.Chart(issues).mark_bar(color="#1570ef").encode(  # 蓝色条形图
                    y=alt.Y("check:N", sort="-x", title=None), x=alt.X("claims:Q", title="Claims flagged"), tooltip=["check", "claims"]  # 纵轴是检查项，横轴是笔数
                ).properties(height=260, title="Most frequent issues"),  # 高度和标题
                use_container_width=True,  # 宽度占满
            )  # 图表结束

    tab_all, tab_manual, tab_detail = st.tabs(["📋 All decisions", f"🧑‍⚖️ Manual review queue ({s['manual']})", "🔍 Claim detail"])  # 三个标签：全部结论、人工复核队列（带数量）、单条详情
    cols = ["claim_id", "employee", "date", "category", "policy_category", "amount", "decision", "final_decision", "reasons"]  # 结果表要显示的列
    with tab_all:  # 标签一：全部结论
        f1, f2 = st.columns([2, 2])  # 两栏
        sel = f1.multiselect("Filter by decision", [APPROVED, REJECTED, MANUAL], default=[APPROVED, REJECTED, MANUAL])  # 按结论筛选的多选框
        q = f2.text_input("Search (employee, category, description)")  # 搜索框
        view = res[res["decision"].isin(sel)]  # 按结论筛选
        if q:  # 如果输入了搜索词
            mask = view[["employee", "category", "description", "claim_id"]].astype(str).apply(lambda c: c.str.contains(q, case=False)).any(axis=1)  # 在员工、类别、描述、单号里搜索（不区分大小写）
            view = view[mask]  # 只保留匹配的行
        st.dataframe(  # 显示表格
            view[cols].style.map(color_decision, subset=["decision", "final_decision"]).format({"amount": "{:,.2f}"}, na_rep="—"),  # 结论上色、金额格式化、空值显示为 —
            use_container_width=True, hide_index=True, height=420,  # 宽度、隐藏行号、高度
            column_config={"date": st.column_config.DateColumn("Date"), "reasons": st.column_config.TextColumn("Reasons", width="large")},  # 日期列和原因列的显示设置
        )  # 表格结束
    with tab_manual:  # 标签二：人工复核队列
        q = res[res["decision"] == MANUAL].copy()  # 取出所有转人工的报销
        if q.empty:  # 没有
            st.success("No claims require manual review.")  # 提示不需要人工复核
        else:  # 有
            st.caption("Ambiguous claims are referred to an approver. Record the final decision and a note; they are included in the export.")  # 说明
            q["approver_note"] = [ss.overrides.get(str(c), {}).get("note", "") for c in q["claim_id"]]  # 加一列：之前保存的审核备注
            ed = st.data_editor(  # 可编辑表格
                q[["claim_id", "employee", "category", "amount", "reasons", "final_decision", "approver_note"]],  # 显示的列
                hide_index=True, use_container_width=True, disabled=["claim_id", "employee", "category", "amount", "reasons"],  # 前五列不能编辑
                column_config={  # 列设置
                    "final_decision": st.column_config.SelectboxColumn("Final decision", options=[MANUAL, APPROVED, REJECTED], required=True),  # 最终决定：下拉选择
                    "approver_note": st.column_config.TextColumn("Approver note", width="medium"),  # 审核备注
                    "reasons": st.column_config.TextColumn("Why referred", width="large"),  # 转人工的原因
                },  # 列设置结束
                key="manual_editor",  # 表格的唯一标识
            )  # 表格结束
            if st.button("💾 Save approver decisions"):  # 按钮：保存审核决定
                for row in ed.itertuples():  # 逐行
                    ss.overrides[str(row.claim_id)] = {"final": row.final_decision, "note": row.approver_note}  # 保存最终决定和备注
                st.success("Saved.")  # 提示已保存
                st.rerun()  # 刷新页面
    with tab_detail:  # 标签三：单条详情
        cid = st.selectbox("Select claim", res["claim_id"].astype(str))  # 下拉选择一笔报销
        row = res[res["claim_id"].astype(str) == cid].iloc[0]  # 取出这一笔
        a, b = st.columns([2, 3])  # 左右两栏
        with a:  # 左栏
            st.markdown(f"### {cid} &nbsp; {badge(row['decision'], DECISION_COLORS[row['decision']])}", unsafe_allow_html=True)  # 显示单号和彩色结论标签
            info = {k: row[k] for k in ["employee", "department", "date", "submission_date", "category", "policy_category", "amount",  # 要显示的字段
                                        "description", "receipt", "preapproved", "attendees", "nights", "justification"]}  # （续）
            st.table(pd.DataFrame({"field": list(info), "value": [("—" if pd.isna(v) or v == "" else str(v)) for v in info.values()]}).set_index("field"))  # 以“字段 - 值”表格显示，空值显示 —
        with b:  # 右栏
            st.markdown("#### Rule checks")  # 小标题：规则检查
            if not row["_findings"]:  # 没有任何问题
                st.success("All applicable rules satisfied.")  # 显示全部通过
            for fnd in row["_findings"]:  # 逐个问题
                icon = "❌" if fnd["level"] == REJECTED else "⚠️"  # 拒绝级用 ❌，转人工级用 ⚠️
                st.markdown(f"{icon} **{fnd['check']}** — {fnd['msg']}")  # 显示检查名和说明
            pc = next((c for c in ss.rules["categories"] if c["category"] == row["policy_category"]), None)  # 找到对应的政策类别规则
            if pc and pc.get("clause"):  # 有政策原文
                st.markdown("#### Applicable policy clause")  # 小标题
                st.info(pc["clause"])  # 显示政策原文

    export = res.drop(columns=["_findings"]).copy()  # 导出数据：去掉内部用的详细问题列
    export["approver_note"] = [ss.overrides.get(str(c), {}).get("note", "") for c in export["claim_id"]]  # 加一列：审核备注
    buf = io.BytesIO()  # 准备内存文件
    export.to_excel(buf, index=False)  # 写成 Excel
    d1, d2, _ = st.columns([1, 1, 3])  # 放两个下载按钮
    d1.download_button("⬇️ Export Excel", buf.getvalue(), "compliance_review.xlsx", use_container_width=True)  # 下载 Excel
    d2.download_button("⬇️ Export CSV", export.to_csv(index=False), "compliance_review.csv", use_container_width=True)  # 下载 CSV


# ---------------------------------------------------------------------------；分隔线
# Page: Stress test；页面四：压力测试；Page: Stress test
# ---------------------------------------------------------------------------；分隔线
def page_stress():  # 压力测试页
    st.title("🧪 Policy Stress Test")  # 页面标题
    if not ss.rules:  # 还没有规则
        st.info("Upload a policy on the **Home & Upload** page first (or load the sample data).")  # 提示先上传政策
        return  # 结束这个页面
    st.caption("Generates boundary, loophole and exception scenarios, processes them through the same decision engine and "  # 说明
               "identifies where the policy produces inconsistent or unreasonable outcomes.")  # （续）
    cfg = llm_cfg()  # 当前大模型配置
    c1, c2, c3 = st.columns([1.2, 1.5, 2])  # 三栏
    n_llm = c2.slider("Extra AI-generated scenarios", 0, 30, 12 if cfg.enabled else 0, disabled=not cfg.enabled,  # 滑块：额外生成多少个 AI 场景（没 key 时不能用）
                      help="Requires an API key in the sidebar")  # （续）悬停提示
    use_llm_report = c3.checkbox("AI-written executive summary", value=cfg.enabled, disabled=not cfg.enabled)  # 勾选框：用 AI 写执行摘要
    if c1.button("▶️ Run stress test", type="primary", use_container_width=True) or ss.stress is None:  # 点了“运行”，或者还没运行过
        with st.spinner("Generating scenarios and testing the policy…"):  # 显示转圈动画
            ss.stress = run_stress_test(ss.rules, ss.expenses, cfg, n_llm)  # 运行压力测试
            ss.report_summary = template_summary(ss.stress, ss.rules)  # 先用模板生成摘要
            if use_llm_report and cfg.enabled:  # 如果要求 AI 写摘要
                try:  # 尝试
                    ss.report_summary = llm_summary(ss.stress, ss.rules, cfg)  # 用 AI 写摘要
                except Exception as e:  # AI 出错
                    st.warning(f"AI summary failed, using template: {e}")  # 提示失败，继续使用模板摘要
    stt = ss.stress  # 压力测试结果（起个短名字）
    if stt.get("llm_error"):  # 如果 AI 场景生成失败
        st.warning(f"AI scenario generation failed: {stt['llm_error']}")  # 显示警告
    res, F = stt["results"], stt["findings"]  # 场景结果和漏洞列表

    m = st.columns(5)  # 五个指标卡
    m[0].metric("Robustness score", f"{stt['score']}/100")  # 稳健性得分
    m[1].metric("Scenarios tested", len(res))  # 测试场景数
    m[2].metric("High-severity", sum(f["severity"] == "High" for f in F))  # 高严重度漏洞数
    m[3].metric("Medium-severity", sum(f["severity"] == "Medium" for f in F))  # 中严重度漏洞数
    m[4].metric("Low-severity", sum(f["severity"] == "Low" for f in F))  # 低严重度漏洞数

    t1, t2, t3, t4 = st.tabs(["🚩 Weaknesses", "🧾 Scenarios", "📈 Sensitivity", "📄 Assessment report"])  # 四个标签：漏洞、场景、敏感性、评估报告
    with t1:  # 标签一：漏洞
        if not F:  # 没有漏洞
            st.success("No weaknesses found.")  # 显示“未发现漏洞”
        for f in F:  # 逐个漏洞
            with st.expander(f"{f['id']} · {f['title']}", expanded=f["severity"] == "High"):  # 可展开的折叠框，高严重度默认展开
                st.markdown(badge(f["severity"], SEV_COLORS[f["severity"]]) + f" &nbsp; <small>{f['area']}</small>", unsafe_allow_html=True)  # 严重度标签和领域
                st.markdown(f"**Evidence.** {f['evidence']}")  # 证据
                st.markdown(f"**Business impact.** {f['impact']}")  # 业务影响
                st.markdown(f"**Recommendation.** {f['recommendation']}")  # 修改建议
                if f.get("suggested_clause"):  # 如果有建议条款
                    st.success(f"**Suggested clause:** {f['suggested_clause']}")  # 绿色框显示
                if f.get("scenarios"):  # 如果有相关场景
                    st.dataframe(res[res["claim_id"].isin(f["scenarios"])][["claim_id", "scenario", "amount", "decision", "reasons"]]  # 显示这些场景的表格
                                 .style.map(color_decision, subset=["decision"]), hide_index=True, use_container_width=True)  # （续）结论上色
    with t2:  # 标签二：场景
        fam = res.groupby(["family", "decision"]).size().reset_index(name="n")  # 按场景类型和结论统计
        st.altair_chart(  # 显示图表
            alt.Chart(fam).mark_bar().encode(  # 条形图
                y=alt.Y("family:N", title=None), x=alt.X("n:Q", title="Scenarios", stack="normalize", axis=alt.Axis(format="%")),  # 纵轴是场景类型；横轴按百分比堆叠
                color=alt.Color("decision:N", scale=alt.Scale(domain=list(DECISION_COLORS), range=list(DECISION_COLORS.values())), legend=alt.Legend(orient="bottom", title=None)),  # 颜色按结论区分
                tooltip=["family", "decision", "n"],  # 悬停提示
            ).properties(height=320, title="Outcome mix by scenario family"),  # 高度和标题
            use_container_width=True,  # 宽度占满
        )  # 图表结束
        fams = st.multiselect("Scenario families", list(res["family"].unique()), default=list(res["family"].unique()))  # 按场景类型筛选的多选框
        show = ["claim_id", "family", "scenario", "category", "amount", "attendees", "nights", "receipt", "preapproved", "decision", "reasons"]  # 要显示的列
        if "expected" in res and res["expected"].astype(str).str.len().gt(0).any():  # 如果有 AI 场景（有合理预期）
            show.insert(-1, "expected")  # 多显示一列“合理预期”
        st.dataframe(res[res["family"].isin(fams)][show].style.map(color_decision, subset=["decision"]).format({"amount": "{:,.2f}"}),  # 显示场景表格
                     hide_index=True, use_container_width=True, height=420)  # （续）
    with t3:  # 标签三：敏感性分析
        sens = stt.get("sensitivity")  # 取出结果
        if sens is None:  # 没有上传真实报销
            st.info("Upload expense records to see how approval rates on your real claims change when limits move ±20%.")  # 提示上传后才能看
        else:  # 否则
            st.caption("How the outcome mix of your uploaded claims changes if all category limits are scaled.")  # 说明
            long = sens.melt(id_vars="limit_factor", value_vars=["approved_pct", "rejected_pct", "manual_pct"], var_name="outcome", value_name="pct")  # 把表格从“宽”转成“长”格式，方便画折线图
            long["outcome"] = long["outcome"].map({"approved_pct": APPROVED, "rejected_pct": REJECTED, "manual_pct": MANUAL})  # 把列名换成三种结论
            st.altair_chart(  # 显示折线图
                alt.Chart(long).mark_line(point=True).encode(  # 带圆点的折线
                    x=alt.X("limit_factor:N", title="Limits as % of current", sort=None), y=alt.Y("pct:Q", title="% of claims"),  # 横轴是限额比例，纵轴是百分比
                    color=alt.Color("outcome:N", scale=alt.Scale(domain=list(DECISION_COLORS), range=list(DECISION_COLORS.values())), legend=alt.Legend(orient="bottom", title=None)),  # 颜色按结论区分
                    tooltip=["limit_factor", "outcome", alt.Tooltip("pct:Q", format=".1f")],  # 悬停提示
                ).properties(height=320),  # 高度
                use_container_width=True,  # 宽度占满
            )  # 图表结束
            st.dataframe(sens.style.format({"approved_pct": "{:.1f}%", "rejected_pct": "{:.1f}%", "manual_pct": "{:.1f}%", "approved_amount": "{:,.0f}"}),  # 显示数据表（百分比和金额格式化）
                         hide_index=True, use_container_width=True)  # （续）
    with t4:  # 标签四：评估报告
        summary_text = st.text_area("Executive summary (editable)", ss.report_summary, height=160)  # 执行摘要（可以修改）
        ss.report_summary = summary_text  # 保存修改后的摘要
        md = build_markdown(stt, ss.rules, summary_text)  # 生成 Markdown 报告
        html_str = build_html(stt, ss.rules, summary_text)  # 生成 HTML 报告
        d1, d2, d3, _ = st.columns([1, 1, 1, 2])  # 三个下载按钮
        try:  # 尝试生成 PDF
            d1.download_button("⬇️ PDF report", html_to_pdf(html_str), "policy_assessment_report.pdf", "application/pdf", use_container_width=True)  # 下载 PDF
        except Exception as e:  # 生成 PDF 出错
            d1.caption(f"PDF unavailable: {e}")  # 显示原因
        d2.download_button("⬇️ Markdown", md, "policy_assessment_report.md", use_container_width=True)  # 下载 Markdown
        d3.download_button("⬇️ HTML", html_str, "policy_assessment_report.html", "text/html", use_container_width=True)  # 下载 HTML
        with st.container(border=True):  # 带边框的区域
            st.markdown(md)  # 在网页上预览报告


def render_status():  # 填写侧边栏的状态灯
    with status_box.container():  # 写进之前占好的位置
        st.caption("STATUS")  # 小标题：状态
        st.write(("🟢" if ss.rules else "⚪️") + " Policy " + (f"· {len(ss.rules['categories'])} categories" if ss.rules else "not loaded"))  # 政策：绿灯 + 类别数，或灰灯 + 未加载
        st.write(("🟢" if ss.expenses is not None else "⚪️") + " Expenses " + (f"· {len(ss.expenses)} claims" if ss.expenses is not None else "not loaded"))  # 报销：绿灯 + 笔数，或灰灯 + 未加载
        st.write(("🟢" if ss.review is not None else "⚪️") + " Compliance review")  # 合规审查是否已完成
        st.write(("🟢" if ss.stress else "⚪️") + " Stress test & report")  # 压力测试是否已完成


{  # 页面路由：页面名 → 页面函数
    "🏠 Home & Upload": page_home,  # 首页
    "📜 Policy Rules": page_rules,  # 规则页
    "✅ Compliance Review": page_review,  # 合规审查页
    "🧪 Policy Stress Test": page_stress,  # 压力测试页
}[page]()  # 根据侧边栏选中的页面，调用对应的函数
render_status()  # 最后更新侧边栏状态灯
