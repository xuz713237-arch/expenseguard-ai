"""Policy assessment report: Markdown, HTML and PDF renderings."""  # 模块说明：生成政策评估报告的 Markdown、HTML 和 PDF 三种格式
from __future__ import annotations  # 让类型注解延迟解析

import html  # html：用来转义特殊字符，防止内容破坏 HTML 结构
import io  # io：在内存里读写二进制数据（生成 PDF 用）
import json  # json：把分析结果转成 JSON 发给大模型
from typing import Dict, List, Optional  # 类型注解用的类型

import pandas as pd  # pandas：处理表格数据

from .llm import LLMConfig, chat  # 从同一个包里导入大模型配置和对话函数

SEV_COLOR = {"High": "#b42318", "Medium": "#b54708", "Low": "#175cd3"}  # 三种严重度对应的颜色（HTML/PDF 报告里使用）


def template_summary(st: Dict, rules: Dict) -> str:  # 不用 AI 时，用模板句子生成执行摘要
    f = st["findings"]  # 取出所有漏洞发现
    n_hi = sum(x["severity"] == "High" for x in f)  # 统计高严重度漏洞数量（True 算 1，False 算 0）
    n_md = sum(x["severity"] == "Medium" for x in f)  # 统计中严重度漏洞数量
    n_lo = sum(x["severity"] == "Low" for x in f)  # 统计低严重度漏洞数量
    res = st["results"]  # 取出所有场景的判定结果表
    s = (f"{len(res)} hypothetical expense scenarios were generated and processed through the automated decision engine "  # 第一句：测试了多少个场景
         f"to test whether “{rules.get('policy_name', 'the policy')}” produces consistent and reasonable outcomes. "  # 测试的是哪份政策
         f"The analysis identified {len(f)} policy weaknesses ({n_hi} high, {n_md} medium, {n_lo} low severity), "  # 找到多少漏洞，各严重度各几个
         f"giving a policy robustness score of {st['score']}/100. ")  # 稳健性得分
    if f:  # 如果有漏洞
        s += "The most significant issues are: " + "; ".join(x["title"].lower() for x in f[:3]) + ". "  # 列出最严重的前 3 个漏洞标题
    s += ("Addressing the recommended revisions below would close the identified loopholes, reduce the share of claims "  # 最后一句：说明修改建议的作用
          "requiring manual review, and make approval decisions more consistent across approvers.")  # （接上一行）
    return s  # 返回拼好的摘要


def llm_summary(st: Dict, rules: Dict, cfg: LLMConfig) -> str:  # 用大模型写执行摘要
    payload = {  # 准备发给大模型的数据
        "policy": rules.get("policy_name"),  # 政策名称
        "score": st["score"],  # 稳健性得分
        "scenarios": len(st["results"]),  # 场景数量
        "findings": [{k: v for k, v in f.items() if k != "scenarios"} for f in st["findings"]],  # 所有漏洞（去掉很长的场景编号列表，节省字数）
    }  # 数据准备结束
    return chat(  # 调用大模型
        cfg,  # 模型配置
        "You are a senior internal-audit consultant writing for the finance team of an SME. "  # 系统提示词：设定角色为内部审计顾问
        "Write a concise executive summary (2 short paragraphs, plain prose, no headings, no bullet points) of a "  # 要求：两段、纯文字、不要标题和列表
        "policy stress test, covering overall robustness, the most material weaknesses and their business impact, "  # 内容：整体稳健性、主要漏洞及业务影响
        "and the priority revisions.",  # 以及优先修改建议
        json.dumps(payload, default=str),  # 用户消息：分析数据的 JSON 文本（default=str 让日期等也能转成文字）
        temperature=0.3,  # 稍低的随机性，保证写作稳定
    ).strip()  # 去掉回答首尾的空白


def build_markdown(st: Dict, rules: Dict, summary_text: str) -> str:  # 生成 Markdown 格式的报告
    res = st["results"]  # 所有场景的判定结果
    lines = [  # 报告的每一行先放进列表，最后再拼接
        f"# Policy Assessment Report",  # 一级标题
        f"**Policy:** {rules.get('policy_name', '')}  ",  # 政策名称（行尾两个空格在 Markdown 里表示换行）
        f"**Generated:** {st['generated_at']:%Y-%m-%d %H:%M} by ExpenseGuard AI  ",  # 生成时间
        f"**Robustness score:** {st['score']}/100  ",  # 稳健性得分
        f"**Scenarios tested:** {len(res)}",  # 测试的场景数
        "",  # 空行
        "## 1. Executive summary",  # 第 1 节标题
        summary_text,  # 执行摘要正文
        "",  # 空行
        "## 2. Stress-test outcomes by scenario family",  # 第 2 节标题
        "",  # 空行
        "| Family | Scenarios | Approved | Rejected | Manual review |",  # 表格表头
        "|---|---|---|---|---|",  # 表格分隔线
    ]  # 列表定义结束
    for fam, g in res.groupby("family", sort=False):  # 按场景类型分组（sort=False 保持原来的顺序）
        vc = g["decision"].value_counts()  # 统计这组里各种结论的数量
        lines.append(f"| {fam} | {len(g)} | {vc.get('Approved', 0)} | {vc.get('Rejected', 0)} | {vc.get('Manual Review', 0)} |")  # 输出一行：类型、场景数、批准数、拒绝数、转人工数
    lines += ["", "## 3. Identified weaknesses and recommended revisions", ""]  # 第 3 节标题
    for f in st["findings"]:  # 逐个漏洞输出
        lines += [  # 追加这个漏洞的内容
            f"### {f['id']} · {f['title']}",  # 小标题：编号和标题
            f"*Severity:* **{f['severity']}** · *Area:* {f['area']}",  # 严重度和所属领域
            "",  # 空行
            f"**Evidence.** {f['evidence']}",  # 证据
            "",  # 空行
            f"**Business impact.** {f['impact']}",  # 业务影响
            "",  # 空行
            f"**Recommendation.** {f['recommendation']}",  # 修改建议
        ]  # 追加结束
        if f.get("suggested_clause"):  # 如果有建议的条款原文
            lines += ["", f"> **Suggested clause:** {f['suggested_clause']}"]  # 用引用格式显示
        if f.get("scenarios"):  # 如果有相关场景编号
            lines += ["", f"*Scenarios:* {', '.join(f['scenarios'][:20])}{' …' if len(f['scenarios']) > 20 else ''}"]  # 最多列 20 个，多的用省略号表示
        lines.append("")  # 每个漏洞后加空行
    sens: Optional[pd.DataFrame] = st.get("sensitivity")  # 取敏感性分析结果（只有上传了报销数据才有）
    if sens is not None:  # 如果有敏感性分析结果
        lines += ["## 4. Sensitivity of approval rates to limit changes (uploaded claims)", "",  # 第 4 节标题
                  "| Limits at | Approved % | Rejected % | Manual % | Approved amount |", "|---|---|---|---|---|"]  # 表头和分隔线
        for r in sens.itertuples():  # 逐行输出
            lines.append(f"| {r.limit_factor} | {r.approved_pct:.1f} | {r.rejected_pct:.1f} | {r.manual_pct:.1f} | {r.approved_amount:,.0f} |")  # 限额比例、批准率、拒绝率、转人工率、批准金额
        lines.append("")  # 空行
    return "\n".join(lines)  # 用换行把所有行拼成完整的 Markdown 文本


def build_html(st: Dict, rules: Dict, summary_text: str) -> str:  # 生成 HTML 格式的报告（PDF 也由它转换）
    e = html.escape  # 给转义函数起个短名字
    res = st["results"]  # 所有场景的判定结果
    fam_rows = "".join(  # 拼接表格的每一行
        f"<tr><td>{e(str(fam))}</td><td>{len(g)}</td><td>{(g['decision']=='Approved').sum()}</td>"  # 一行：场景类型、数量、批准数
        f"<td>{(g['decision']=='Rejected').sum()}</td><td>{(g['decision']=='Manual Review').sum()}</td></tr>"  # 拒绝数、转人工数
        for fam, g in res.groupby("family", sort=False)  # 对每个场景类型生成一行
    )  # 拼接结束
    items = []  # 每个漏洞的 HTML 片段
    for f in st["findings"]:  # 逐个漏洞处理
        clause = (f"<p style='background:#f4f6f8;padding:6px 8px;border-left:3px solid #475467'><b>Suggested clause:</b> "  # 如果有建议条款，生成一个灰底的段落
                  f"{e(f['suggested_clause'])}</p>") if f.get("suggested_clause") else ""  # 没有则为空字符串
        items.append(  # 追加这个漏洞的 HTML
            f"<h3>{e(f['id'])} · {e(f['title'])}</h3>"  # 小标题
            f"<p><b style='color:{SEV_COLOR[f['severity']]}'>{e(f['severity'])} severity</b> · {e(f['area'])}</p>"  # 严重度（带颜色）和领域
            f"<p><b>Evidence.</b> {e(f['evidence'])}</p>"  # 证据
            f"<p><b>Business impact.</b> {e(f['impact'])}</p>"  # 业务影响
            f"<p><b>Recommendation.</b> {e(f['recommendation'])}</p>{clause}"  # 修改建议和建议条款
        )  # 追加结束
    sens_html = ""  # 敏感性分析的 HTML，默认为空
    sens = st.get("sensitivity")  # 取敏感性分析结果
    if sens is not None:  # 如果有结果
        sens_html = ("<h2>4. Sensitivity of approval rates to limit changes</h2><table><tr><th>Limits at</th><th>Approved %</th>"  # 第 4 节标题和表头
                     "<th>Rejected %</th><th>Manual %</th><th>Approved amount</th></tr>" +  # （表头续）
                     "".join(f"<tr><td>{r.limit_factor}</td><td>{r.approved_pct:.1f}</td><td>{r.rejected_pct:.1f}</td>"  # 每行数据
                             f"<td>{r.manual_pct:.1f}</td><td>{r.approved_amount:,.0f}</td></tr>" for r in sens.itertuples())  # （续）
                     + "</table>")  # 表格结束
    paras = "".join(f"<p>{e(p)}</p>" for p in summary_text.split("\n") if p.strip())  # 把执行摘要的每一段变成一个 <p> 段落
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
</body></html>"""  # 上面从“return f\"\"\"”开始的多行字符串是完整的 HTML 模板：样式、标题、摘要、表格和漏洞列表


def html_to_pdf(html_str: str) -> bytes:  # 把 HTML 排版成 A4 尺寸的 PDF
    import fitz  # PyMuPDF 库（导入名是 fitz）

    buf = io.BytesIO()  # 在内存里准备一个文件
    story = fitz.Story(html=html_str)  # 把 HTML 交给排版引擎
    writer = fitz.DocumentWriter(buf)  # 创建 PDF 写入器
    mediabox = fitz.paper_rect("a4")  # A4 纸的尺寸
    where = mediabox + (48, 48, -48, -48)  # 内容区域：四周各留 48 点边距
    more = 1  # 标记“还有内容没排完”
    while more:  # 只要还有内容就继续加页
        dev = writer.begin_page(mediabox)  # 开始新的一页
        more, _ = story.place(where)  # 把尽可能多的内容排进这一页，返回是否还有剩余
        story.draw(dev)  # 画到页面上
        writer.end_page()  # 结束这一页
    writer.close()  # 关闭写入器，PDF 完成
    return buf.getvalue()  # 返回 PDF 的二进制数据
