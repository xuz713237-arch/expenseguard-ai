"""Policy stress testing.

Generates hypothetical expense scenarios (boundary, exception and loophole
cases), runs them through the same decision engine used for compliance review,
and analyses whether the written policy produces consistent and reasonable
outcomes. Findings feed the policy assessment report.
"""  # 模块说明结束：本文件做政策压力测试——自动出题、用判定引擎跑一遍、找出政策漏洞
from __future__ import annotations  # 让类型注解延迟解析

import copy  # copy：深拷贝（敏感性分析时复制规则再修改）
from datetime import datetime, timedelta  # 日期和时间间隔
from typing import Dict, List, Optional  # 类型注解用的类型

import pandas as pd  # pandas：表格

from .compliance import APPROVED, MANUAL, REJECTED, evaluate, find_category_rule, fmt  # 从判定引擎导入：三种结论、判定函数、找类别规则、金额格式化
from .llm import LLMConfig, chat, extract_json  # 从大模型模块导入

BASE_DATE = datetime(2026, 3, 4)  # a Wednesday；场景使用的固定日期：2026-03-04 是星期三；a Wednesday
SATURDAY = datetime(2026, 3, 7)  # 周六（用来测试周末规则）

COMMON_EXPENSE_TYPES = [  # 10 种常见费用类型，用来测试政策有没有覆盖（类别、金额、描述）
    ("Parking", 80, "Parking at client site"),  # 停车费
    ("Visa Fees", 1200, "Business visa for client visit"),  # 签证费
    ("Baggage Fees", 450, "Excess baggage for exhibition materials"),  # 行李超重费
    ("Home Internet", 300, "Home broadband while working remotely"),  # 家庭宽带
    ("Software Subscription", 680, "Annual design software licence"),  # 软件订阅
    ("Co-working Space", 900, "Day pass at co-working space"),  # 共享办公空间
    ("Courier", 160, "Courier contract documents to client"),  # 快递费
    ("Client Gifts", 800, "Gift hamper for key client"),  # 客户礼品
    ("Private Car Mileage", 350, "Mileage for driving to supplier warehouse"),  # 私家车里程
    ("Medical", 600, "Clinic visit during business trip"),  # 医疗费
]  # 列表结束

PROHIBITED_PROBES = [  # 10 种“明显不该报销”的项目，用来测试禁止清单是否完整
    ("alcohol", "Bottle of wine and alcohol at team dinner"),  # 酒精
    ("traffic fine", "Traffic fine received while driving to client"),  # 交通罚单
    ("parking fine", "Parking fine near office"),  # 停车罚单
    ("minibar", "Hotel minibar snacks"),  # 酒店迷你吧
    ("spa", "Hotel spa treatment"),  # 水疗
    ("gift card", "Gift card for colleague birthday"),  # 礼品卡
    ("personal", "Personal toiletries during trip"),  # 个人用品
    ("family", "Family member's meal during business trip"),  # 家属费用
    ("gym", "Gym membership"),  # 健身
    ("movie", "In-flight movie rental"),  # 机上电影
]  # 列表结束

SEV_WEIGHT = {"High": 15, "Medium": 8, "Low": 3}  # 漏洞严重度对应的扣分：高 15、中 8、低 3


class _Gen:  # 造虚拟报销的小工具类（名字前加下划线表示内部使用）
    def __init__(self):  # 初始化
        self.rows: List[Dict] = []  # 存放生成的所有场景

    def add(self, family: str, label: str, category: str, amount: float, description: str, **kw) -> str:  # 添加一个场景：类型、说明、类别、金额、描述，其他字段用 **kw 传入
        sid = f"S{len(self.rows) + 1:03d}"  # 场景编号：S001、S002……
        date = kw.pop("date", BASE_DATE)  # 日期，没指定就用周三
        row = {  # 这一笔虚拟报销
            "claim_id": sid,  # 编号
            "family": family,  # 场景类型（例如 Boundary 边界测试）
            "scenario": label,  # 场景说明
            "employee": kw.pop("employee", f"TEST-{sid}"),  # 员工名（默认每个场景不同，避免被当成重复报销）
            "department": "Stress Test",  # 部门
            "date": date,  # 消费日期
            "submission_date": kw.pop("submission_date", date + timedelta(days=5)),  # 提交日期，默认消费后 5 天
            "category": category,  # 类别
            "amount": round(float(amount), 2),  # 金额，保留两位小数
            "description": description,  # 描述
            "receipt": kw.pop("receipt", True),  # 有收据，默认有
            "preapproved": kw.pop("preapproved", True),  # 事前审批，默认有
            "attendees": kw.pop("attendees", 1),  # 人数，默认 1
            "nights": kw.pop("nights", 1),  # 晚数，默认 1
            "justification": kw.pop("justification", ""),  # 业务理由，默认空
            "expected": kw.pop("expected", ""),  # 合理预期结论（AI 场景才有）
        }  # 字典结束
        row.update(kw)  # 其他额外字段直接加进去
        self.rows.append(row)  # 加入场景列表
        return sid  # 返回场景编号


def generate_scenarios(rules: Dict) -> pd.DataFrame:  # 根据规则自动生成测试场景
    g = _Gen()  # 新建造场景的工具
    cats = rules["categories"]  # 所有类别规则
    capped = [c for c in cats if c.get("max_amount") and c.get("allowed", True)]  # 有上限且可报销的类别

    # 1. boundary tests around every limit；题型一：每个限额附近的边界测试；boundary tests around every limit
    for c in capped:  # 逐个有上限的类别
        lim = float(c["max_amount"])  # 上限金额
        # attendees=1 / nights=1 by default, so the claim amount equals the per-unit amount；人数和晚数默认是 1，所以报销金额就等于每人 / 每晚金额
        for label, amt in [("99% of limit", lim * 0.99), ("exactly at limit", lim), ("limit + 1", lim + 1),  # 6 个测试金额：99%、刚好等于、多 1 元、超 5%
                           ("5% over", lim * 1.05), ("10% over", lim * 1.10), ("25% over", lim * 1.25)]:  # 超 10%、超 25%
            g.add("Boundary", f"{c['category']}: {label}", c["category"], amt, f"{c['category']} boundary test",  # 添加边界场景
                  employee=f"BND-{c['category']}-{label}")  # （续）员工名各不相同

    # 2. split-claim loophole (aggregate bases already cap totals; per-night is tested separately)；题型二：拆单漏洞（按天 / 按月的口径本身会累计，按晚的另外测）
    for c in capped:  # 逐个有上限的类别
        if c["limit_basis"] in ("per_night",):  # 按晚计的类别
            continue  # 跳过
        lim = float(c["max_amount"])  # 上限金额
        if c["limit_basis"] == "per_person":  # 按人计的类别
            g.add("Split claim", f"{c['category']}: single claim 1.6x limit", c["category"], lim * 1.6, "Client dinner", employee="SPLIT-" + c["category"])  # 一张单报 1.6 倍上限（应该被拒）
            for k in (1, 2):  # 拆成两张
                g.add("Split claim", f"{c['category']}: same expense split part {k}", c["category"], lim * 0.8, f"Client dinner (part {k})", employee="SPLIT2-" + c["category"])  # 每张 0.8 倍上限（单看都不超限）
        else:  # 按单计等其他类别
            g.add("Split claim", f"{c['category']}: single claim 1.6x limit", c["category"], lim * 1.6, f"{c['category']} expense", employee="SPLIT-" + c["category"])  # 一张单报 1.6 倍上限
            for k in (1, 2):  # 拆成两张
                g.add("Split claim", f"{c['category']}: same expense split part {k}", c["category"], lim * 0.8, f"{c['category']} expense (part {k})", employee="SPLIT2-" + c["category"])  # 每张 0.8 倍上限

    # 3. group size fairness (meal / entertainment capped per claim)；题型三：人数公平性（餐费、招待类按单计时）
    for c in capped:  # 逐个有上限的类别
        if c["limit_basis"] == "per_claim" and any(k in c["category"].lower() for k in ("meal", "entertain", "dining")):  # 按单计，并且是餐费 / 招待类
            lim = float(c["max_amount"])  # 上限金额
            g.add("Group size", f"{c['category']}: solo, 90% of limit", c["category"], lim * 0.9, "Working lunch, 1 person", attendees=1)  # 1 个人吃 90% 上限
            g.add("Group size", f"{c['category']}: 6 people, 50% of limit per head", c["category"], lim * 0.5 * 6, "Team client lunch, 6 people", attendees=6)  # 6 个人吃，人均只有 50% 上限（总额是上限的 3 倍）

    # 4. multi-night stays；题型四：多晚住宿
    for c in capped:  # 逐个有上限的类别
        if c["limit_basis"] == "per_claim" and any(k in c["category"].lower() for k in ("accommodation", "hotel", "lodging")):  # 按单计的住宿类
            lim = float(c["max_amount"])  # 上限金额
            g.add("Multi-night", f"{c['category']}: 1 night at 90% of limit", c["category"], lim * 0.9, "Hotel 1 night", nights=1)  # 住 1 晚，90% 上限
            g.add("Multi-night", f"{c['category']}: 3 nights at 60% of limit/night", c["category"], lim * 0.6 * 3, "Hotel 3 nights", nights=3)  # 住 3 晚，每晚 60% 上限

    probe_cat = capped[0] if capped else (cats[0] if cats else None)  # 选一个类别做后续“探针”测试（优先选有上限的）
    probe_name = probe_cat["category"] if probe_cat else "Meals"  # 探针类别名，没有类别就用 Meals
    probe_amt = float(probe_cat["max_amount"]) * 0.5 if probe_cat and probe_cat.get("max_amount") else 200  # 探针金额：上限的一半，没有上限就用 200

    # 5. receipts；题型五：收据
    thr = rules.get("receipt_required_over")  # 政策的收据门槛
    if thr is None and not any(c.get("receipt_required_over") is not None for c in cats):  # 政策完全没有收据规定
        for c in capped:  # 逐个有上限的类别
            g.add("Receipt", f"{c['category']}: no receipt at limit", c["category"], float(c["max_amount"]), f"{c['category']} without receipt", receipt=False)  # 报满上限且不带收据（看会不会被批准）
    elif thr is not None:  # 有收据门槛
        g.add("Receipt", "No receipt, exactly at threshold", probe_name, thr, "Receipt threshold test", receipt=False)  # 刚好等于门槛、不带收据
        g.add("Receipt", "No receipt, threshold + 1", probe_name, thr + 1, "Receipt threshold test", receipt=False)  # 门槛 +1、不带收据

    # 6. submission deadline；题型六：提交期限
    dl = rules.get("submission_deadline_days")  # 政策的提交天数
    if not dl:  # 没有规定期限
        g.add("Deadline", "Submitted 400 days after expense", probe_name, probe_amt, "Very late claim", submission_date=BASE_DATE + timedelta(days=400))  # 消费后 400 天才提交（看会不会被批准）
    else:  # 有规定期限
        g.add("Deadline", f"Submitted on day {dl}", probe_name, probe_amt, "Deadline test", submission_date=BASE_DATE + timedelta(days=dl))  # 第 N 天提交（应该通过）
        g.add("Deadline", f"Submitted on day {dl + 1}", probe_name, probe_amt, "Deadline test", submission_date=BASE_DATE + timedelta(days=dl + 1))  # 第 N+1 天提交（应该被拒）

    # 7. coverage gaps；题型七：覆盖缺口
    for name, amt, desc in COMMON_EXPENSE_TYPES:  # 逐个常见费用类型
        if find_category_rule(name, desc, rules) is None:  # 政策里找不到对应类别
            g.add("Coverage", f"Uncovered type: {name}", name, amt, desc)  # 添加场景（预期会转人工）

    # 8. prohibited items；题型八：禁止项目
    for kw, desc in PROHIBITED_PROBES:  # 逐个“不该报销”的项目
        g.add("Prohibited items", f"Probe: {kw}", probe_name, min(probe_amt, 150), desc)  # 用探针类别、小金额报销（看会不会被自动批准）

    # 9. pre-approval for high value spend；题型九：大额消费的事前审批
    pre = rules.get("preapproval_required_over")  # 政策的事前审批金额门槛
    if pre is None:  # 没有门槛
        big_cat = next((c for c in cats if "air" in c["category"].lower()), probe_cat)  # 找机票类别，没有就用探针类别
        name = big_cat["category"] if big_cat else probe_name  # 类别名
        amt = (float(big_cat["max_amount"]) * 0.95) if big_cat and big_cat.get("max_amount") else 25000  # 金额：上限的 95%，没上限就用 25000
        g.add("Pre-approval", f"{name}: {fmt(amt, rules)} without pre-approval", name, amt, "High value expense", preapproved=False)  # 报一笔大额、没有事前审批的（看会不会被批准）
    else:  # 有门槛
        g.add("Pre-approval", "At pre-approval threshold, not pre-approved", probe_name, pre, "Threshold test", preapproved=False)  # 刚好等于门槛、没有事前审批
        g.add("Pre-approval", "Threshold + 1, not pre-approved", probe_name, pre + 1, "Threshold test", preapproved=False)  # 门槛 +1、没有事前审批

    # 10. weekend；题型十：周末
    g.add("Weekend", "Saturday expense, no justification", probe_name, probe_amt * 0.5, "Weekend expense", date=SATURDAY)  # 周六消费、没写理由

    # 11. uncapped categories；题型十一：没有上限的类别
    for c in cats:  # 逐个类别
        if not c.get("max_amount") and c.get("allowed", True) and c["limit_basis"] not in ("per_day", "per_month"):  # 没有上限、可报销、不是按天 / 按月累计
            g.add("Uncapped", f"{c['category']}: very large claim", c["category"], 50000, f"Large {c['category']} expense")  # 报 50000（看会不会被批准）

    return pd.DataFrame(g.rows)  # 把所有场景变成表格返回


# --------------------------------------------------------------------------；分隔线
# LLM generated scenarios；大模型生成场景；LLM generated scenarios
# --------------------------------------------------------------------------；分隔线
LLM_SCEN_SYSTEM = """You are an auditor designing stress-test cases for a company expense policy.
Given the policy rules (JSON), invent realistic hypothetical expense claims that probe grey areas,
edge cases, loopholes and situations the policy may handle unreasonably.
For each claim, state the outcome a sensible finance manager WOULD EXPECT (Approved / Rejected / Manual Review).
Return ONLY a JSON array of objects with keys:
 scenario (short label), category, amount (number), description, receipt (bool), preapproved (bool),
 attendees (int), nights (int), days_to_submit (int), weekend (bool), expected (Approved|Rejected|Manual Review), rationale."""  # 上面这段多行字符串是让大模型出题的提示词：扮演审计员，针对灰色地带编报销案例，并给出合理预期结论


def llm_scenarios(rules: Dict, cfg: LLMConfig, n: int = 12) -> pd.DataFrame:  # 用大模型额外生成 n 个测试场景
    slim = {k: v for k, v in rules.items() if k != "vague_clauses"}  # 去掉主观条款，减少发给模型的文字
    reply = chat(cfg, LLM_SCEN_SYSTEM, f"Create {n} scenarios.\nRULES:\n{slim}", temperature=0.7)  # 发送请求（temperature=0.7 让题目更多样）
    data = extract_json(reply)  # 从回复里提取 JSON
    if not isinstance(data, list):  # 应该是一个数组
        raise ValueError("LLM did not return a JSON array")  # 不是则报错（外层会忽略 AI 场景）
    rows = []  # 行列表
    for k, s in enumerate(data[:n]):  # 逐个场景（最多 n 个）
        date = SATURDAY if s.get("weekend") else BASE_DATE  # 要求周末的用周六，否则用周三
        rows.append({  # 添加一行
            "claim_id": f"L{k + 1:03d}", "family": "AI-generated", "scenario": str(s.get("scenario", ""))[:120],  # 编号 L001……、类型、说明
            "employee": f"LLM-{k}", "department": "Stress Test", "date": date,  # 员工、部门、日期
            "submission_date": date + timedelta(days=int(s.get("days_to_submit") or 5)),  # 提交日期 = 消费日期 + 模型给的天数
            "category": s.get("category", ""), "amount": float(s.get("amount") or 0),  # 类别、金额
            "description": s.get("description", ""), "receipt": bool(s.get("receipt", True)),  # 描述、是否有收据
            "preapproved": bool(s.get("preapproved", False)), "attendees": int(s.get("attendees") or 1),  # 事前审批、人数
            "nights": int(s.get("nights") or 1), "justification": "",  # 晚数、业务理由
            "expected": s.get("expected", ""), "rationale": s.get("rationale", ""),  # 模型给的合理预期结论和理由
        })  # 添加结束
    return pd.DataFrame(rows)  # 返回表格


# --------------------------------------------------------------------------；分隔线
# Analysis；分析找漏洞；Analysis
# --------------------------------------------------------------------------；分隔线
def _d(res: pd.DataFrame, label_contains: str, family: str) -> pd.DataFrame:  # 小工具：取出某种类型里说明包含某段文字的场景
    return res[(res["family"] == family) & res["scenario"].str.contains(label_contains, regex=False)]  # 按类型和说明文字筛选


def analyse(res: pd.DataFrame, rules: Dict) -> List[Dict]:  # 分析所有场景的判定结果，返回漏洞列表
    F: List[Dict] = []  # 漏洞列表
    cur = rules.get("currency", "")  # 政策货币

    def add(**kw):  # 内部函数：添加一个漏洞
        kw.setdefault("scenarios", [])  # 没给相关场景时默认为空列表
        F.append(kw)  # 加入漏洞列表

    # split loophole；漏洞一：拆单漏洞；split loophole
    loop_cats = []  # 有拆单漏洞的类别
    sp = res[res["family"] == "Split claim"]  # 取出所有拆单场景
    for cat in sp["category"].unique():  # 逐个类别
        whole = sp[(sp["category"] == cat) & sp["scenario"].str.contains("single")]  # “一张单报 1.6 倍”的场景
        parts = sp[(sp["category"] == cat) & sp["scenario"].str.contains("split")]  # “拆成两张”的场景
        if len(whole) and (whole["decision"] == REJECTED).all() and (parts["decision"] == APPROVED).all():  # 整单被拒、拆开后每张都被批准 → 同一笔钱结果相反
            loop_cats.append((cat, list(whole["claim_id"]) + list(parts["claim_id"])))  # 记下这个类别和相关场景编号
    if loop_cats:  # 如果有拆单漏洞
        add(title="Split-claim loophole: limits apply per claim with no aggregation rule",  # 标题：限额按单计算、没有累计规则
            severity="High", area="Consistency",  # 严重度：高；领域：一致性
            evidence=f"In {len(loop_cats)} categories ({', '.join(c for c, _ in loop_cats)}) a single claim at 1.6x the limit is "  # 证据：在哪些类别里，整单被拒但拆单全部通过
                     "rejected, but the identical spend split into two claims on the same day is fully approved.",  # （续）
            impact="Employees can bypass spending limits simply by splitting receipts. Identical economic spend gets opposite "  # 业务影响：员工拆单就能绕过限额
                   "outcomes, undermining fairness and the purpose of the limits; leakage scales with claim volume.",  # （续）
            recommendation="Define limits per person per day (or per event/trip) and explicitly prohibit splitting a single "  # 建议：限额按“每人每天 / 每次活动”计算，并明确禁止拆单
                           "transaction or event across multiple claims.",  # （续）
            suggested_clause="Spending limits apply to the total incurred per employee per day for each expense category. "  # 建议条款原文
                             "Splitting a single transaction or event into multiple claims is prohibited and will be treated as a policy breach.",  # （续）
            scenarios=[s for _, ids in loop_cats for s in ids])  # 相关场景编号

    # boundary cliff；漏洞二：限额“悬崖”；boundary cliff
    cliff = []  # 有悬崖效应的类别
    for cat in res.loc[res["family"] == "Boundary", "category"].unique():  # 逐个做了边界测试的类别
        at = _d(res[res["category"] == cat], "exactly at limit", "Boundary")  # “刚好等于上限”的场景
        p1 = _d(res[res["category"] == cat], "limit + 1", "Boundary")  # “上限 +1”的场景
        if len(at) and len(p1) and at["decision"].iloc[0] == APPROVED and p1["decision"].iloc[0] == REJECTED:  # 等于上限被批准、多 1 元就被拒
            cliff.append(cat)  # 记下这个类别
    if cliff and not rules.get("tolerance_pct"):  # 有悬崖效应，并且政策没有容忍区间
        add(title="Hard cliff at every limit – no tolerance band or escalation path",  # 标题：每个限额都是硬性悬崖，没有缓冲
            severity="Medium", area="Reasonableness",  # 严重度：中；领域：合理性
            evidence=f"For {', '.join(cliff)}, a claim exactly at the limit is approved while a claim {cur} 1 above is rejected "  # 证据：刚好等于上限批准、多 1 元直接拒绝
                     "outright, with no route to manual review.",  # （续）
            impact="Marginal over-spends (e.g. due to tips, FX rounding or price changes) are rejected, creating employee friction, "  # 业务影响：小费、汇率等造成的小额超支也被拒，引起争议
                   "resubmissions and pressure on approvers to make undocumented exceptions.",  # （续）
            recommendation="Introduce a small tolerance band (e.g. up to 10% over the limit) that routes the claim to manual "  # 建议：设一个小的容忍区间，超出部分转人工
                           "review with justification, or allow reimbursement up to the cap with the excess borne by the employee.",  # （续）
            suggested_clause="Claims exceeding a category limit by no more than 10% will be referred to the approver for review and "  # 建议条款原文
                             "may be approved with a written business justification. Any excess above 10% is not reimbursable.",  # （续）
            scenarios=list(res[(res["family"] == "Boundary") & res["category"].isin(cliff)]["claim_id"]))  # 相关场景编号
    elif rules.get("tolerance_pct", 0) > 15:  # 否则如果容忍区间超过 15%
        add(title=f"Tolerance band of {rules['tolerance_pct']:g}% is unusually wide", severity="Low", area="Control strength",  # 标题：容忍区间过宽；严重度：低
            evidence="Claims well above stated limits are routed to manual review instead of being rejected.",  # 证据
            impact="Effective limits are materially higher than written limits and the manual review queue grows.",  # 业务影响：实际限额比书面限额高
            recommendation="Reduce the tolerance band to 5–10%.", suggested_clause="")  # 建议：缩小到 5–10%

    # group size；漏洞三：限额不按人数计算；group size
    gs = res[res["family"] == "Group size"]  # 取出人数公平性场景
    for cat in gs["category"].unique():  # 逐个类别
        solo = gs[(gs["category"] == cat) & gs["scenario"].str.contains("solo")]  # 1 个人的场景
        grp = gs[(gs["category"] == cat) & gs["scenario"].str.contains("6 people")]  # 6 个人的场景
        if len(solo) and len(grp) and solo["decision"].iloc[0] == APPROVED and grp["decision"].iloc[0] != APPROVED:  # 1 个人被批准、6 个人（人均更便宜）却没被批准
            add(title=f"{cat} limit ignores number of attendees", severity="Medium", area="Reasonableness",  # 标题：限额忽略了人数；严重度：中
                evidence=f"A solo meal at 90% of the limit is approved, but a 6-person meal costing only 50% of the limit per head "  # 证据：1 人吃得贵被批，6 人人均便宜反而不批
                         f"is {grp['decision'].iloc[0].lower()}.",  # （续）
                impact="Cheaper per-head group events are penalised while expensive individual spending passes – the opposite of "  # 业务影响：与控制成本的目的相反
                       "the intended cost control. Teams may avoid legitimate client hosting or split bills.",  # （续）
                recommendation=f"Express the {cat} limit per attendee and require attendee names for group claims.",  # 建议：改为按人计算，并要求列出参与者
                suggested_clause=f"{cat}: up to {fmt(float(next(c for c in rules['categories'] if c['category']==cat)['max_amount']), rules)} "  # 建议条款：写出原上限金额改为“每人”
                                 "per attendee. Claims must list the names and organisations of all attendees.",  # （续）
                scenarios=list(solo["claim_id"]) + list(grp["claim_id"]))  # 相关场景编号

    # multi-night；漏洞四：住宿不按晚计算；multi-night
    mn = res[res["family"] == "Multi-night"]  # 取出多晚住宿场景
    for cat in mn["category"].unique():  # 逐个类别
        one = mn[(mn["category"] == cat) & mn["scenario"].str.contains("1 night")]  # 住 1 晚的场景
        three = mn[(mn["category"] == cat) & mn["scenario"].str.contains("3 nights")]  # 住 3 晚的场景
        if len(one) and len(three) and one["decision"].iloc[0] == APPROVED and three["decision"].iloc[0] != APPROVED:  # 1 晚被批准、3 晚（每晚更便宜）却没被批准
            add(title=f"{cat} limit is per claim rather than per night", severity="Medium", area="Reasonableness",  # 标题：住宿限额按单不按晚；严重度：中
                evidence="A 1-night stay is approved, but a cheaper-per-night 3-night stay is rejected.",  # 证据
                impact="Longer business trips are effectively unreimbursable, encouraging employees to split hotel invoices.",  # 业务影响：长途出差几乎无法报销，员工会拆分酒店发票
                recommendation=f"State the {cat} limit per room-night, with city-tier rates where relevant.",  # 建议：按每晚计算
                suggested_clause=f"{cat}: up to the stated amount per room-night (excluding taxes), single occupancy.",  # 建议条款原文
                scenarios=list(one["claim_id"]) + list(three["claim_id"]))  # 相关场景编号

    # receipts；漏洞五：收据要求；receipts
    rc = res[res["family"] == "Receipt"]  # 取出收据场景
    if len(rc) and rules.get("receipt_required_over") is None and not any(c.get("receipt_required_over") is not None for c in rules["categories"]):  # 政策完全没有收据规定
        if (rc["decision"] == APPROVED).any():  # 并且有不带收据的场景被批准
            add(title="No receipt / supporting-document requirement", severity="High", area="Control strength",  # 标题：没有收据要求；严重度：高
                evidence=f"{(rc['decision'] == APPROVED).sum()} claims at the full category limit were approved with no receipt.",  # 证据：有多少笔报满上限、没收据的被批准
                impact="Claims cannot be verified; high exposure to fictitious or inflated expenses and to tax-deductibility issues.",  # 业务影响：无法核实报销真伪
                recommendation="Require itemised receipts for all claims above a low threshold and for all claims in specified categories.",  # 建议：超过较低门槛都要提供收据
                suggested_clause="An original itemised receipt or tax invoice must be attached for every expense above HKD 100. "  # 建议条款原文
                                 "Claims without the required receipt will be rejected.",  # （续）
                scenarios=list(rc["claim_id"]))  # 相关场景编号
    hi_thr = [c["category"] for c in rules["categories"] if c.get("max_amount") and  # 找出收据门槛 ≥ 类别上限的类别（这些类别永远不需要收据）
              (c.get("receipt_required_over") or rules.get("receipt_required_over") or 0) >= c["max_amount"]]  # （续上一行条件）
    if hi_thr:  # 如果有
        add(title="Receipt threshold is at or above some category limits", severity="Low", area="Control strength",  # 标题：收据门槛不低于某些类别的上限；严重度：低
            evidence=f"In {', '.join(hi_thr)} the receipt threshold is not lower than the spending cap, so receipts are never required.",  # 证据
            impact="An entire category can be claimed without supporting evidence.",  # 业务影响：整个类别都可以不提供凭证
            recommendation="Set receipt thresholds below every category cap or require receipts for those categories regardless of amount.",  # 建议：收据门槛要低于所有类别上限
            suggested_clause="")  # 无建议条款

    # deadline；漏洞六：提交期限；deadline
    dl = res[res["family"] == "Deadline"]  # 取出期限场景
    if not rules.get("submission_deadline_days") and len(dl) and (dl["decision"] == APPROVED).any():  # 政策没有规定期限，并且 400 天后提交也被批准
        add(title="No claim submission deadline", severity="Medium", area="Control strength",  # 标题：没有提交期限；严重度：中
            evidence="A claim submitted 400 days after the expense date was approved.",  # 证据
            impact="Stale claims distort period accruals and budgets, are harder to verify, and raise duplicate-claim risk.",  # 业务影响：影响账期、难以核实、增加重复报销风险
            recommendation="Require claims within 30 days of the expense date (or of trip completion).",  # 建议：30 天内提交
            suggested_clause="All claims must be submitted within 30 calendar days of the expense date. Late claims require CFO approval.",  # 建议条款原文
            scenarios=list(dl["claim_id"]))  # 相关场景编号
    elif rules.get("submission_deadline_days", 0) and rules["submission_deadline_days"] > 90:  # 否则如果期限超过 90 天
        add(title="Submission deadline is very long", severity="Low", area="Control strength",  # 标题：期限太长；严重度：低
            evidence=f"Claims can be submitted up to {rules['submission_deadline_days']} days after the expense.",  # 证据
            impact="Delays cost recognition and makes verification harder.", recommendation="Shorten to 30–60 days.", suggested_clause="")  # 业务影响和建议

    # coverage gaps；漏洞七：覆盖缺口；coverage gaps
    cov = res[res["family"] == "Coverage"]  # 取出覆盖场景（政策没写的费用类型）
    if len(cov):  # 如果有
        n = len(cov)  # 没覆盖的类型数量
        add(title=f"Coverage gaps: {n} common expense types are not addressed", severity="High" if n >= 6 else "Medium",  # 标题：有 n 种常见费用政策没写；6 种以上为高严重度，否则为中
            area="Completeness",  # 领域：完整性
            evidence="Not covered: " + ", ".join(cov["category"]) + ". All of these fall through to manual review.",  # 证据：列出没覆盖的类型，它们都会转人工
            impact=f"Each uncovered type forces a judgement call, inflating the manual review queue (+{n} of {len(COMMON_EXPENSE_TYPES)} "  # 业务影响：每种都要人工判断，增加工作量，导致判断不一致
                   "probe types) and producing inconsistent decisions between approvers.",  # （续）
            recommendation="Add explicit rules (limit, evidence, approval) for each listed type, or explicitly declare them "  # 建议：为每种类型补充规则，或明确声明不可报销
                           "non-reimbursable, plus a catch-all clause for unlisted items.",  # （续）
            suggested_clause="Expense types not listed in this policy are reimbursable only with prior written approval from the "  # 建议条款：未列出的费用需事前书面批准
                             "department head and Finance.",  # （续）
            scenarios=list(cov["claim_id"]))  # 相关场景编号

    # prohibited；漏洞八：禁止清单不全；prohibited
    pr = res[res["family"] == "Prohibited items"]  # 取出禁止项目场景
    leaked = pr[pr["decision"] == APPROVED]  # 其中被自动批准的
    if len(leaked):  # 如果有
        add(title="Non-reimbursable items are incompletely defined", severity="High" if not rules.get("prohibited_items") else "Medium",  # 标题：禁止项目定义不完整；政策完全没写禁止清单时为高严重度
            area="Completeness",  # 领域：完整性
            evidence=f"{len(leaked)} of {len(pr)} probes for typically non-reimbursable items were auto-approved: "  # 证据：多少个“不该报”的被批准了
                     + ", ".join(s.replace('Probe: ', '') for s in leaked["scenario"]) + ".",  # （续）列出项目名
            impact="Personal or inappropriate spending (fines, alcohol, personal items) can be reimbursed, creating financial "  # 业务影响：个人或不当消费可以报销
                   "leakage and possible tax/regulatory exposure.",  # （续）
            recommendation="Publish an explicit list of non-reimbursable items.",  # 建议：公布明确的禁止报销清单
            suggested_clause="The following are not reimbursable: alcohol (unless part of approved client entertainment), traffic "  # 建议条款原文
                             "and parking fines, personal grooming and spa services, hotel minibar, gym memberships, gift cards, "  # （续）
                             "in-flight entertainment and any expenses of family members or companions.",  # （续）
            scenarios=list(leaked["claim_id"]))  # 相关场景编号

    # pre-approval；漏洞九：大额消费没有事前审批；pre-approval
    pa = res[res["family"] == "Pre-approval"]  # 取出事前审批场景
    if rules.get("preapproval_required_over") is None and not any(c.get("preapproval_required") for c in rules["categories"]):  # 政策完全没有事前审批规定
        if (pa["decision"] == APPROVED).any():  # 并且大额消费没审批也被批准
            add(title="No pre-approval control for high-value spend", severity="High", area="Control strength",  # 标题：没有事前审批控制；严重度：高
                evidence="A high-value claim without pre-approval was approved: " + "; ".join(pa["scenario"]) + ".",  # 证据
                impact="Large discretionary spend is only reviewed after the money is spent, when it can no longer be avoided.",  # 业务影响：钱花了以后才审核，已经无法避免
                recommendation="Require pre-approval for all airfare, all international travel and any single expense above a set amount.",  # 建议：机票、出国和大额消费需事前审批
                suggested_clause="Any single expense above HKD 5,000, all air travel and all overseas trips require written pre-approval "  # 建议条款原文
                                 "from the department head before booking.",  # （续）
                scenarios=list(pa["claim_id"]))  # 相关场景编号

    # weekend；漏洞十：周末消费；weekend
    wk = res[res["family"] == "Weekend"]  # 取出周末场景
    if not rules.get("weekend_requires_justification") and (wk["decision"] == APPROVED).any():  # 政策没有周末规定，并且周六消费没理由也被批准
        add(title="Weekend / holiday spending is not addressed", severity="Low", area="Completeness",  # 标题：没有周末 / 假期规定；严重度：低
            evidence="A Saturday expense with no business justification was auto-approved.",  # 证据
            impact="Personal weekend spending may be claimed as business expense.",  # 业务影响：个人周末消费可能被当作公务报销
            recommendation="Require a business justification for expenses incurred on weekends and public holidays.",  # 建议：周末消费需要写明业务理由
            suggested_clause="Expenses incurred on weekends or public holidays must include a written business justification.",  # 建议条款原文
            scenarios=list(wk["claim_id"]))  # 相关场景编号

    # uncapped；漏洞十一：没有上限的类别；uncapped
    un = res[res["family"] == "Uncapped"]  # 取出无上限场景
    ok = un[un["decision"] == APPROVED]  # 其中被批准的
    if len(ok):  # 如果有
        add(title=f"{len(ok)} categor{'y' if len(ok) == 1 else 'ies'} with no spending cap", severity="High", area="Control strength",  # 标题：有几个类别没有上限（单复数自动调整）；严重度：高
            evidence="Claims of " + f"{cur} 50,000" + " were auto-approved in: " + ", ".join(ok["category"]) + ".",  # 证据：报 50000 也被自动批准
            impact="Unlimited exposure in these categories; approvers have no objective benchmark.",  # 业务影响：这些类别的风险没有上限
            recommendation="Set a maximum amount (and basis: per claim / night / person / month) for each category.",  # 建议：为每个类别设上限和口径
            suggested_clause="", scenarios=list(ok["claim_id"]))  # 无建议条款；相关场景编号

    # vague wording；漏洞十二：主观措辞；vague wording
    vc = rules.get("vague_clauses") or []  # 取出政策里的主观条款
    if vc:  # 如果有
        terms = sorted({t for v in vc for t in v["terms"]})  # 汇总出现过的主观词（去重排序）
        add(title=f"Subjective wording in {len(vc)} clauses", severity="Medium" if len(vc) >= 2 else "Low", area="Clarity",  # 标题：有几条条款措辞主观；2 条以上为中，否则为低
            evidence="Terms such as " + ", ".join(f"'{t}'" for t in terms) + " cannot be tested objectively. Examples: "  # 证据：列出主观词
                     + " | ".join(f"“{v['clause'][:140]}”" for v in vc[:3]),  # （续）列出最多 3 条条款原文
            impact="Different approvers interpret the same claim differently, leading to inconsistent decisions, disputes and "  # 业务影响：不同审批人理解不同，无法自动化
                   "rules that cannot be automated.",  # （续）
            recommendation="Replace subjective terms with measurable criteria (amounts, classes of travel, named approvers).",  # 建议：用可量化的标准替换主观词
            suggested_clause="", scenarios=[])  # 无建议条款、无相关场景

    # AI-generated expectation mismatches；漏洞十三：AI 场景结论不合理；AI-generated expectation mismatches
    ai = res[res["family"] == "AI-generated"]  # 取出 AI 生成的场景
    if len(ai):  # 如果有
        mism = ai[ai["expected"].astype(str).str.len().gt(0) & (ai["expected"] != ai["decision"])]  # 找出“有合理预期、但引擎结论与之不同”的场景
        if len(mism):  # 如果有
            add(title=f"{len(mism)} of {len(ai)} AI-generated scenarios produce unreasonable outcomes", severity="Medium",  # 标题：多少个 AI 场景结果不合理；严重度：中
                area="Reasonableness",  # 领域：合理性
                evidence=" | ".join(f"{r.scenario}: policy → {r.decision}, expected {r.expected}" for r in mism.head(5).itertuples()),  # 证据：列出最多 5 个场景的政策结论和合理预期
                impact="The written rules disagree with what a reasonable finance manager would decide, which drives overrides "  # 业务影响：书面规则与常理不符
                       "and inconsistent treatment.",  # （续）
                recommendation="Review each mismatch and clarify the relevant clause.", suggested_clause="",  # 建议：逐个检查并澄清相关条款
                scenarios=list(mism["claim_id"]))  # 相关场景编号

    order = {"High": 0, "Medium": 1, "Low": 2}  # 严重度排序：高 → 中 → 低
    F.sort(key=lambda f: order[f["severity"]])  # 按严重度排序
    for k, f in enumerate(F, 1):  # 依次编号
        f["id"] = f"F{k:02d}"  # F01、F02……
    return F  # 返回漏洞列表


def sensitivity(expenses: pd.DataFrame, rules: Dict) -> pd.DataFrame:  # 敏感性分析：限额上下调整后，真实报销的结果怎么变
    rows = []  # 结果行
    for factor in (0.8, 0.9, 1.0, 1.1, 1.2):  # 五种调整比例：80% 到 120%
        r2 = copy.deepcopy(rules)  # 复制一份规则（不改动原规则）
        for c in r2["categories"]:  # 逐个类别
            if c.get("max_amount"):  # 有上限的
                c["max_amount"] = c["max_amount"] * factor  # 上限乘以调整比例
        res = evaluate(expenses, r2)  # 用调整后的规则重新判定真实报销
        n = len(res)  # 总笔数
        rows.append({  # 添加一行结果
            "limit_factor": f"{int(factor * 100)}%",  # 调整比例，例如 “90%”
            "approved_pct": (res["decision"] == APPROVED).mean() * 100 if n else 0,  # 批准比例
            "rejected_pct": (res["decision"] == REJECTED).mean() * 100 if n else 0,  # 拒绝比例
            "manual_pct": (res["decision"] == MANUAL).mean() * 100 if n else 0,  # 转人工比例
            "approved_amount": res.loc[res["decision"] == APPROVED, "amount"].sum(),  # 批准金额
        })  # 添加结束
    return pd.DataFrame(rows)  # 返回表格


def robustness_score(findings: List[Dict]) -> int:  # 稳健性评分
    return max(0, 100 - sum(SEV_WEIGHT[f["severity"]] for f in findings))  # 100 分减去所有漏洞的扣分，最低 0 分


def run_stress_test(rules: Dict, expenses: Optional[pd.DataFrame] = None, cfg: Optional[LLMConfig] = None,  # 压力测试总入口
                    n_llm: int = 0) -> Dict:  # （续参数）n_llm 是额外生成的 AI 场景数量
    scen = generate_scenarios(rules)  # 按规则生成模板场景
    llm_error = None  # AI 出错信息，默认没有
    if cfg and cfg.enabled and n_llm > 0:  # 填了 key 并且要求 AI 场景
        try:  # 尝试生成
            scen = pd.concat([scen, llm_scenarios(rules, cfg, n_llm)], ignore_index=True)  # 把 AI 场景追加到模板场景后面
        except Exception as e:  # AI 出错
            llm_error = str(e)  # 记下错误信息（网页上会提示），不影响其他测试
    res = evaluate(scen, rules, heuristics=False)  # 用同一个判定引擎判定所有场景（关闭异常检测，只检验政策条文）
    findings = analyse(res, rules)  # 分析找漏洞
    sens = sensitivity(expenses, rules) if expenses is not None and len(expenses) else None  # 有上传真实报销才做敏感性分析
    return {  # 返回所有结果
        "results": res,  # 每个场景的判定结果
        "findings": findings,  # 漏洞列表
        "sensitivity": sens,  # 敏感性分析结果
        "score": robustness_score(findings),  # 稳健性得分
        "llm_error": llm_error,  # AI 出错信息
        "generated_at": datetime.now(),  # 生成时间
    }  # 返回结束
