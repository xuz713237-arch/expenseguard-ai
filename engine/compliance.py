"""Decision engine: evaluates expense claims against structured policy rules.

Outcome per claim:
  * Approved       – no issues found
  * Rejected       – at least one clear policy violation
  * Manual Review  – ambiguous / incomplete / suspicious, needs a human
"""  # 模块说明结束：本文件是判定引擎，给每笔报销判“批准 / 拒绝 / 转人工”
from __future__ import annotations  # 让类型注解延迟解析

import re  # re：正则表达式
from typing import Dict, List, Optional  # 类型注解用的类型

import pandas as pd  # pandas：处理表格数据（DataFrame）

APPROVED, REJECTED, MANUAL = "Approved", "Rejected", "Manual Review"  # 三种结论的文字常量：批准、拒绝、转人工

COLUMN_SYNONYMS = {  # 列名同义词表：标准字段名 → 可能出现的各种列名（中英文）
    "claim_id": ["claim_id", "claim id", "id", "claim no", "claim number", "ref", "reference",  # 报销单号的各种写法
                 "报销单号", "单号", "编号", "序号", "单据号"],  # （续：中文写法）
    "employee": ["employee", "employee name", "name", "staff", "claimant", "employee_id",  # 员工姓名的各种写法
                 "员工", "员工姓名", "姓名", "报销人", "申请人"],  # （续：中文写法）
    "department": ["department", "dept", "team", "部门", "所属部门"],  # 部门
    "submission_date": ["submission_date", "submission date", "submitted", "submitted on", "claim date",  # 提交日期
                        "提交日期", "报销日期", "申请日期", "提交时间"],  # （续：中文写法）
    "date": ["date", "expense date", "expense_date", "transaction date", "txn date",  # 消费日期
             "日期", "消费日期", "发生日期", "费用日期", "交易日期"],  # （续：中文写法）
    "category": ["category", "expense type", "type", "expense category", "expense_type",  # 费用类别
                 "类别", "费用类别", "报销类别", "费用类型", "类型", "科目"],  # （续：中文写法）
    "amount": ["amount", "total", "amount (hkd)", "cost", "value", "amount_hkd",  # 金额
               "金额", "报销金额", "总额", "费用金额", "合计"],  # （续：中文写法）
    "description": ["description", "details", "purpose", "memo", "remarks", "note",  # 描述 / 事由
                    "描述", "说明", "事由", "用途", "备注", "摘要", "费用说明"],  # （续：中文写法）
    "receipt": ["receipt", "has_receipt", "receipt attached", "receipt_attached", "has receipt",  # 是否有收据
                "收据", "发票", "是否有发票", "是否有收据", "附发票", "票据"],  # （续：中文写法）
    "preapproved": ["preapproved", "pre-approved", "pre_approved", "preapproval", "approved in advance",  # 是否事前审批
                    "事前审批", "是否事前审批", "预审批", "事先审批"],  # （续：中文写法）
    "attendees": ["attendees", "headcount", "pax", "people", "no. of attendees", "participants",  # 参与人数
                  "人数", "参与人数", "用餐人数"],  # （续：中文写法）
    "nights": ["nights", "no. of nights", "night", "room nights", "晚数", "住宿晚数", "入住晚数"],  # 住宿晚数
    "justification": ["justification", "reason", "business reason", "explanation", "理由", "业务理由", "原因"],  # 业务理由
}  # 同义词表结束

VAGUE_DESCRIPTIONS = {"misc", "miscellaneous", "other", "others", "various", "expense", "n/a", "na", "-", "sundry",  # 被视为“描述含糊”的词，例如只写 misc / other / 其他
                      "其他", "杂费", "费用", "无"}  # （续：中文写法）


# --------------------------------------------------------------------------；分隔线
# Data preparation；第一部分：数据准备；Data preparation
# --------------------------------------------------------------------------；分隔线
def load_expenses(file_bytes: bytes, filename: str) -> pd.DataFrame:  # 读取上传的报销文件，返回清洗后的表格
    import io  # io：把字节数据包装成“文件”给 pandas 读

    name = filename.lower()  # 文件名转小写，方便判断后缀
    if name.endswith((".xlsx", ".xls")):  # 如果是 Excel 文件
        # .xls (Excel 97-2003) needs the xlrd engine; .xlsx uses openpyxl；旧版 .xls 用 xlrd 读，新版 .xlsx 用 openpyxl 读
        df = pd.read_excel(io.BytesIO(file_bytes), engine="xlrd" if name.endswith(".xls") else None)  # 读取 Excel（只读第一个工作表）
    else:  # 否则当作 CSV 文件
        df = None  # 先设为空
        # UTF-8 (incl. BOM), then GB18030 (superset of GBK, used by Chinese Excel), then Big5 / Latin-1；依次尝试 UTF-8（含 BOM）、GB18030（兼容 GBK）、Big5、Latin-1 编码
        for enc in ("utf-8-sig", "gb18030", "big5", "latin-1"):  # 逐个尝试编码
            try:  # 尝试读取
                df = pd.read_csv(io.BytesIO(file_bytes), encoding=enc)  # 用当前编码读取 CSV
                break  # 成功就停止尝试
            except UnicodeDecodeError:  # 编码不对会报这个错
                continue  # 换下一种编码
    return standardize(df)  # 读完后统一做数据清洗


def _is_cjk(s: str) -> bool:  # 判断文字里是否包含中文字符
    return any("\u4e00" <= ch <= "\u9fff" for ch in s)  # 中文常用字的 Unicode 范围是 4E00 到 9FFF


def _parse_dates(col: pd.Series) -> pd.Series:  # 把一列日期文字转成真正的日期
    """Day-first parsing (HK / mainland convention): 07/10/2026 -> 7 Oct 2026.
    ISO dates (2026-10-07) and real Excel date cells are unaffected."""  # ISO 格式（2026-10-07）和 Excel 自带的日期格式不受影响
    if pd.api.types.is_datetime64_any_dtype(col):  # 如果这一列已经是日期类型
        return col  # 直接返回，不用转换
    return pd.to_datetime(col.astype("string").str.strip(), errors="coerce", dayfirst=True, format="mixed")  # 转成日期：去空格、dayfirst=True 表示日在前、format="mixed" 允许每行格式不同、errors="coerce" 表示认不出就变成空值


def standardize(df: pd.DataFrame) -> pd.DataFrame:  # 数据清洗：把各种格式的报销表统一成标准格式
    rename = {}  # 记录“原列名 → 标准列名”的对应关系
    lower_map = {str(c).strip().lower(): c for c in df.columns}  # 把每个列名转小写、去空格，方便比对
    for std, syns in COLUMN_SYNONYMS.items():  # 第一轮：对每个标准字段
        for s in syns:  # 看它的每个同义词
            if s in lower_map and lower_map[s] not in rename:  # 表格里有这个列名，且这一列还没被用过
                rename[lower_map[s]] = std  # 记下对应关系
                break  # 找到就停止，看下一个字段
    # second pass for Chinese headers with extra words, e.g. "金额（港币）", "消费日期(年/月/日)"；第二轮：处理带后缀的中文列名，例如“金额（港币）”
    for std, syns in COLUMN_SYNONYMS.items():  # 对每个标准字段
        if std in rename.values():  # 如果第一轮已经找到
            continue  # 跳过
        for s in sorted((x for x in syns if _is_cjk(x)), key=len, reverse=True):  # 中文同义词按长度从长到短尝试（避免“日期”抢先匹配到“提交日期”）
            hit = next((orig for low, orig in lower_map.items() if s in low and orig not in rename), None)  # 找一个包含这个中文词、还没被用过的列名
            if hit is not None:  # 如果找到
                rename[hit] = std  # 记下对应关系
                break  # 停止，看下一个字段
    df = df.rename(columns=rename).copy()  # 按对应关系重命名列，并复制一份（不改动原表）
    for col in COLUMN_SYNONYMS:  # 检查每个标准字段
        if col not in df.columns:  # 如果表格里没有这一列
            df[col] = None  # 补一列空值，保证后面的代码都能运行
    if df["claim_id"].isna().all():  # 如果没有报销单号
        df["claim_id"] = [f"C{i + 1:04d}" for i in range(len(df))]  # 自动编号 C0001、C0002……
    df["amount"] = pd.to_numeric(df["amount"].astype(str).str.replace(r"[^\d.\-]", "", regex=True), errors="coerce")  # 金额：先去掉 “HK$”、逗号等非数字字符，再转成数字，转不了的变成空值
    for c in ("date", "submission_date"):  # 两个日期列
        df[c] = _parse_dates(df[c])  # 转成日期类型
    for c in ("attendees", "nights"):  # 人数和晚数
        df[c] = pd.to_numeric(df[c], errors="coerce")  # 转成数字
    for c in ("receipt", "preapproved"):  # 是否有收据、是否事前审批
        df[c] = df[c].map(_to_bool)  # 转成 True / False / None
    for c in ("employee", "department", "category", "description", "justification"):  # 文字类的列
        df[c] = df[c].fillna("").astype(str).str.strip()  # 空值变成空字符串，并去掉首尾空格
    return df  # 返回清洗好的表格


def _to_bool(v) -> Optional[bool]:  # 把各种“是 / 否”写法转成布尔值；看不出来时返回 None（未知）
    if v is None or (isinstance(v, float) and v != v):  # 空值（NaN 不等于它自己，所以 v != v 可以判断 NaN）
        return None  # 返回“未知”
    if isinstance(v, bool):  # 本来就是布尔值
        return v  # 直接返回
    s = str(v).strip().lower()  # 转成小写文字
    if s in {"y", "yes", "true", "1", "1.0", "t", "attached", "是", "有", "已附", "已审批", "√", "✓"}:  # 表示“是”的各种写法
        return True  # 返回 True
    if s in {"n", "no", "false", "0", "0.0", "f", "missing", "none", "否", "无", "没有", "未附", "未审批", "×", "✗"}:  # 表示“否”的各种写法
        return False  # 返回 False
    return None  # 都不是，返回“未知”（会导致转人工审核）


# --------------------------------------------------------------------------；分隔线
# Rule lookup；第二部分：找对应的政策规则；Rule lookup
# --------------------------------------------------------------------------；分隔线
def find_category_rule(category: str, description: str, rules: Dict) -> Optional[Dict]:  # 根据报销的类别，找到政策里对应的类别规则
    cat = (category or "").strip().lower()  # 类别转小写、去空格
    if not cat:  # 没填类别
        return None  # 找不到规则
    for c in rules["categories"]:  # 第一轮：逐个类别规则
        if cat == c["category"].lower():  # 类别名完全相同
            return c  # 返回这条规则
    for c in rules["categories"]:  # 第二轮：用别名匹配
        aliases = [a.strip().lower() for a in str(c.get("aliases", "")).split(",") if a.strip()]  # 把别名字符串按逗号拆成列表
        # Chinese has no word boundaries, so CJK aliases match as substrings ("午餐费" contains "午餐")；中文没有空格分词，所以中文别名用“包含”判断（“午餐费”包含“午餐”）
        if any(a == cat or (a in cat if _is_cjk(a) else re.search(rf"\b{re.escape(a)}\b", cat)) for a in aliases):  # 中文：包含即算匹配；英文：要求是完整单词（\b 表示单词边界）
            return c  # 返回这条规则
    return None  # 都没找到，返回 None（这笔报销会转人工）


def fmt(v: float, rules: Dict) -> str:  # 把金额格式化成 “HKD 1,200.00” 的样子
    return f"{rules.get('currency', '')} {v:,.2f}".strip()  # 货币代码 + 千分位 + 两位小数


# --------------------------------------------------------------------------；分隔线
# Evaluation；第三部分：逐条判定；Evaluation
# --------------------------------------------------------------------------；分隔线
def evaluate(df: pd.DataFrame, rules: Dict, heuristics: bool = True) -> pd.DataFrame:  # 核心函数：判定所有报销，heuristics 控制是否做异常检测
    """Evaluate all claims. `heuristics=False` checks the written policy only
    (no duplicate/split/vague-description detection) – used by the stress test."""  # 压力测试用的就是 False
    df = standardize(df)  # idempotent; also cleans rows added from photos or the editor；先统一清洗数据（重复清洗也没关系）
    df = df.reset_index(drop=True)  # 重新编号行索引为 0、1、2……
    findings: List[List[Dict]] = [[] for _ in range(len(df))]  # 为每一笔报销准备一个空的“问题列表”

    def add(i, level, check, msg):  # 内部函数：给第 i 笔报销记一个问题（级别、检查名、说明）
        findings[i].append({"level": level, "check": check, "msg": msg})  # 加入这笔报销的问题列表

    cat_rules = [find_category_rule(r.category, r.description, rules) for r in df.itertuples()]  # 为每笔报销找到对应的类别规则
    prohibited = [p.lower() for p in rules.get("prohibited_items", [])]  # 禁止项目清单，全部转小写
    tol = float(rules.get("tolerance_pct") or 0)  # 容忍区间百分比，没有则为 0

    for i, r in enumerate(df.itertuples()):  # 逐笔报销检查（i 是序号，r 是这一行）
        cr = cat_rules[i]  # 这笔报销对应的类别规则
        amount = r.amount  # 金额
        # -------- data completeness；检查一：数据完整性
        if amount is None or pd.isna(amount):  # 金额缺失
            add(i, MANUAL, "Data", "Amount missing or unreadable")  # 转人工：金额缺失或无法识别
            continue  # 金额都没有，其他检查没意义，直接看下一笔
        if amount <= 0:  # 金额为 0 或负数
            add(i, MANUAL, "Data", "Zero or negative amount (refund/credit?)")  # 转人工：可能是退款
        if pd.isna(r.date):  # 消费日期缺失
            add(i, MANUAL, "Data", "Expense date missing or invalid")  # 转人工：日期缺失
        if not r.category:  # 类别为空
            add(i, MANUAL, "Category", "Category missing")  # 转人工：缺类别
        elif cr is None:  # 政策里找不到这个类别
            add(i, MANUAL, "Category", f"Category '{r.category}' is not covered by the policy")  # 转人工：政策没有覆盖这个类别
        elif not cr.get("allowed", True):  # 政策规定这个类别不可报销
            add(i, REJECTED, "Category", f"Category '{cr['category']}' is not reimbursable under the policy")  # 拒绝

        # -------- prohibited items；检查二：禁止报销的项目
        text = f"{r.description} {r.category}".lower()  # 把描述和类别合在一起，转小写
        hit = [p for p in prohibited if p and _mentions(text, p)]  # 逐个禁止项目，看描述里有没有提到
        if hit:  # 如果提到了
            add(i, REJECTED, "Prohibited item", f"Description mentions non-reimbursable item: {', '.join(hit)}")  # 拒绝，并写明是哪个禁止项目

        # -------- limits (per_claim / per_person / per_night; aggregate bases handled below)；检查三：金额上限（按单、按人、按晚；按天和按月在后面单独处理）
        if cr and cr.get("max_amount") and amount > 0:  # 有类别规则、设了上限、金额大于 0
            limit = float(cr["max_amount"])  # 上限金额
            basis = cr.get("limit_basis", "per_claim")  # 限额口径，默认按单
            compare, unit = None, ""  # compare 是要拿来比较的金额，unit 是说明文字
            if basis == "per_claim":  # 按单
                compare = amount  # 直接用总金额比较
            elif basis == "per_person":  # 按人
                if pd.isna(r.attendees) or r.attendees <= 0:  # 没填人数
                    add(i, MANUAL, "Limit", "Per-person limit applies but number of attendees is missing")  # 转人工：按人限额但缺人数
                else:  # 有人数
                    compare, unit = amount / r.attendees, " per person"  # 用人均金额比较
            elif basis == "per_night":  # 按晚
                nights = 1 if pd.isna(r.nights) or r.nights <= 0 else r.nights  # 没填晚数就当 1 晚
                compare, unit = amount / nights, " per night"  # 用每晚金额比较
            if compare is not None and compare > limit:  # 超过上限
                _limit_breach(add, i, compare, limit, tol, unit, rules)  # 交给 _limit_breach 决定是拒绝还是转人工

        # -------- receipt；检查四：收据
        thr = (cr or {}).get("receipt_required_over")  # 先看类别有没有单独的收据门槛
        thr = thr if thr is not None else rules.get("receipt_required_over")  # 没有就用政策的总门槛
        if thr is not None and amount > thr:  # 有门槛且金额超过门槛
            if r.receipt is False:  # 明确没有收据
                add(i, REJECTED, "Receipt", f"Receipt required above {fmt(thr, rules)} but not provided")  # 拒绝
            elif r.receipt is None:  # 收据情况未知
                add(i, MANUAL, "Receipt", "Receipt status unknown")  # 转人工

        # -------- pre-approval；检查五：事前审批
        need_pre = bool((cr or {}).get("preapproval_required"))  # 类别是否规定必须事前审批
        pre_thr = rules.get("preapproval_required_over")  # 政策的事前审批金额门槛
        if pre_thr is not None and amount > pre_thr:  # 金额超过门槛
            need_pre = True  # 也需要事前审批
        if need_pre:  # 需要事前审批时
            if r.preapproved is False:  # 明确没有事前审批
                why = f"category '{cr['category']}'" if (cr or {}).get("preapproval_required") else f"amounts above {fmt(pre_thr, rules)}"  # 说明原因：是因为类别规定，还是因为金额超过门槛
                add(i, REJECTED, "Pre-approval", f"Pre-approval required for {why} but not obtained")  # 拒绝
            elif r.preapproved is None:  # 事前审批情况未知
                add(i, MANUAL, "Pre-approval", "Pre-approval required; status unknown")  # 转人工

        # -------- submission deadline；检查六：提交期限
        dl = rules.get("submission_deadline_days")  # 政策规定的提交天数
        if not pd.isna(r.date) and not pd.isna(r.submission_date):  # 消费日期和提交日期都有
            lag = (r.submission_date - r.date).days  # 计算相隔天数
            if lag < 0:  # 提交日早于消费日，不合理
                add(i, MANUAL, "Deadline", "Submitted before the expense date")  # 转人工
            elif dl and lag > dl:  # 超过规定天数
                add(i, REJECTED, "Deadline", f"Submitted {lag} days after expense (limit {dl} days)")  # 拒绝

        # -------- weekend；检查七：周末消费（政策要求说明、且消费日是周六或周日；weekday() 5=周六 6=周日）
        if rules.get("weekend_requires_justification") and not pd.isna(r.date) and r.date.weekday() >= 5:  # 没写业务理由
            if not r.justification:  # （续上一行条件）
                add(i, MANUAL, "Weekend", "Weekend expense without business justification")  # 转人工

        # -------- heuristics (anomaly detection beyond the written policy)；检查八：异常检测（政策条文以外的额外检查）
        if heuristics:  # 只有开启异常检测时才做
            d = (r.description or "").strip().lower()  # 描述转小写、去空格
            if not d or d in VAGUE_DESCRIPTIONS or len(d) < (2 if _is_cjk(d) else 4):  # 描述为空、属于含糊词，或太短（中文少于 2 字、英文少于 4 字母）
                add(i, MANUAL, "Description", "Description missing or too vague to verify business purpose")  # 转人工：描述含糊，无法确认业务目的

    # -------- aggregate limits (per_day / per_month)；检查九：按天 / 按月累计限额
    _aggregate_limits(df, rules, cat_rules, add, tol)  # 交给 _aggregate_limits 处理

    # -------- duplicate & split detection；检查十：重复报销和拆单
    if heuristics:  # 只有开启异常检测时才做
        _duplicates_and_splits(df, cat_rules, add, rules)  # 交给 _duplicates_and_splits 处理

    decisions, reasons, checks = [], [], []  # 准备三个列表：结论、原因、问题类别
    for f in findings:  # 逐笔报销汇总
        levels = {x["level"] for x in f}  # 这笔报销所有问题的级别（集合，自动去重）
        decision = REJECTED if REJECTED in levels else MANUAL if MANUAL in levels else APPROVED  # 定结论：有拒绝级问题就拒绝；否则有转人工级问题就转人工；都没有才批准
        decisions.append(decision)  # 记录结论
        ordered = sorted(f, key=lambda x: 0 if x["level"] == REJECTED else 1)  # 把问题排序：拒绝级排在前面
        reasons.append("; ".join(x["msg"] for x in ordered) or "Complies with all applicable rules")  # 把所有原因用分号连起来；没有问题就写“符合所有规则”
        checks.append(", ".join(dict.fromkeys(x["check"] for x in ordered)))  # 列出涉及的检查名称（dict.fromkeys 用来去重并保持顺序）
    out = df.copy()  # 复制一份表格作为输出
    out["policy_category"] = [c["category"] if c else "—" for c in cat_rules]  # 加一列：对应的政策类别（找不到显示 —）
    out["decision"] = decisions  # 加一列：结论
    out["issues"] = checks  # 加一列：问题类别
    out["reasons"] = reasons  # 加一列：原因
    out["_findings"] = findings  # 加一列：详细问题列表（给网页的单条详情用）
    return out  # 返回判定结果表


def _stem(w: str) -> str:  # 简单去掉英文复数的 s，例如 fines → fine
    return w[:-1] if len(w) > 3 and w.endswith("s") else w  # 长度大于 3 且以 s 结尾才去掉


# Chinese equivalents of common English prohibited-item keywords, so an English policy；英文禁止项目的中文对应词，让英文政策也能识别中文描述
# still catches Chinese claim descriptions (e.g. "traffic fines" -> 交通罚款).；例如 traffic fines → 交通罚款
PROHIBITED_ZH = {  # 对照表开始
    "fine": ["罚款", "罚单", "罚金"], "spa": ["水疗", "按摩", "spa"], "alcohol": ["酒水", "洋酒", "啤酒", "红酒", "白酒"],  # 罚款、水疗、酒水
    "gift card": ["礼品卡", "购物卡", "礼券"], "minibar": ["迷你吧"], "gym": ["健身"], "tobacco": ["香烟", "烟草"],  # 礼品卡、迷你吧、健身、香烟
}  # 对照表结束


def _mentions(text: str, item: str) -> bool:  # 判断一段描述里是否提到某个禁止项目
    """True when every word of a prohibited item (singular/plural-insensitive) appears in the text.
    Chinese items match as substrings; English items also match their Chinese equivalents."""  # 中文按“包含”判断；英文项目也会去对照表里找中文说法
    item_low = item.lower()  # 禁止项目转小写
    if _is_cjk(item_low):  # 如果禁止项目本身是中文
        return item_low in text  # 直接看描述里有没有包含它
    if any(k in item_low and any(z in text for z in zh) for k, zh in PROHIBITED_ZH.items()):  # 英文项目：看对照表里的中文词是否出现在描述中
        return True  # 出现就算命中
    words = {_stem(w) for w in re.findall(r"[a-z]+", text)}  # 把描述拆成英文单词，并去掉复数 s
    need = [_stem(w) for w in re.findall(r"[a-z]+", item_low)]  # 把禁止项目也拆成单词，去掉复数 s
    return bool(need) and all(w in words for w in need)  # 禁止项目的每个单词都在描述里出现，才算命中


def _limit_breach(add, i, value, limit, tol, unit, rules):  # 处理“超出上限”：决定拒绝还是转人工
    over_pct = (value - limit) / limit * 100  # 计算超出的百分比
    msg = f"{fmt(value, rules)}{unit} exceeds limit of {fmt(limit, rules)}{unit} by {over_pct:.1f}%"  # 拼出说明文字，例如“HKD 520.00 超过上限 HKD 400.00 30.0%”
    if tol > 0 and over_pct <= tol:  # 设置了容忍区间，并且超出没超过容忍范围
        add(i, MANUAL, "Limit", msg + f" (within {tol:g}% tolerance band)")  # 转人工
    else:  # 否则
        add(i, REJECTED, "Limit", msg)  # 拒绝


def _aggregate_limits(df, rules, cat_rules, add, tol):  # 按天 / 按月累计金额检查限额
    for basis, keyfn, label in (  # 依次处理两种口径
        ("per_day", lambda d: d.strftime("%Y-%m-%d"), "daily"),  # 按天：用“年-月-日”作为分组键
        ("per_month", lambda d: d.strftime("%Y-%m"), "monthly"),  # 按月：用“年-月”作为分组键
    ):  # 口径列表结束
        running: Dict = {}  # 记录每个“员工 + 类别 + 日期段”已累计的金额
        order = df.sort_values(["date", "claim_id"]).index  # 按日期排序，保证先发生的先累计
        for i in order:  # 逐笔报销
            cr = cat_rules[i]  # 这笔报销对应的规则
            r = df.loc[i]  # 这一行数据
            if not cr or cr.get("limit_basis") != basis or not cr.get("max_amount") or pd.isna(r["date"]) or pd.isna(r["amount"]):  # 不是这种口径、没设上限、缺日期或缺金额
                continue  # 跳过
            key = (r["employee"], cr["category"], keyfn(r["date"]))  # 分组键：同一员工、同一类别、同一天 / 同一月
            running[key] = running.get(key, 0) + r["amount"]  # 累加金额
            if running[key] > cr["max_amount"]:  # 累计金额超过上限
                _limit_breach(add, i, running[key], float(cr["max_amount"]), tol, f" ({label} total)", rules)  # 在超过上限的这一笔记问题


def _duplicates_and_splits(df, cat_rules, add, rules):  # 检测重复报销和拆单
    valid = df[~df["date"].isna() & ~df["amount"].isna()]  # 只看日期和金额都有的记录
    dup_cols = ["employee", "date", "category", "amount"]  # 判断重复的依据：同员工、同日期、同类别、同金额
    dups = valid[valid.duplicated(dup_cols, keep="first")]  # 找出重复的记录（第一条不算重复）
    for i in dups.index:  # 逐条重复记录
        first = valid[(valid[dup_cols] == valid.loc[i, dup_cols]).all(axis=1)].iloc[0]  # 找到和它相同的第一条记录
        add(i, MANUAL, "Duplicate", f"Possible duplicate of claim {first['claim_id']}")  # 转人工：可能和某张单重复
    for (emp, date, cat), g in valid.groupby(["employee", "date", "category"]):  # 按“员工 + 日期 + 类别”分组
        if len(g) < 2:  # 这组只有 1 笔
            continue  # 不可能拆单，跳过
        cr = cat_rules[g.index[0]]  # 这组的类别规则
        if not cr or not cr.get("max_amount") or cr.get("limit_basis") != "per_claim":  # 没规则、没上限，或不是按单计的限额
            continue  # 跳过
        if (g["amount"] <= cr["max_amount"]).all() and g["amount"].sum() > cr["max_amount"]:  # 每笔都没超限，但加起来超限，说明可能是拆单
            ids = ", ".join(g["claim_id"].astype(str))  # 列出这组的报销单号
            for i in g.index:  # 这组里的每一笔
                add(i, MANUAL, "Split claim",  # 都标记转人工
                    f"Possible split claim: {len(g)} same-day '{cat}' claims ({ids}) total {fmt(g['amount'].sum(), rules)} > limit")  # 说明：同一天几张单合计超过上限


def summary(results: pd.DataFrame) -> Dict:  # 统计汇总：给网页顶部的指标卡使用
    n = len(results)  # 总笔数
    counts = results["decision"].value_counts().to_dict()  # 统计每种结论的数量
    return {  # 返回一个字典
        "total": n,  # 总笔数
        "approved": counts.get(APPROVED, 0),  # 批准笔数
        "rejected": counts.get(REJECTED, 0),  # 拒绝笔数
        "manual": counts.get(MANUAL, 0),  # 转人工笔数
        "auto_rate": (counts.get(APPROVED, 0) + counts.get(REJECTED, 0)) / n * 100 if n else 0,  # 自动化率 =（批准 + 拒绝）÷ 总数 × 100
        "amount_total": results["amount"].sum(),  # 总金额
        "amount_approved": results.loc[results["decision"] == APPROVED, "amount"].sum(),  # 批准的金额
        "amount_rejected": results.loc[results["decision"] == REJECTED, "amount"].sum(),  # 拒绝的金额
    }  # 字典结束
