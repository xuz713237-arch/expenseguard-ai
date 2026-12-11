"""Policy ingestion: PDF -> text -> structured JSON rules.

Two extraction paths:
  * LLM (when an API key is configured) – most flexible.
  * Rule-based regex parser – always available, works well on policies that
    state limits as "<category> ... HKD 300 per person" style sentences.
"""  # 模块说明结束：本文件把政策 PDF 转成文字，再转成结构化的 JSON 规则
from __future__ import annotations  # 让类型注解延迟解析

import copy  # copy：深拷贝，复制默认规则时不影响原模板
import json  # json：把规则转成 JSON 文本
import re  # re：正则表达式，用来识别条款里的金额、关键词
from typing import Dict, List, Optional, Tuple  # 类型注解用的类型

from .llm import LLMConfig, chat, extract_json  # 从同包导入：大模型配置、对话函数、提取 JSON 函数

# --------------------------------------------------------------------------；分隔线
# Rule schema；第一部分：规则的结构定义；Rule schema
# --------------------------------------------------------------------------；分隔线
LIMIT_BASES = ["per_claim", "per_person", "per_night", "per_day", "per_month"]  # 五种限额口径：每单、每人、每晚、每天、每月

CATEGORY_KEYWORDS: Dict[str, List[str]] = {  # 8 个预设类别及其关键词（规则法靠这些词判断条款说的是哪个类别）
    "Meals": ["meal", "meals", "lunch", "dinner", "breakfast", "food", "餐费", "餐饮", "午餐", "晚餐", "早餐", "用餐"],  # 餐费
    "Local Transportation": ["taxi", "local transport", "ground transport", "uber", "mtr", "transportation",  # 市内交通
                             "交通", "市内交通", "出租车", "的士", "打车", "地铁"],  # （续：中文关键词）
    "Accommodation": ["hotel", "accommodation", "lodging", "住宿", "酒店"],  # 住宿
    "Airfare": ["airfare", "air ticket", "air travel", "flight", "机票", "航班"],  # 机票
    "Client Entertainment": ["entertainment", "招待", "业务招待", "客户招待", "应酬"],  # 客户招待
    "Office Supplies": ["office supplies", "stationery", "办公用品", "文具"],  # 办公用品
    "Training": ["training", "course", "conference", "seminar", "培训", "会议", "课程"],  # 培训和会议
    "Telecommunications": ["mobile phone", "telecommunication", "phone bill", "roaming", "telecom",  # 通讯费
                           "电话费", "话费", "通讯", "手机费"],  # （续：中文关键词）
}  # 关键词表结束

VAGUE_TERMS = [  # 主观措辞词表：出现这些词的条款机器无法客观判断
    "reasonable", "appropriate", "where necessary", "as needed", "at the discretion",  # 合理、适当、必要时、按需、酌情……
    "discretion", "normally", "generally", "customary", "exceptional circumstances",  # 酌情、通常、一般、惯例、特殊情况
    "modest", "where possible", "may be", "should be kept to a minimum", "on a case-by-case",  # 适度、尽可能、可以、尽量减少、逐案处理
]  # 词表结束

GENERIC_WORDS = {"expenses", "expense", "items", "costs", "following", "claims", "the following", "any"}  # 太笼统的词，不能当作“禁止项目”（例如 “expenses” 本身不是一个项目）

DEFAULT_RULES: Dict = {  # 规则 JSON 的默认结构（所有字段的初始值）
    "policy_name": "Untitled policy",  # 政策名称
    "currency": "HKD",  # 货币
    "receipt_required_over": None,  # 超过多少金额需要收据（None 表示没规定）
    "submission_deadline_days": None,  # 多少天内必须提交
    "preapproval_required_over": None,  # 超过多少金额需要事前审批
    "tolerance_pct": 0.0,  # 容忍区间百分比（超限在此范围内转人工而不是直接拒绝）
    "weekend_requires_justification": False,  # 周末消费是否需要说明理由
    "prohibited_items": [],  # 禁止报销的项目清单
    "categories": [],  # 各类别的规则列表
    "vague_clauses": [],  # 主观措辞条款列表
}  # 默认结构结束

CURRENCY_RE = r"(?:HK\$|US\$|HKD|USD|RMB|CNY|SGD|EUR|GBP|\$|¥)"  # 货币符号的正则：HK$、US$、HKD、USD、RMB 等
AMOUNT_RE = re.compile(  # 金额的正则：匹配“货币 + 数字”或“数字 + 货币”两种写法
    rf"{CURRENCY_RE}\s?([\d,]+(?:\.\d+)?)|([\d,]+(?:\.\d+)?)\s?(?:HKD|USD|RMB|CNY|SGD|EUR|GBP|dollars)",  # 例如 HKD 400 或 400 HKD（数字里可以有逗号和小数）
    re.I,  # re.I：不区分大小写
)  # 正则定义结束


def new_category(name: str, aliases: Optional[List[str]] = None) -> Dict:  # 新建一条类别规则（所有字段先用默认值）
    return {  # 返回一个字典
        "category": name,  # 类别名称
        "aliases": ", ".join(aliases or []),  # 别名：把关键词列表用逗号拼成字符串
        "max_amount": None,  # 上限金额（默认没有）
        "limit_basis": "per_claim",  # 限额口径（默认按单）
        "receipt_required_over": None,  # 类别单独的收据门槛（默认没有）
        "preapproval_required": False,  # 是否需要事前审批（默认不需要）
        "allowed": True,  # 是否可以报销（默认可以）
        "clause": "",  # 政策原文（默认空）
    }  # 字典结束


def normalize_rules(rules: Dict) -> Dict:  # 规则清洗：不管规则来自哪里，都整理成标准格式
    out = copy.deepcopy(DEFAULT_RULES)  # 先复制一份默认结构
    out.update({k: v for k, v in (rules or {}).items() if k in DEFAULT_RULES})  # 只保留默认结构里有的字段，覆盖默认值
    cats = []  # 准备新的类别列表
    for c in out.get("categories") or []:  # 逐个类别
        base = new_category(str(c.get("category", "")).strip() or "Unnamed")  # 新建一条标准类别规则，名称为空时叫 Unnamed
        base.update({k: v for k, v in c.items() if k in base})  # 用传进来的值覆盖（只保留标准字段）
        if isinstance(base["aliases"], list):  # 如果别名是列表
            base["aliases"] = ", ".join(base["aliases"])  # 转成逗号分隔的字符串
        if base["limit_basis"] not in LIMIT_BASES:  # 如果口径不是五种之一
            base["limit_basis"] = "per_claim"  # 改成按单
        for key in ("max_amount", "receipt_required_over"):  # 两个金额字段
            base[key] = _to_float(base[key])  # 都转成数字（转不了就变成 None）
        base["preapproval_required"] = bool(base["preapproval_required"])  # 事前审批转成布尔值
        base["allowed"] = bool(base["allowed"]) if base["allowed"] is not None else True  # 可否报销转成布尔值，空值当作可以
        cats.append(base)  # 加入新列表
    out["categories"] = cats  # 替换类别列表
    for key in ("receipt_required_over", "preapproval_required_over"):  # 两个金额门槛
        out[key] = _to_float(out[key])  # 都转成数字
    out["submission_deadline_days"] = (  # 提交期限
        int(out["submission_deadline_days"]) if _to_float(out["submission_deadline_days"]) else None  # 转成整数，没有则为 None
    )  # （表达式结束）
    out["tolerance_pct"] = _to_float(out["tolerance_pct"]) or 0.0  # 容忍区间转成数字，没有则为 0
    out["prohibited_items"] = [str(p).strip() for p in out["prohibited_items"] if str(p).strip()]  # 禁止项目：去空格、去掉空项
    return out  # 返回清洗好的规则


def _to_float(v) -> Optional[float]:  # 把各种值安全地转成小数，失败返回 None
    if v is None:  # 空值
        return None  # 返回 None
    try:  # 尝试转换
        f = float(str(v).replace(",", ""))  # 去掉千分位逗号后转成小数
    except ValueError:  # 转换失败（不是数字）
        return None  # 返回 None
    if f != f:  # NaN；NaN（不是数字）不等于它自己
        return None  # 返回 None
    return f  # 返回小数


# --------------------------------------------------------------------------；分隔线
# PDF -> text；第二部分：PDF 转文字；PDF -> text
# --------------------------------------------------------------------------；分隔线
def pdf_to_text(data: bytes) -> str:  # 把 PDF 文件的二进制数据转成文字
    import fitz  # PyMuPDF；PyMuPDF 库（导入名是 fitz）

    with fitz.open(stream=data, filetype="pdf") as doc:  # 从内存中打开 PDF
        return "\n".join(page.get_text() for page in doc)  # 逐页取出文字，用换行拼起来


def split_clauses(text: str) -> List[str]:  # 把整段文字拆成一句一句的条款
    text = re.sub(r"[ \t]+", " ", text)  # 把连续的空格和制表符合并成一个空格
    # join hard-wrapped lines inside paragraphs；合并段落中被硬换行打断的句子
    text = re.sub(r"(?<![.:;\n])\n(?=[a-z(])", " ", text)  # 上一行不是句号等结尾、下一行是小写字母或括号开头，说明是同一句话，把换行换成空格
    parts = re.split(r"(?<=[.;])\s+|\n+", text)  # 在句号、分号后面或换行处切开
    return [p.strip(" -••") for p in parts if len(p.strip()) > 3]  # 去掉首尾的空格、横线、圆点，只保留长度大于 3 的条款


# --------------------------------------------------------------------------；分隔线
# Rule-based extraction；第三部分：规则法抽取；Rule-based extraction
# --------------------------------------------------------------------------；分隔线
def _amounts(s: str) -> List[float]:  # 从一句话里找出所有金额
    vals = []  # 结果列表
    for m in AMOUNT_RE.finditer(s):  # 逐个匹配金额正则
        raw = m.group(1) or m.group(2)  # 数字可能在第 1 组（货币在前）或第 2 组（货币在后）
        f = _to_float(raw)  # 转成小数
        if f is not None:  # 转换成功
            vals.append(f)  # 加入结果
    return vals  # 返回所有金额


def _basis(s: str) -> str:  # 判断限额口径（每人 / 每晚 / 每月 / 每天 / 每单）
    s = s.lower()  # 转小写
    if re.search(r"per (person|head|attendee|guest)", s):  # 出现 per person / per head 等
        return "per_person"  # 每人
    if re.search(r"per night|per room night|nightly", s):  # 出现 per night / nightly
        return "per_night"  # 每晚
    if re.search(r"per (calendar )?month|monthly", s):  # 出现 per month / monthly
        return "per_month"  # 每月
    if re.search(r"per day|daily|per diem", s):  # 出现 per day / daily / per diem
        return "per_day"  # 每天
    return "per_claim"  # 都没有就是每单


def _match_category(s: str) -> Optional[str]:  # 判断一句话说的是哪个类别
    low = s.lower()  # 转小写
    for cat, kws in CATEGORY_KEYWORDS.items():  # 逐个类别
        for kw in kws:  # 逐个关键词
            if re.search(rf"\b{re.escape(kw)}\b", low):  # 关键词作为完整单词出现（\b 是单词边界）
                return cat  # 返回这个类别
    return None  # 没匹配到任何类别


def parse_rules_regex(text: str) -> Dict:  # 规则法主函数：逐条款识别，生成规则 JSON
    rules = copy.deepcopy(DEFAULT_RULES)  # 从默认结构开始
    cats: Dict[str, Dict] = {}  # 类别规则字典：类别名 → 规则
    cur = re.search(r"\b(HKD|USD|RMB|CNY|SGD|EUR|GBP)\b", text)  # 找政策里出现的第一个货币代码
    if cur:  # 如果找到
        rules["currency"] = cur.group(1).upper()  # 记为政策货币
    first_line = next((l.strip() for l in text.splitlines() if l.strip()), "")  # 取第一行非空文字
    if first_line:  # 如果有
        rules["policy_name"] = first_line[:80]  # 作为政策名称（最多 80 个字）

    for clause in split_clauses(text):  # 逐条款处理
        low = clause.lower()  # 条款转小写
        amts = _amounts(clause)  # 找出条款里的金额
        cat = _match_category(clause)  # 判断条款说的是哪个类别

        # prohibited / non-reimbursable items；规则一：禁止报销的项目
        if re.search(r"not (be )?reimburs|non-reimbursable|prohibited|will not be (paid|covered)|excluded", low):  # 出现“不可报销 / 禁止 / 不予支付”等字样
            tail = clause.split(":", 1)[1] if ":" in clause else clause  # 取冒号后面的部分（通常是项目清单）
            items = re.split(r",|;|\band\b|\bor\b", tail)  # 按逗号、分号、and、or 拆成多个项目
            for it in items:  # 逐个项目
                it = re.sub(r"(?i)the following|are|is|not reimbursable|non-reimbursable|will not be reimbursed|prohibited|expenses? (for|on)?", "", it)  # 去掉 “are / is / not reimbursable” 等无用字样
                it = it.strip(" .:")  # 去掉首尾的空格、句号、冒号
                if 2 < len(it) < 60 and it.lower() not in GENERIC_WORDS and not re.match(r"^\d", it):  # 长度合适、不是笼统词、不是数字开头
                    rules["prohibited_items"].append(it.lower())  # 加入禁止项目清单
            continue  # 这条已处理，看下一条

        # submission deadline；规则二：提交期限
        m = re.search(r"within (\d+) (?:calendar |working |business )?days", low)  # 找 “within 60 days” 这种写法
        if m and re.search(r"submit|claim|submission", low):  # 并且条款提到 submit / claim
            rules["submission_deadline_days"] = int(m.group(1))  # 记录天数
            continue  # 看下一条

        # tolerance band；规则三：容忍区间
        m = re.search(r"(\d+(?:\.\d+)?)\s?% (?:tolerance|above|over)", low)  # 找 “10% tolerance / above / over” 这种写法
        if m and re.search(r"tolerance|manual review|referred", low):  # 并且提到 tolerance / manual review / referred
            rules["tolerance_pct"] = float(m.group(1))  # 记录百分比
            continue  # 看下一条

        # weekend / holiday；规则四：周末 / 公众假期
        if re.search(r"weekend|public holiday", low) and re.search(r"justif|explanation|reason", low):  # 提到周末或假期，并且提到理由 / 说明
            rules["weekend_requires_justification"] = True  # 记为“周末消费需说明理由”
            continue  # 看下一条

        # receipts；规则五：收据门槛
        if "receipt" in low and amts:  # 提到 receipt 并且有金额
            if cat:  # 如果条款针对某个类别
                cats.setdefault(cat, new_category(cat, CATEGORY_KEYWORDS[cat]))["receipt_required_over"] = amts[0]  # 记为这个类别的收据门槛
            else:  # 否则
                rules["receipt_required_over"] = amts[0]  # 记为政策的总收据门槛
            continue  # 看下一条

        # pre-approval；规则六：事前审批
        if re.search(r"pre-?approv|prior (written )?approval|approved in advance", low):  # 提到 pre-approval / prior approval / approved in advance
            if cat and not amts:  # 有类别、没金额：例如“机票需要事前审批”
                cats.setdefault(cat, new_category(cat, CATEGORY_KEYWORDS[cat]))["preapproval_required"] = True  # 这个类别需要事前审批
            elif amts and not cat:  # 有金额、没类别：例如“超过 5000 元需要事前审批”
                rules["preapproval_required_over"] = amts[0]  # 记为总的事前审批门槛
            elif cat and amts:  # 既有类别又有金额
                cats.setdefault(cat, new_category(cat, CATEGORY_KEYWORDS[cat]))["preapproval_required"] = True  # 也记为这个类别需要事前审批
            continue  # 看下一条

        # category limits；规则七：类别限额
        if cat and amts and re.search(r"up to|maximum|max\.?|not exceed|capped|limit|ceiling|no more than", low):  # 有类别、有金额，并且出现 up to / maximum / not exceed 等字样
            c = cats.setdefault(cat, new_category(cat, CATEGORY_KEYWORDS[cat]))  # 取出（没有就新建）这个类别的规则
            c["max_amount"] = amts[0]  # 上限金额 = 条款里的第一个金额
            c["limit_basis"] = _basis(clause)  # 判断口径（每人 / 每晚……）
            c["clause"] = clause  # 保存政策原文
            continue  # 看下一条

        if cat:  # 其他提到某个类别的条款
            c = cats.setdefault(cat, new_category(cat, CATEGORY_KEYWORDS[cat]))  # 取出（没有就新建）这个类别的规则（这样“培训”这类没写上限的类别也会被记下来）
            if re.search(r"not (be )?(allowed|permitted|covered)", low):  # 如果写明“不允许 / 不包括”
                c["allowed"] = False  # 标记为不可报销
            if not c["clause"]:  # 如果还没保存原文
                c["clause"] = clause  # 保存这条原文

    rules["prohibited_items"] = sorted(set(rules["prohibited_items"]))  # 禁止项目去重并排序
    rules["categories"] = list(cats.values())  # 类别规则字典转成列表
    rules["vague_clauses"] = find_vague_clauses(text)  # 找出所有主观措辞条款
    return normalize_rules(rules)  # 清洗后返回


def find_vague_clauses(text: str) -> List[Dict]:  # 找出含有主观措辞的条款
    found = []  # 结果列表
    for clause in split_clauses(text):  # 逐条款
        low = clause.lower()  # 转小写
        hits = [t for t in VAGUE_TERMS if re.search(rf"\b{re.escape(t)}\b", low)]  # 看这条条款里出现了哪些主观词
        if hits:  # 有出现
            found.append({"clause": clause, "terms": hits})  # 记录条款原文和出现的词
    return found  # 返回结果


# --------------------------------------------------------------------------；分隔线
# LLM extraction；第四部分：大模型抽取；LLM extraction
# --------------------------------------------------------------------------；分隔线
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
Use null when the policy does not state something. Do not invent limits."""  # 上面这段多行字符串是给大模型的系统提示词：要求只返回 JSON，并逐项说明每个字段的含义；没写的字段用 null，不要编造


def parse_rules_llm(text: str, cfg: LLMConfig) -> Dict:  # 用大模型抽取规则
    reply = chat(cfg, LLM_SYSTEM, f"POLICY TEXT:\n\n{text[:24000]}")  # 发送提示词和政策全文（最多 24000 字，避免太长）
    data = extract_json(reply)  # 从回复里提取 JSON
    if not isinstance(data, dict):  # 如果拿到的不是字典
        raise ValueError("LLM did not return valid JSON rules")  # 报错（外层会捕获并改用规则法）
    data["vague_clauses"] = find_vague_clauses(text)  # 主观措辞仍用本地方法检测
    return normalize_rules(data)  # 清洗后返回


def extract_rules(text: str, cfg: Optional[LLMConfig] = None) -> Tuple[Dict, str]:  # 调度函数：决定用大模型还是规则法
    """Returns (rules, method_used)."""  # 返回（规则, 使用的方法名）
    if cfg and cfg.enabled:  # 如果配置了 API key
        try:  # 先尝试大模型
            return parse_rules_llm(text, cfg), "LLM"  # 成功则返回规则和 “LLM”
        except Exception as e:  # fall back gracefully；大模型出错时
            rules = parse_rules_regex(text)  # 改用规则法
            return rules, f"Rule-based (LLM failed: {e})"  # 并在方法名里注明大模型失败的原因
    return parse_rules_regex(text), "Rule-based"  # 没有 key，直接用规则法


def rules_to_json(rules: Dict) -> str:  # 把规则转成格式化的 JSON 文本（用于下载）
    return json.dumps(rules, indent=2, ensure_ascii=False)  # indent=2 缩进美观，ensure_ascii=False 保留中文
