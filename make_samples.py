"""Generate sample input files: a reimbursement policy PDF and expense records (CSV + Excel)."""
from pathlib import Path
import random
from datetime import date, timedelta

import fitz
import pandas as pd

OUT = Path(__file__).parent / "samples"
OUT.mkdir(exist_ok=True)

POLICY = """Brightway Trading Ltd. - Employee Expense Reimbursement Policy (v2.1)

1. Purpose
This policy sets out the rules for reimbursing business expenses incurred by employees of Brightway Trading Ltd. All expenses must be reasonable and incurred wholly for business purposes.

2. General rules
Claims must be submitted within 60 days of the expense date.
Receipts are required for any expense over HKD 200.
Expenses should be kept to a minimum and approved by the line manager.

3. Expense categories and limits
Meals: up to HKD 400 per claim.
Local transportation (taxi, MTR): maximum HKD 300 per claim.
Hotel accommodation: up to HKD 1,500 per night.
Airfare: economy class only, up to HKD 8,000 per trip.
Air travel requires prior approval from the department head.
Client entertainment: up to HKD 2,000 per claim. Alcohol may be claimed where appropriate.
Office supplies: up to HKD 500 per claim.
Mobile phone bills: up to HKD 300 per month.
Training and conferences should be reasonable in cost and approved at the discretion of the manager.

4. Non-reimbursable expenses
The following are not reimbursable: traffic fines, personal entertainment, spa services.

5. Approval
Exceptional circumstances will be considered on a case-by-case basis by Finance.
"""


def make_pdf():
    doc = fitz.open()
    page = doc.new_page()
    rect = page.rect + (56, 56, -56, -56)
    page.insert_textbox(rect, POLICY, fontsize=10.5, fontname="helv")
    doc.save(OUT / "sample_policy.pdf")


def make_expenses():
    random.seed(7)
    emps = [("Alice Chan", "Sales"), ("Ben Wong", "Sales"), ("Carmen Lee", "Operations"), ("David Ho", "Finance"),
            ("Emily Lau", "Marketing"), ("Frank Ng", "Operations")]
    rows = []

    def add(emp, d, cat, amt, desc, receipt="Y", pre="N", att="", nights="", lag=7, just=""):
        rows.append({
            "Claim ID": f"EXP-{len(rows) + 1:04d}", "Employee": emp[0], "Department": emp[1],
            "Expense Date": d.isoformat(), "Submission Date": (d + timedelta(days=lag)).isoformat(),
            "Category": cat, "Amount (HKD)": amt, "Description": desc, "Receipt": receipt, "Pre-approved": pre,
            "Attendees": att, "Nights": nights, "Justification": just,
        })

    base = date(2026, 10, 5)  # Monday
    wd = lambda k: base + timedelta(days=k + 2 * (k // 5))  # k-th working day
    # normal compliant claims
    for k in range(26):
        e = emps[k % len(emps)]
        cat, amt, desc = random.choice([
            ("Meals", random.randint(80, 380), "Lunch with supplier"),
            ("Taxi", random.randint(60, 260), "Taxi to client office"),
            ("Office Supplies", random.randint(50, 450), "Printer toner and paper"),
            ("Client Entertainment", random.randint(600, 1900), "Dinner with ABC Corp procurement team"),
        ])
        add(e, wd(k), cat, amt, desc, att=2 if "Dinner" in desc else "")
    # hotel
    add(emps[0], wd(3), "Hotel", 4200, "Shenzhen supplier visit hotel", nights=3)
    add(emps[1], wd(8), "Hotel", 2100, "Hotel in Guangzhou for trade fair", nights=1)  # over per-night
    # airfare
    add(emps[0], wd(2), "Airfare", 3800, "HKG-SZX return flight", pre="Y")
    add(emps[4], wd(6), "Airfare", 6200, "Flight to Shanghai for marketing expo", pre="N")  # missing pre-approval
    # over limits
    add(emps[2], wd(4), "Meals", 520, "Team lunch")  # over limit
    add(emps[3], wd(5), "Taxi", 315, "Late night taxi home after month-end close")  # slightly over
    # missing receipt
    add(emps[5], wd(9), "Office Supplies", 380, "Keyboard and mouse", receipt="N")
    # late submission
    add(emps[1], wd(18), "Meals", 260, "Client breakfast meeting", lag=75)
    # prohibited item
    add(emps[2], wd(10), "Taxi", 120, "Traffic fine received on the way to warehouse")
    # uncovered category
    add(emps[4], wd(11), "Parking", 90, "Parking at Kowloon Bay client site")
    add(emps[3], wd(12), "Software Subscription", 780, "Annual PDF editor licence")
    # duplicate
    add(emps[0], wd(13), "Meals", 340, "Lunch with distributor")
    add(emps[0], wd(13), "Meals", 340, "Lunch with distributor")
    # split claims
    add(emps[5], wd(14), "Client Entertainment", 1800, "Dinner with XYZ Ltd (part 1)", att=6)
    add(emps[5], wd(14), "Client Entertainment", 1500, "Dinner with XYZ Ltd (part 2)", att=6)
    # vague description
    add(emps[2], wd(15), "Office Supplies", 150, "misc")
    # weekend
    add(emps[4], base + timedelta(days=12), "Meals", 280, "Lunch")  # Saturday
    # mobile phone monthly cap
    add(emps[1], wd(3), "Mobile Phone", 220, "Mobile phone bill October")
    add(emps[1], wd(16), "Mobile Phone", 180, "Roaming charges Shanghai trip")
    # training (uncapped)
    add(emps[3], wd(7), "Training", 12800, "CPA continuing education course")
    # missing amount
    add(emps[5], wd(17), "Meals", "", "Dinner with logistics partner")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sample_expenses.csv", index=False)
    df.to_excel(OUT / "sample_expenses.xlsx", index=False)


CN_HEADERS = {
    "Claim ID": "报销单号", "Employee": "报销人", "Department": "部门", "Expense Date": "消费日期",
    "Submission Date": "提交日期", "Category": "费用类别", "Amount (HKD)": "金额（港币）", "Description": "事由",
    "Receipt": "是否有发票", "Pre-approved": "事前审批", "Attendees": "人数", "Nights": "晚数", "Justification": "理由",
}
CN_CATEGORIES = {
    "Meals": "餐费", "Taxi": "出租车", "Hotel": "酒店住宿", "Airfare": "机票", "Client Entertainment": "客户招待",
    "Office Supplies": "办公用品", "Mobile Phone": "手机费", "Training": "培训", "Parking": "停车费",
    "Software Subscription": "软件订阅",
}


def make_expenses_cn():
    """Chinese-header version of the same claims (dates written day-first, Y/N as 是/否) for upload demos."""
    df = pd.read_csv(OUT / "sample_expenses.csv", keep_default_na=False)
    for c in ("Expense Date", "Submission Date"):
        df[c] = pd.to_datetime(df[c]).dt.strftime("%d/%m/%Y")
    df["Category"] = df["Category"].map(CN_CATEGORIES).fillna(df["Category"])
    for c in ("Receipt", "Pre-approved"):
        df[c] = df[c].map({"Y": "是", "N": "否"}).fillna(df[c])
    df.rename(columns=CN_HEADERS).to_excel(OUT / "sample_expenses_cn.xlsx", index=False)


if __name__ == "__main__":
    make_pdf()
    make_expenses()
    make_expenses_cn()
    print("Samples written to", OUT)
