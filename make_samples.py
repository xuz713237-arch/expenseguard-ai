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


# --------------------------------------------------------------------------
# Receipt / claim-form photos for the image-recognition demo (fictional data)
# --------------------------------------------------------------------------
FONT_CJK = "/System/Library/Fonts/STHeiti Medium.ttc"
FONT_MONO = "/System/Library/Fonts/Menlo.ttc"


def _font(path, size):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def _photo_effect(img, angle, seed):
    """Make a clean rendering look like a phone photo: rotate on a desk, slight blur and noise."""
    import numpy as np
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(seed)
    pad = 60
    desk = Image.new("RGB", (img.width + 2 * pad, img.height + 2 * pad), (118, 104, 92))
    desk.paste(img, (pad, pad))
    desk = desk.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(118, 104, 92))
    arr = np.asarray(desk).astype(np.int16)
    shade = np.linspace(1.0, 0.86, arr.shape[1])[None, :, None]  # uneven lighting
    arr = arr * shade + rng.normal(0, 6, arr.shape)
    out = Image.fromarray(np.clip(arr, 0, 255).astype("uint8")).filter(ImageFilter.GaussianBlur(0.6))
    return out


def _receipt(lines, width=520, line_h=34, seed=0, angle=1.5):
    """lines: list of (text, size, align, font) ; align in l/c/r or ('lr', left, right)."""
    from PIL import Image, ImageDraw
    height = 40 + sum(int(l[1] * 1.55) for l in lines) + 30
    img = Image.new("RGB", (width, height), (250, 249, 244))
    d = ImageDraw.Draw(img)
    y = 30
    for text, size, align, fpath in lines:
        f = _font(fpath, size)
        if align == "lr":
            left, right = text
            d.text((28, y), left, font=f, fill=(25, 25, 25))
            w = d.textlength(right, font=f)
            d.text((width - 28 - w, y), right, font=f, fill=(25, 25, 25))
        elif text == "---":
            d.text((28, y), "-" * 60, font=_font(FONT_MONO, 14), fill=(90, 90, 90))
        else:
            w = d.textlength(text, font=f)
            x = {"l": 28, "c": (width - w) / 2, "r": width - 28 - w}[align]
            d.text((x, y), text, font=f, fill=(25, 25, 25))
        y += int(size * 1.55)
    return _photo_effect(img, angle, seed)


def make_receipts():
    out = OUT / "receipts"
    out.mkdir(exist_ok=True)
    C, M = FONT_CJK, FONT_MONO
    # 1. Chinese restaurant receipt
    _receipt([
        ("金湾茶餐厅（示例）", 28, "c", C), ("九龙湾宏照道 38 号", 17, "c", C), ("---", 14, "l", M),
        ("日期：2026-10-15  13:05", 19, "l", C), ("单号：A0816    人数：3", 19, "l", C), ("---", 14, "l", M),
        (("海南鸡饭 x2", "HK$156.00"), 20, "lr", C), (("干炒牛河 x1", "HK$88.00"), 20, "lr", C),
        (("冻柠茶 x3", "HK$66.00"), 20, "lr", C), (("加一服务费", "HK$31.00"), 20, "lr", C), ("---", 14, "l", M),
        (("合计", "HK$341.00"), 26, "lr", C), ("八达通付款", 18, "l", C), ("多谢惠顾", 18, "c", C),
    ], seed=1, angle=2.2).save(out / "receipt_restaurant_cn.jpg", quality=88)
    # 2. English taxi receipt
    _receipt([
        ("HONG KONG TAXI", 26, "c", M), ("RECEIPT (SAMPLE)", 18, "c", M), ("---", 14, "l", M),
        ("Date: 16/10/2026", 19, "l", M), ("Time: 21:47", 19, "l", M), ("Taxi No: AB1234", 19, "l", M),
        ("From: Kowloon Bay", 19, "l", M), ("To: Central", 19, "l", M), ("---", 14, "l", M),
        (("Fare", "212.50"), 19, "lr", M), (("Tunnel toll", "26.00"), 19, "lr", M), ("---", 14, "l", M),
        (("TOTAL HK$", "238.50"), 24, "lr", M), ("Thank you", 18, "c", M),
    ], width=460, seed=2, angle=-1.8).save(out / "receipt_taxi_en.jpg", quality=88)
    # 3. Hotel invoice, 2 nights
    _receipt([
        ("BAYLINE HOTEL (SAMPLE)", 22, "c", M), ("INVOICE", 20, "c", M), ("---", 14, "l", M),
        ("Guest: Alice Chan", 18, "l", M), ("Arrival: 05/11/2026", 18, "l", M), ("Departure: 07/11/2026", 18, "l", M),
        ("Nights: 2", 18, "l", M), ("---", 14, "l", M),
        (("Room 2 x 1,580.00", "3,160.00"), 18, "lr", M), (("Service charge", "316.00"), 18, "lr", M),
        ("---", 14, "l", M), (("TOTAL HKD", "3,476.00"), 22, "lr", M), ("Paid by Visa", 17, "l", M),
    ], width=520, seed=3, angle=1.0).save(out / "receipt_hotel_en.jpg", quality=88)
    make_claim_form(out / "claim_form_cn.jpg")


def make_claim_form(path):
    """A filled-in Chinese expense claim form (报销单) with several rows."""
    from PIL import Image, ImageDraw
    C = FONT_CJK
    W, H = 1100, 760
    img = Image.new("RGB", (W, H), (252, 252, 248))
    d = ImageDraw.Draw(img)
    f_title, f, f_small = _font(C, 36), _font(C, 21), _font(C, 18)
    d.text((W / 2 - d.textlength("费用报销单", font=f_title) / 2, 30), "费用报销单", font=f_title, fill=(20, 20, 20))
    d.text((40, 100), "报销人：陈小明", font=f, fill=(20, 20, 20))
    d.text((360, 100), "部门：销售部", font=f, fill=(20, 20, 20))
    d.text((680, 100), "提交日期：2026-10-22", font=f, fill=(20, 20, 20))
    cols = [40, 210, 380, 760, 920, 1060]
    heads = ["日期", "费用类别", "事由", "金额(HKD)", "发票"]
    rows = [
        ["2026-10-13", "午餐费", "与供应商午餐", "280.00", "有"],
        ["2026-10-14", "出租车", "去客户公司开会", "165.00", "有"],
        ["2026-10-17", "客户招待", "宴请ABC公司采购团队", "2,350.00", "有"],
        ["2026-10-18", "办公用品", "打印纸和墨盒", "420.00", "无"],
        ["2026-10-19", "出租车", "交通罚款", "320.00", "有"],
    ]
    top, rh = 160, 62
    for i in range(len(rows) + 3):
        d.line([(cols[0], top + i * rh), (cols[-1], top + i * rh)], fill=(60, 60, 60), width=2)
    for x in cols:
        d.line([(x, top), (x, top + (len(rows) + 2) * rh)], fill=(60, 60, 60), width=2)
    for j, h in enumerate(heads):
        d.text((cols[j] + 14, top + 18), h, font=f, fill=(20, 20, 20))
    for i, r in enumerate(rows, 1):
        for j, v in enumerate(r):
            d.text((cols[j] + 14, top + i * rh + 18), v, font=f, fill=(15, 30, 110))  # handwriting-blue ink
    total_y = top + (len(rows) + 1) * rh
    d.text((cols[0] + 14, total_y + 18), "合计", font=f, fill=(20, 20, 20))
    d.text((cols[3] + 14, total_y + 18), "3,535.00", font=f, fill=(15, 30, 110))
    d.text((40, top + (len(rows) + 2) * rh + 40), "部门主管签字：__________        财务审核：__________", font=f_small, fill=(60, 60, 60))
    _photo_effect(img, 1.2, 4).save(path, quality=88)


if __name__ == "__main__":
    make_pdf()
    make_expenses()
    make_expenses_cn()
    make_receipts()
    print("Samples written to", OUT)
