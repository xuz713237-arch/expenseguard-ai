"""Generate sample input files: a reimbursement policy PDF and expense records (CSV + Excel)."""  # 说明：生成示例文件——报销政策 PDF、报销记录 CSV/Excel、凭证图片
from pathlib import Path  # Path：处理文件路径
import random  # random：生成随机数
from datetime import date, timedelta  # 日期和时间间隔

import fitz  # PyMuPDF：生成 PDF
import pandas as pd  # pandas：生成表格

OUT = Path(__file__).parent / "samples"  # 示例文件输出到 samples 文件夹
OUT.mkdir(exist_ok=True)  # 文件夹不存在就创建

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
"""  # 示例政策全文结束


def make_pdf():  # 生成示例政策 PDF
    doc = fitz.open()  # 新建空白 PDF
    page = doc.new_page()  # 新建一页
    rect = page.rect + (56, 56, -56, -56)  # 文字区域：四周留 56 点边距
    page.insert_textbox(rect, POLICY, fontsize=10.5, fontname="helv")  # 把政策文字写进去
    doc.save(OUT / "sample_policy.pdf")  # 保存为 sample_policy.pdf


def make_expenses():  # 生成 47 笔示例报销
    random.seed(7)  # 固定随机种子，保证每次生成的数据一样
    emps = [("Alice Chan", "Sales"), ("Ben Wong", "Sales"), ("Carmen Lee", "Operations"), ("David Ho", "Finance"),  # 6 名员工及其部门
            ("Emily Lau", "Marketing"), ("Frank Ng", "Operations")]  # （续）
    rows = []  # 报销行列表

    def add(emp, d, cat, amt, desc, receipt="Y", pre="N", att="", nights="", lag=7, just=""):  # 内部函数：添加一笔报销（默认有收据、没事前审批、7 天后提交）
        rows.append({  # 添加一行
            "Claim ID": f"EXP-{len(rows) + 1:04d}", "Employee": emp[0], "Department": emp[1],  # 单号 EXP-0001……、员工、部门
            "Expense Date": d.isoformat(), "Submission Date": (d + timedelta(days=lag)).isoformat(),  # 消费日期、提交日期
            "Category": cat, "Amount (HKD)": amt, "Description": desc, "Receipt": receipt, "Pre-approved": pre,  # 类别、金额、描述、收据、事前审批
            "Attendees": att, "Nights": nights, "Justification": just,  # 人数、晚数、理由
        })  # 添加结束

    base = date(2026, 10, 5)  # Monday；起始日期：2026-10-05（星期一）
    wd = lambda k: base + timedelta(days=k + 2 * (k // 5))  # k-th working day；第 k 个工作日（跳过周末）；k-th working day
    # normal compliant claims；一、26 笔正常的报销；normal compliant claims
    for k in range(26):  # 循环 26 次
        e = emps[k % len(emps)]  # 轮流选员工
        cat, amt, desc = random.choice([  # 随机选一种报销
            ("Meals", random.randint(80, 380), "Lunch with supplier"),  # 餐费 80-380
            ("Taxi", random.randint(60, 260), "Taxi to client office"),  # 的士 60-260
            ("Office Supplies", random.randint(50, 450), "Printer toner and paper"),  # 办公用品 50-450
            ("Client Entertainment", random.randint(600, 1900), "Dinner with ABC Corp procurement team"),  # 客户招待 600-1900
        ])  # 选择结束
        add(e, wd(k), cat, amt, desc, att=2 if "Dinner" in desc else "")  # 添加（晚餐类填 2 人）
    # hotel；二、住宿；hotel
    add(emps[0], wd(3), "Hotel", 4200, "Shenzhen supplier visit hotel", nights=3)  # 3 晚 4200，每晚 1400，不超限
    add(emps[1], wd(8), "Hotel", 2100, "Hotel in Guangzhou for trade fair", nights=1)  # over per-night；1 晚 2100，每晚超限；over per-night
    # airfare；三、机票；airfare
    add(emps[0], wd(2), "Airfare", 3800, "HKG-SZX return flight", pre="Y")  # 有事前审批，正常
    add(emps[4], wd(6), "Airfare", 6200, "Flight to Shanghai for marketing expo", pre="N")  # missing pre-approval；没有事前审批，应被拒；missing pre-approval
    # over limits；四、超限；over limits
    add(emps[2], wd(4), "Meals", 520, "Team lunch")  # over limit；餐费 520，超过 400；over limit
    add(emps[3], wd(5), "Taxi", 315, "Late night taxi home after month-end close")  # slightly over；的士 315，略超 300；slightly over
    # missing receipt；五、缺收据；missing receipt
    add(emps[5], wd(9), "Office Supplies", 380, "Keyboard and mouse", receipt="N")  # 420 元没收据，应被拒
    # late submission；六、迟交；late submission
    add(emps[1], wd(18), "Meals", 260, "Client breakfast meeting", lag=75)  # 75 天后才提交，超过 60 天
    # prohibited item；七、禁止项目；prohibited item
    add(emps[2], wd(10), "Taxi", 120, "Traffic fine received on the way to warehouse")  # 交通罚单，应被拒
    # uncovered category；八、政策没写的类别；uncovered category
    add(emps[4], wd(11), "Parking", 90, "Parking at Kowloon Bay client site")  # 停车费，应转人工
    add(emps[3], wd(12), "Software Subscription", 780, "Annual PDF editor licence")  # 软件订阅，应转人工
    # duplicate；九、重复报销；duplicate
    add(emps[0], wd(13), "Meals", 340, "Lunch with distributor")  # 第一笔
    add(emps[0], wd(13), "Meals", 340, "Lunch with distributor")  # 完全相同的第二笔，应转人工
    # split claims；十、拆单；split claims
    add(emps[5], wd(14), "Client Entertainment", 1800, "Dinner with XYZ Ltd (part 1)", att=6)  # 同一顿饭拆成两张：第一张
    add(emps[5], wd(14), "Client Entertainment", 1500, "Dinner with XYZ Ltd (part 2)", att=6)  # 第二张（合计超过上限），应转人工
    # vague description；十一、描述含糊；vague description
    add(emps[2], wd(15), "Office Supplies", 150, "misc")  # 描述只写 misc，应转人工
    # weekend；十二、周末；weekend
    add(emps[4], base + timedelta(days=12), "Meals", 280, "Lunch")  # Saturday；周六的午餐；Saturday
    # mobile phone monthly cap；十三、话费按月累计；mobile phone monthly cap
    add(emps[1], wd(3), "Mobile Phone", 220, "Mobile phone bill October")  # 当月第一笔 220
    add(emps[1], wd(16), "Mobile Phone", 180, "Roaming charges Shanghai trip")  # 当月第二笔 180，累计 400 超过 300，应被拒
    # training (uncapped)；十四、培训（政策没设上限）；training (uncapped)
    add(emps[3], wd(7), "Training", 12800, "CPA continuing education course")  # 12800 也会被批准
    # missing amount；十五、缺金额；missing amount
    add(emps[5], wd(17), "Meals", "", "Dinner with logistics partner")  # 金额为空，应转人工

    df = pd.DataFrame(rows)  # 转成表格
    df.to_csv(OUT / "sample_expenses.csv", index=False)  # 保存为 CSV
    df.to_excel(OUT / "sample_expenses.xlsx", index=False)  # 保存为 Excel


CN_HEADERS = {  # 英文列名 → 中文列名
    "Claim ID": "报销单号", "Employee": "报销人", "Department": "部门", "Expense Date": "消费日期",  # 单号、报销人、部门、消费日期
    "Submission Date": "提交日期", "Category": "费用类别", "Amount (HKD)": "金额（港币）", "Description": "事由",  # 提交日期、类别、金额、事由
    "Receipt": "是否有发票", "Pre-approved": "事前审批", "Attendees": "人数", "Nights": "晚数", "Justification": "理由",  # 发票、事前审批、人数、晚数、理由
}  # 对照表结束
CN_CATEGORIES = {  # 英文类别 → 中文类别
    "Meals": "餐费", "Taxi": "出租车", "Hotel": "酒店住宿", "Airfare": "机票", "Client Entertainment": "客户招待",  # 餐费、出租车、酒店住宿、机票、客户招待
    "Office Supplies": "办公用品", "Mobile Phone": "手机费", "Training": "培训", "Parking": "停车费",  # 办公用品、手机费、培训、停车费
    "Software Subscription": "软件订阅",  # 软件订阅
}  # 对照表结束


def make_expenses_cn():  # 生成中文版示例报销
    """Chinese-header version of the same claims (dates written day-first, Y/N as 是/否) for upload demos."""  # 说明：同样的数据，改成中文列名、日在前的日期、是/否
    df = pd.read_csv(OUT / "sample_expenses.csv", keep_default_na=False)  # 读取英文版 CSV（空值保留为空字符串）
    for c in ("Expense Date", "Submission Date"):  # 两个日期列
        df[c] = pd.to_datetime(df[c]).dt.strftime("%d/%m/%Y")  # 改成“日/月/年”格式
    df["Category"] = df["Category"].map(CN_CATEGORIES).fillna(df["Category"])  # 类别换成中文
    for c in ("Receipt", "Pre-approved"):  # 收据、事前审批两列
        df[c] = df[c].map({"Y": "是", "N": "否"}).fillna(df[c])  # Y/N 换成 是/否
    df.rename(columns=CN_HEADERS).to_excel(OUT / "sample_expenses_cn.xlsx", index=False)  # 换成中文列名，保存为 Excel


# --------------------------------------------------------------------------；分隔线
# Receipt / claim-form photos for the image-recognition demo (fictional data)；凭证图片（虚构数据，用于识别演示）；Receipt / claim-form photos for the image-recognition demo
# --------------------------------------------------------------------------；分隔线
FONT_CJK = "/System/Library/Fonts/STHeiti Medium.ttc"  # 中文字体（macOS 自带）
FONT_MONO = "/System/Library/Fonts/Menlo.ttc"  # 等宽英文字体


def _font(path, size):  # 加载字体
    from PIL import ImageFont  # PIL 的字体模块
    try:  # 尝试
        return ImageFont.truetype(path, size)  # 加载指定字体和字号
    except OSError:  # 找不到字体（例如不是 Mac）
        return ImageFont.load_default()  # 改用默认字体


def _photo_effect(img, angle, seed):  # 把干净的图片做成“手机拍照”的效果
    """Make a clean rendering look like a phone photo: rotate on a desk, slight blur and noise."""  # 说明：放在桌面上、旋转、轻微模糊和噪点
    import numpy as np  # numpy：数值计算
    from PIL import Image, ImageFilter  # PIL 的图片和滤镜模块
    rng = np.random.default_rng(seed)  # 随机数生成器（固定种子，保证每次一样）
    pad = 60  # 四周留白 60 像素
    desk = Image.new("RGB", (img.width + 2 * pad, img.height + 2 * pad), (118, 104, 92))  # 新建一张褐色的“桌面”背景
    desk.paste(img, (pad, pad))  # 把单据贴在桌面中间
    desk = desk.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(118, 104, 92))  # 旋转一个小角度，模拟拍歪
    arr = np.asarray(desk).astype(np.int16)  # 转成数字矩阵
    shade = np.linspace(1.0, 0.86, arr.shape[1])[None, :, None]  # uneven lighting；从左到右逐渐变暗，模拟光线不均；uneven lighting
    arr = arr * shade + rng.normal(0, 6, arr.shape)  # 乘上明暗，再加随机噪点
    out = Image.fromarray(np.clip(arr, 0, 255).astype("uint8")).filter(ImageFilter.GaussianBlur(0.6))  # 转回图片并轻微模糊
    return out  # 返回效果图


def _receipt(lines, width=520, line_h=34, seed=0, angle=1.5):  # 画一张收据
    """lines: list of (text, size, align, font) ; align in l/c/r or ('lr', left, right)."""  # 说明：每行是（文字, 字号, 对齐方式, 字体），lr 表示左右两端各一段文字
    from PIL import Image, ImageDraw  # PIL 的图片和绘图模块
    height = 40 + sum(int(l[1] * 1.55) for l in lines) + 30  # 根据行数和字号计算图片高度
    img = Image.new("RGB", (width, height), (250, 249, 244))  # 新建米白色的空白图片
    d = ImageDraw.Draw(img)  # 绘图工具
    y = 30  # 从上往下画，起始 y 坐标
    for text, size, align, fpath in lines:  # 逐行
        f = _font(fpath, size)  # 加载字体
        if align == "lr":  # 左右两端对齐（例如“商品名 …… 价格”）
            left, right = text  # 左边和右边的文字
            d.text((28, y), left, font=f, fill=(25, 25, 25))  # 左边的文字靠左画
            w = d.textlength(right, font=f)  # 计算右边文字的宽度
            d.text((width - 28 - w, y), right, font=f, fill=(25, 25, 25))  # 右边的文字靠右画
        elif text == "---":  # 分隔线
            d.text((28, y), "-" * 60, font=_font(FONT_MONO, 14), fill=(90, 90, 90))  # 画一行短横线
        else:  # 其他
            w = d.textlength(text, font=f)  # 计算文字宽度
            x = {"l": 28, "c": (width - w) / 2, "r": width - 28 - w}[align]  # 根据左 / 中 / 右对齐计算 x 坐标
            d.text((x, y), text, font=f, fill=(25, 25, 25))  # 画文字
        y += int(size * 1.55)  # 移到下一行
    return _photo_effect(img, angle, seed)  # 加上拍照效果后返回


def make_receipts():  # 生成 4 张示例凭证图片
    out = OUT / "receipts"  # 输出到 samples/receipts
    out.mkdir(exist_ok=True)  # 文件夹不存在就创建
    C, M = FONT_CJK, FONT_MONO  # 简写两种字体
    # 1. Chinese restaurant receipt；第 1 张：中文茶餐厅收据；Chinese restaurant receipt
    _receipt([  # 画收据
        ("金湾茶餐厅（示例）", 28, "c", C), ("九龙湾宏照道 38 号", 17, "c", C), ("---", 14, "l", M),  # 店名、地址、分隔线
        ("日期：2026-10-15  13:05", 19, "l", C), ("单号：A0816    人数：3", 19, "l", C), ("---", 14, "l", M),  # 日期时间、单号和人数
        (("海南鸡饭 x2", "HK$156.00"), 20, "lr", C), (("干炒牛河 x1", "HK$88.00"), 20, "lr", C),  # 菜品和价格
        (("冻柠茶 x3", "HK$66.00"), 20, "lr", C), (("加一服务费", "HK$31.00"), 20, "lr", C), ("---", 14, "l", M),  # 饮品、服务费
        (("合计", "HK$341.00"), 26, "lr", C), ("八达通付款", 18, "l", C), ("多谢惠顾", 18, "c", C),  # 合计、付款方式、致谢
    ], seed=1, angle=2.2).save(out / "receipt_restaurant_cn.jpg", quality=88)  # 收据结束：拍歪 2.2 度，保存
    # 2. English taxi receipt；第 2 张：英文的士收据；English taxi receipt
    _receipt([  # 画收据
        ("HONG KONG TAXI", 26, "c", M), ("RECEIPT (SAMPLE)", 18, "c", M), ("---", 14, "l", M),  # 标题、分隔线
        ("Date: 16/10/2026", 19, "l", M), ("Time: 21:47", 19, "l", M), ("Taxi No: AB1234", 19, "l", M),  # 日期、时间、车牌
        ("From: Kowloon Bay", 19, "l", M), ("To: Central", 19, "l", M), ("---", 14, "l", M),  # 起点、终点
        (("Fare", "212.50"), 19, "lr", M), (("Tunnel toll", "26.00"), 19, "lr", M), ("---", 14, "l", M),  # 车费、隧道费
        (("TOTAL HK$", "238.50"), 24, "lr", M), ("Thank you", 18, "c", M),  # 总额、致谢
    ], width=460, seed=2, angle=-1.8).save(out / "receipt_taxi_en.jpg", quality=88)  # 收据结束：向另一边歪 1.8 度，保存
    # 3. Hotel invoice, 2 nights；第 3 张：英文酒店发票，住 2 晚；Hotel invoice, 2 nights
    _receipt([  # 画发票
        ("BAYLINE HOTEL (SAMPLE)", 22, "c", M), ("INVOICE", 20, "c", M), ("---", 14, "l", M),  # 酒店名、INVOICE
        ("Guest: Alice Chan", 18, "l", M), ("Arrival: 05/11/2026", 18, "l", M), ("Departure: 07/11/2026", 18, "l", M),  # 住客、入住、退房日期
        ("Nights: 2", 18, "l", M), ("---", 14, "l", M),  # 晚数
        (("Room 2 x 1,580.00", "3,160.00"), 18, "lr", M), (("Service charge", "316.00"), 18, "lr", M),  # 房费、服务费
        ("---", 14, "l", M), (("TOTAL HKD", "3,476.00"), 22, "lr", M), ("Paid by Visa", 17, "l", M),  # 总额
    ], width=520, seed=3, angle=1.0).save(out / "receipt_hotel_en.jpg", quality=88)  # 发票结束，保存
    make_claim_form(out / "claim_form_cn.jpg")  # 第 4 张：中文报销单


def make_claim_form(path):  # 画一张填好的中文费用报销单
    """A filled-in Chinese expense claim form (报销单) with several rows."""  # 说明：有多行明细的报销单
    from PIL import Image, ImageDraw  # PIL 的图片和绘图模块
    C = FONT_CJK  # 中文字体
    W, H = 1100, 760  # 图片宽 1100、高 760
    img = Image.new("RGB", (W, H), (252, 252, 248))  # 新建空白图片
    d = ImageDraw.Draw(img)  # 绘图工具
    f_title, f, f_small = _font(C, 36), _font(C, 21), _font(C, 18)  # 标题、正文、小字三种字号
    d.text((W / 2 - d.textlength("费用报销单", font=f_title) / 2, 30), "费用报销单", font=f_title, fill=(20, 20, 20))  # 居中画标题“费用报销单”
    d.text((40, 100), "报销人：陈小明", font=f, fill=(20, 20, 20))  # 抬头：报销人
    d.text((360, 100), "部门：销售部", font=f, fill=(20, 20, 20))  # 抬头：部门
    d.text((680, 100), "提交日期：2026-10-22", font=f, fill=(20, 20, 20))  # 抬头：提交日期
    cols = [40, 210, 380, 760, 920, 1060]  # 表格各列的 x 坐标
    heads = ["日期", "费用类别", "事由", "金额(HKD)", "发票"]  # 表头
    rows = [  # 5 行明细
        ["2026-10-13", "午餐费", "与供应商午餐", "280.00", "有"],  # 午餐费
        ["2026-10-14", "出租车", "去客户公司开会", "165.00", "有"],  # 出租车
        ["2026-10-17", "客户招待", "宴请ABC公司采购团队", "2,350.00", "有"],  # 客户招待（超限）
        ["2026-10-18", "办公用品", "打印纸和墨盒", "420.00", "无"],  # 办公用品（没有发票）
        ["2026-10-19", "出租车", "交通罚款", "320.00", "有"],  # “交通罚款”（禁止项目）
    ]  # 明细结束
    top, rh = 160, 62  # 表格顶部位置、每行高度
    for i in range(len(rows) + 3):  # 画横线（表头 + 5 行 + 合计 = 7 行，需要 8 条线）
        d.line([(cols[0], top + i * rh), (cols[-1], top + i * rh)], fill=(60, 60, 60), width=2)  # 一条横线
    for x in cols:  # 画竖线
        d.line([(x, top), (x, top + (len(rows) + 2) * rh)], fill=(60, 60, 60), width=2)  # 一条竖线
    for j, h in enumerate(heads):  # 逐个表头
        d.text((cols[j] + 14, top + 18), h, font=f, fill=(20, 20, 20))  # 写表头文字
    for i, r in enumerate(rows, 1):  # 逐行明细
        for j, v in enumerate(r):  # 逐格
            d.text((cols[j] + 14, top + i * rh + 18), v, font=f, fill=(15, 30, 110))  # handwriting-blue ink；用蓝色写，模拟手写墨水；handwriting-blue ink
    total_y = top + (len(rows) + 1) * rh  # 合计行的位置
    d.text((cols[0] + 14, total_y + 18), "合计", font=f, fill=(20, 20, 20))  # 写“合计”
    d.text((cols[3] + 14, total_y + 18), "3,535.00", font=f, fill=(15, 30, 110))  # 写合计金额
    d.text((40, top + (len(rows) + 2) * rh + 40), "部门主管签字：__________        财务审核：__________", font=f_small, fill=(60, 60, 60))  # 底部签字栏
    _photo_effect(img, 1.2, 4).save(path, quality=88)  # 加上拍照效果后保存


if __name__ == "__main__":  # 直接运行这个文件时执行以下内容
    make_pdf()  # 生成政策 PDF
    make_expenses()  # 生成报销 CSV / Excel
    make_expenses_cn()  # 生成中文版报销
    make_receipts()  # 生成 4 张凭证图片
    print("Samples written to", OUT)  # 打印完成提示
