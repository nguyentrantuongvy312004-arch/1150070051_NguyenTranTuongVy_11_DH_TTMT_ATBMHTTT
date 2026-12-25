"""Bước 4: tổng quan, trực quan hóa và làm sạch dữ liệu PhiUSIIL. Chạy: python src/01_du_lieu.py"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import roc_auc_score
from common import *

plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
load_data()                                         # tải dữ liệu nếu chưa có
df = pd.read_csv(CSV, encoding_errors="replace")    # bản gốc, chưa làm sạch, để xem tổng quan

# %% [2] Tổng quan dữ liệu
print("Số dòng, số cột:", df.shape)
print(df["label"].value_counts().rename({1: "Hợp lệ (1)", 0: "Lừa đảo (0)"}))
print("Giá trị thiếu:", int(df.isna().sum().sum()))
print("Dòng trùng hoàn toàn:", int(df.duplicated().sum()))
print("URL lặp lại:", int(df["URL"].duplicated().sum()))
text_cols = ["FILENAME", "URL", "Domain", "TLD", "Title"]
num_cols = [c for c in df.columns if c not in text_cols + ["label"]]
print("Số đặc trưng dạng số:", len(num_cols))

# %% [3] Biểu đồ 1: phân bố nhãn
cnt = df["label"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.bar(["Lừa đảo", "Hợp lệ"], cnt.values, color=[CAM, XANH], width=0.55)
for i, v in enumerate(cnt.values):
    ax.text(i, v, f"{v:,} ({v/len(df):.1%})".replace(",", "."), ha="center", va="bottom", fontsize=9)
ax.set_title("Phân bố nhãn trong PhiUSIIL (235.795 URL)", fontsize=10); ax.set_ylabel("Số URL")
fig.tight_layout(); fig.savefig(f"{HINH}/h1_phan_bo_nhan.png"); plt.close()

# %% [4] Biểu đồ 2: độ dài URL theo nhãn
fig, ax = plt.subplots(figsize=(5.5, 3.2))
bins = np.logspace(np.log10(10), np.log10(df.URLLength.max()), 50)
for lab, col, name in [(1, XANH, "Hợp lệ"), (0, CAM, "Lừa đảo")]:
    ax.hist(df.loc[df.label == lab, "URLLength"], bins=bins, color=col, alpha=0.6, label=name)
ax.set_xscale("log"); ax.set_xlabel("Độ dài URL (ký tự, thang log)"); ax.set_ylabel("Số URL")
ax.set_title("Phân phối độ dài URL theo nhãn", fontsize=10); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{HINH}/h2_do_dai_url.png"); plt.close()
print(df.groupby("label")["URLLength"].describe().round(1))

# %% [5] Làm sạch
n0 = len(df)
dup = df[df["URL"].duplicated(keep=False)]
conflict = dup.groupby("URL")["label"].nunique().gt(1).sum()
print("URL lặp có nhãn mâu thuẫn:", int(conflict))
df = df.drop_duplicates(subset="URL", keep="first").reset_index(drop=True)
const = [c for c in num_cols if df[c].nunique() <= 1]
print("Cột hằng số (bỏ):", const)
num_cols = [c for c in num_cols if c not in const]
print(f"Còn {len(df):,} dòng (bỏ {n0-len(df)} URL lặp), {len(num_cols)} đặc trưng số")

# %% [6] Tìm cột "lối tắt": mỗi cột một mình phân loại tốt đến đâu (AUC)
auc = {c: max(roc_auc_score(df.label, df[c]), 1 - roc_auc_score(df.label, df[c])) for c in num_cols}
auc = pd.Series(auc).sort_values(ascending=False)
print(auc.head(10).round(4))
shortcut_tim_duoc = auc[auc >= 0.99].index.tolist() + ["IsHTTPS"]  # IsHTTPS: 100% URL hợp lệ có HTTPS, ngoài đời kẻ gian cũng có HTTPS miễn phí
print("Cột lối tắt:", shortcut_tim_duoc, "| AUC IsHTTPS =", round(auc["IsHTTPS"], 4))
top = auc.head(15)[::-1]
fig, ax = plt.subplots(figsize=(5.5, 4.2))
ax.barh(top.index, top.values, color=[CAM if v >= 0.99 else XANH for v in top.values], height=0.6)
ax.axvline(0.99, color="#555", lw=1, ls="--"); ax.set_xlim(0.5, 1.0)
ax.set_xlabel("AUC khi chỉ dùng 1 cột (1,0 = tách hoàn hảo)")
ax.set_title("15 đặc trưng mạnh nhất khi đứng một mình\n(cam: AUC ≥ 0,99, nghi là lối tắt)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{HINH}/h3_auc_tung_cot.png"); plt.close()

# %% [7] Biểu đồ 4: tương quan giữa 15 đặc trưng mạnh nhất
c15 = auc.head(15).index.tolist()
fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(df[c15 + ["label"]].corr(), cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax,
            cbar_kws={"shrink": 0.7}, xticklabels=True, yticklabels=True)
ax.set_title("Tương quan giữa 15 đặc trưng mạnh nhất và nhãn", fontsize=10)
ax.tick_params(labelsize=7); fig.tight_layout(); fig.savefig(f"{HINH}/h4_tuong_quan.png"); plt.close()

# %% [8] Biểu đồ 5: hai đặc trưng lối tắt theo nhãn
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3))
for ax, col, title in [(axs[0], "URLSimilarityIndex", "URLSimilarityIndex = 100"), (axs[1], "IsHTTPS", "Có HTTPS")]:
    r = df.assign(v=(df[col] == (100 if col == "URLSimilarityIndex" else 1))).groupby("label")["v"].mean()
    ax.bar(["Lừa đảo", "Hợp lệ"], r.values * 100, color=[CAM, XANH], width=0.55)
    for i, v in enumerate(r.values * 100): ax.text(i, v, f"{v:.1f}%".replace(".", ","), ha="center", va="bottom", fontsize=9)
    ax.set_title(title, fontsize=10); ax.set_ylim(0, 112); ax.set_ylabel("% URL")
fig.suptitle("Tỉ lệ URL có dấu hiệu lối tắt, theo nhãn", fontsize=10)
fig.tight_layout(); fig.savefig(f"{HINH}/h5_loi_tat.png"); plt.close()
rule = (df.URLSimilarityIndex == 100).astype(int)
print("Độ chính xác của quy tắc 1 cột:", round((rule == df.label).mean(), 4))

auc.round(4).to_csv(f"{OUT}/bang_auc_tung_cot.csv", header=["AUC"])
print("Xong. Hình lưu trong thư mục", HINH)
