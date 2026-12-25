"""Bước 6 (phần 3) + Bước 7: gộp kết quả, kiểm định thống kê, biểu đồ so sánh, giải thích SHAP,
bảng đối chiếu 6 nguyên tắc đạo đức. Chạy SAU 02, 03 và 03b: python src/04_thong_ke.py"""
import warnings, joblib
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, wilcoxon, chi2, binomtest
import shap
from common import *
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
OURS = "Stacking (nhóm đề xuất)"


def holm(pvals):
    """Hiệu chỉnh Holm cho nhiều phép so sánh (tránh 'ăn may' khi so với nhiều mô hình)."""
    p = np.asarray(pvals); order = np.argsort(p); adj = np.empty_like(p); m = len(p); run = 0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def mcnemar(y, p1, p2):
    """McNemar: hai mô hình có tỉ lệ sai khác nhau thật sự trên cùng tập test không?"""
    a, b = (p1 >= .5) == y, (p2 >= .5) == y
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())   # n01: ta đúng, họ sai
    if n01 + n10 < 25:
        pv = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    else:
        pv = chi2.sf((abs(n01 - n10) - 1) ** 2 / (n01 + n10), 1)
    return n01, n10, pv


df, FEAT_A, FEAT_B, _ = load_data()
train, test = split(df)

# ---------- 1) Kiểm định trên 10-fold (các mô hình học máy) ----------
cv = pd.read_csv(f"{OUT}/bang_cv10_ml.csv")
tom_tat, wil = [], []
for bo in ["A", "B"]:
    piv = cv[cv.bo == bo].pivot(index="fold", columns="mo_hinh", values="f1")
    stat, p_fr = friedmanchisquare(*[piv[c] for c in piv.columns])
    print(f"Bộ {bo}: Friedman chi2 = {stat:.2f}, p = {p_fr:.2e}")
    tom_tat.append(dict(bo=bo, kiem_dinh="Friedman (tất cả mô hình, F1 10-fold)", thong_ke=stat, p=p_fr))
    others = [c for c in piv.columns if c != OURS]
    ps = [wilcoxon(piv[OURS], piv[c], zero_method="zsplit").pvalue for c in others]
    for c, pv, pa in zip(others, ps, holm(ps)):
        wil.append(dict(bo=bo, so_voi=c, f1_nhom_tb=piv[OURS].mean(), f1_ho_tb=piv[c].mean(),
                        chenh_lech=piv[OURS].mean() - piv[c].mean(), p_wilcoxon=pv, p_holm=pa,
                        ket_luan=("Nhóm tốt hơn" if piv[OURS].mean() > piv[c].mean() else "Nhóm kém hơn")
                        if pa < 0.05 else "Không khác biệt có ý nghĩa"))
pd.DataFrame(tom_tat).to_csv(f"{OUT}/bang_friedman.csv", index=False)
pd.DataFrame(wil).to_csv(f"{OUT}/bang_wilcoxon.csv", index=False)
cv_sum = cv.groupby(["bo", "mo_hinh", "bai"])[["accuracy", "precision", "recall", "f1", "auc", "FPR_bao_nham"]] \
           .agg(["mean", "std"]).round(5)
cv_sum.to_csv(f"{OUT}/bang_cv10_tom_tat.csv")

# ---------- 2) Kết quả trên tập test: gộp học máy + học sâu, McNemar ----------
tst = pd.concat([pd.read_csv(f"{OUT}/bang_test_ml.csv"), pd.read_csv(f"{OUT}/bang_test_hoc_sau.csv")], ignore_index=True)
ps_all = {**pd.read_pickle(f"{OUT}/xac_suat_test_ml.pkl"), **pd.read_pickle(f"{OUT}/xac_suat_test_hoc_sau.pkl")}
ps_all[("A", "Quy tắc 1 cột (lối tắt)")] = (test.URLSimilarityIndex < 100).astype(float).values
tst = pd.concat([tst, pd.DataFrame([dict(bo="A", mo_hinh="Quy tắc 1 cột (lối tắt)", bai="(mốc tham chiếu)",
                 **danh_gia(test.y, ps_all[("A", "Quy tắc 1 cột (lối tắt)")]))])], ignore_index=True)
mc = []
for (bo, ten), p in ps_all.items():
    if ten != OURS:
        n01, n10, pv = mcnemar(test.y.values, ps_all[(bo, OURS)], p)
        mc.append(dict(bo=bo, so_voi=ten, nhom_dung_ho_sai=n01, nhom_sai_ho_dung=n10, p_mcnemar=pv))
mc = pd.DataFrame(mc)
for bo in ["A", "B"]:
    mc.loc[mc.bo == bo, "p_holm"] = holm(mc.loc[mc.bo == bo, "p_mcnemar"])
mc["ket_luan"] = np.where(mc.p_holm >= .05, "Không khác biệt có ý nghĩa",
                          np.where(mc.nhom_dung_ho_sai > mc.nhom_sai_ho_dung, "Nhóm tốt hơn", "Nhóm kém hơn"))
mc.to_csv(f"{OUT}/bang_mcnemar.csv", index=False)
tst.round(6).to_csv(f"{OUT}/bang_test_tong_hop.csv", index=False)

# ---------- 3) Độ bền (Mục tiêu 2): F1 bộ A so với bộ B ----------
rb = tst.pivot_table(index="mo_hinh", columns="bo", values="f1").dropna()
rb["giam_F1_diem_%"] = (rb["A"] - rb["B"]) * 100
rb.sort_values("B", ascending=False).round(5).to_csv(f"{OUT}/bang_do_ben_A_B.csv")

# Hình 9: tỉ lệ lỗi (1 - F1) trên test, bộ A và B, mỗi mô hình một hàng (thang log để thấy khác biệt nhỏ)
e = (1 - rb[["A", "B"]]) * 100
e = e.sort_values("B", ascending=False)
zero = e["A"] == 0; e["A"] = e["A"].clip(lower=1e-3)  # thang log không vẽ được 0: đặt ở 0,001% và vẽ vòng rỗng
fig, ax = plt.subplots(figsize=(7, 5.2)); yy = np.arange(len(e))
ax.hlines(yy, e.min(1), e.max(1), color="#cfcfcf", lw=2)
ax.plot(e["A"][~zero], yy[~zero], "o", color=XANH, ms=8, label="Bộ A (đủ 50 cột)")
ax.plot(e["A"][zero], yy[zero], "o", mfc="white", mec=XANH, mew=2, ms=8, label="Bộ A: 0 lỗi")
ax.plot(e["B"], yy, "o", color=CAM, ms=8, label="Bộ B (bỏ lối tắt)")
ax.set_yticks(yy, [("★ " if i == OURS else "") + i for i in e.index], fontsize=8)
ax.set_xscale("log"); ax.set_xlabel("Tỉ lệ lỗi = 100 − F1 (%) trên tập test, thang log (thấp = tốt)")
ax.set_title("Lỗi của từng mô hình trên tập test, bộ A và bộ B", fontsize=10); ax.legend(frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(f"{HINH}/h9_so_sanh_test.png"); plt.close()

# Hình 10: phân bố F1 qua 10 fold, bộ B
piv = cv[cv.bo == "B"].pivot(index="fold", columns="mo_hinh", values="f1")
piv = piv[piv.mean().sort_values().index]
fig, ax = plt.subplots(figsize=(7, 4.5))
bp = ax.boxplot([(1 - piv[c]) * 100 for c in piv.columns], vert=False, patch_artist=True, widths=0.5)
for b, c in zip(bp["boxes"], piv.columns):
    b.set(facecolor=CAM if c == OURS else "#dbe9fa", edgecolor="#333")
ax.set_yticks(range(1, len(piv.columns) + 1), piv.columns, fontsize=8); ax.set_xscale("log")
ax.set_xlabel("Tỉ lệ lỗi 100 − F1 (%) qua 10 fold, thang log")
ax.set_title("Độ ổn định qua 10-fold (bộ B, các mô hình học máy)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{HINH}/h10_cv10_boxplot.png"); plt.close()

# Hình 11: lịch sử huấn luyện học sâu
hs = pd.read_csv(f"{OUT}/bang_lich_su_hoc_sau.csv"); hs = hs[hs.bo == "B"]
fig, axs = plt.subplots(1, 4, figsize=(10, 2.8), sharey=True)
for ax, (ten, g) in zip(axs, hs.groupby("mo_hinh")):
    ax.plot(g.epoch, g.loss, "o-", color=XANH, lw=2, label="Huấn luyện"); ax.plot(g.epoch, g.val_loss, "o-", color=CAM, lw=2, label="Kiểm định")
    ax.set_title(ten, fontsize=9); ax.set_xlabel("Epoch"); ax.set_xticks(g.epoch)
axs[0].set_ylabel("Loss"); axs[-1].legend(frameon=False, fontsize=8)
fig.suptitle("Đường cong huấn luyện các mô hình học sâu (bộ B)", fontsize=10); fig.tight_layout()
fig.savefig(f"{HINH}/h11_hoc_sau_loss.png"); plt.close()

# ---------- 4) Giải thích bằng SHAP (Mục tiêu 3, nguyên tắc minh bạch) ----------
m, feats = joblib.load(f"{OUT}/mo_hinh_stacking_B.joblib")
lgbm = m.named_estimators_["lgbm"]            # SHAP trên thành phần LightGBM của mô hình stacking
mau = test.sample(3000, random_state=SEED)
sv = shap.TreeExplainer(lgbm).shap_values(mau[feats])
sv = sv[1] if isinstance(sv, list) else sv
plt.figure(); shap.summary_plot(sv, mau[feats], max_display=12, show=False, plot_size=(7, 4.5))
plt.title("SHAP: đặc trưng ảnh hưởng nhiều nhất (bộ B)", fontsize=10); plt.tight_layout()
plt.savefig(f"{HINH}/h12_shap_tong_quat.png"); plt.close()
pd.Series(np.abs(sv).mean(0), feats).sort_values(ascending=False).round(4).to_csv(f"{OUT}/bang_shap_tam_quan_trong.csv", header=["mean_abs_shap"])

# Ví dụ cảnh báo cho 1 URL lừa đảo: 3 lý do lớn nhất, viết thành câu cho người dùng đọc
p_mau = m.predict_proba(mau[feats])[:, 1]
i = int(np.argmax(np.where(mau.y.values == 1, p_mau, -1)))
top = pd.Series(sv[i], feats).sort_values(ascending=False).head(3)
canh_bao = pd.DataFrame({"URL": mau.URL.iloc[i], "xac_suat_lua_dao": p_mau[i], "dac_trung": top.index,
                         "gia_tri": [mau[f].iloc[i] for f in top.index], "muc_day_ve_lua_dao": top.values.round(3)})
canh_bao.to_csv(f"{OUT}/vi_du_canh_bao.csv", index=False); print(canh_bao)

# ---------- 5) Bảng đối chiếu 6 nguyên tắc (số liệu thật của mô hình nhóm, bộ B) ----------
ours_b = tst[(tst.bo == "B") & (tst.mo_hinh == OURS)].iloc[0]
pd.DataFrame([
    ("Tự chủ", "Chỉ hiện cảnh báo, người dùng vẫn được quyết định mở trang hay không", "Thiết kế"),
    ("Có lợi", "Phát hiện đúng phần lớn trang lừa đảo", f"Recall = {ours_b.recall:.4%}"),
    ("Không gây hại", "Ít báo nhầm trang thật (gây phiền, mất tin tưởng)", f"FPR = {ours_b.FPR_bao_nham:.4%}"),
    ("Công bằng", "Chạy như nhau cho mọi người, nhanh, không cần máy mạnh", f"{ours_b.ms_moi_url:.3f} ms/URL"),
    ("Minh bạch", "Nêu 3 lý do chính bằng SHAP cho mỗi cảnh báo", "Xem vi_du_canh_bao.csv"),
    ("Riêng tư", "Chỉ dùng URL và mã trang, không thu thập dữ liệu người dùng", "Thiết kế"),
], columns=["nguyen_tac", "cach_dap_ung", "so_lieu"]).to_csv(f"{OUT}/bang_dao_duc.csv", index=False)
print(tst[["bo", "mo_hinh", "f1", "auc", "FPR_bao_nham"]].sort_values(["bo", "f1"], ascending=[True, False]).round(5).to_string())
print(pd.DataFrame(wil)[["bo", "so_voi", "chenh_lech", "p_holm", "ket_luan"]].round(5).to_string())
