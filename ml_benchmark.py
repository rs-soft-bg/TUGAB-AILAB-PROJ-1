"""
ML Benchmark — Breast Cancer Wisconsin Dataset (UCI / sklearn)
Сравнява 10 класификационни техники по: train time, accuracy, F1, AUC-ROC,
precision, recall, MCC и матрица на объркване.
Dataset: 569 проби, 30 числови признака, бинарна класификация (злокачествен/доброкачествен).
"""

import os, time, warnings, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, precision_score,
    recall_score, matthews_corrcoef, confusion_matrix, roc_curve,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
)
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════
# ANSI цветове
# ══════════════════════════════════════════════════════════════
R   = "\033[0m"
B   = "\033[1m"
DIM = "\033[2m"
FW  = "\033[97m"
FY  = "\033[93m"
FC  = "\033[96m"
FG  = "\033[92m"
FM  = "\033[95m"
FR  = "\033[91m"
FB  = "\033[94m"
FO  = "\033[38;5;208m"
BG_HEAD = "\033[48;5;17m"
BG_ROW1 = "\033[48;5;233m"
BG_ROW2 = "\033[48;5;234m"

MODEL_COLORS = {
    "Logistic Regression": ("#378ADD", FB),
    "K-Nearest Neighbors": ("#1D9E75", FG),
    "SVM (RBF)":           ("#D85A30", FO),
    "Decision Tree":       ("#BA7517", FY),
    "Random Forest":       ("#534AB7", FM),
    "Gradient Boosting":   ("#D4537E", FM),
    "AdaBoost":            ("#0F6E56", FC),
    "XGBoost":             ("#E24B4A", FR),
    "LightGBM":            ("#639922", FG),
    "Naive Bayes":         ("#888780", DIM + FW),
}
PALETTE = [v[0] for v in MODEL_COLORS.values()]

def bar_spark(val, width=30, color=FG):
    filled = int(round(val * width))
    return color + "█" * filled + DIM + "░" * (width - filled) + R

def header(text):
    w = 74
    print()
    print(FC + B + "╔" + "═" * (w - 2) + "╗" + R)
    print(FC + B + "║" + R + B + text.center(w - 2) + R + FC + B + "║" + R)
    print(FC + B + "╚" + "═" * (w - 2) + "╝" + R)

def section(text):
    print()
    print(FY + B + f"  ▸ {text}" + R)
    print(DIM + "  " + "─" * 62 + R)

# ══════════════════════════════════════════════════════════════
header("  ML BENCHMARK — Breast Cancer Wisconsin (UCI)  ")

# ── 1. Dataset ──────────────────────────────────────────────
section("Зареждане на dataset")
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target

print(f"  {FC}Размер:{R}      {B}{X.shape[0]}{R} реда × {B}{X.shape[1]}{R} признака")
print(f"  {FC}Класове:{R}     {FR}злокачествен={sum(y==0)}{R}   {FG}доброкачествен={sum(y==1)}{R}")
print(f"  {FC}Разделение:{R}  80% трениране / 20% тест  (stratified, seed=42)")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── 2. Модели ────────────────────────────────────────────────
models = {
    "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), True),
    "K-Nearest Neighbors": (KNeighborsClassifier(n_neighbors=7), True),
    "SVM (RBF)":           (SVC(probability=True, random_state=42), True),
    "Decision Tree":       (DecisionTreeClassifier(max_depth=5, random_state=42), False),
    "Random Forest":       (RandomForestClassifier(n_estimators=200, random_state=42), False),
    "Gradient Boosting":   (GradientBoostingClassifier(n_estimators=200, random_state=42), False),
    "AdaBoost":            (AdaBoostClassifier(n_estimators=200, random_state=42), False),
    "XGBoost":             (XGBClassifier(n_estimators=200, random_state=42, eval_metric="logloss", verbosity=0), False),
    "LightGBM":            (LGBMClassifier(n_estimators=200, random_state=42, verbose=-1), False),
    "Naive Bayes":         (GaussianNB(), True),
}

section("Обучение на модели")

# ── Таблица с бордери ─────────────────────────────────────────
# Колони: [ширина_в_символи, ...]  — само видими символи
COL  = [25, 9, 10, 7, 7, 7, 7, 7, 7]
HDRS = ["Модел", "Train(s)", "Infer(ms)", "Acc", "F1", "AUC", "Prec", "Rec", "MCC"]

import re as _re
import unicodedata as _ud
_ANSI_RE = _re.compile(r'\x1b\[[0-9;]*m')

def _cw(ch):
    """Терминална ширина на един символ (1 за всички освен CJK wide = 2)."""
    cat = _ud.east_asian_width(ch)
    return 2 if cat in ('W', 'F') else 1

def _vis(s):
    """Екранна ширина на стринг без ANSI escape кодове."""
    return sum(_cw(ch) for ch in _ANSI_RE.sub('', str(s)))

def _cell(s, w):
    """Нареди стринг в клетка с точна екранна ширина w."""
    s = str(s)
    out, vis, i = '', 0, 0
    while i < len(s):
        m = _ANSI_RE.match(s, i)
        if m:
            out += m.group(); i = m.end()
        else:
            cw = _cw(s[i])
            if vis + cw > w: break
            out += s[i]; vis += cw; i += 1
    out += ' ' * max(0, w - vis)
    return out

# Ширина на вътрешността: сума от колоните + " │ " (3 символа) между тях
_INNER_W = sum(COL) + 3 * (len(COL) - 1)

def _hbar(l, fill, cross, r):
    """Хоризонтална линия с точни ширини по COL."""
    segs = [fill * w for w in COL]
    print(DIM + "  " + l + (fill + cross + fill).join(segs) + r + R)

def trow(*cells, bg="", sep_color=DIM):
    """Ред от таблица — всяка клетка точно COL[i] видими символа."""
    parts = [_cell(str(c), COL[i]) for i, c in enumerate(cells)]
    # Съединяваме с " │ " — 3 видими символа — запазваме bg след reset
    sep = sep_color + " │ " + R + bg
    inner = sep.join(parts)
    print(bg + "  │ " + R + bg + inner + R + " │" + R)

print()
_hbar("┌", "─", "┬", "┐")
trow(*HDRS, bg=BG_HEAD, sep_color=FC)
_hbar("├", "─", "┼", "┤")

results  = []
roc_data = {}

def colour_metric(v, bg, lo=0.930, hi=0.980):
    s = f"{v:.3f}"
    if v >= hi:   return FG + B + s + R + bg
    if v >= lo:   return FY + s + R + bg
    return FR + s + R + bg

for i, (name, (model, needs_scaling)) in enumerate(models.items()):
    mcolor, ansi = MODEL_COLORS[name]
    Xtr = X_train_s if needs_scaling else X_train
    Xte = X_test_s  if needs_scaling else X_test

    t0 = time.perf_counter(); model.fit(Xtr, y_train); train_time = time.perf_counter() - t0
    t1 = time.perf_counter(); y_pred = model.predict(Xte); infer_ms = (time.perf_counter() - t1) * 1000

    y_prob = model.predict_proba(Xte)[:, 1] if hasattr(model, "predict_proba") else y_pred.astype(float)

    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc_ = roc_auc_score(y_test, y_prob)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    mcc  = matthews_corrcoef(y_test, y_pred)
    cm   = confusion_matrix(y_test, y_pred).tolist()
    cv   = cross_val_score(model, Xtr, y_train, cv=5, scoring="accuracy")

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, auc_, mcolor)

    results.append({
        "model": name, "train_time_s": round(train_time, 4),
        "infer_time_ms": round(infer_ms, 3),
        "accuracy": round(acc, 4), "f1": round(f1, 4),
        "auc_roc": round(auc_, 4), "precision": round(prec, 4),
        "recall": round(rec, 4), "mcc": round(mcc, 4),
        "cv_mean": round(cv.mean(), 4), "cv_std": round(cv.std(), 4),
        "cm": cm,
    })

    bg = BG_ROW1 if i % 2 == 0 else BG_ROW2
    trow(
        ansi + name[:25] + R + bg,
        f"{train_time:.4f}",
        f"{infer_ms:.2f}",
        colour_metric(acc, bg), colour_metric(f1, bg),
        colour_metric(auc_, bg), colour_metric(prec, bg),
        colour_metric(rec, bg), colour_metric(mcc, bg),
        bg=bg,
    )

_hbar("└", "─", "┴", "┘")
print()
print(f"  {DIM}Легенда:{R}  {FG+B}≥0.980 отлично{R}   {FY}≥0.930 добро{R}   {FR}<0.930 слабо{R}")

# ── Spark bars ───────────────────────────────────────────────
section("F1 Score — визуален преглед")
sf = sorted(results, key=lambda r: r["f1"], reverse=True)
for r in sf:
    _, ansi = MODEL_COLORS[r["model"]]
    spark = bar_spark(r["f1"], width=32, color=ansi.replace(DIM, ""))
    print(f"  {ansi}{r['model']:<25}{R}  {spark}  {B}{r['f1']:.4f}{R}")

# ── JSON ─────────────────────────────────────────────────────
section("Записване на резултати")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"  {FG}✓{R} results.json → {FB}{out}{R}")

# ══════════════════════════════════════════════════════════════
# MATPLOTLIB ГРАФИКИ
# ══════════════════════════════════════════════════════════════
section("Генериране на графики...")

DARK_BG  = "#111317"
PANEL_BG = "#1a1d23"
GRID_COL = "#2a2d35"
TEXT_COL = "#c8ccd4"

plt.style.use("dark_background")
plt.rcParams.update({
    "figure.facecolor": DARK_BG, "axes.facecolor": PANEL_BG,
    "axes.edgecolor": GRID_COL, "axes.labelcolor": TEXT_COL,
    "xtick.color": TEXT_COL, "ytick.color": TEXT_COL,
    "text.color": TEXT_COL, "grid.color": GRID_COL,
    "grid.linewidth": 0.6, "font.size": 9,
})

names_f1 = [r["model"] for r in sf]
colors_f1 = [MODEL_COLORS[n][0] for n in names_f1]

# ── Фиг 1: Grouped metrics bar ───────────────────────────────
fig1, ax = plt.subplots(figsize=(14, 5))
fig1.patch.set_facecolor(DARK_BG)
mkeys   = ["accuracy","f1","auc_roc","precision","recall","mcc"]
mlabels = ["Accuracy","F1","AUC-ROC","Precision","Recall","MCC"]
mcolors = ["#378ADD","#1D9E75","#D85A30","#BA7517","#D4537E","#534AB7"]
x = np.arange(len(names_f1));  w = 0.13
offsets = np.linspace(-(len(mkeys)-1)/2*w, (len(mkeys)-1)/2*w, len(mkeys))
for j, (mk, ml, mc) in enumerate(zip(mkeys, mlabels, mcolors)):
    vals = [next(r for r in results if r["model"]==n)[mk] for n in names_f1]
    ax.bar(x + offsets[j], vals, w, label=ml, color=mc, alpha=0.88)
ax.set_xticks(x); ax.set_xticklabels(names_f1, rotation=28, ha="right", fontsize=8.5)
ax.set_ylim(0.80, 1.02)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
ax.set_title("Метрики по модел (сортирано по F1)", fontsize=12, fontweight="bold", pad=10)
ax.grid(axis="y", alpha=0.4); ax.legend(loc="lower right", framealpha=0.2, fontsize=8)
ax.axhline(1.0, color=GRID_COL, linewidth=0.8, linestyle="--")
fig1.tight_layout()
print(f"  {FG}✓{R} Фиг. 1 — Метрики по модел")

# ── Фиг 2: Времена ───────────────────────────────────────────
fig2, (ax_t, ax_i) = plt.subplots(1, 2, figsize=(14, 5))
fig2.patch.set_facecolor(DARK_BG)

st = sorted(results, key=lambda r: r["train_time_s"])
ax_t.barh([r["model"] for r in st], [r["train_time_s"] for r in st],
          color=[MODEL_COLORS[r["model"]][0] for r in st], alpha=0.88)
ax_t.set_xlabel("секунди (s)"); ax_t.set_title("Трениране", fontsize=11, fontweight="bold")
ax_t.grid(axis="x", alpha=0.4)
for bar_, r in zip(ax_t.patches, st):
    ax_t.text(bar_.get_width()+0.002, bar_.get_y()+bar_.get_height()/2,
              f"{r['train_time_s']:.4f}s", va="center", fontsize=7.5)

si = sorted(results, key=lambda r: r["infer_time_ms"])
ax_i.barh([r["model"] for r in si], [r["infer_time_ms"] for r in si],
          color=[MODEL_COLORS[r["model"]][0] for r in si], alpha=0.88)
ax_i.set_xscale("log"); ax_i.set_xlabel("ms (log скала)")
ax_i.set_title("Инференция", fontsize=11, fontweight="bold"); ax_i.grid(axis="x", alpha=0.4)
for bar_, r in zip(ax_i.patches, si):
    ax_i.text(bar_.get_width()*1.05, bar_.get_y()+bar_.get_height()/2,
              f"{r['infer_time_ms']:.2f}", va="center", fontsize=7.5)

fig2.suptitle("Времена за трениране и инференция", fontsize=12, fontweight="bold")
fig2.tight_layout()
print(f"  {FG}✓{R} Фиг. 2 — Времена")

# ── Фиг 3: ROC криви ─────────────────────────────────────────
fig3, ax = plt.subplots(figsize=(9, 7))
fig3.patch.set_facecolor(DARK_BG)
ax.plot([0,1],[0,1], color=GRID_COL, lw=1, ls="--", label="Случаен класификатор")
for name, (fpr, tpr, auc_val, color) in roc_data.items():
    ax.plot(fpr, tpr, color=color, lw=2, label=f"{name}  AUC={auc_val:.3f}")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC криви", fontsize=12, fontweight="bold", pad=12)
ax.legend(fontsize=8, loc="lower right", framealpha=0.2)
ax.grid(alpha=0.3); ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.02)
fig3.tight_layout()
print(f"  {FG}✓{R} Фиг. 3 — ROC криви")

# ── Фиг 4: Матрици на объркване ──────────────────────────────
fig4, axes = plt.subplots(2, 5, figsize=(16, 6))
fig4.patch.set_facecolor(DARK_BG)
fig4.suptitle("Матрици на объркване", fontsize=13, fontweight="bold")
for ax4, name in zip(axes.flat, list(models.keys())):
    r = next(x for x in results if x["model"] == name)
    cm_arr = np.array(r["cm"])
    mcolor = MODEL_COLORS[name][0]
    cmap = LinearSegmentedColormap.from_list("cm", [PANEL_BG, mcolor])
    ax4.imshow(cm_arr, cmap=cmap, aspect="auto")
    ax4.set_xticks([0,1]); ax4.set_yticks([0,1])
    ax4.set_xticklabels(["Pred 0","Pred 1"], fontsize=7.5)
    ax4.set_yticklabels(["Act 0","Act 1"], fontsize=7.5)
    ax4.set_title(name, fontsize=8, fontweight="bold", color=mcolor, pad=4)
    total = cm_arr.sum()
    for ii in range(2):
        for jj in range(2):
            v = cm_arr[ii, jj]
            ax4.text(jj, ii, f"{v}\n{v/total:.1%}", ha="center", va="center",
                     fontsize=9, fontweight="bold",
                     color="white" if v > cm_arr.max()*0.4 else TEXT_COL)
fig4.tight_layout()
print(f"  {FG}✓{R} Фиг. 4 — Матрици на объркване")

# ── Фиг 5: Cross-Validation ──────────────────────────────────
fig5, ax = plt.subplots(figsize=(13, 5))
fig5.patch.set_facecolor(DARK_BG)
cv_s = sorted(results, key=lambda r: r["cv_mean"], reverse=True)
x5 = np.arange(len(cv_s))
bars5 = ax.bar(x5, [r["cv_mean"] for r in cv_s],
               yerr=[r["cv_std"] for r in cv_s],
               color=[MODEL_COLORS[r["model"]][0] for r in cv_s],
               alpha=0.85, capsize=5,
               error_kw={"ecolor":"#E24B4A","linewidth":1.8,"capthick":1.8})
for bar_, r in zip(bars5, cv_s):
    ax.text(bar_.get_x()+bar_.get_width()/2,
            bar_.get_height()+r["cv_std"]+0.002,
            f"{r['cv_mean']:.3f}", ha="center", va="bottom", fontsize=7.5)
ax.set_xticks(x5); ax.set_xticklabels([r["model"] for r in cv_s], rotation=28, ha="right", fontsize=8.5)
ax.set_ylim(0.88, 1.01)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
ax.set_title("Cross-Validation Accuracy (5-fold) ± стандартно отклонение",
             fontsize=11, fontweight="bold", pad=10)
ax.grid(axis="y", alpha=0.35)
fig5.tight_layout()
print(f"  {FG}✓{R} Фиг. 5 — Cross-Validation")

# ── Фиг 6: Radar (топ 5) ─────────────────────────────────────
top5 = sf[:5]
r_metrics = ["accuracy","f1","auc_roc","precision","recall","mcc"]
r_labels  = ["Accuracy","F1","AUC-ROC","Precision","Recall","MCC"]
N = len(r_metrics)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist() + [0]

fig6, ax6 = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
fig6.patch.set_facecolor(DARK_BG); ax6.set_facecolor(PANEL_BG)
ax6.set_theta_offset(np.pi / 2); ax6.set_theta_direction(-1)
ax6.set_xticks(angles[:-1]); ax6.set_xticklabels(r_labels, fontsize=10)
ax6.set_ylim(0.85, 1.0)
ax6.set_yticks([0.87, 0.91, 0.95, 0.98, 1.0])
ax6.set_yticklabels(["87%","91%","95%","98%","100%"], fontsize=7)
ax6.grid(color=GRID_COL, linewidth=0.8); ax6.spines["polar"].set_color(GRID_COL)
legend_patches = []
for r in top5:
    vals = [r[m] for m in r_metrics] + [r[r_metrics[0]]]
    color = MODEL_COLORS[r["model"]][0]
    ax6.plot(angles, vals, color=color, lw=2)
    ax6.fill(angles, vals, color=color, alpha=0.12)
    legend_patches.append(Patch(facecolor=color, label=r["model"]))
ax6.set_title("Radar — Топ 5 модела", fontsize=13, fontweight="bold", pad=18)
ax6.legend(handles=legend_patches, loc="upper right",
           bbox_to_anchor=(1.3, 1.1), fontsize=9, framealpha=0.2)
fig6.tight_layout()
print(f"  {FG}✓{R} Фиг. 6 — Radar сравнение (топ 5)")


plt.show()
