
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve, auc,
)
import warnings
warnings.filterwarnings("ignore")

# 1. LOAD & PREPROCESS DATASET

data  = load_breast_cancer()
X     = pd.DataFrame(data.data, columns=data.feature_names)
y     = pd.Series(data.target, name="target")

print("=" * 55)
print(" Dataset : Breast Cancer Wisconsin")
print(f" Samples : {X.shape[0]}   Features : {X.shape[1]}")
print(f" Classes : {list(data.target_names)}")
print(f" Missing : {X.isnull().sum().sum()}")
print("=" * 55)



# 2. TRAIN / TEST SPLIT  (80 / 20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size : {len(X_train)}   Test size : {len(X_test)}\n")


# 3. TRAIN MODELS
models = {
    "Decision Tree":  DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":  RandomForestClassifier(n_estimators=100, random_state=42),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"✓  {name} trained.")


# ─────────────────────────────────────────────────────────
# 4. EVALUATE — accuracy, precision, recall, F1
# ─────────────────────────────────────────────────────────
def evaluate(name, model):
    y_pred = model.predict(X_test)
    proba  = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    return {
        "name"      : name,
        "y_pred"    : y_pred,
        "proba"     : proba,
        "accuracy"  : accuracy_score(y_test, y_pred),
        "precision" : precision_score(y_test, y_pred),
        "recall"    : recall_score(y_test, y_pred),
        "f1"        : f1_score(y_test, y_pred),
        "cm"        : confusion_matrix(y_test, y_pred),
        "fpr"       : fpr,
        "tpr"       : tpr,
        "auc"       : auc(fpr, tpr),
    }

results = [evaluate(n, m) for n, m in models.items()]

print("\n" + "=" * 55)
print(f"{'Model':<18} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7}")
print("-" * 55)
for r in results:
    print(f"{r['name']:<18} {r['accuracy']:>7.4f} {r['precision']:>7.4f} "
          f"{r['recall']:>7.4f} {r['f1']:>7.4f} {r['auc']:>7.4f}")
print("=" * 55)


# ─────────────────────────────────────────────────────────
# 5. VISUALISE
# ─────────────────────────────────────────────────────────
BG, CARD = "#0D1117", "#161B22"
C1, C2   = "#58A6FF", "#3FB950"
TXT      = "#E6EDF3"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": CARD,
    "axes.edgecolor": "#21262D", "text.color": TXT,
    "xtick.color": TXT, "ytick.color": TXT,
    "axes.labelcolor": TXT, "font.family": "monospace",
})

fig, axes = plt.subplots(2, 3, figsize=(17, 10), facecolor=BG)
fig.suptitle("Predictive Modeling · Breast Cancer Classification",
             fontsize=16, fontweight="bold", color=TXT, y=0.98)

palette = [C1, C2]
mnames  = [r["name"] for r in results]

# — A) Metric bars
ax = axes[0, 0]
metrics = ["accuracy", "precision", "recall", "f1"]
labels  = ["Accuracy", "Precision", "Recall", "F1-Score"]
x, w = np.arange(4), 0.32
for i, (r, c) in enumerate(zip(results, palette)):
    vals = [r[m] for m in metrics]
    bars = ax.bar(x + i*w - w/2, vals, w, color=c, alpha=0.88,
                  label=r["name"], zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.004, f"{v:.2f}",
                ha="center", va="bottom", fontsize=8, color=TXT, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0.80, 1.03); ax.set_title("Performance Metrics", fontweight="bold")
ax.legend(fontsize=8, framealpha=0.2); ax.yaxis.grid(True, lw=0.5); ax.set_axisbelow(True)

# — B) ROC curves
ax = axes[0, 1]
for r, c in zip(results, palette):
    ax.plot(r["fpr"], r["tpr"], color=c, lw=2.2,
            label=f"{r['name']}  AUC={r['auc']:.3f}")
ax.plot([0,1],[0,1], "--", color="#6E7681", lw=1.2)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves", fontweight="bold")
ax.legend(fontsize=8, framealpha=0.2); ax.yaxis.grid(True, lw=0.5); ax.set_axisbelow(True)

# — C) Feature importances (RF)
ax = axes[0, 2]
rf_model   = models["Random Forest"]
imp        = rf_model.feature_importances_
top_idx    = np.argsort(imp)[-12:]
ax.barh([data.feature_names[i] for i in top_idx], imp[top_idx], color=C2, alpha=0.85)
ax.set_title("Top 12 Feature Importances\n(Random Forest)", fontweight="bold", fontsize=10)
ax.set_xlabel("Importance"); ax.xaxis.grid(True, lw=0.5); ax.set_axisbelow(True)
ax.tick_params(axis="y", labelsize=8)

# — D & E) Confusion matrices
import matplotlib
for ax, r, c in zip(axes[1, :2], results, palette):
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("x", [CARD, c])
    sns.heatmap(r["cm"], annot=True, fmt="d", cmap=cmap,
                xticklabels=data.target_names, yticklabels=data.target_names,
                linewidths=1.5, linecolor=BG, ax=ax, cbar=False,
                annot_kws={"size": 14, "weight": "bold"})
    ax.set_title(f"Confusion Matrix\n{r['name']}", fontweight="bold", fontsize=10)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

# — F) Summary table
ax = axes[1, 2]; ax.axis("off")
best_i = int(np.argmax([r["f1"] for r in results]))
tdata  = [[r["name"], f"{r['accuracy']:.4f}", f"{r['precision']:.4f}",
           f"{r['recall']:.4f}", f"{r['f1']:.4f}", f"{r['auc']:.4f}",
           "✓ Best" if i == best_i else ""]
          for i, r in enumerate(results)]
table = ax.table(cellText=tdata,
                 colLabels=["Model","Acc","Prec","Rec","F1","AUC",""],
                 loc="center", cellLoc="center")
table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1.1, 2.1)
for (row, col), cell in table.get_celld().items():
    cell.set_facecolor(CARD if row > 0 else "#1F2937")
    cell.set_edgecolor("#21262D")
    cell.set_text_props(color=TXT, fontweight="bold" if row == 0 else "normal")
    if row == best_i + 1:
        cell.set_facecolor("#1A3A1A")
ax.set_title("Summary Scorecard", fontweight="bold", loc="left", x=0, pad=10)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("ml_report.png", dpi=150, bbox_inches="tight", facecolor=BG)
print("\nFigure saved → ml_report.png")
