# %%
"""
Grouped-holdout validation of the RF surrogate for J_sc.

Random row-wise splits let the same microstructure and the same
(mu_n, mu_p, tau_x) combination appear in both training and test sets.
This script evaluates the same 5-feature RF model under group holdouts:

  A  random          : shuffled KFold over rows (reference; as in the paper)
  B  microstructure  : entire microstructures held out
                       (StratifiedGroupKFold on morphID, stratified by class)
  C  material        : entire (mu_n, mu_p, tau_x) combinations held out
                       (material-wise holdout)
  E  both            : test rows whose microstructure AND material combination
                       are both absent from training (training rows sharing
                       either one are dropped)

Each split: 5 folds x 3 seeds. Metrics: R^2, MAE, RMSE.

Outputs:
  data/generalization_folds.csv    one row per (split, seed, fold)
  data/generalization_summary.csv  one row per split (mean and std over folds)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

N_FOLDS = 5
SEEDS = [0, 1, 2]
RF_PARAMS = dict(n_estimators=100, n_jobs=-1)  # same as model_with_confidence.py

with open(DATA / "feature_map.yaml") as f:
    alias_to_feature = yaml.safe_load(f)

FEATURES = [alias_to_feature[a] for a in ["c1", "c2", "c3", "d1", "d12"]]
MATERIAL = [alias_to_feature[a] for a in ["c1", "c2", "c3"]]
TARGET = "J"

df = pd.read_parquet(DATA / "data.parquet", engine="pyarrow").reset_index(drop=True)
df["combo"] = df.groupby(MATERIAL).ngroup()

X = df[FEATURES].to_numpy()
y = df[TARGET].to_numpy()
morph = df["morphID"].to_numpy()
combo = df["combo"].to_numpy()
label = df["label"].to_numpy()

print(f"rows={len(df)}  microstructures={df.morphID.nunique()}  "
      f"material combinations={df.combo.nunique()}")


# %%
def group_folds(groups, k, seed):
    """Shuffle the unique group ids and split them into k folds."""
    uniq = np.random.default_rng(seed).permutation(np.unique(groups))
    return np.array_split(uniq, k)


def holdout_folds(groups, k, seed):
    """(train_idx, test_idx) pairs where each fold holds out whole groups."""
    folds = []
    for g in group_folds(groups, k, seed):
        te = np.isin(groups, g)
        folds.append((np.where(~te)[0], np.where(te)[0]))
    return folds


PLOT_SEED = SEEDS[0]
oof = {}  # split -> list of (test_idx, pred, ci_lo, ci_hi) for PLOT_SEED


def evaluate(split, seed, fold, tr, te):
    rf = RandomForestRegressor(random_state=seed, **RF_PARAMS)
    rf.fit(X[tr], y[tr])
    pred = rf.predict(X[te])
    if seed == PLOT_SEED and split != "A_random":
        tree_preds = np.stack([t.predict(X[te]) for t in rf.estimators_])
        lo, hi = np.percentile(tree_preds, [5, 95], axis=0)
        oof.setdefault(split, []).append((te, pred, lo, hi))
    return {
        "split": split, "seed": seed, "fold": fold,
        "n_train": len(tr), "n_test": len(te),
        "r2": r2_score(y[te], pred),
        "mae": mean_absolute_error(y[te], pred),
        "rmse": np.sqrt(mean_squared_error(y[te], pred)),
    }


SPLITS = {
    "A_random": lambda s: list(KFold(N_FOLDS, shuffle=True, random_state=s).split(X)),
    "B_microstructure": lambda s: list(
        StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=s).split(X, label, groups=morph)),
    "C_material": lambda s: holdout_folds(combo, N_FOLDS, s),
}


def both_unseen_folds(s):
    # Fold i pairs the i-th group of microstructures with the i-th group of
    # material combinations.
    folds = []
    for mg, cg in zip(group_folds(morph, N_FOLDS, s), group_folds(combo, N_FOLDS, s + 1000)):
        in_m, in_c = np.isin(morph, mg), np.isin(combo, cg)
        folds.append((np.where(~in_m & ~in_c)[0], np.where(in_m & in_c)[0]))
    return folds


SPLITS["E_both"] = both_unseen_folds

# %%
rows = []
for split, make_folds in SPLITS.items():
    for s in SEEDS:
        for i, (tr, te) in enumerate(make_folds(s)):
            rows.append(evaluate(split, s, i, tr, te))
    print(f"{split} done")

folds_df = pd.DataFrame(rows)
folds_df.to_csv(DATA / "generalization_folds.csv", index=False)

summary = folds_df.groupby("split", sort=False)[["r2", "mae", "rmse", "n_train", "n_test"]].agg(["mean", "std"])
summary.columns = [f"{a}_{b}" for a, b in summary.columns]
summary = summary.reset_index()
summary.to_csv(DATA / "generalization_summary.csv", index=False)

# %%
pm = lambda c, d=3: (summary[f"{c}_mean"].map(f"{{:.{d}f}}".format) + " ± "
                     + summary[f"{c}_std"].map(f"{{:.{d}f}}".format))
print("\nmean ± std over 5 folds x 3 seeds")
print(pd.DataFrame({
    "split": summary.split,
    "R2": pm("r2"),
    "MAE (mA/cm2)": pm("mae", 2),
    "RMSE (mA/cm2)": pm("rmse", 2),
    "n_train": summary.n_train_mean.round().astype(int),
    "n_test": summary.n_test_mean.round().astype(int),
}).to_string(index=False))

# %%
# -------------------------------------------------------------------------
# Parity plots for the holdout splits (same style as Fig. 6(b),
# model_with_confidence.py). Pooled test predictions over the 5 folds of
# seed PLOT_SEED; confidence = 1 - CI width / max CI width, as in the paper.
# -------------------------------------------------------------------------
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic

FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams["text.usetex"] = False
plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Times New Roman"
plt.rcParams["font.family"] = "Times New Roman"

PLOT_NAMES = {
    "B_microstructure": "holdout_parity_microstructure",
    "C_material": "holdout_parity_material",
    "E_both": "holdout_parity_both",
}

for split, name in PLOT_NAMES.items():
    te = np.concatenate([f[0] for f in oof[split]])
    y_pred_vals = np.concatenate([f[1] for f in oof[split]])
    ci_lower = np.concatenate([f[2] for f in oof[split]])
    ci_upper = np.concatenate([f[3] for f in oof[split]])
    y_test_vals = y[te]
    ci_width = ci_upper - ci_lower
    confidence = 1 - (ci_width / ci_width.max())
    r2 = r2_score(y_test_vals, y_pred_vals)

    plt.figure(figsize=(8.5, 8), dpi=50)
    fontsize = 35

    sorted_idx = np.argsort(y_test_vals)
    x_sorted = y_test_vals[sorted_idx]
    n_bins = 20
    bin_means, bin_edges, _ = binned_statistic(x_sorted, y_pred_vals[sorted_idx], statistic="mean", bins=n_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    plt.plot(bin_centers, bin_means, color="blue", label="Mean Prediction", linewidth=2)
    plt.plot(bin_centers, bin_centers, "r--", label="Ideal (y = x)", linewidth=2)

    plt.xlabel(r"True J (mA/cm$^2$)", fontsize=fontsize)
    plt.gca().xaxis.set_label_coords(0.5, -0.07)
    plt.ylabel(r"Predicted J (mA/cm$^2$)", fontsize=fontsize)
    plt.xticks(fontsize=fontsize - 5)
    plt.yticks(fontsize=fontsize - 5)
    plt.legend(fontsize=fontsize - 8, loc="upper left")
    plt.tight_layout()

    plt.scatter(y_test_vals, y_pred_vals, c=confidence, cmap="viridis", s=15, alpha=0.8, linewidth=0.5, rasterized=True)
    plt.text(0.60, 0.15, r"R$^2$ = %.3f" % r2, fontsize=fontsize - 5,
             ha="left", va="top", transform=plt.gca().transAxes)

    cbar = plt.colorbar()
    cbar.set_label("Confidence (CI)", fontsize=fontsize)
    cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8])  # same ticks as Fig. 6(b)
    cbar.ax.tick_params(labelsize=fontsize - 5)
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.pdf", dpi=600)  # scatter rasterized at 600 dpi; text and lines stay vector
    plt.savefig(FIG_DIR / f"{name}.png", dpi=600)
    plt.close()
    print(f"{split}: n={len(te)}  pooled R2={r2:.3f}  -> figures/{name}.pdf")
