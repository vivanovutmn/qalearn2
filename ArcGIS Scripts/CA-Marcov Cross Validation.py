"""
Cross-validation for Markov chain land-cover forecast:
- Train on early period (<= cutoff) to predict later (> cutoff) -- forward
- Train on late period (>= cutoff) to predict earlier (< cutoff) -- backward
Only Kappa (composition) and MAE (percentage points) are reported, per reviewer's request.
"""

import numpy as np
import pandas as pd
import geopandas as gpd

# ----------------------- SETTINGS -----------------------

SHAPEFILE_PATH = r'your_shap_file'
AREA_COL = "Area_column_name"
YEAR_COLS = ["years"]

CUTOFF_YEAR = #put your year

# Optional rule: allow transitions non-water -> water?
ALLOW_NONWATER_TO_WATER = True

# Optional hard blocks (example: forbid returning to active extraction)
BLOCK_TRANSITIONS = set()

# ----------------------- LOAD ---------------------------

gdf = gpd.read_file(SHAPEFILE_PATH)

def year_from_col(c): return int(c.split('_')[1])
YEARS = sorted(year_from_col(c) for c in YEAR_COLS)
COLS  = [f"Cl_{y}" for y in YEARS]

ALL_CLASSES = sorted(set(np.concatenate([gdf[c].astype(str).unique() for c in YEAR_COLS])))

# -------------------- UTILITIES -------------------------

def _ensure_probs(x):
    x = np.asarray(x, float)
    s = x.sum()
    return x / s if s > 0 else np.zeros_like(x)

def get_dist(year, classes=ALL_CLASSES):
    col = f"Cl_{year}"
    area = gdf.groupby(col)[AREA_COL].sum()
    total = area.sum()
    return _ensure_probs(area.reindex(classes, fill_value=0.0).values)

def composition_kappa(pred, obs):
    pred = np.asarray(pred, float); obs = np.asarray(obs, float)
    obs_agree    = np.sum(np.minimum(pred, obs))
    chance_agree = np.sum(pred * obs)
    denom = 1 - chance_agree
    return np.nan if denom == 0 else (obs_agree - chance_agree) / denom

def mae_percent(pred, obs):
    pred = np.asarray(pred, float); obs = np.asarray(obs, float)
    return np.mean(np.abs(pred - obs)) * 100.0

# pooled forward transition matrix
def estimate_T_forward(steps, classes=ALL_CLASSES,
                       allow_nonwater_to_water=ALLOW_NONWATER_TO_WATER,
                       block_transitions=BLOCK_TRANSITIONS,
                       alpha_diag=1.2, alpha_off=0.1):
    n = len(classes)
    counts = np.zeros((n, n), float)
    for s in steps:
        col_prev = COLS[s]
        col_next = COLS[s+1]
        gp = gdf.groupby([col_prev, col_next])[AREA_COL].sum()
        for (c1, c2), area in gp.items():
            if (c1 in classes) and (c2 in classes):
                i = classes.index(c1); j = classes.index(c2)
                if not allow_nonwater_to_water:  #or any other transition
                    if (classes[j] == "Water bodies") and (classes[i] != "Water bodies"):
                        continue
                counts[i, j] += float(area)

    if block_transitions:
        for (src, dst) in block_transitions:
            if (src in classes) and (dst in classes):
                counts[classes.index(src), classes.index(dst)] = 0.0

    counts += alpha_off
    for i in range(n):
        counts[i, i] += (alpha_diag - alpha_off)

    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    return counts / row_sums

# pooled backward transition matrix
def estimate_T_backward(steps_desc, classes=ALL_CLASSES,
                        allow_nonwater_to_water=ALLOW_NONWATER_TO_WATER,
                        block_transitions=BLOCK_TRANSITIONS,
                        alpha_diag=1.2, alpha_off=0.1):
    n = len(classes)
    counts = np.zeros((n, n), float)
    years_desc = YEARS[::-1]
    for s in steps_desc:
        col_now  = COLS[::-1][s]     # later year
        col_prev = COLS[::-1][s+1]   # earlier year
        gp = gdf.groupby([col_now, col_prev])[AREA_COL].sum()
        for (c_now, c_prev), area in gp.items():
            if (c_now in classes) and (c_prev in classes):
                j = classes.index(c_now); k = classes.index(c_prev)
                if not allow_nonwater_to_water:
                    if (classes[k] == "Water bodies") and (classes[j] != "Water bodies"):
                        continue
                counts[j, k] += float(area)

    if block_transitions:
        for (src, dst) in block_transitions:
            if (src in classes) and (dst in classes):
                counts[classes.index(src), classes.index(dst)] = 0.0

    counts += alpha_off
    for i in range(n):
        counts[i, i] += (alpha_diag - alpha_off)

    row_sums = counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    return counts / row_sums

def apply_T(dist, T, n_steps):
    d = np.asarray(dist, float)
    for _ in range(int(n_steps)):
        d = _ensure_probs(d @ T)
    return d

# -------------------- CROSS-VALIDATION ---------------------------------------

def early_to_late_cv(cutoff=CUTOFF_YEAR):
    train_end = max(y for y in YEARS if y <= cutoff)  # e.g., 2003
    train_step_idxs = [i for i in range(len(YEARS)-1) if YEARS[i+1] <= train_end]
    T_fwd = estimate_T_forward(train_step_idxs)

    start_dist = get_dist(train_end)
    test_years = [y for y in YEARS if y > train_end]
    results = []
    for y in test_years:
        steps = sum(1 for yr in YEARS if (yr > train_end) and (yr <= y))
        pred = apply_T(start_dist, T_fwd, steps)
        obs  = get_dist(y)
        results.append({
            "split":"train<=cutoff→predict>", "train_end":train_end, "year":y,
            "steps":steps, "Kappa":composition_kappa(pred, obs), "MAE_pp":mae_percent(pred, obs)
        })
    return pd.DataFrame(results)

def late_to_early_cv(cutoff=CUTOFF_YEAR):
    train_start = min(y for y in YEARS if y >= cutoff)  # e.g., 2006
    years_desc = YEARS[::-1]
    train_step_idxs_desc = [s for s in range(len(years_desc)-1) if years_desc[s] >= train_start]
    T_back = estimate_T_backward(train_step_idxs_desc)

    start_dist = get_dist(train_start)
    test_years = [y for y in YEARS if y < train_start]
    results = []
    for y in test_years[::-1]:
        steps = sum(1 for yr in YEARS if (yr >= y) and (yr < train_start))
        pred = apply_T(start_dist, T_back, steps)
        obs  = get_dist(y)
        results.append({
            "split":"train>=cutoff→predict<", "train_start":train_start, "year":y,
            "steps":steps, "Kappa":composition_kappa(pred, obs), "MAE_pp":mae_percent(pred, obs)
        })
    return pd.DataFrame(results)

# ---------------------- RUN & PRINT ------------------------------------------

if __name__ == "__main__":
    df_early = early_to_late_cv(CUTOFF_YEAR)
    df_late  = late_to_early_cv(CUTOFF_YEAR)
    print("\nCROSS-VALIDATION: train <= cutoff → predict future")
    print(df_early.to_string(index=False))
    print("\nCROSS-VALIDATION: train >= cutoff → predict past (backcast)")
    print(df_late.to_string(index=False))
