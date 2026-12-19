"""
Multi-output modelling pipeline for copolymerisation data.

Analysis tasks
--------------
1. Exploratory data analysis using the original experimental variables and a
   consistent engineered feature set.
2. All-material, five-output regression (all continuous properties except Tm).
3. Crystalline-domain, six-output regression (includes Tm).
4. Crystallinity classification for deciding whether the six-output/Tm model is
   applicable.
5. Classical multi-output models and a shared-representation dual-path neural
   network, evaluated from the same repeated outer-CV predictions.
6. Optional inverse-design screening over a user-defined conditions grid.

Important interpretation
------------------------
The crystalline six-output model is the appropriate forward model when inverse
search targets include Tm. Predictions outside the observed feature domain are
flagged and should not be treated as validated extrapolations.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from io import StringIO
import platform
from importlib.metadata import version, PackageNotFoundError
import os
os.environ["MPLBACKEND"] = "Agg"
import random
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial"]
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy.stats import pearsonr, wilcoxon

from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from joblib import parallel_config
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

# =============================================================================
# Configuration
# =============================================================================

SEED = 100
DATA_PATH = Path("CopolModelData.csv")
# Shared summary files contain the models enabled for the current run.
OUTPUT_DIR = Path("analysis_final")

OUTER_SPLITS = 5
OUTER_REPEATS = 3
INNER_SPLITS = 3
N_BOOTSTRAP = 1000
N_JOBS = -1  # Parallel inner-CV jobs for non-CatBoost models; -1 = all CPUs
CV_BACKEND = "loky"  # Process isolation; use "threading" only if explicitly desired
CATBOOST_CV_N_JOBS = 1  # Keep native CatBoost fits serial by default
FOREST_THREAD_COUNT = 1  # Avoid nested parallelism inside CV workers
CV_INNER_MAX_THREADS = 1  # Limit native BLAS/OpenMP threads in loky workers
SHOW_PLOTS = False
# Select the regression models to evaluate.
RUN_RIDGE = True
RUN_PLS = True
RUN_RANDOM_FOREST = True
RUN_EXTRA_TREES = True
RUN_CATBOOST = True
RUN_NEURAL_NETWORK = True

# Independent analysis switches (no need to repeat EDA or the classifier).
RUN_EDA = True
RUN_CRYSTALLINITY_CLASSIFIER = True
# Automatically plot fresh classifier predictions when training is enabled.
# To plot historical predictions without training, set the diagnostics switch
# True; predictions are read from the current OUTPUT_DIR.
RUN_CRYSTALLINITY_DIAGNOSTICS = True
CRYSTALLINITY_PREDICTIONS_CSV = OUTPUT_DIR / "predictions" / "crystallinity_repeated_oof_predictions.csv"
CRYSTALLINITY_DIAGNOSTICS_DIR = OUTPUT_DIR / "crystallinity_diagnostics"
CRYSTALLINITY_CALIBRATION_BINS = 8
RUN_REGRESSION = True
RUN_MESOSCALE_ONLY_REGRESSION = True
# CatBoost uses native joint multi-output regression with scaled targets.
# Parallelise within CatBoost, not across concurrent CV fits.
CATBOOST_THREAD_COUNT = 4
SAVE_TRANSFER_CHECKPOINTS = True  # Store completed fits in one SQLite database.
RESUME_COMPLETED_MODELS = True  # False = refit enabled models and overwrite their outputs.
# Existing checkpoints are trusted without manifest validation. Disable resume
# when changing data, model settings or CV settings. Disabled outputs are retained.
MESOSCALE_LABEL = None  # None = auto-detect the unique Scale label containing "meso"
MIN_COMPLETE_CASES = 12

# Dedicated scale-transfer analysis. Each mesoscale test fold is evaluated twice:
# (1) mesoscale training rows only and (2) the same rows plus all non-mesoscale data.
RUN_SCALE_TRANSFER = True
TRANSFER_OUTER_SPLITS = 5
TRANSFER_OUTER_REPEATS = 3
# Select eligible models for paired scale-transfer evaluation. Disabled models
# are automatically excluded; add RandomForestMultiOutput here if desired.
TRANSFER_MODEL_CANDIDATES = ["MultiOutputRidge", "PLSRegression", "ExtraTreesMultiOutput", "CatBoostMultiOutput"]
RUN_TRANSFER_LEARNING_CURVES = True  # optional, expensive
LEARNING_CURVE_FRACTIONS = [0.25, 0.50, 0.75, 1.00]
LEARNING_CURVE_REPEATS = 5
RUN_FEATURE_ABLATION = True  # optional raw-vs-engineered transfer comparison
ABLATION_MODEL = "ExtraTreesMultiOutput"
RUN_MODEL_INTERPRETATION = True  # optional held-out permutation importance
PERMUTATION_REPEATS = 30

# Import optional libraries only if their models are requested.
TF_AVAILABLE = False
if RUN_NEURAL_NETWORK:
    try:
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        from tensorflow.keras.layers import BatchNormalization, Concatenate, Dense, Dropout, Input
        from tensorflow.keras.models import Model
        from tensorflow.keras.optimizers import Adam
        TF_AVAILABLE = True
    except ImportError as exc:
        raise ImportError("RUN_NEURAL_NETWORK=True requires TensorFlow.") from exc

if RUN_CATBOOST:
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise ImportError("RUN_CATBOOST=True requires CatBoost. Install with: python -m pip install catboost") from exc


BASE_NUMERIC_COLS = ["T (°C)", "p (bar)", "[H] (mM)"]
CATEGORY_COL = "Scale"
TM_COL = "DSC Tm (°C)"
TARGETS_5 = [
    "Activity (kg mol-1 h-1)",
    "GPC Mw (kDa)",
    "GPC Ð",
    "GPCIR Incorporation (wt%)",
    "DSC α (%)",
]
TARGETS_6 = TARGETS_5[:4] + [TM_COL, "DSC α (%)"]


# Human-readable labels used only in figures. Internal column and task names are
# deliberately left unchanged so that CSV outputs remain machine-readable.
PLOT_LABELS = {
    "T (°C)": r"Temperature, $T$ / °C",
    "p (bar)": r"Ethylene pressure, $p_{\mathrm{C_2}}$ / bar",
    "[H] (mM)": r"Comonomer concentration, $[\mathrm{C_6}]$ / mM",
    "T_K": r"$T$ / K",
    "H_M": r"$[\mathrm{C_6}]$ / M",
    "T_K_x_p_bar": r"$T p_{\mathrm{C_2}}$ / K bar",
    "H_M_per_T_K": r"$[\mathrm{C_6}]/T$ / M K$^{-1}$",
    "log1p_H_M": r"$\ln(1+[\mathrm{C_6}])$",
    "H_M_per_p_bar": r"$[\mathrm{C_6}]/p_{\mathrm{C_2}}$ / M bar$^{-1}$",
    "T_K_sq": r"$T^2$ / K$^2$",
    "p_bar_sq": r"$p_{\mathrm{C_2}}^2$ / bar$^2$",
    "H_M_sq": r"$[\mathrm{C_6}]^2$ / M$^2$",
    "Activity (kg mol-1 h-1)": r"Activity / kg mol$^{-1}$ h$^{-1}$",
    "GPC Mw (kDa)": r"$M_{\mathrm{w}}$ / kDa",
    "GPC Ð": r"$Đ$",
    "GPCIR Incorporation (wt%)": r"C$_6$ incorporation / wt%",
    "DSC Tm (°C)": r"$T_{\mathrm{m}}$ / °C",
    "DSC α (%)": r"Crystallinity, $\alpha$ / %",
    "Scale": "Scale regime",
    "Combined": "Combined scales",
    "Scale_HTE": "HTE scale",
    "Scale_meso": "Mesoscale",
    "AllMaterials_5Output": "All materials: five outputs",
    "Crystalline_6Output": "Crystalline materials: six outputs",
    "Combined__AllMaterials_5Output": "Combined scales: all materials, five outputs",
    "Combined__Crystalline_6Output": "Combined scales: crystalline materials, six outputs",
    "MesoscaleOnly__AllMaterials_5Output": "Mesoscale only: all materials, five outputs",
    "MesoscaleOnly__Crystalline_6Output": "Mesoscale only: crystalline materials, six outputs",
    "MultiOutputRidge": "Ridge regression",
    "PLSRegression": "PLS regression",
    "RandomForestMultiOutput": "Random forest",
    "ExtraTreesMultiOutput": "Extra Trees",
    "DualPathNN": "Dual-path neural network",
    "CatBoostMultiOutput": "CatBoost",
    "MesoscaleOnly": "Mesoscale only",
    "AugmentedWithSmallerScale": "Augmented with smaller-scale data",
    "Engineered": "Engineered features",
    "Raw": "Raw features",
}

# Groups used for physically interpretable permutation importance. Correlated
# transformations are permuted together so their shared information is not
# arbitrarily divided among individual columns.
FEATURE_FAMILIES = {
    "Temperature": ["T_K", "T_K_sq"],
    "Pressure": ["p (bar)", "p_bar_sq"],
    "Comonomer concentration": ["H_M", "H_M_sq", "log1p_H_M"],
    "Interactions and ratios": ["T_K_x_p_bar", "H_M_per_T_K", "H_M_per_p_bar"],
    "Scale regime": [CATEGORY_COL],
}

# All models are genuinely multi-output at prediction time. Ridge solves a
# matrix-valued response; tree split criteria aggregate impurity over outputs;
# PLS explicitly models X-Y latent covariance.
CLASSICAL_MODELS = {
    "MultiOutputRidge": {
        "regressor": Ridge(),
        "params": {"model__regressor__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
    },
    "PLSRegression": {
        "regressor": PLSRegression(scale=False, max_iter=1000),
        "params": {"model__regressor__n_components": [1, 2, 3, 4, 5]},
    },
    "RandomForestMultiOutput": {
        "regressor": RandomForestRegressor(random_state=SEED, n_jobs=FOREST_THREAD_COUNT),
        "params": {
            "model__regressor__n_estimators": [250],
            "model__regressor__max_depth": [None, 3, 6],
            "model__regressor__min_samples_leaf": [1, 2, 4],
            "model__regressor__max_features": [1.0, "sqrt"],
        },
    },
    "ExtraTreesMultiOutput": {
        "regressor": ExtraTreesRegressor(random_state=SEED, n_jobs=FOREST_THREAD_COUNT),
        "params": {
            "model__regressor__n_estimators": [250],
            "model__regressor__max_depth": [None, 3, 6],
            "model__regressor__min_samples_leaf": [1, 2, 4],
            "model__regressor__max_features": [1.0, "sqrt"],
        },
    },
}


# A compact 12-candidate grid, matching the 12 configurations used for each
# tree ensemble. All tuning uses the same inner-CV scorer.
if RUN_CATBOOST:
    CLASSICAL_MODELS["CatBoostMultiOutput"] = {
        "regressor": CatBoostRegressor(
            loss_function="MultiRMSE", random_seed=SEED, task_type="CPU",
            thread_count=CATBOOST_THREAD_COUNT, verbose=False,
            allow_writing_files=False, l2_leaf_reg=3.0,
        ),
        "params": {
            "model__regressor__depth": [2, 4, 6],
            "model__regressor__iterations": [250, 500],
            "model__regressor__learning_rate": [0.03, 0.1],
        },
    }
MODEL_SWITCHES = {
    "MultiOutputRidge": RUN_RIDGE,
    "PLSRegression": RUN_PLS,
    "RandomForestMultiOutput": RUN_RANDOM_FOREST,
    "ExtraTreesMultiOutput": RUN_EXTRA_TREES,
    "CatBoostMultiOutput": RUN_CATBOOST,
    "DualPathNN": RUN_NEURAL_NETWORK,
}
CLASSICAL_MODELS = {name: spec for name, spec in CLASSICAL_MODELS.items()
                    if MODEL_SWITCHES[name]}
TRANSFER_MODELS = [name for name in TRANSFER_MODEL_CANDIDATES if name in CLASSICAL_MODELS]


# =============================================================================
# Reproducibility and I/O
# =============================================================================

def set_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if TF_AVAILABLE:
        tf.random.set_seed(seed)


def atomic_to_csv(df: pd.DataFrame, path: Path, **kwargs) -> None:
    """Write a CSV atomically so interrupted runs do not leave partial files."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, **kwargs)
    tmp.replace(path)


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Save and close each figure immediately after it is created."""
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def ensure_dirs() -> Dict[str, Path]:
    dirs = {
        "root": OUTPUT_DIR,
        "tables": OUTPUT_DIR / "tables",
        "figures": OUTPUT_DIR / "figures",
        "predictions": OUTPUT_DIR / "predictions",
        "metadata": OUTPUT_DIR / "metadata",
        "transfer": OUTPUT_DIR / "scale_transfer",
        "interpretation": OUTPUT_DIR / "interpretation",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def load_validate(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path.resolve()}")
    df = pd.read_csv(path)
    required = BASE_NUMERIC_COLS + [CATEGORY_COL] + TARGETS_6
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df[required].copy()
    df.insert(0, "RowID", np.arange(len(df), dtype=int))
    df = df.dropna(subset=BASE_NUMERIC_COLS + [CATEGORY_COL]).reset_index(drop=True)
    df[CATEGORY_COL] = df[CATEGORY_COL].astype(str)
    if (df["T (°C)"] <= -273.15).any():
        raise ValueError("Temperature must exceed absolute zero.")
    if (df["p (bar)"] <= 0).any():
        raise ValueError("Pressure must be positive.")
    if (df["[H] (mM)"] < 0).any():
        raise ValueError("Comonomer concentration cannot be negative.")
    
    alpha = df["DSC α (%)"]
    df["Crystalline"] = np.where(
        alpha.notna(),
        (alpha > 0).astype(int),
        np.nan,
    )
    return df


def add_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    out = df.copy()
    out["T_K"] = out["T (°C)"] + 273.15
    out["H_M"] = out["[H] (mM)"] / 1000.0
    out["T_K_x_p_bar"] = out["T_K"] * out["p (bar)"]
    out["H_M_per_T_K"] = out["H_M"] / out["T_K"]
    out["log1p_H_M"] = np.log1p(out["H_M"])
    out["H_M_per_p_bar"] = out["H_M"] / out["p (bar)"]
    out["T_K_sq"] = out["T_K"] ** 2
    out["p_bar_sq"] = out["p (bar)"] ** 2
    out["H_M_sq"] = out["H_M"] ** 2
    features = [
        "T_K", "p (bar)", "H_M", "T_K_x_p_bar", "H_M_per_T_K",
        "log1p_H_M", "H_M_per_p_bar", "T_K_sq", "p_bar_sq", "H_M_sq",
    ]
    if not np.isfinite(out[features].to_numpy(float)).all():
        raise ValueError("Engineered features contain NaN or infinity.")
    return out, features


def resolve_mesoscale_label(df: pd.DataFrame) -> str:
    labels = sorted(df[CATEGORY_COL].dropna().astype(str).unique())
    if MESOSCALE_LABEL is not None:
        if MESOSCALE_LABEL not in labels:
            raise ValueError(f"MESOSCALE_LABEL={MESOSCALE_LABEL!r} not found. Available labels: {labels}")
        return MESOSCALE_LABEL
    matches = [x for x in labels if "meso" in x.lower()]
    if len(matches) != 1:
        raise ValueError(
            "Could not uniquely auto-detect the mesoscale label. "
            f"Set MESOSCALE_LABEL explicitly. Available labels: {labels}"
        )
    return matches[0]


def analysis_subsets(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    subsets = {"Combined": df.copy()}
    for label, group in df.groupby(CATEGORY_COL, sort=True):
        subsets[f"Scale_{safe_name(str(label))}"] = group.copy()
    return subsets


# =============================================================================
# Exploratory data analysis
# =============================================================================

def write_eda_tables(df: pd.DataFrame, features: Sequence[str], dirs: Dict[str, Path]) -> None:
    for scope, subset in analysis_subsets(df).items():
        prefix = safe_name(scope)
        atomic_to_csv(subset.describe(include="all").transpose(), dirs["tables"] / f"{prefix}__data_summary.csv")
        missing = subset.isna().sum().rename("N_missing").to_frame()
        missing["Fraction_missing"] = missing["N_missing"] / len(subset)
        atomic_to_csv(missing, dirs["tables"] / f"{prefix}__missingness.csv")
    atomic_to_csv(
        df.groupby([CATEGORY_COL, "Crystalline"], dropna=False).size().rename("N").reset_index(),
        dirs["tables"] / "scale_phase_counts.csv", index=False
    )
    atomic_to_csv(
        df.groupby(CATEGORY_COL)[BASE_NUMERIC_COLS + TARGETS_6].agg(["count", "mean", "std", "median"]),
        dirs["tables"] / "summary_by_scale.csv"
    )


def plot_eda(df: pd.DataFrame, dirs: Dict[str, Path]) -> None:
    """Plot input coverage by scale and output distributions by analysis scope."""
    # Input boxplots reveal whether each scale explores comparable conditions.
    for col in BASE_NUMERIC_COLS:
        fig, ax = plt.subplots(figsize=(7, 5))
        grouped = list(df.groupby(CATEGORY_COL, sort=True))
        ax.boxplot(
            [g[col].dropna().to_numpy() for _, g in grouped],
            tick_labels=[pretty_label(str(k)) for k, _ in grouped],
        )
        ax.set_xlabel("Scale regime")
        ax.set_ylabel(pretty_label(col))
        ax.set_title(f"Distribution of {pretty_label(col)} by scale")
        save_figure(fig, dirs["figures"] / f"Combined__EDA_input_{safe_name(col)}_by_scale.png")

    # Output histograms are produced for the combined dataset and each scale.
    for scope, subset in analysis_subsets(df).items():
        for col in TARGETS_6:
            vals = subset[col].dropna().to_numpy(float)
            if len(vals) == 0:
                continue
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.hist(vals, bins="auto", edgecolor="black", alpha=0.75)
            ax.set_xlabel(pretty_label(col))
            ax.set_ylabel("Count")
            ax.set_title(f"{pretty_scope(scope)}: distribution of {pretty_label(col)} ($N$ = {len(vals)})")
            save_figure(fig, dirs["figures"] / f"{safe_name(scope)}__EDA_output_{safe_name(col)}.png")


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values); ranked = p_values[order]; m = len(ranked)
    adjusted = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    restored = np.empty_like(adjusted); restored[order] = adjusted
    return restored


def correlation_analysis_and_plot(df: pd.DataFrame, features: Sequence[str], dirs: Dict[str, Path]) -> None:
    """Calculate within-scope Pearson correlations and draw FDR-annotated ellipses."""
    for scope, subset in analysis_subsets(df).items():
        rows = []
        for target in TARGETS_6:
            for feature in features:
                valid = subset[[feature, target]].dropna()
                if len(valid) >= 3 and valid[feature].nunique() > 1 and valid[target].nunique() > 1:
                    r, p = pearsonr(valid[feature], valid[target])
                else:
                    r, p = np.nan, np.nan
                rows.append({"Scope": scope, "Target": target, "Feature": feature, "N": len(valid), "Pearson_r": r, "Raw_p": p})
        table = pd.DataFrame(rows)
        mask = table["Raw_p"].notna()
        table.loc[mask, "FDR_q"] = bh_fdr(table.loc[mask, "Raw_p"].to_numpy())
        atomic_to_csv(table, dirs["tables"] / f"{safe_name(scope)}__xy_correlations_fdr.csv", index=False)

        corr = table.pivot(index="Target", columns="Feature", values="Pearson_r").reindex(index=TARGETS_6, columns=features)
        qvals = table.pivot(index="Target", columns="Feature", values="FDR_q").reindex(index=TARGETS_6, columns=features)
        fig, ax = plt.subplots(figsize=(15, 8))
        cmap = plt.cm.bwr
        norm = mpl.colors.Normalize(vmin=-1, vmax=1)
        for i, target in enumerate(TARGETS_6):
            for j, feature in enumerate(features):
                r, q = corr.loc[target, feature], qvals.loc[target, feature]
                if pd.isna(r):
                    continue
                width, height = np.sqrt(1 + abs(r)), np.sqrt(1 - abs(r))
                ax.add_patch(Ellipse((j, i), 0.82 * width, 0.82 * height, angle=-45 if r >= 0 else 45,
                                     facecolor=cmap(norm(r)), edgecolor="none", alpha=0.95))
                stars = "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""
                if stars:
                    ax.text(j, i, stars, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.set_xlim(-0.5, len(features) - 0.5)
        ax.set_ylim(len(TARGETS_6) - 0.5, -0.5)
        ax.set_xticks(range(len(features)))
        ax.set_yticks(range(len(TARGETS_6)))
        ax.set_xticklabels([pretty_label(x) for x in features], rotation=45, ha="right")
        ax.set_yticklabels([pretty_label(y) for y in TARGETS_6])
        ax.set_xticks(np.arange(-0.5, len(features), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(TARGETS_6), 1), minor=True)
        ax.grid(which="minor", linestyle="--", linewidth=0.7, alpha=0.5)
        ax.tick_params(which="minor", bottom=False, left=False)
        sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02, label=r"Pearson $r$")
        ax.set_title(
            f"{pretty_scope(scope)}: synthesis–property correlations\n"
            "Stars denote Benjamini–Hochberg FDR-adjusted significance"
        )
        save_figure(fig, dirs["figures"] / f"{safe_name(scope)}__XY_correlation_ellipse_plot_FDR.png")


# =============================================================================
# Preprocessing, CV and metrics
# =============================================================================

def make_ohe() -> OneHotEncoder:
    try:
        return OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(drop="first", handle_unknown="ignore", sparse=False)


def make_preprocessor(features: Sequence[str], include_scale: bool = True) -> ColumnTransformer:
    transformers = [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                        ("scale", StandardScaler())]), list(features))]
    if include_scale:
        transformers.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                                ("encode", make_ohe())]), [CATEGORY_COL]))
    return ColumnTransformer(transformers)


def safe_splits(labels: Sequence[str], requested: int) -> int:
    minimum = int(pd.Series(labels).value_counts().min())
    n = min(requested, minimum)
    if n < 2:
        raise ValueError("Every CV stratum requires at least two observations.")
    return n


def make_strata(df: pd.DataFrame, include_phase: bool = False) -> np.ndarray:
    scale = df[CATEGORY_COL].astype(str)
    if include_phase:
        joint = scale + "__phase" + df["Crystalline"].astype(str)
        if joint.value_counts().min() >= 2:
            return joint.to_numpy()
    return scale.to_numpy()


def multioutput_metrics(y_true: np.ndarray, y_pred: np.ndarray, targets: Sequence[str]) -> Tuple[pd.DataFrame, Dict[str, float]]:
    rows = []
    for j, target in enumerate(targets):
        yt, yp = y_true[:, j], y_pred[:, j]
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        mae = float(mean_absolute_error(yt, yp))
        sd = float(np.std(yt, ddof=1)) if len(yt) > 1 else np.nan
        iqr = float(np.subtract(*np.percentile(yt, [75, 25])))
        rows.append({
            "Target": target,
            "N": len(yt),
            "RMSE": rmse,
            "MAE": mae,
            "R2": float(r2_score(yt, yp)) if len(yt) >= 2 else np.nan,
            "NRMSE_SD": rmse / sd if sd > 0 else np.nan,
            "NMAE_IQR": mae / iqr if iqr > 0 else np.nan,
            "Bias": float(np.mean(yp - yt)),
        })
    per_target = pd.DataFrame(rows)
    aggregate = {
        "Mean_R2": float(per_target["R2"].mean()),
        "Median_R2": float(per_target["R2"].median()),
        "Mean_NRMSE_SD": float(per_target["NRMSE_SD"].mean()),
        "Mean_NMAE_IQR": float(per_target["NMAE_IQR"].mean()),
    }
    return per_target, aggregate


def dimensionless_scorer(estimator: BaseEstimator, X: pd.DataFrame, y: np.ndarray) -> float:
    pred = estimator.predict(X)
    sd = np.std(y, axis=0, ddof=1)
    rmse = np.sqrt(np.mean((y - pred) ** 2, axis=0))
    valid = sd > 0
    return -float(np.mean(rmse[valid] / sd[valid]))


def build_classical_pipeline(features: Sequence[str], regressor: BaseEstimator, include_scale: bool) -> Pipeline:
    # Standardising Y is essential so large-magnitude properties do not dominate
    # tree split selection or the joint optimisation objective.
    target_scaled_model = TransformedTargetRegressor(
        regressor=clone(regressor), transformer=StandardScaler(), check_inverse=False
    )
    return Pipeline([("preprocess", make_preprocessor(features, include_scale)), ("model", target_scaled_model)])


@dataclass
class MultiOutputResult:
    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    selected_params: pd.DataFrame


def cv_jobs(model_name: str) -> int:
    """Keep CatBoost native fits isolated from concurrent CV by default."""
    return CATBOOST_CV_N_JOBS if model_name == "CatBoostMultiOutput" else N_JOBS


def fit_cv_search(search, X, y):
    """GridSearchCV already uses sklearn.utils.parallel.Parallel and delayed.

    Configure its backend rather than wrapping it in another Parallel pool.
    Serial searches bypass the backend context entirely.
    """
    if search.n_jobs == 1:
        return search.fit(X, y)
    if CV_BACKEND not in ("loky", "threading"):
        raise ValueError("CV_BACKEND must be loky or threading")
    options = {"backend": CV_BACKEND}
    if CV_BACKEND == "loky":
        options["inner_max_num_threads"] = CV_INNER_MAX_THREADS
    with parallel_config(**options):
        return search.fit(X, y)


def nested_cv_classical(
    data: pd.DataFrame,
    features: Sequence[str],
    targets: Sequence[str],
    task_name: str,
    model_name: str,
    spec: Dict,
) -> MultiOutputResult:
    work = data.dropna(subset=list(targets)).copy().reset_index(drop=True)
    X = work[list(features) + [CATEGORY_COL]]
    Y = work[list(targets)].to_numpy(float)
    strata = make_strata(work)
    outer_n = safe_splits(strata, OUTER_SPLITS)
    outer = RepeatedStratifiedKFold(n_splits=outer_n, n_repeats=OUTER_REPEATS, random_state=SEED)

    pred_rows, metric_rows, param_rows = [], [], []
    for split_id, (tr, te) in enumerate(outer.split(X, strata)):
        repeat, fold = split_id // outer_n + 1, split_id % outer_n + 1
        print(f"  {model_name} | {task_name} | repeat {repeat}, fold {fold}", flush=True)
        inner_strata = strata[tr]
        inner_n = safe_splits(inner_strata, INNER_SPLITS)
        inner = StratifiedKFold(n_splits=inner_n, shuffle=True, random_state=SEED + split_id)
        include_scale = work[CATEGORY_COL].nunique() > 1
        pipe = build_classical_pipeline(features, spec["regressor"], include_scale)
        search = GridSearchCV(pipe, spec["params"], scoring=dimensionless_scorer,
                              cv=list(inner.split(X.iloc[tr], inner_strata)), n_jobs=cv_jobs(model_name),
                              refit=True, error_score="raise")
        fit_cv_search(search, X.iloc[tr], Y[tr])
        pred = np.asarray(search.predict(X.iloc[te]), dtype=float)
        per_target, aggregate = multioutput_metrics(Y[te], pred, targets)
        for _, row in per_target.iterrows():
            metric_rows.append({"Task": task_name, "Model": model_name, "Repeat": repeat, "Fold": fold, **row.to_dict()})
        metric_rows.append({"Task": task_name, "Model": model_name, "Repeat": repeat, "Fold": fold,
                            "Target": "__AGGREGATE__", "N": len(te), **aggregate})
        param_rows.append({"Task": task_name, "Model": model_name, "Repeat": repeat, "Fold": fold,
                           "Best_inner_score_neg_mean_NRMSE_SD": search.best_score_,
                           "Best_params": json.dumps(search.best_params_, sort_keys=True)})
        for local, idx in enumerate(te):
            for j, target in enumerate(targets):
                pred_rows.append({"RowID": int(work.loc[idx, "RowID"]), "Task": task_name, "Model": model_name,
                                  "Repeat": repeat, "Fold": fold, "Target": target,
                                  "Actual": float(Y[idx, j]), "Predicted": float(pred[local, j]),
                                  CATEGORY_COL: work.loc[idx, CATEGORY_COL]})
    return MultiOutputResult(pd.DataFrame(pred_rows), pd.DataFrame(metric_rows), pd.DataFrame(param_rows))


# =============================================================================
# Dual-path shared-representation neural network
# =============================================================================

def build_dual_path_nn(n_numeric: int, n_category: int, n_outputs: int) -> Model:
    num_in = Input(shape=(n_numeric,), name="numeric_conditions")
    x_num = Dense(32, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(num_in)
    x_num = BatchNormalization()(x_num)
    x_num = Dropout(0.20)(x_num)

    cat_in = Input(shape=(n_category,), name="scale_regime")
    x_cat = Dense(8, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(cat_in)

    shared = Concatenate()([x_num, x_cat])
    shared = Dense(24, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(shared)
    shared = Dropout(0.20)(shared)
    out = Dense(n_outputs, activation="linear", name="scaled_properties")(shared)
    model = Model([num_in, cat_in], out)
    model.compile(optimizer=Adam(learning_rate=5e-4), loss="mse")
    return model


def nested_cv_nn(
    data: pd.DataFrame,
    features: Sequence[str],
    targets: Sequence[str],
    task_name: str,
) -> MultiOutputResult:
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow is not installed.")
    work = data.dropna(subset=list(targets)).copy().reset_index(drop=True)
    X = work[list(features) + [CATEGORY_COL]]
    Y = work[list(targets)].to_numpy(float)
    strata = make_strata(work)
    outer_n = safe_splits(strata, OUTER_SPLITS)
    outer = RepeatedStratifiedKFold(n_splits=outer_n, n_repeats=OUTER_REPEATS, random_state=SEED)
    pred_rows, metric_rows, param_rows = [], [], []

    for split_id, (tr, te) in enumerate(outer.split(X, strata)):
        repeat, fold = split_id // outer_n + 1, split_id % outer_n + 1
        tf.keras.backend.clear_session()
        set_seed(SEED + split_id)

        # Explicit stratified validation split within the outer training fold.
        train_strata = strata[tr]
        val_n = safe_splits(train_strata, min(5, INNER_SPLITS))
        split = StratifiedKFold(n_splits=val_n, shuffle=True, random_state=SEED + split_id)
        fit_local, val_local = next(split.split(X.iloc[tr], train_strata))
        fit_idx, val_idx = tr[fit_local], tr[val_local]

        include_scale = work[CATEGORY_COL].nunique() > 1
        pre = make_preprocessor(features, include_scale)
        X_fit = pre.fit_transform(X.iloc[fit_idx])
        X_val = pre.transform(X.iloc[val_idx])
        X_test = pre.transform(X.iloc[te])
        n_num = len(features)
        n_cat = X_fit.shape[1] - n_num

        y_scaler = StandardScaler()
        Y_fit = y_scaler.fit_transform(Y[fit_idx])
        Y_val = y_scaler.transform(Y[val_idx])

        model = build_dual_path_nn(n_num, n_cat, len(targets))
        history = model.fit(
            [X_fit[:, :n_num], X_fit[:, n_num:]], Y_fit,
            validation_data=([X_val[:, :n_num], X_val[:, n_num:]], Y_val),
            epochs=1000, batch_size=min(32, max(4, len(fit_idx) // 4)), verbose=0,
            callbacks=[
                EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True),
                ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=15, min_lr=1e-6, verbose=0),
            ],
        )
        pred = y_scaler.inverse_transform(model.predict([X_test[:, :n_num], X_test[:, n_num:]], verbose=0))
        per_target, aggregate = multioutput_metrics(Y[te], pred, targets)
        for _, row in per_target.iterrows():
            metric_rows.append({"Task": task_name, "Model": "DualPathNN", "Repeat": repeat, "Fold": fold, **row.to_dict()})
        metric_rows.append({"Task": task_name, "Model": "DualPathNN", "Repeat": repeat, "Fold": fold,
                            "Target": "__AGGREGATE__", "N": len(te), **aggregate})
        param_rows.append({"Task": task_name, "Model": "DualPathNN", "Repeat": repeat, "Fold": fold,
                           "Best_epoch": int(np.argmin(history.history["val_loss"]) + 1),
                           "Validation_loss": float(np.min(history.history["val_loss"])),
                           "Architecture": "32 numeric / 8 categorical / 24 shared"})
        for local, idx in enumerate(te):
            for j, target in enumerate(targets):
                pred_rows.append({"RowID": int(work.loc[idx, "RowID"]), "Task": task_name, "Model": "DualPathNN",
                                  "Repeat": repeat, "Fold": fold, "Target": target,
                                  "Actual": float(Y[idx, j]), "Predicted": float(pred[local, j]),
                                  CATEGORY_COL: work.loc[idx, CATEGORY_COL]})
    return MultiOutputResult(pd.DataFrame(pred_rows), pd.DataFrame(metric_rows), pd.DataFrame(param_rows))


# =============================================================================
# Crystallinity classifier
# =============================================================================

def nested_cv_crystallinity(data: pd.DataFrame, features: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X = data[list(features) + [CATEGORY_COL]]
    y = data["Crystalline"].to_numpy(int)
    strata = make_strata(data, include_phase=True)
    outer_n = safe_splits(strata, OUTER_SPLITS)
    outer = RepeatedStratifiedKFold(n_splits=outer_n, n_repeats=OUTER_REPEATS, random_state=SEED)
    preds, metrics = [], []
    for split_id, (tr, te) in enumerate(outer.split(X, strata)):
        repeat, fold = split_id // outer_n + 1, split_id % outer_n + 1
        inner_labels = y[tr].astype(str)
        inner_n = safe_splits(inner_labels, INNER_SPLITS)
        inner = StratifiedKFold(n_splits=inner_n, shuffle=True, random_state=SEED + split_id)
        pipe = Pipeline([("preprocess", make_preprocessor(features)),
                         ("model", LogisticRegression(max_iter=10000, class_weight="balanced", random_state=SEED))])
        search = GridSearchCV(pipe, {"model__C": [0.01, 0.1, 1, 10, 100]}, scoring="roc_auc",
                              cv=list(inner.split(X.iloc[tr], inner_labels)), n_jobs=N_JOBS, refit=True)
        fit_cv_search(search, X.iloc[tr], y[tr])
        prob = search.predict_proba(X.iloc[te])[:, 1]
        hard = (prob >= 0.5).astype(int)
        metrics.append({"Repeat": repeat, "Fold": fold,
                        "ROC_AUC": roc_auc_score(y[te], prob) if len(np.unique(y[te])) == 2 else np.nan,
                        "Balanced_accuracy": balanced_accuracy_score(y[te], hard),
                        "F1": f1_score(y[te], hard, zero_division=0),
                        "Precision": precision_score(y[te], hard, zero_division=0),
                        "Recall": recall_score(y[te], hard, zero_division=0),
                        "Brier": brier_score_loss(y[te], prob)})
        for local, idx in enumerate(te):
            preds.append({"RowID": int(data.iloc[idx]["RowID"]), "Repeat": repeat, "Fold": fold,
                          "Actual_crystalline": int(y[idx]), "Probability_crystalline": float(prob[local]),
                          "Predicted_crystalline": int(hard[local]), CATEGORY_COL: data.iloc[idx][CATEGORY_COL]})
    return pd.DataFrame(preds), pd.DataFrame(metrics)


def summarise_crystallinity_predictions(preds: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate repeated OOF crystallinity predictions and compute overall metrics."""
    if preds.empty:
        return pd.DataFrame(), pd.DataFrame()
    if "RowID" in preds.columns:
        agg = preds.groupby("RowID", as_index=False).agg(
            Actual_crystalline=("Actual_crystalline", "first"),
            Probability_crystalline=("Probability_crystalline", "mean"),
            Scale=(CATEGORY_COL, "first"),
        )
        agg["Predicted_crystalline"] = (agg["Probability_crystalline"] >= 0.5).astype(int)
    else:
        agg = preds.copy()
        if "Predicted_crystalline" not in agg.columns:
            agg["Predicted_crystalline"] = (agg["Probability_crystalline"] >= 0.5).astype(int)

    y_true = agg["Actual_crystalline"].to_numpy(int)
    prob = agg["Probability_crystalline"].to_numpy(float)
    pred = agg["Predicted_crystalline"].to_numpy(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()

    summary = pd.DataFrame([
        {
            "N": len(agg),
            "ROC_AUC": roc_auc_score(y_true, prob) if len(np.unique(y_true)) == 2 else np.nan,
            "Balanced_accuracy": balanced_accuracy_score(y_true, pred),
            "F1": f1_score(y_true, pred, zero_division=0),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred, zero_division=0),
            "Brier": brier_score_loss(y_true, prob),
            "Accuracy": float((pred == y_true).mean()),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "Mean_probability": float(np.mean(prob)),
            "Median_probability": float(np.median(prob)),
        }
    ])
    return agg, summary


def summarise_scale_transfer_predictions(predictions: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate repeated transfer predictions and compute condition-level summaries."""
    if predictions.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    group_cols = ["RowID", "Task", "Model", "FeatureSet", "Condition", "Target"]
    if CATEGORY_COL in predictions.columns:
        group_cols.append(CATEGORY_COL)
    agg = predictions.groupby(
        group_cols,
        as_index=False,
    ).agg(
        Actual=("Actual", "first"),
        Predicted=("Predicted", "mean"),
        Residual=("Residual", "mean"),
        Training_target_SD=("Training_target_SD", "first"),
        Absolute_standardised_residual=("Absolute_standardised_residual", "mean"),
        Nearest_training_distance=("Nearest_training_distance", "first"),
    )

    target_rows = []
    for (task, model, feature_set, condition, target), g in agg.groupby(["Task", "Model", "FeatureSet", "Condition", "Target"]):
        yt = g["Actual"].to_numpy(float)
        yp = g["Predicted"].to_numpy(float)
        per, _ = multioutput_metrics(yt[:, None], yp[:, None], [target])
        row = {"Task": task, "Model": model, "FeatureSet": feature_set, "Condition": condition, **per.iloc[0].to_dict()}
        target_rows.append(row)
    per_target = pd.DataFrame(target_rows)

    overall = per_target.groupby(["Task", "Model", "FeatureSet", "Condition"], as_index=False).agg(
        Targets=("Target", "nunique"),
        Mean_R2=("R2", "mean"),
        Median_R2=("R2", "median"),
        Mean_NRMSE_SD=("NRMSE_SD", "mean"),
        Mean_NMAE_IQR=("NMAE_IQR", "mean"),
    ).sort_values(["Task", "Model", "FeatureSet", "Condition"])

    return agg, per_target, overall


def summarise_learning_curve(table: pd.DataFrame) -> pd.DataFrame:
    """Summarise learning curves across all folds at each training fraction."""
    if table.empty:
        return pd.DataFrame()

    return table.groupby(
        ["Fraction", "Condition"],
        as_index=False,
    ).agg(
        MesoscaleTrainingN=("MesoscaleTrainingN", "mean"),
        Mean_NRMSE_SD=("Mean_NRMSE_SD", "mean"),
        SD_NRMSE=("Mean_NRMSE_SD", "std"),
        Mean_R2=("Mean_R2", "mean"),
        SD_R2=("Mean_R2", "std"),
    )


# =============================================================================
# Summaries and figures
# =============================================================================

def safe_name(text: str) -> str:
    """Convert arbitrary text to a filesystem-safe stem."""
    return "".join(c if c.isalnum() else "_" for c in text).strip("_")


def pretty_label(value: str) -> str:
    """Return publication-style plot text without changing internal names."""
    if value in PLOT_LABELS:
        return PLOT_LABELS[value]
    # Fall back gracefully for scale labels or future task names.
    cleaned = str(value).replace("__", ": ").replace("_", " ")
    cleaned = cleaned.replace("5Output", "five outputs").replace("6Output", "six outputs")
    return cleaned


def pretty_scope(scope: str) -> str:
    """Format EDA scope labels, including data-defined scale names."""
    if scope in PLOT_LABELS:
        return PLOT_LABELS[scope]
    if scope.startswith("Scale_"):
        return f"{scope[len('Scale_'):].replace('_', ' ')} scale"
    return pretty_label(scope)


def aggregate_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    return pred.groupby(["RowID", "Task", "Model", "Target", CATEGORY_COL], as_index=False).agg(
        Actual=("Actual", "first"), Predicted=("Predicted", "mean"), Prediction_SD=("Predicted", "std")
    )


# Bootstrap cache lives only for the duration of one run. The same repeated-OOF
# observations, samples, and statistics are reused by summary tables and plots.
BOOTSTRAP_METRICS = ("RMSE", "MAE", "R2", "NRMSE_SD", "NMAE_IQR")


def bootstrap_all_cis(yt: np.ndarray, yp: np.ndarray) -> Dict[str, Tuple[float, float]]:
    """Calculate all five percentile CIs using observation-level bootstrap resampling.

    Each observation-level resample uses a fixed seed, generator, size,
    percentile definition, and finite-value handling. Chunked array operations
    avoid repeated Python/scikit-learn calls, while bounding peak memory usage.
    """
    yt = np.asarray(yt, dtype=float)
    yp = np.asarray(yp, dtype=float)
    n = len(yt)
    rng = np.random.default_rng(SEED)
    values = {name: [] for name in BOOTSTRAP_METRICS}
    if n == 0:
        return {name: (np.nan, np.nan) for name in BOOTSTRAP_METRICS}

    chunk_size = max(1, min(128, 100000 // n))
    for first in range(0, N_BOOTSTRAP, chunk_size):
        batch = min(chunk_size, N_BOOTSTRAP - first)
        # Row-major order consumes the random generator in precisely the same
        # sequence as separate draws of n observation indices.
        idx = rng.integers(0, n, size=(batch, n))
        t, p = yt[idx], yp[idx]
        err = p - t
        rmse = np.sqrt(np.mean(err ** 2, axis=1))
        mae = np.mean(np.abs(err), axis=1)
        sd = np.std(t, axis=1, ddof=1)
        quartiles = np.percentile(t, [75, 25], axis=1)
        iqr = quartiles[0] - quartiles[1]
        numerator = np.sum((t - p) ** 2, axis=1)
        denominator = np.sum((t - np.mean(t, axis=1, keepdims=True)) ** 2, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            # Mirrors sklearn r2_score(force_finite=True) for a single output.
            r2 = np.where(denominator == 0, np.where(numerator == 0, 1.0, 0.0),
                          1.0 - numerator / denominator)
            if n < 2:
                r2[:] = np.nan
            nrmse = np.where(sd > 0, rmse / sd, np.nan)
            nmae = np.where(iqr > 0, mae / iqr, np.nan)
        for name, arr in zip(BOOTSTRAP_METRICS, (rmse, mae, r2, nrmse, nmae)):
            finite = arr[np.isfinite(arr)]
            values[name].extend(finite.tolist())

    return {
        name: tuple(np.percentile(v, [2.5, 97.5])) if len(v) >= 20 else (np.nan, np.nan)
        for name, v in values.items()
    }


def bootstrap_ci(yt: np.ndarray, yp: np.ndarray, metric: str) -> Tuple[float, float]:
    """Return the interval for a single performance metric."""
    return bootstrap_all_cis(yt, yp)[metric]


def summarise_aggregated(
    agg: pd.DataFrame,
    ci_cache: Optional[Dict[Tuple[str, str, str], Dict[str, Tuple[float, float]]]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    groups = agg.groupby(["Task", "Model", "Target"])
    total = groups.ngroups
    started = time.perf_counter()
    print(f"Bootstrap summary: {total} model/target groups x {N_BOOTSTRAP} resamples (all 5 metrics per resample)", flush=True)
    for i, ((task, model, target), g) in enumerate(groups, 1):
        yt, yp = g["Actual"].to_numpy(float), g["Predicted"].to_numpy(float)
        per, _ = multioutput_metrics(yt[:, None], yp[:, None], [target])
        row = {"Task": task, "Model": model, **per.iloc[0].to_dict()}
        cis = bootstrap_all_cis(yt, yp)
        if ci_cache is not None:
            ci_cache[(task, model, target)] = cis
        for metric in BOOTSTRAP_METRICS:
            lo, hi = cis[metric]
            row[f"{metric}_CI_low"], row[f"{metric}_CI_high"] = lo, hi
        rows.append(row)
        if i == 1 or i % 10 == 0 or i == total:
            print(f"  Bootstrap summary {i}/{total}: {task} | {model} | {target} ({time.perf_counter()-started:.1f}s)", flush=True)
    per_target = pd.DataFrame(rows)
    overall = per_target.groupby(["Task", "Model"], as_index=False).agg(
        Targets=("Target", "nunique"), Mean_R2=("R2", "mean"), Median_R2=("R2", "median"),
        Mean_NRMSE_SD=("NRMSE_SD", "mean"), Mean_NMAE_IQR=("NMAE_IQR", "mean")
    ).sort_values(["Task", "Mean_NRMSE_SD"])
    return per_target, overall

def axis_limits(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    lo = float(np.min(values))
    hi = float(np.max(values))
    if hi <= lo:
        pad = 0.05 * max(abs(lo), 1.0)
    else:
        pad = 0.03 * (hi - lo)
    return lo - pad, hi + pad

def plot_prediction_panels(
    agg: pd.DataFrame, targets_by_task: Dict[str, Sequence[str]], dirs: Dict[str, Path],
    ci_cache: Optional[Dict[Tuple[str, str, str], Dict[str, Tuple[float, float]]]] = None,
) -> None:
    """Draw observed-versus-out-of-fold-predicted panels for every task and model."""
    print("Rendering prediction panels (reusing bootstrap intervals)", flush=True)
    for (task, model), gm in agg.groupby(["Task", "Model"]):
        print(f"  Prediction panels: {task} | {model}", flush=True)
        targets = list(targets_by_task[task])
        fig, axes = plt.subplots(2, 3, figsize=(10, 5))
        axes = axes.ravel()
        
        for j, target in enumerate(targets):
            ax = axes[j]
            g = gm[gm["Target"] == target]
            yt, yp = g["Actual"].to_numpy(float), g["Predicted"].to_numpy(float)
            per, _ = multioutput_metrics(yt[:, None], yp[:, None], [target])
            m = per.iloc[0]
            key = (task, model, target)
            cis = ci_cache[key] if ci_cache is not None and key in ci_cache else bootstrap_all_cis(yt, yp)
            r2_lo, r2_hi = cis["R2"]
            rmse_lo, rmse_hi = cis["RMSE"]
            mae_lo, mae_hi = cis["MAE"]
            xlo, xhi = axis_limits(yt)
            ylo, yhi = axis_limits(yp)
            ax.set_xlim(xlo, xhi)
            ax.set_ylim(ylo, yhi)
            lo, hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
            ax.scatter(yt, yp, alpha=0.75)
            ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.2)
            ax.set_xlabel("Observed")
            ax.set_ylabel("Repeated outer-CV prediction")
            ax.set_title(pretty_label(target), fontsize=9, pad=3)
            ax.text(
                0.04,
                0.96,
                f"$R^2$ = {m.R2:.2f} ({r2_lo:.2f}\u2013{r2_hi:.2f})\n"
                f"RMSE = {m.RMSE:.2g} ({rmse_lo:.2g}\u2013{rmse_hi:.2g})",
                #f"MAE = {m.MAE:.2g} ({mae_lo:.2g}\u2013{mae_hi:.2g})",
                transform=ax.transAxes,
                va="top",
                fontsize=7,
                bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            )
        for k in range(len(targets), 6):
            axes[k].axis("off")
        if task == "Combined__Crystalline_6Output":
            dataset_label = "Crystalline subset"
        elif task == "Combined__AllMaterials_5Output":
            dataset_label = "All materials"
        elif task.startswith("MesoscaleOnly"):
            dataset_label = "Mesoscale subset"
        else:
            dataset_label = pretty_label(task)

        if model == "ExtraTreesMultiOutput":
            model_label = "Extra Trees"
        elif model == "RandomForestMultiOutput":
            model_label = "Random Forest"
        elif model == "MultiOutputRidge":
            model_label = "Ridge regression"
        elif model == "PLSRegression":
            model_label = "PLS regression"
        elif model == "DualPathNN":
            model_label = "Dual-path neural network"
        else:
            model_label = pretty_label(model)

        fig.suptitle(
            f"Dataset: {dataset_label}, Model: {model_label}",
            fontsize=12,
            y=0.995,
        )

        fig.subplots_adjust(
            left=0.08,
            right=0.99,
            bottom=0.08,
            top=0.93,
            wspace=0.30,
            hspace=0.35,
        )
        save_figure(fig, dirs["figures"] / f"{safe_name(task)}__{safe_name(model)}__predicted_vs_actual.png")


def write_dataset_flow(data: pd.DataFrame, dirs: Dict[str, Path]) -> None:
    rows = [
        {"Dataset": "Validated inputs", "N": len(data), "Definition": "All rows with complete synthesis inputs"},
        {"Dataset": "AllMaterials_5Output", "N": int(data[TARGETS_5].notna().all(axis=1).sum()),
         "Definition": "Complete cases for five continuous outputs; Tm excluded"},
        {"Dataset": "Crystalline_6Output", "N": int(((data["Crystalline"] == 1) & data[TARGETS_6].notna().all(axis=1)).sum()),
         "Definition": "Experimentally crystalline complete cases for all six outputs including Tm"},
    ]
    pd.DataFrame(rows).to_csv(dirs["tables"] / "analysis_dataset_flow.csv", index=False)


# =============================================================================
# Representative inverse-design grid search function
# =============================================================================

def inverse_design_grid_search(
    fitted_model: BaseEstimator,
    grid: pd.DataFrame,
    desired: Dict[str, float],
    tolerances: Dict[str, float],
    targets: Sequence[str],
    training_inputs: pd.DataFrame,
) -> pd.DataFrame:
    pred = np.asarray(fitted_model.predict(grid), float)
    out = grid.copy()
    for j, target in enumerate(targets):
        out[f"Predicted_{target}"] = pred[:, j]
    score = np.zeros(len(out))
    for target, wanted in desired.items():
        if target not in targets:
            raise ValueError(f"Desired target not modelled: {target}")
        tol = tolerances[target]
        score += ((out[f"Predicted_{target}"] - wanted) / tol) ** 2
    out["Weighted_target_distance"] = np.sqrt(score)
    # Simple rectangular applicability-domain flag in the raw continuous inputs.
    inside = np.ones(len(out), dtype=bool)
    for col in BASE_NUMERIC_COLS:
        inside &= out[col].between(training_inputs[col].min(), training_inputs[col].max()).to_numpy()
    inside &= out[CATEGORY_COL].isin(training_inputs[CATEGORY_COL].unique()).to_numpy()
    out["Inside_observed_input_bounds"] = inside
    return out.sort_values(["Inside_observed_input_bounds", "Weighted_target_distance"], ascending=[False, True])


# =============================================================================
# Dedicated scale-transfer evaluation and publication diagnostics
# =============================================================================

def raw_feature_set() -> List[str]:
    return ["T_K", "p (bar)", "H_M"]


def transfer_feature_sets(engineered_features: Sequence[str]) -> Dict[str, List[str]]:
    return {
        "Raw": raw_feature_set(),
        "Engineered": list(engineered_features),
    }


def fit_tuned_model(
    train: pd.DataFrame,
    features: Sequence[str],
    targets: Sequence[str],
    model_name: str,
    spec: Dict,
    seed: int,
) -> Tuple[BaseEstimator, Dict, float]:
    """Tune only within the supplied training data, then refit on all of it."""
    X = train[list(features) + [CATEGORY_COL]]
    y = train[list(targets)].to_numpy(float)
    n_splits = min(INNER_SPLITS, max(2, len(train) // 4))
    n_splits = min(n_splits, len(train))
    if n_splits < 2:
        raise ValueError("At least two training observations are required.")
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    include_scale = train[CATEGORY_COL].nunique() > 1
    pipe = build_classical_pipeline(features, spec["regressor"], include_scale)
    search = GridSearchCV(
        pipe, spec["params"], scoring=dimensionless_scorer, cv=cv,
        n_jobs=cv_jobs(model_name), refit=True, error_score="raise"
    )
    fit_cv_search(search, X, y)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def standardized_nearest_distance(
    train: pd.DataFrame, test: pd.DataFrame, features: Sequence[str]
) -> np.ndarray:
    """Distance from each test row to its nearest training row in scaled X space."""
    scaler = StandardScaler()
    xtr = scaler.fit_transform(train[list(features)].to_numpy(float))
    xte = scaler.transform(test[list(features)].to_numpy(float))
    nn = NearestNeighbors(n_neighbors=1).fit(xtr)
    distance, _ = nn.kneighbors(xte)
    return distance[:, 0]


def evaluate_transfer_condition(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: Sequence[str],
    targets: Sequence[str],
    model_name: str,
    spec: Dict,
    repeat: int,
    fold: int,
    condition: str,
    feature_set: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, BaseEstimator]:
    estimator, params, inner_score = fit_tuned_model(
        train, features, targets, model_name, spec, SEED + repeat * 100 + fold
    )
    pred = np.asarray(estimator.predict(test[list(features) + [CATEGORY_COL]]), float)
    actual = test[list(targets)].to_numpy(float)
    distances = standardized_nearest_distance(train, test, features)

    # Scale each target residual by the standard deviation observed in this
    # training fold. This makes residuals dimensionless and prevents activity
    # or molecular weight from dominating the applicability-domain diagnostic.
    training_target_sd = train[list(targets)].std(axis=0, ddof=1).to_numpy(dtype=float, copy=True)
    invalid_sd = ~np.isfinite(training_target_sd) | (training_target_sd <= 0)
    training_target_sd[invalid_sd] = np.nan
    pred_rows, metric_rows = [], []
    per_target, aggregate = multioutput_metrics(actual, pred, targets)
    for _, row in per_target.iterrows():
        metric_rows.append({
            "Model": model_name, "FeatureSet": feature_set, "Condition": condition,
            "Repeat": repeat, "Fold": fold, **row.to_dict()
        })
    metric_rows.append({
        "Model": model_name, "FeatureSet": feature_set, "Condition": condition,
        "Repeat": repeat, "Fold": fold, "Target": "__AGGREGATE__", "N": len(test), **aggregate
    })
    for local, (_, test_row) in enumerate(test.iterrows()):
        for j, target in enumerate(targets):
            pred_rows.append({
                "RowID": int(test_row["RowID"]), "Model": model_name,
                "FeatureSet": feature_set, "Condition": condition,
                "Repeat": repeat, "Fold": fold, "Target": target,
                CATEGORY_COL: test_row[CATEGORY_COL],
                "Actual": float(actual[local, j]), "Predicted": float(pred[local, j]),
                "Residual": float(pred[local, j] - actual[local, j]),
                "Training_target_SD": float(training_target_sd[j]),
                "Absolute_standardised_residual": float(
                    abs(pred[local, j] - actual[local, j]) / training_target_sd[j]
                ) if np.isfinite(training_target_sd[j]) else np.nan,
                "Nearest_training_distance": float(distances[local]),
            })
    params_row = pd.DataFrame([{
        "Model": model_name, "FeatureSet": feature_set, "Condition": condition,
        "Repeat": repeat, "Fold": fold, "Training_N": len(train),
        "Best_inner_score_neg_mean_NRMSE_SD": inner_score,
        "Best_params": json.dumps(params, sort_keys=True),
    }])
    return pd.DataFrame(pred_rows), pd.DataFrame(metric_rows), params_row, estimator



def paired_transfer_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate the benefit of smaller-scale augmentation using paired,
    observation-level out-of-fold predictions.

    Repeated predictions are averaged by RowID before analysis.
    Bootstrap resampling is performed over unique experimental
    observations, NOT repeated cross-validation folds.

    Confidence intervals describe observation-level sampling
    uncertainty conditional on the cross-validated predictions.
    They do not include model-refitting uncertainty.
    """

    conditions = [
        "MesoscaleOnly",
        "AugmentedWithSmallerScale",
    ]

    keys = [
        "Task", "Model", "FeatureSet", "Target", "RowID"
    ]

    # Average repeated out-of-fold predictions for each observation.
    agg = (
        predictions
        .groupby(keys + ["Condition"], as_index=False)
        .agg(
            Actual=("Actual", "first"),
            Predicted=("Predicted", "mean"),
        )
    )

    # Put both predictions for each observation on the same row.
    wide = agg.pivot(
        index=keys,
        columns="Condition",
        values="Predicted",
    ).reset_index()

    actual = (
        agg.groupby(keys, as_index=False)
        .agg(Actual=("Actual", "first"))
    )

    wide = wide.merge(actual, on=keys, validate="one_to_one")
    wide = wide.dropna(subset=conditions)

    if wide.empty:
        raise ValueError("No complete paired transfer predictions found.")

    def improvements(y, base, augmented, sd, iqr):
        """Positive values always indicate augmentation is better."""

        rmse_base = np.sqrt(np.mean((base - y) ** 2))
        rmse_aug = np.sqrt(np.mean((augmented - y) ** 2))

        mae_base = np.mean(np.abs(base - y))
        mae_aug = np.mean(np.abs(augmented - y))

        values = {
            "RMSE": rmse_base - rmse_aug,
            "MAE": mae_base - mae_aug,
            "NRMSE_SD": (
                (rmse_base - rmse_aug) / sd
                if sd > 0 else np.nan
            ),
            "NMAE_IQR": (
                (mae_base - mae_aug) / iqr
                if iqr > 0 else np.nan
            ),
            "R2": (
                r2_score(y, augmented) - r2_score(y, base)
                if len(y) >= 2 and np.ptp(y) > 0
                else np.nan
            ),
        }
        return values

    rows = []

    for (task, model, fs, target), g in wide.groupby(
        ["Task", "Model", "FeatureSet", "Target"]
    ):
        y = g["Actual"].to_numpy(float)
        base = g["MesoscaleOnly"].to_numpy(float)
        augmented = g["AugmentedWithSmallerScale"].to_numpy(float)

        n = len(y)
        if n < 3:
            continue

        # Fixed reference denominators for the bootstrap.
        # This avoids unstable normalisation when a resample
        # contains only a narrow range of target values.
        sd = float(np.std(y, ddof=1))
        iqr = float(np.subtract(*np.percentile(y, [75, 25])))

        observed = improvements(y, base, augmented, sd, iqr)

        rng = np.random.default_rng(SEED)
        boot_values = {metric: [] for metric in observed}

        for _ in range(N_BOOTSTRAP):
            idx = rng.integers(0, n, size=n)

            sampled = improvements(
                y[idx],
                base[idx],
                augmented[idx],
                sd,
                iqr,
            )

            for metric, value in sampled.items():
                if np.isfinite(value):
                    boot_values[metric].append(value)

        fraction_improved = float(
            np.mean(
                np.abs(augmented - y) < np.abs(base - y)
            )
        )

        for metric, point_estimate in observed.items():
            values = np.asarray(boot_values[metric], dtype=float)

            if len(values) >= 20:
                ci_low, ci_high = np.percentile(
                    values, [2.5, 97.5]
                )
            else:
                ci_low, ci_high = np.nan, np.nan

            rows.append({
                "Task": task,
                "Model": model,
                "FeatureSet": fs,
                "Target": target,
                "Metric": metric,
                "Positive_means_augmented_is_better": True,
                "Mean_paired_improvement": float(point_estimate),
                "CI_low": float(ci_low),
                "CI_high": float(ci_high),
                "Paired_observations": n,
                "Fraction_observations_improved": fraction_improved,
                "Bootstrap_resamples": N_BOOTSTRAP,
                "Bootstrap_unit": "Unique mesoscale RowID",
            })

    return pd.DataFrame(rows)



def plot_transfer_comparison(metrics: pd.DataFrame, dirs: Dict[str, Path]) -> None:
    """Show paired aggregate NRMSE for identical held-out mesoscale folds."""
    agg = metrics[(metrics["Target"] == "__AGGREGATE__")].copy()
    if agg.empty:
        return
    for (task, model, fs), g in agg.groupby(["Task", "Model", "FeatureSet"]):
        pivot = g.pivot_table(index=["Repeat", "Fold"], columns="Condition", values="Mean_NRMSE_SD")
        if not {"MesoscaleOnly", "AugmentedWithSmallerScale"}.issubset(pivot.columns):
            continue
        fig, ax = plt.subplots(figsize=(7, 5))
        x = np.arange(1, len(pivot) + 1)
        ax.scatter(x, pivot["MesoscaleOnly"], label=pretty_label("MesoscaleOnly"))
        ax.scatter(x, pivot["AugmentedWithSmallerScale"], label=pretty_label("AugmentedWithSmallerScale"))
        for i, xpos in enumerate(x):
            ax.plot([xpos, xpos], [pivot.iloc[i]["MesoscaleOnly"], pivot.iloc[i]["AugmentedWithSmallerScale"]], linewidth=0.7)
        ax.set_xlabel("Paired held-out mesoscale fold")
        ax.set_ylabel("Mean target-wise NRMSE (lower is better)")
        ax.set_title(f"{pretty_label(task)}\n{pretty_label(model)} — {pretty_label(fs)}")
        ax.legend()
        save_figure(fig, dirs["figures"] / f"ScaleTransfer__{safe_name(task)}__{safe_name(model)}__{safe_name(fs)}__paired_NRMSE.png")


class TransferCheckpointStore:
    """Store complete fit results atomically in a single local SQLite file.

    Each key identifies one held-out fold and training condition. CSV payloads
    preserve the tabular output schema; a transaction commits all tables together.
    The database is optional for publication because final CSV exports contain
    the scientific results. Resume trusts the selected dataset and settings.
    """

    def __init__(self, directory: Path):
        self.path = directory / "transfer_checkpoints.sqlite3"

    def load(self, key):
        if not RESUME_COMPLETED_MODELS or not self.path.exists():
            return None
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT payload FROM fits WHERE key = ?", (json.dumps(key),)).fetchone()
        return [pd.read_csv(StringIO(csv)) for csv in json.loads(row[0])] if row else None

    def save(self, key, *tables):
        if not SAVE_TRANSFER_CHECKPOINTS:
            return
        payload = json.dumps([table.to_csv(index=False) for table in tables])
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS fits (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            db.execute("INSERT OR REPLACE INTO fits VALUES (?, ?)", (json.dumps(key), payload))


def run_scale_transfer(
    data: pd.DataFrame,
    mesoscale_label: str,
    engineered_features: Sequence[str],
    dirs: Dict[str, Path],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    store = TransferCheckpointStore(dirs["transfer"])
    all_predictions, all_metrics, all_params = [], [], []
    feature_sets = transfer_feature_sets(engineered_features)
    if not RUN_FEATURE_ABLATION:
        feature_sets = {"Engineered": list(engineered_features)}
    tasks = {
        "AllMaterials_5Output": (TARGETS_5, False),
        "Crystalline_6Output": (TARGETS_6, True),
    }
    for task, (targets, crystalline_only) in tasks.items():
        work = data.copy()
        if crystalline_only:
            work = work[work["Crystalline"] == 1].copy()
        work = work.dropna(subset=list(targets)).copy().reset_index(drop=True)
        meso = work[work[CATEGORY_COL] == mesoscale_label].copy().reset_index(drop=True)
        smaller = work[work[CATEGORY_COL] != mesoscale_label].copy().reset_index(drop=True)
        if len(meso) < MIN_COMPLETE_CASES or len(smaller) < 2:
            print(f"Skipping transfer {task}: mesoscale N={len(meso)}, smaller-scale N={len(smaller)}")
            continue
        n_splits = min(TRANSFER_OUTER_SPLITS, max(2, len(meso) // 3))
        outer = RepeatedKFold(n_splits=n_splits, n_repeats=TRANSFER_OUTER_REPEATS, random_state=SEED)
        for model_name in TRANSFER_MODELS:
            spec = CLASSICAL_MODELS[model_name]
            for fs_name, features in feature_sets.items():
                # Full ablation for the designated efficient model; other models use engineered features.
                if fs_name == "Raw" and model_name != ABLATION_MODEL:
                    continue
                for split_id, (tr, te) in enumerate(outer.split(meso)):
                    repeat, fold = split_id // n_splits + 1, split_id % n_splits + 1
                    meso_train, meso_test = meso.iloc[tr].copy(), meso.iloc[te].copy()
                    conditions = {
                        "MesoscaleOnly": meso_train,
                        "AugmentedWithSmallerScale": pd.concat([meso_train, smaller], ignore_index=True),
                    }
                    for condition, train in conditions.items():
                        key = ["transfer", task, model_name, fs_name, repeat, fold, condition]
                        print(f"  {task} | {model_name} | {fs_name} | repeat {repeat}, fold {fold} | {condition}", flush=True)
                        saved = store.load(key)
                        if saved is not None:
                            pred, met, par = saved
                        else:
                            pred, met, par, _ = evaluate_transfer_condition(
                                train, meso_test, features, targets, model_name, spec,
                                repeat, fold, condition, fs_name
                            )
                            for table in (pred, met, par):
                                table.insert(0, "Task", task)
                            store.save(key, pred, met, par)
                        if CATEGORY_COL not in pred.columns:
                            pred = pred.merge(meso_test[["RowID", CATEGORY_COL]], on="RowID", how="left")
                        all_predictions.append(pred); all_metrics.append(met); all_params.append(par)
                atomic_to_csv(pd.concat(all_predictions, ignore_index=True), dirs["transfer"] / "scale_transfer_predictions.csv", index=False)
                atomic_to_csv(pd.concat(all_metrics, ignore_index=True), dirs["transfer"] / "scale_transfer_fold_metrics.csv", index=False)
                atomic_to_csv(pd.concat(all_params, ignore_index=True), dirs["transfer"] / "scale_transfer_selected_parameters.csv", index=False)
    if not all_predictions:
        return pd.DataFrame(), pd.DataFrame()
    predictions = pd.concat(all_predictions, ignore_index=True)
    metrics = pd.concat(all_metrics, ignore_index=True)
    paired = paired_transfer_summary(predictions)
    atomic_to_csv(paired, dirs["transfer"] / "scale_transfer_paired_improvements.csv", index=False)
    plot_transfer_comparison(metrics, dirs)
    return predictions, metrics


def run_transfer_learning_curves(
    data: pd.DataFrame,
    mesoscale_label: str,
    features: Sequence[str],
    dirs: Dict[str, Path],
) -> None:
    """Run the mesoscale learning curve and save the two scale-transfer diagnostics at every stage.

    For each learning-curve fraction, the function saves:
      1. A paired held-out mesoscale NRMSE plot comparing mesoscale-only and
         smaller-scale-augmented training.
      2. An applicability-domain plot of nearest training-point distance versus
         mean target-wise absolute standardised residual.

    The diagnostic CSVs are also saved so the figures can be reproduced or
    re-plotted without rerunning model fitting.
    """
    if not RUN_TRANSFER_LEARNING_CURVES:
        return

    targets = TARGETS_5
    work = data.dropna(subset=targets).copy().reset_index(drop=True)
    meso = work[work[CATEGORY_COL] == mesoscale_label].copy().reset_index(drop=True)
    smaller = work[work[CATEGORY_COL] != mesoscale_label].copy().reset_index(drop=True)
    if len(meso) < MIN_COMPLETE_CASES or len(smaller) < 2:
        return

    model_name = ABLATION_MODEL
    spec = CLASSICAL_MODELS[model_name]
    outer = KFold(
        n_splits=min(5, max(2, len(meso) // 3)),
        shuffle=True,
        random_state=SEED,
    )

    store = TransferCheckpointStore(dirs["transfer"])
    metric_rows = []
    diagnostic_rows = []

    for fold, (pool_idx, test_idx) in enumerate(outer.split(meso), 1):
        pool, test = meso.iloc[pool_idx].copy(), meso.iloc[test_idx].copy()

        for frac in LEARNING_CURVE_FRACTIONS:
            n = max(4, int(round(frac * len(pool))))
            n = min(n, len(pool))

            for rep in range(1, LEARNING_CURVE_REPEATS + 1):
                sample = pool.sample(
                    n=n,
                    replace=False,
                    random_state=SEED + fold * 100 + rep,
                )
                conditions = {
                    "MesoscaleOnly": sample,
                    "AugmentedWithSmallerScale": pd.concat(
                        [sample, smaller], ignore_index=True
                    ),
                }

                for condition, train in conditions.items():
                    print(f"  Learning curve | {model_name} | fold {fold} | N={n} | repeat {rep} | {condition}", flush=True)
                    key = ["learning", model_name, fold, frac, rep, condition]
                    saved = store.load(key)
                    if saved is not None:
                        metric_rows.extend(saved[0].to_dict("records"))
                        diagnostic_rows.extend(saved[1].to_dict("records"))
                        print("    Loaded learning-curve checkpoint", flush=True)
                        continue
                    diagnostic_start = len(diagnostic_rows)
                    est, best_params, inner_score = fit_tuned_model(
                        train,
                        features,
                        targets,
                        model_name,
                        spec,
                        SEED + rep + fold,
                    )
                    pred = np.asarray(
                        est.predict(test[list(features) + [CATEGORY_COL]]),
                        dtype=float,
                    )
                    actual = test[targets].to_numpy(float)
                    _, agg = multioutput_metrics(actual, pred, targets)

                    metric_rows.append({
                        "Fold": fold,
                        "Repeat": rep,
                        "MesoscaleTrainingN": n,
                        "Fraction": frac,
                        "Condition": condition,
                        "Model": model_name,
                        "TrainingN_total": len(train),
                        "Best_inner_score_neg_mean_NRMSE_SD": inner_score,
                        "Best_params": json.dumps(best_params, sort_keys=True),
                        **agg,
                    })

                    # Applicability-domain distance is calculated against the
                    # actual training set used for this learning-curve run.
                    distances = standardized_nearest_distance(train, test, features)
                    train_sd = np.asarray(
                        train[targets].std(axis=0, ddof=1),
                        dtype=float,
                    )
                    train_sd = np.where(
                        np.isfinite(train_sd) & (train_sd > 0),
                        train_sd,
                        np.nan,
                    )
                    abs_std_residual = np.abs(pred - actual) / train_sd[None, :]
                    mean_abs_std_residual = np.nanmean(abs_std_residual, axis=1)

                    for local, (_, test_row) in enumerate(test.iterrows()):
                        diagnostic_rows.append({
                            "Fold": fold,
                            "Repeat": rep,
                            "MesoscaleTrainingN": n,
                            "Fraction": frac,
                            "Condition": condition,
                            "Model": model_name,
                            "TrainingN_total": len(train),
                            "RowID": int(test_row["RowID"]),
                            CATEGORY_COL: test_row[CATEGORY_COL],
                            "Nearest_training_distance": float(distances[local]),
                            "Mean_absolute_standardised_residual": float(
                                mean_abs_std_residual[local]
                            ),
                        })

                    store.save(key, pd.DataFrame([metric_rows[-1]]),
                               pd.DataFrame(diagnostic_rows[diagnostic_start:]))

    table = pd.DataFrame(metric_rows)
    diagnostics = pd.DataFrame(diagnostic_rows)

    atomic_to_csv(
        table,
        dirs["transfer"] / "scale_transfer_learning_curve.csv",
        index=False,
    )
    atomic_to_csv(
        diagnostics,
        dirs["transfer"] / "scale_transfer_learning_curve_domain_diagnostics.csv",
        index=False,
    )

    summary = summarise_learning_curve(table)
    atomic_to_csv(
        summary,
        dirs["transfer"] / "scale_transfer_learning_curve_summary.csv",
        index=False,
    )

    # ------------------------------------------------------------------
    # Overall learning curve
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    for condition, g in summary.groupby("Condition"):
        g = g.sort_values("MesoscaleTrainingN")
        ax.errorbar(
            g["MesoscaleTrainingN"],
            g["Mean_NRMSE_SD"],
            yerr=g["SD_NRMSE"],
            marker="o",
            label=pretty_label(condition),
        )
    ax.set_xlabel("Mesoscale training observations")
    ax.set_ylabel("Held-out mesoscale mean NRMSE")
    ax.set_title(
        f"Learning curve: value of smaller-scale augmentation — {pretty_label(model_name)}"
    )
    ax.legend()
    save_figure(
        fig,
        dirs["figures"] / "ScaleTransfer__learning_curve.png",
    )

    # ------------------------------------------------------------------
    # Save the two scale-transfer diagnostics at every learning-curve stage.
    # ------------------------------------------------------------------
    for frac in LEARNING_CURVE_FRACTIONS:
        frac_table = table[np.isclose(table["Fraction"], frac)].copy()
        frac_diag = diagnostics[np.isclose(diagnostics["Fraction"], frac)].copy()
        if frac_table.empty or frac_diag.empty:
            continue

        # 1. Paired held-out mesoscale NRMSE, analogous to the main
        #    scale-transfer comparison plot.
        paired = frac_table.pivot_table(
            index=["Fold", "Repeat"],
            columns="Condition",
            values="Mean_NRMSE_SD",
            aggfunc="first",
        )
        if {"MesoscaleOnly", "AugmentedWithSmallerScale"}.issubset(paired.columns):
            paired = paired.dropna(subset=["MesoscaleOnly", "AugmentedWithSmallerScale"])
            if not paired.empty:
                fig, ax = plt.subplots(figsize=(7, 5))
                x = np.arange(1, len(paired) + 1)
                ax.scatter(
                    x,
                    paired["MesoscaleOnly"],
                    label=pretty_label("MesoscaleOnly"),
                )
                ax.scatter(
                    x,
                    paired["AugmentedWithSmallerScale"],
                    label=pretty_label("AugmentedWithSmallerScale"),
                )
                for i, xpos in enumerate(x):
                    ax.plot(
                        [xpos, xpos],
                        [
                            paired.iloc[i]["MesoscaleOnly"],
                            paired.iloc[i]["AugmentedWithSmallerScale"],
                        ],
                        linewidth=0.7,
                    )
                ax.set_xlabel("Paired held-out mesoscale fold / repeat")
                ax.set_ylabel("Mean target-wise NRMSE (lower is better)")
                ax.set_title(
                    f"Scale-transfer comparison — {pretty_label(model_name)}\n"
                    f"Mesoscale training fraction = {frac:.0%} (N = {int(round(frac * len(meso)))} pool fraction)"
                )
                ax.legend()
                save_figure(
                    fig,
                    dirs["figures"] /
                    f"ScaleTransfer__learning_curve_{frac:.2f}__paired_NRMSE.png",
                )

                paired_out = paired.reset_index()
                paired_out.insert(0, "Fraction", frac)
                atomic_to_csv(
                    paired_out,
                    dirs["transfer"] /
                    f"scale_transfer_learning_curve_{frac:.2f}__paired_NRMSE.csv",
                    index=False,
                )

        # 2. Applicability-domain diagnostic at this exact training fraction.
        fig, ax = plt.subplots(figsize=(7, 5))
        for condition, gc in frac_diag.groupby("Condition"):
            ax.scatter(
                gc["Nearest_training_distance"],
                gc["Mean_absolute_standardised_residual"],
                alpha=0.65,
                label=pretty_label(condition),
            )
        ax.set_xlabel("Nearest training-point distance in standardised feature space")
        ax.set_ylabel(r"Mean target-wise $|y-\hat{y}|/s_{\mathrm{train}}$")
        ax.set_title(
            f"Applicability-domain diagnostic — {pretty_label(model_name)}\n"
            f"Mesoscale training fraction = {frac:.0%}"
        )
        ax.legend()
        save_figure(
            fig,
            dirs["figures"] /
            f"ScaleTransfer__learning_curve_{frac:.2f}__domain_diagnostic.png",
        )

        atomic_to_csv(
            frac_diag,
            dirs["transfer"] /
            f"scale_transfer_learning_curve_{frac:.2f}__domain_diagnostics.csv",
            index=False,
        )

def grouped_permutation_importance(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: np.ndarray,
    feature_families: Dict[str, Sequence[str]],
    n_repeats: int,
    seed: int,
) -> pd.DataFrame:
    """Jointly permute correlated feature families and measure score reduction."""
    baseline = dimensionless_scorer(estimator, X, y)
    rng = np.random.default_rng(seed)
    rows = []
    for family, requested_columns in feature_families.items():
        columns = [column for column in requested_columns if column in X.columns]
        # A scale column is constant in an all-mesoscale holdout and therefore
        # cannot have a meaningful permutation importance on that test set.
        variable_columns = [column for column in columns if X[column].nunique(dropna=False) > 1]
        decreases = []
        if variable_columns:
            for _ in range(n_repeats):
                permuted = X.copy()
                order = rng.permutation(len(permuted))
                # One common row permutation preserves relationships within a
                # family while breaking the family's association with outcomes.
                permuted.loc[:, variable_columns] = permuted[variable_columns].to_numpy()[order]
                decreases.append(baseline - dimensionless_scorer(estimator, permuted, y))
        rows.append({
            "Feature_family": family,
            "Columns": "; ".join(columns),
            "Permuted_columns": "; ".join(variable_columns),
            "Importance_mean": float(np.mean(decreases)) if decreases else np.nan,
            "Importance_SD": float(np.std(decreases, ddof=1)) if len(decreases) > 1 else np.nan,
            "N_repeats": len(decreases),
            "Baseline_dimensionless_score": baseline,
        })
    return pd.DataFrame(rows).sort_values("Importance_mean", ascending=False, na_position="last")


def fit_and_interpret_best_transfer_model(
    data: pd.DataFrame,
    mesoscale_label: str,
    features: Sequence[str],
    transfer_metrics: pd.DataFrame,
    dirs: Dict[str, Path],
) -> None:
    """Fit the best augmented model and calculate grouped permutation importance."""
    if not RUN_MODEL_INTERPRETATION or transfer_metrics.empty:
        return
    agg = transfer_metrics[transfer_metrics["Target"] == "__AGGREGATE__"].copy()
    agg = agg[(agg["Condition"] == "AugmentedWithSmallerScale") & (agg["FeatureSet"] == "Engineered")]
    if agg.empty:
        return
    best_model = agg.groupby("Model")["Mean_NRMSE_SD"].mean().idxmin()
    work = data.dropna(subset=TARGETS_5).copy()
    meso = work[work[CATEGORY_COL] == mesoscale_label].copy()
    if len(meso) < 5:
        return

    # Hold out one reproducible mesoscale fold solely for interpretation.
    train_idx, test_idx = next(KFold(n_splits=min(5, len(meso)), shuffle=True, random_state=SEED).split(meso))
    test = meso.iloc[test_idx].copy()
    meso_train = meso.iloc[train_idx].copy()
    smaller = work[work[CATEGORY_COL] != mesoscale_label].copy()
    train = pd.concat([meso_train, smaller], ignore_index=True)
    estimator, params, _ = fit_tuned_model(train, features, TARGETS_5, best_model, CLASSICAL_MODELS[best_model], SEED)

    X_test = test[list(features) + [CATEGORY_COL]].copy()
    y_test = test[TARGETS_5].to_numpy(float)
    importance = grouped_permutation_importance(
        estimator, X_test, y_test, FEATURE_FAMILIES, PERMUTATION_REPEATS, SEED
    )
    importance.insert(0, "Model", best_model)
    atomic_to_csv(importance, dirs["interpretation"] / "best_transfer_model_grouped_permutation_importance.csv", index=False)
    (dirs["interpretation"] / "best_transfer_model.json").write_text(
        json.dumps({"model": best_model, "best_params": params}, indent=2), encoding="utf-8"
    )

    shown = importance.dropna(subset=["Importance_mean"]).sort_values("Importance_mean")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(shown["Feature_family"], shown["Importance_mean"], xerr=shown["Importance_SD"])
    ax.axvline(0, linewidth=0.8)
    ax.set_xlabel("Decrease in dimensionless held-out score after grouped permutation")
    ax.set_title(f"Grouped permutation importance — {pretty_label(best_model)}")
    save_figure(fig, dirs["figures"] / "ScaleTransfer__best_model_grouped_permutation_importance.png")


def plot_applicability_domain(predictions: pd.DataFrame, dirs: Dict[str, Path]) -> None:
    """Relate feature-space distance to dimensionless prediction error."""
    if predictions.empty:
        return
    required = {"Absolute_standardised_residual", "Nearest_training_distance"}
    if not required.issubset(predictions.columns):
        raise ValueError(
            "Scale-transfer predictions lack residual normalisation. "
            "Use the new output directory or delete old transfer checkpoints and rerun."
        )

    # Average the target-wise |residual|/training-SD values for each held-out row.
    # Every point is therefore dimensionless and each output contributes equally.
    agg = predictions.groupby(
        ["Task", "Model", "FeatureSet", "Condition", "Repeat", "Fold", "RowID"], as_index=False
    ).agg(
        Mean_absolute_standardised_residual=("Absolute_standardised_residual", "mean"),
        Nearest_training_distance=("Nearest_training_distance", "first"),
    )
    atomic_to_csv(agg, dirs["transfer"] / "applicability_domain_diagnostics.csv", index=False)

    for (task, model, feature_set), g in agg.groupby(["Task", "Model", "FeatureSet"]):
        fig, ax = plt.subplots(figsize=(7, 5))
        for condition, gc in g.groupby("Condition"):
            ax.scatter(
                gc["Nearest_training_distance"],
                gc["Mean_absolute_standardised_residual"],
                alpha=0.65,
                label=pretty_label(condition),
            )
        ax.set_xlabel("Nearest training-point distance in standardised feature space")
        ax.set_ylabel(r"Mean target-wise $|y-\hat{y}|/s_{\mathrm{train}}$")
        ax.set_title(f"Applicability-domain diagnostic\n{pretty_label(task)} — {pretty_label(model)}, {pretty_label(feature_set)}")
        ax.legend()
        save_figure(
            fig,
            dirs["figures"] / f"ScaleTransfer__{safe_name(task)}__{safe_name(model)}__{safe_name(feature_set)}__domain_diagnostic.png",
        )


# =============================================================================
# Main
# =============================================================================

def persist_partial_results(all_pred, all_metrics, all_params, dirs: Dict[str, Path]) -> None:
    if all_pred:
        atomic_to_csv(pd.concat(all_pred, ignore_index=True), dirs["predictions"] / "all_repeated_outer_cv_predictions.csv", index=False)
    if all_metrics:
        atomic_to_csv(pd.concat(all_metrics, ignore_index=True), dirs["tables"] / "fold_level_metrics.csv", index=False)
    if all_params:
        atomic_to_csv(pd.concat(all_params, ignore_index=True), dirs["metadata"] / "selected_hyperparameters_and_nn_epochs.csv", index=False)


def software_versions() -> Dict[str, str]:
    versions = {"Python": platform.python_version()}
    for package in ("numpy", "pandas", "scipy", "matplotlib", "joblib", "scikit-learn", "tensorflow", "keras", "catboost"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def aggregate_crystallinity_diagnostics(df: pd.DataFrame, true_col: str, prob_col: str, pred_col: str, rowid_col: str) -> pd.DataFrame:
    """Average repeated out-of-fold predictions by RowID when available."""
    if rowid_col not in df.columns:
        return df.copy()

    grouped_rows = []
    for rowid, g in df.groupby(rowid_col, sort=False):
        # The observed class should be identical across repeats; if not, keep the first
        # but flag the inconsistency through a helper column.
        y_vals = g[true_col].astype(int).to_numpy()
        y_true = int(y_vals[0])
        consistent = bool(np.all(y_vals == y_true))

        row = {
            rowid_col: rowid,
            true_col: y_true,
            prob_col: float(g[prob_col].astype(float).mean()),
            "N_repeats": int(len(g)),
            "Observed_consistent": consistent,
        }

        # Match the aggregation method used in the main ML pipeline:
        # average predicted probabilities, then apply the 0.5 threshold.
        row[pred_col] = int(row[prob_col] >= 0.5)
        grouped_rows.append(row)

    return pd.DataFrame(grouped_rows)


def plot_crystallinity_diagnostics(df: pd.DataFrame, outdir: Path, n_bins: int = 8) -> None:
    """Reproduce the standalone calibration plots from repeated OOF predictions.

    Average probabilities by RowID before applying the 0.5 decision threshold.
    No classifier fitting or probability recalibration is performed here.
    """
    true_col, prob_col, pred_col, rowid_col = (
        "Actual_crystalline", "Probability_crystalline", "Predicted_crystalline", "RowID"
    )
    if n_bins < 1:
        raise ValueError("Calibration bins must be positive.")
    required = {true_col, prob_col}
    if df.empty or not required.issubset(df.columns):
        raise ValueError("Crystallinity predictions are empty or missing required columns.")
    df = df.copy()
    df[true_col] = pd.to_numeric(df[true_col], errors="raise")
    df[prob_col] = pd.to_numeric(df[prob_col], errors="raise")
    if not df[true_col].isin([0, 1]).all() or not df[prob_col].between(0, 1).all():
        raise ValueError("Expected binary observed labels and finite probabilities in [0, 1].")
    if rowid_col in df and df[rowid_col].isna().any():
        raise ValueError("Missing RowID in crystallinity predictions.")
    plot_df = aggregate_crystallinity_diagnostics(df, true_col, prob_col, pred_col, rowid_col)
    if "Observed_consistent" in plot_df and not plot_df["Observed_consistent"].all():
        raise ValueError("Inconsistent observed crystallinity across repeats for a RowID.")
    outdir.mkdir(parents=True, exist_ok=True)
    atomic_to_csv(plot_df, outdir / "aggregated_predictions.csv", index=False)
    y_true = plot_df[true_col].astype(int).to_numpy()
    y_prob = plot_df[prob_col].astype(float).to_numpy()

    # --- Calibration curve ---
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")

    fig, ax = plt.subplots(figsize=(6.2, 5.8))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    ax.plot(mean_pred, frac_pos, marker="o", linewidth=2, label="Classifier")
    ax.set_xlabel("Predicted probability of crystallinity")
    ax.set_ylabel("Observed fraction crystalline")
    ax.set_title("Crystallinity classifier calibration curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / "calibration_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Probability histogram ---
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    ax.hist(y_prob[y_true == 1], bins=10, alpha=0.65, label="Crystalline")
    ax.hist(y_prob[y_true == 0], bins=10, alpha=0.65, label="Amorphous")
    ax.set_xlabel("Predicted probability of crystallinity")
    ax.set_ylabel("Count")
    ax.set_title("Classifier probability distribution")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / "probability_histogram.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Confusion matrix (optional) ---
    if pred_col in plot_df.columns:
        y_pred = plot_df[pred_col].astype(int).to_numpy()
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5.6, 5.2))
        disp = ConfusionMatrixDisplay(cm, display_labels=["Amorphous", "Crystalline"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title("Crystallinity classifier confusion matrix")
        fig.tight_layout()
        fig.savefig(outdir / "confusion_matrix.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    atomic_to_csv(pd.DataFrame({"Mean_predicted_probability": mean_pred,
                                "Observed_fraction_crystalline": frac_pos}),
                  outdir / "calibration_curve_data.csv", index=False)
    print(f"Saved crystallinity diagnostics to: {outdir.resolve()}", flush=True)


def main() -> None:
    # Diagnostics-only mode does not require the original experimental dataset.
    if RUN_CRYSTALLINITY_DIAGNOSTICS and not (RUN_REGRESSION or RUN_EDA or RUN_CRYSTALLINITY_CLASSIFIER or RUN_SCALE_TRANSFER):
        plot_crystallinity_diagnostics(pd.read_csv(CRYSTALLINITY_PREDICTIONS_CSV),
                                      CRYSTALLINITY_DIAGNOSTICS_DIR, CRYSTALLINITY_CALIBRATION_BINS)
        return
    if not (RUN_REGRESSION or RUN_EDA or RUN_CRYSTALLINITY_CLASSIFIER or RUN_SCALE_TRANSFER):
        raise ValueError("No analysis enabled.")
    if RUN_REGRESSION and not (CLASSICAL_MODELS or RUN_NEURAL_NETWORK):
        raise ValueError("Regression enabled but no regression models selected.")
    if RUN_SCALE_TRANSFER and not TRANSFER_MODELS:
        raise ValueError("Scale transfer enabled but no eligible models selected.")
    if RUN_SCALE_TRANSFER and (RUN_FEATURE_ABLATION or RUN_TRANSFER_LEARNING_CURVES) and ABLATION_MODEL not in TRANSFER_MODELS:
        raise ValueError("ABLATION_MODEL must be an enabled transfer model, or disable ablation/learning curves.")
    set_seed(); dirs = ensure_dirs()
    print(f"Enabled models: {[k for k, v in MODEL_SWITCHES.items() if v]}", flush=True)
    print(f"Transfer models: {TRANSFER_MODELS if RUN_SCALE_TRANSFER else []}", flush=True)
    raw = load_validate(DATA_PATH); data, features = add_features(raw)
    mesoscale_label = resolve_mesoscale_label(data)
    mesoscale = data.loc[data[CATEGORY_COL] == mesoscale_label].copy()

    write_dataset_flow(data, dirs)
    if RUN_EDA:
        write_eda_tables(data, features, dirs)
        plot_eda(data, dirs)
        correlation_analysis_and_plot(data, features, dirs)

    tasks = {
        "Combined__AllMaterials_5Output": (data, TARGETS_5),
        "Combined__Crystalline_6Output": (data.loc[data["Crystalline"] == 1].copy(), TARGETS_6),
        "MesoscaleOnly__AllMaterials_5Output": (mesoscale, TARGETS_5),
        "MesoscaleOnly__Crystalline_6Output": (mesoscale.loc[mesoscale["Crystalline"] == 1].copy(), TARGETS_6),
    }
    if not RUN_MESOSCALE_ONLY_REGRESSION:
        tasks = {k: v for k, v in tasks.items() if not k.startswith("MesoscaleOnly")}
    all_pred, all_metrics, all_params = [], [], []
    for task_name, (task_data, targets) in (tasks.items() if RUN_REGRESSION else []):
        complete_n = int(task_data[list(targets)].notna().all(axis=1).sum())
        if complete_n < MIN_COMPLETE_CASES:
            print(f"Skipping {task_name}: only {complete_n} complete cases.")
            continue
        for model_name, spec in CLASSICAL_MODELS.items():
            checkpoint = dirs["predictions"] / f"checkpoint__{safe_name(task_name)}__{safe_name(model_name)}.csv"
            if RESUME_COMPLETED_MODELS and all(p.exists() for p in (
                checkpoint,
                dirs["tables"] / f"checkpoint__{safe_name(task_name)}__{safe_name(model_name)}__metrics.csv",
                dirs["metadata"] / f"checkpoint__{safe_name(task_name)}__{safe_name(model_name)}__params.csv",
            )):
                print(f"Loading checkpoint: {task_name} | {model_name}")
                pred = pd.read_csv(checkpoint)
                met = pd.read_csv(dirs["tables"] / f"checkpoint__{safe_name(task_name)}__{safe_name(model_name)}__metrics.csv")
                par = pd.read_csv(dirs["metadata"] / f"checkpoint__{safe_name(task_name)}__{safe_name(model_name)}__params.csv")
                all_pred.append(pred); all_metrics.append(met); all_params.append(par)
                continue
            print(f"Nested CV: {task_name} | {model_name}")
            result = nested_cv_classical(task_data, features, targets, task_name, model_name, spec)
            atomic_to_csv(result.predictions, checkpoint, index=False)
            atomic_to_csv(result.fold_metrics, dirs["tables"] / f"checkpoint__{safe_name(task_name)}__{safe_name(model_name)}__metrics.csv", index=False)
            atomic_to_csv(result.selected_params, dirs["metadata"] / f"checkpoint__{safe_name(task_name)}__{safe_name(model_name)}__params.csv", index=False)
            all_pred.append(result.predictions); all_metrics.append(result.fold_metrics); all_params.append(result.selected_params)
            persist_partial_results(all_pred, all_metrics, all_params, dirs)

        # The dual-path architecture requires a varying scale input; run it only for combined data.
        if RUN_NEURAL_NETWORK and TF_AVAILABLE and task_data[CATEGORY_COL].nunique() > 1:
            print(f"Repeated outer CV: {task_name} | DualPathNN")
            result = nested_cv_nn(task_data, features, targets, task_name)
            atomic_to_csv(
                aggregate_predictions(result.predictions),
                dirs["predictions"]/f"{safe_name(task_name)}_DualPathNN_predictions.csv",
                index=False,
            )
            all_pred.append(result.predictions); all_metrics.append(result.fold_metrics); all_params.append(result.selected_params)
            persist_partial_results(all_pred, all_metrics, all_params, dirs)

    if RUN_REGRESSION:
        if not all_pred:
            raise RuntimeError("No modelling task had enough complete cases.")
        predictions = pd.concat(all_pred, ignore_index=True)
        fold_metrics = pd.concat(all_metrics, ignore_index=True)
        selected = pd.concat(all_params, ignore_index=True)
        atomic_to_csv(predictions, dirs["predictions"] / "all_repeated_outer_cv_predictions.csv", index=False)
        atomic_to_csv(fold_metrics, dirs["tables"] / "fold_level_metrics.csv", index=False)
        atomic_to_csv(selected, dirs["metadata"] / "selected_hyperparameters_and_nn_epochs.csv", index=False)

        agg = aggregate_predictions(predictions)
        atomic_to_csv(agg, dirs["predictions"] / "aggregated_repeated_oof_predictions.csv", index=False)
        ci_cache = {}
        per_target, overall = summarise_aggregated(agg, ci_cache)
        atomic_to_csv(per_target, dirs["tables"] / "per_target_metrics_with_bootstrap_ci.csv", index=False)
        atomic_to_csv(overall, dirs["tables"] / "multioutput_model_summary_dimensionless.csv", index=False)
        plot_prediction_panels(agg, {k: v[1] for k, v in tasks.items()}, dirs, ci_cache)

    if RUN_CRYSTALLINITY_CLASSIFIER:
        # Exclude observations without a measured crystallinity value.
        classifier_data = data.dropna(subset=["Crystalline"]).copy()

        print(
            f"Crystallinity classification: {len(classifier_data)} labelled "
            f"observations; {len(data) - len(classifier_data)} excluded."
        )

        class_pred, class_metrics = nested_cv_crystallinity(
            classifier_data, features
        )
    
        atomic_to_csv(class_pred, dirs["predictions"] / "crystallinity_repeated_oof_predictions.csv", index=False)
        atomic_to_csv(class_metrics, dirs["tables"] / "crystallinity_fold_metrics.csv", index=False)
        class_agg, class_summary = summarise_crystallinity_predictions(class_pred)
        atomic_to_csv(class_agg, dirs["predictions"] / "crystallinity_aggregated_oof_predictions.csv", index=False)
        atomic_to_csv(class_summary, dirs["tables"] / "crystallinity_oof_summary.csv", index=False)

        plot_crystallinity_diagnostics(class_pred, CRYSTALLINITY_DIAGNOSTICS_DIR,
                                      CRYSTALLINITY_CALIBRATION_BINS)
    elif RUN_CRYSTALLINITY_DIAGNOSTICS:
        plot_crystallinity_diagnostics(pd.read_csv(CRYSTALLINITY_PREDICTIONS_CSV),
                                      CRYSTALLINITY_DIAGNOSTICS_DIR, CRYSTALLINITY_CALIBRATION_BINS)

    transfer_predictions, transfer_metrics = pd.DataFrame(), pd.DataFrame()
    if RUN_SCALE_TRANSFER:
        print("Running paired held-out mesoscale scale-transfer evaluation")
        transfer_predictions, transfer_metrics = run_scale_transfer(
            data, mesoscale_label, features, dirs
        )
        transfer_agg, transfer_per_target, transfer_overall = summarise_scale_transfer_predictions(transfer_predictions)
        atomic_to_csv(transfer_agg, dirs["transfer"] / "scale_transfer_aggregated_predictions.csv", index=False)
        atomic_to_csv(transfer_per_target, dirs["transfer"] / "scale_transfer_target_summary.csv", index=False)
        atomic_to_csv(transfer_overall, dirs["transfer"] / "scale_transfer_condition_summary.csv", index=False)
        plot_applicability_domain(transfer_predictions, dirs)
        if RUN_TRANSFER_LEARNING_CURVES:
            print("Running learning curve evaluation", flush=True)
            run_transfer_learning_curves(data, mesoscale_label, features, dirs)
        fit_and_interpret_best_transfer_model(
            data, mesoscale_label, features, transfer_metrics, dirs
        )

    metadata = {
        "seed": SEED, "outer_splits_requested": OUTER_SPLITS, "outer_repeats": OUTER_REPEATS,
        "inner_splits_requested": INNER_SPLITS, "bootstrap_iterations": N_BOOTSTRAP,
        "features": features, "mesoscale_label": mesoscale_label,
        "tasks": {k: list(v[1]) for k, v in tasks.items()},
        "classical_models": list(CLASSICAL_MODELS),
        "model_switches": MODEL_SWITCHES,
        "software_versions": software_versions(),
        "cv_n_jobs": N_JOBS, "catboost_thread_count": CATBOOST_THREAD_COUNT,
        "cv_backend": CV_BACKEND, "catboost_cv_n_jobs": CATBOOST_CV_N_JOBS,
        "forest_thread_count": FOREST_THREAD_COUNT, "cv_inner_max_threads": CV_INNER_MAX_THREADS,
        "run_eda": RUN_EDA, "run_crystallinity_classifier": RUN_CRYSTALLINITY_CLASSIFIER,
        "run_crystallinity_diagnostics": bool(RUN_CRYSTALLINITY_CLASSIFIER or RUN_CRYSTALLINITY_DIAGNOSTICS),
        "crystallinity_calibration_bins": CRYSTALLINITY_CALIBRATION_BINS,
        "crystallinity_diagnostics_source": "fresh classifier OOF predictions" if RUN_CRYSTALLINITY_CLASSIFIER else str(CRYSTALLINITY_PREDICTIONS_CSV) if RUN_CRYSTALLINITY_DIAGNOSTICS else None,
        "run_regression": RUN_REGRESSION, "run_mesoscale_only_regression": RUN_MESOSCALE_ONLY_REGRESSION,
        "run_transfer_learning_curves": RUN_TRANSFER_LEARNING_CURVES,
        "run_model_interpretation": RUN_MODEL_INTERPRETATION,
        "ablation_model": ABLATION_MODEL,
        "hyperparameter_grids": {name: spec["params"] for name, spec in CLASSICAL_MODELS.items()},
        "neural_network_included_for_combined_tasks": bool(RUN_NEURAL_NETWORK and TF_AVAILABLE),
        "resume_completed_models": RESUME_COMPLETED_MODELS,
        "scale_transfer_evaluation": RUN_SCALE_TRANSFER,
        "transfer_models": TRANSFER_MODELS,
        "transfer_outer_splits": TRANSFER_OUTER_SPLITS,
        "transfer_outer_repeats": TRANSFER_OUTER_REPEATS,
        "learning_curve_fractions": LEARNING_CURVE_FRACTIONS,
        "feature_ablation": RUN_FEATURE_ABLATION,
        "applicability_domain": "nearest-neighbour distance in standardised feature space versus mean target-wise absolute residual divided by the training-fold target SD",
        "classifier_summary": "crystallinity repeated OOF predictions aggregated by RowID with ROC AUC, Brier, confusion-matrix and probability summary saved to CSV",
        "scale_transfer_summary": "scale-transfer predictions aggregated by RowID with target-level and condition-level summaries saved to CSV",
        "learning_curve_summary": "learning-curve runs summarised by training size and condition and saved to CSV",
        "permutation_importance": "grouped permutation of temperature, pressure, comonomer, interaction/ratio and scale feature families on a held-out mesoscale fold",
        "inner_selection_metric": "negative mean target-wise RMSE/SD",
        "target_scaling": "StandardScaler fitted only on each training fold",
        "tm_policy": "missing Tm retained as missing; six-output model restricted to crystalline domain",
        "correlation_policy": "Pearson pairwise-complete within each scale and combined, with BH-FDR correction per scope",
    }
    (dirs["metadata"] / "analysis_configuration.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Analysis complete: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    import faulthandler
    faulthandler.enable()
    main()
