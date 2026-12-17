"""Part 2: Random Forest vs XGBoost for referral to a diabetes blood test. Run: python model.py"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import matplotlib

matplotlib.use("Agg")


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import sklearn
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import brier_score_loss, log_loss, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split

from sklearn.pipeline import Pipeline

Grid = tuple[tuple[str, tuple[Any, ...]], ...]
Folds = list[tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class Config:
    data_path: Path = Path("results/clean.csv")
    results_dir: Path = Path("results")
    log_file: str = "model.log"
    metrics_file: str = "metrics.csv"
    summary_file: str = "summary.csv"
    # Figures: (file, height in inches)
    fig_confusions: tuple[str, float] = ("fig_confusion_matrices.png", 4.2)
    fig_decision: tuple[str, float] = ("fig_decision_curves.png", 5.6)

    fig_reliability: tuple[str, float] = ("fig_reliability.png", 6.0)
    fig_learning: tuple[str, float] = ("fig_learning_curves.png", 3.0)
    fig_shares: tuple[str, float] = ("fig_metrics_by_share.png", 8.6)
    fig_shap: tuple[str, float] = ("fig_shap_xgboost.png", 3.8)
    fig_pdp: tuple[str, float] = ("fig_partial_dependence_forest.png", 4.5)
    decision_ylim: tuple[float, float] = (-0.05, 0.4)
    target: str = "outcome"
    features: tuple[str, ...] = ("pregnancies", "glucose", "blood_pressure", "skin_thickness",
                                 "insulin", "bmi", "pedigree", "age")
    models: tuple[str, ...] = ("Random Forest", "XGBoost")
    colours: tuple[str, ...] = ("#0072B2", "#D55E00")
    shares: tuple[float, ...] = (0.45, 0.62, 0.78, 0.88)
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    reference_share: float = 0.78
    reference_seed: int = 0
    folds: int = 4

    calibration_folds: int = 3
    miss_cost: float = 5.0
    test_cost: float = 1.0
    clip: float = 1e-6
    n_jobs: int = -1
    impute_iterations: int = 10
    n_trees: int = 200
    rf_curve_trees: tuple[int, ...] = (5, 10, 20, 35, 50, 75, 100, 150, 200, 300)
    rf_shape: Grid = (("max_depth", (4, 7, None)), ("min_samples_leaf", (1, 5, 15)))
    rf_regularisation: Grid = (("max_features", ("sqrt", 0.6)), ("max_samples", (0.6, None)))
    xgb_shape: Grid = (("max_depth", (2, 3, 4)), ("min_child_weight", (1, 5)))
    xgb_regularisation: Grid = (("reg_lambda", (1, 5, 15)), ("learning_rate", (0.03, 0.1)))
    xgb_start_rate: float = 0.1
    max_rounds: int = 800
    early_stopping: int = 30
    curve_extra_rounds: int = 150

    decision_thresholds: tuple[float, float, int] = (0.02, 0.60, 59)
    reliability_bins: int = 6
    pdp_points: int = 25
    pdp_quantiles: tuple[float, float] = (0.05, 0.95)
    width_in: float = 16 / 2.54
    dpi: int = 300
    font_size: float = 8.0
    time_limit_s: float = 600.0

    @property
    def threshold(self) -> float:
        return self.test_cost / (self.test_cost + self.miss_cost)


CFG = Config()
LOG = logging.getLogger("model")



class RunResult(NamedTuple):
    row: dict[str, Any]
    y_test: np.ndarray
    p_test: np.ndarray
    fitted: tuple[Any, Any] | None  # (uncalibrated, reported), reference runs only
    params: dict[str, Any]
    warnings: dict[str, int]


def setup_logging(cfg: Config) -> None:
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)-7s %(message)s",

        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(cfg.results_dir / cfg.log_file, mode="w", encoding="utf-8"),
        ],
    )


def load_data(cfg: Config) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if not cfg.data_path.exists():
        LOG.error("%s not found. Run explore.py first.", cfg.data_path)
        raise SystemExit(1)
    df = pd.read_csv(cfg.data_path)
    absent = set(cfg.features + (cfg.target,)) - set(df.columns)
    if absent:
        LOG.error("Columns missing from %s: %s", cfg.data_path, sorted(absent))
        raise SystemExit(1)

    unknown = df[cfg.target].isna()
    if unknown.any():
        LOG.warning("Excluding %d rows with no outcome.", int(unknown.sum()))
        df = df.loc[~unknown].reset_index(drop=True)
    X = df[list(cfg.features)].astype(float)
    y = df[cfg.target].to_numpy(dtype=int)
    if set(np.unique(y)) != {0, 1}:
        LOG.error("Outcome must contain both 0 and 1, found %s", np.unique(y))
        raise SystemExit(1)
    groups = X.groupby(list(cfg.features), dropna=False, sort=False).ngroup().to_numpy()
    repeated = len(y) - len(np.unique(groups))
    if repeated:
        LOG.warning("%d rows repeat another row's inputs. Each such group is kept on one "
                    "side of every split and fold.", repeated)
    LOG.info("%d patients, %.1f%% with diabetes.", len(y), 100 * y.mean())
    return X, y, groups



def split_indices(y: np.ndarray, groups: np.ndarray, share: float,
                  seed: int) -> tuple[np.ndarray, np.ndarray]:
    labels = pd.Series(y).groupby(groups).first()
    train_groups, _ = train_test_split(labels.index.to_numpy(), train_size=share,
                                       stratify=labels.to_numpy(), random_state=seed)
    in_train = np.isin(groups, train_groups)
    return np.flatnonzero(in_train), np.flatnonzero(~in_train)


def make_folds(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, n: int, seed: int) -> Folds:
    splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    return list(splitter.split(X, y, groups))



def risk(estimator: Any, X: pd.DataFrame, cfg: Config) -> np.ndarray:
    return np.clip(estimator.predict_proba(X)[:, 1], cfg.clip, 1 - cfg.clip)


def make_forest(cfg: Config, seed: int) -> Pipeline:
    imputer = IterativeImputer(max_iter=cfg.impute_iterations, min_value=0,
                               add_indicator=True, random_state=seed)
    forest = RandomForestClassifier(n_estimators=cfg.n_trees, random_state=seed, n_jobs=1)
    return Pipeline([("impute", imputer), ("model", forest)])


def tune_forest(X: pd.DataFrame, y: np.ndarray, folds: Folds, seed: int,
                cfg: Config) -> tuple[Pipeline, dict[str, Any]]:
    def search(grid: dict[str, list[Any]]) -> GridSearchCV:
        return GridSearchCV(make_forest(cfg, seed), grid, scoring="neg_log_loss", cv=folds,
                            refit=False, n_jobs=1, error_score="raise").fit(X, y)


    shape = search({f"model__{k}": list(v) for k, v in cfg.rf_shape}).best_params_
    grid = {k: [v] for k, v in shape.items()}
    grid |= {f"model__{k}": list(v) for k, v in cfg.rf_regularisation}
    best = search(grid).best_params_
    params = {k.removeprefix("model__"): v for k, v in best.items()}
    return make_forest(cfg, seed).set_params(**best), params


def booster_params(params: dict[str, Any], seed: int) -> dict[str, Any]:
    return {"objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
            "nthread": 1, "seed": seed, **params}


def tune_xgboost(X: pd.DataFrame, y: np.ndarray, folds: Folds, seed: int,
                 cfg: Config) -> tuple[xgb.XGBClassifier, dict[str, Any]]:

    data = xgb.DMatrix(X, label=y)

    def search(base: dict[str, Any], grid: Grid) -> tuple[float, dict[str, Any], int]:
        (a, a_values), (b, b_values) = grid
        best: tuple[float, dict[str, Any], int] = (np.inf, {}, 0)
        for av in a_values:
            for bv in b_values:
                params = {**base, a: av, b: bv}
                history = xgb.cv(booster_params(params, seed), data, folds=folds,
                                 num_boost_round=cfg.max_rounds,
                                 early_stopping_rounds=cfg.early_stopping)
                losses = history["test-logloss-mean"].to_numpy()
                if losses.min() < best[0]:
                    best = (float(losses.min()), params, int(losses.argmin()) + 1)
        return best


    _, shape, _ = search({"learning_rate": cfg.xgb_start_rate}, cfg.xgb_shape)
    _, params, rounds = search(shape, cfg.xgb_regularisation)
    model = xgb.XGBClassifier(n_estimators=rounds, tree_method="hist", eval_metric="logloss",
                              n_jobs=1, random_state=seed, **params)
    return model, {**params, "n_estimators": rounds}


def calibrated(estimator: Any, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
               seed: int, cfg: Config) -> CalibratedClassifierCV:
    folds = make_folds(X, y, groups, cfg.calibration_folds, seed)
    return CalibratedClassifierCV(clone(estimator), method="sigmoid", cv=folds,
                                  ensemble=False).fit(X, y)


def compare_calibration(estimator: Any, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                        folds: Folds, seed: int, cfg: Config) -> dict[bool, dict[str, Any]]:

    """Held-out predictions without (False) and with (True) calibration. The calibrator
    is fitted inside each outer training fold, so it never sees that fold's held-out rows."""
    out: dict[bool, dict[str, Any]] = {
        flag: {"oof": np.empty(len(y)), "train": [], "val": []} for flag in (False, True)
    }
    for fit_idx, val_idx in folds:
        X_fit, y_fit = X.iloc[fit_idx], y[fit_idx]
        candidates = {
            False: clone(estimator).fit(X_fit, y_fit),
            True: calibrated(estimator, X_fit, y_fit, groups[fit_idx], seed, cfg),
        }
        for flag, model in candidates.items():
            p_val = risk(model, X.iloc[val_idx], cfg)
            out[flag]["oof"][val_idx] = p_val
            out[flag]["train"].append(log_loss(y_fit, risk(model, X_fit, cfg), labels=[0, 1]))
            out[flag]["val"].append(log_loss(y[val_idx], p_val, labels=[0, 1]))

    return out


def net_benefit(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    referred = p >= threshold
    tp, fp = np.sum(referred & (y == 1)), np.sum(referred & (y == 0))
    return float((tp - fp * threshold / (1 - threshold)) / len(y))


def score(y: np.ndarray, p: np.ndarray, cfg: Config) -> dict[str, float]:
    referred = p >= cfg.threshold
    tp, fp = int(np.sum(referred & (y == 1))), int(np.sum(referred & (y == 0)))
    fn, tn = int(np.sum(~referred & (y == 1))), int(np.sum(~referred & (y == 0)))
    n = len(y)
    return {
        "net_benefit": net_benefit(y, p, cfg.threshold),

        "net_benefit_refer_all": net_benefit(y, np.ones(n), cfg.threshold),
        "net_benefit_refer_none": 0.0,
        "cost_per_100": 100 * (cfg.miss_cost * fn + cfg.test_cost * fp) / n,
        "cost_per_100_refer_all": 100 * cfg.test_cost * (fp + tn) / n,
        "cost_per_100_refer_none": 100 * cfg.miss_cost * (tp + fn) / n,
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "mcc": matthews_corrcoef(y, referred.astype(int)),
        "roc_auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def fit_one(name: str, share: float, seed: int, X: pd.DataFrame, y: np.ndarray,

            groups: np.ndarray, cfg: Config) -> RunResult:
    start = time.perf_counter()
    train, test = split_indices(y, groups, share, seed)
    X_tr, y_tr, g_tr = X.iloc[train], y[train], groups[train]
    folds = make_folds(X_tr, y_tr, g_tr, cfg.folds, seed)
    tune = tune_forest if name == cfg.models[0] else tune_xgboost
    estimator, params = tune(X_tr, y_tr, folds, seed, cfg)
    cv = compare_calibration(estimator, X_tr, y_tr, g_tr, folds, seed, cfg)
    use = bool(np.mean(cv[True]["val"]) < np.mean(cv[False]["val"]))
    raw = clone(estimator).fit(X_tr, y_tr)
    final = calibrated(estimator, X_tr, y_tr, g_tr, seed, cfg) if use else raw
    p_test = risk(final, X.iloc[test], cfg)
    row = {
        "model": name, "train_share": share, "seed": seed,
        "n_train": len(train), "n_test": len(test), "calibrated": use,
        "cv_log_loss_uncalibrated": float(np.mean(cv[False]["val"])),

        "cv_log_loss_calibrated": float(np.mean(cv[True]["val"])),
        "cv_train_log_loss": float(np.mean(cv[use]["train"])),
        "cv_val_log_loss": float(np.mean(cv[use]["val"])),
        "cv_net_benefit": net_benefit(y_tr, cv[use]["oof"], cfg.threshold),
        "cv_net_benefit_refer_all": net_benefit(y_tr, np.ones(len(y_tr)), cfg.threshold),
        **score(y[test], p_test, cfg),
        "params": str(params), "seconds": time.perf_counter() - start,
    }
    is_reference = (share, seed) == (cfg.reference_share, cfg.reference_seed)
    return RunResult(row, y[test], p_test, (raw, final) if is_reference else None, params, {})


def run_one(name: str, share: float, seed: int, X: pd.DataFrame, y: np.ndarray,
            groups: np.ndarray, cfg: Config) -> RunResult:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        result = fit_one(name, share, seed, X, y, groups, cfg)
    seen = Counter(f"{w.category.__name__}: {w.message}" for w in caught)
    return result._replace(warnings=dict(seen))


def run_all(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
            cfg: Config) -> list[RunResult]:
    jobs = [(m, s, k) for s in reversed(cfg.shares) for k in cfg.seeds for m in cfg.models]
    LOG.info("Starting %d runs in parallel.", len(jobs))
    start = time.perf_counter()
    results = Parallel(n_jobs=cfg.n_jobs, verbose=0)(
        delayed(run_one)(m, s, k, X, y, groups, cfg) for m, s, k in jobs
    )
    LOG.info("All runs finished in %.1f minutes.", (time.perf_counter() - start) / 60)
    seen: Counter[str] = Counter()
    for res in results:

        r = res.row
        LOG.info("%-13s share=%.2f seed=%d  CV log-loss raw %.4f, calibrated %.4f -> %s",
                 r["model"], r["train_share"], r["seed"], r["cv_log_loss_uncalibrated"],
                 r["cv_log_loss_calibrated"],
                 "calibrated" if r["calibrated"] else "left uncalibrated")
        seen.update(res.warnings)
    for message, count in seen.most_common():
        LOG.warning("Raised %d times during fitting: %s", count, message)
    return results


def new_grid(rows: int, cols: int, height: float, cfg: Config,
             **kwargs: Any) -> tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(rows, cols, figsize=(cfg.width_in, height), layout="constrained",
                             squeeze=False, **kwargs)
    return fig, axes



def save(fig: plt.Figure, name: str, cfg: Config) -> None:
    fig.savefig(cfg.results_dir / name, dpi=cfg.dpi)
    plt.close(fig)
    LOG.info("Saved %s", cfg.results_dir / name)


def pooled(results: list[RunResult], name: str, share: float) -> list[RunResult]:
    return [r for r in results if r.row["model"] == name and r.row["train_share"] == share]


def plot_confusions(results: list[RunResult], cfg: Config) -> None:
    file, height = cfg.fig_confusions
    fig, axes = new_grid(2, len(cfg.shares), height, cfg)
    for i, name in enumerate(cfg.models):

        for j, share in enumerate(cfg.shares):
            rows = [r.row for r in pooled(results, name, share)]
            m = np.array([[sum(r[k] for r in rows) for k in pair]
                          for pair in (("tn", "fp"), ("fn", "tp"))])
            pct = m / m.sum(axis=1, keepdims=True)
            text = np.array([[f"{c}\n{q:.0%}" for c, q in zip(cr, qr)]
                             for cr, qr in zip(m, pct)])
            ax = axes[i, j]
            sns.heatmap(pct, ax=ax, annot=text, fmt="", cmap="Blues", vmin=0, vmax=1,
                        cbar=False, xticklabels=["No", "Refer"], yticklabels=["Healthy", "Diab."])
            ax.set_title(f"{name}\ntrain {share:.0%}")
            ax.tick_params(labelsize=cfg.font_size - 1)
    fig.suptitle("Test decisions summed over seeds (row percentages)")
    save(fig, file, cfg)



def plot_decision_curves(results: list[RunResult], cfg: Config) -> None:
    file, height = cfg.fig_decision
    low, high, points = cfg.decision_thresholds
    grid = np.linspace(low, high, points)
    fig, axes = new_grid(2, 2, height, cfg, sharex=True, sharey=True)
    for ax, share in zip(axes.flat, cfg.shares):
        for name, colour in zip(cfg.models, cfg.colours):
            runs = pooled(results, name, share)
            curve = np.mean([[net_benefit(r.y_test, r.p_test, t) for t in grid]
                             for r in runs], axis=0)
            ax.plot(grid, curve, color=colour, label=name)
        everyone = np.mean([[net_benefit(r.y_test, np.ones(len(r.y_test)), t) for t in grid]
                            for r in runs], axis=0)
        ax.plot(grid, everyone, color="grey", linestyle="--", label="Refer everyone")
        ax.axhline(0, color="black", linewidth=0.7, label="Refer nobody")
        ax.axvline(cfg.threshold, color="grey", linestyle=":", linewidth=0.8)

        ax.set(title=f"Training share {share:.0%}", ylim=cfg.decision_ylim)
    for ax in axes[-1]:
        ax.set_xlabel("Risk threshold")
    for ax in axes[:, 0]:
        ax.set_ylabel("Net benefit")
    axes[0, 0].legend(fontsize=cfg.font_size - 1.5)
    save(fig, file, cfg)


def plot_reliability(results: list[RunResult], cfg: Config) -> None:
    file, height = cfg.fig_reliability
    fig, axes = new_grid(2, 2, height, cfg, sharex=True, sharey=True)
    for ax, share in zip(axes.flat, cfg.shares):
        ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=0.8)
        ax.axvline(cfg.threshold, color="grey", linestyle=":", linewidth=0.8)
        for name, colour in zip(cfg.models, cfg.colours):

            runs = pooled(results, name, share)
            y = np.concatenate([r.y_test for r in runs])
            p = np.concatenate([r.p_test for r in runs])
            observed, predicted = calibration_curve(y, p, n_bins=cfg.reliability_bins,
                                                    strategy="quantile")
            ax.plot(predicted, observed, marker="o", markersize=3, color=colour, label=name)
        ax.set(title=f"Training share {share:.0%}", xlim=(0, 1), ylim=(0, 1))
    for ax in axes[-1]:
        ax.set_xlabel("Predicted risk")
    for ax in axes[:, 0]:
        ax.set_ylabel("Observed share with diabetes")
    axes[0, 0].legend(fontsize=cfg.font_size - 1)
    fig.suptitle("Reliability on test rows, pooled over seeds (dotted line: referral cut-off)")
    save(fig, file, cfg)



def forest_curve(params: dict[str, Any], X: pd.DataFrame, y: np.ndarray, folds: Folds,
                 cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train, val = [], []
    for fit_idx, val_idx in folds:
        pipe = make_forest(cfg, cfg.reference_seed)
        imputer, forest = pipe["impute"], pipe["model"].set_params(warm_start=True, **params)
        A, B = imputer.fit_transform(X.iloc[fit_idx]), imputer.transform(X.iloc[val_idx])
        fold_train, fold_val = [], []
        for trees in cfg.rf_curve_trees:
            forest.set_params(n_estimators=trees).fit(A, y[fit_idx])
            fold_train.append(log_loss(y[fit_idx], np.clip(
                forest.predict_proba(A)[:, 1], cfg.clip, 1 - cfg.clip), labels=[0, 1]))
            fold_val.append(log_loss(y[val_idx], np.clip(
                forest.predict_proba(B)[:, 1], cfg.clip, 1 - cfg.clip), labels=[0, 1]))
        train.append(fold_train)
        val.append(fold_val)

    return np.array(cfg.rf_curve_trees), np.mean(train, axis=0), np.mean(val, axis=0)


def xgboost_curve(params: dict[str, Any], X: pd.DataFrame, y: np.ndarray, folds: Folds,
                  cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tree_params = {k: v for k, v in params.items() if k != "n_estimators"}
    history = xgb.cv(booster_params(tree_params, cfg.reference_seed), xgb.DMatrix(X, label=y),
                     folds=folds, num_boost_round=params["n_estimators"] + cfg.curve_extra_rounds)
    return (np.arange(1, len(history) + 1), history["train-logloss-mean"].to_numpy(),
            history["test-logloss-mean"].to_numpy())


def plot_learning_curves(refs: dict[str, RunResult], X: pd.DataFrame, y: np.ndarray,
                         folds: Folds, cfg: Config) -> None:
    file, height = cfg.fig_learning
    fig, axes = new_grid(1, 2, height, cfg)

    rf, boost = cfg.models
    curves = (
        (rf, "Trees", cfg.n_trees, forest_curve(refs[rf].params, X, y, folds, cfg)),
        (boost, "Boosting rounds", refs[boost].params["n_estimators"],
         xgboost_curve(refs[boost].params, X, y, folds, cfg)),
    )
    for ax, (name, unit, chosen, (x, train, val)) in zip(axes[0], curves):
        ax.plot(x, train, label="Training folds")
        ax.plot(x, val, label="Validation folds")
        ax.axvline(chosen, color="grey", linestyle=":", label=f"Used: {chosen}")
        ax.set(title=name, xlabel=unit, ylabel="Log-loss (uncalibrated)")
        ax.legend(fontsize=cfg.font_size - 1.5)
    save(fig, file, cfg)


def draw_metric(ax: plt.Axes, df: pd.DataFrame, metric: str, cfg: Config) -> None:

    for name, colour in zip(cfg.models, cfg.colours):
        stats = df[df["model"] == name].groupby("train_share")[metric].agg(["mean", "std"])
        ax.errorbar(100 * stats.index, stats["mean"], yerr=stats["std"], marker="o",
                    markersize=3, capsize=2, color=colour, label=name)
    title = metric.replace("_", " ")
    if metric == "cost_per_100":
        # The default policies cost far more, so drawing them would flatten both models.
        everyone = df["cost_per_100_refer_all"].mean()
        nobody = df["cost_per_100_refer_none"].mean()
        title += f"\n(off scale: refer everyone {everyone:.0f}, refer nobody {nobody:.0f})"
    elif metric == "net_benefit":
        base = df.groupby("train_share")["net_benefit_refer_all"].mean()
        ax.plot(100 * base.index, base, color="grey", linestyle="--", label="Refer everyone")
        ax.axhline(0, color="grey", linestyle=":", label="Refer nobody")
    ax.set_title(title)



def plot_metrics_by_share(df: pd.DataFrame, cfg: Config) -> None:
    file, height = cfg.fig_shares
    metrics = ("net_benefit", "cost_per_100", "sensitivity", "specificity",
               "mcc", "roc_auc", "log_loss", "brier")
    fig, axes = new_grid(4, 2, height, cfg, sharex=True)
    for ax, metric in zip(axes.flat, metrics):
        draw_metric(ax, df, metric, cfg)
    for ax in axes[-1]:
        ax.set_xlabel("Training share (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2,
               fontsize=cfg.font_size - 1)
    save(fig, file, cfg)



def plot_shap(model: xgb.XGBClassifier, X: pd.DataFrame, cfg: Config) -> None:
    # XGBoost computes exact TreeSHAP itself. shap is used only for the plot.
    file, height = cfg.fig_shap
    contributions = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    shap.summary_plot(contributions[:, :-1], X, show=False,
                      plot_size=(cfg.width_in, height), color_bar_label="Input value")
    fig = plt.gcf()
    fig.axes[0].set_xlabel("SHAP value (log-odds of diabetes, before calibration)",
                           fontsize=cfg.font_size)
    for ax in fig.axes:
        ax.tick_params(labelsize=cfg.font_size)
    fig.tight_layout()
    save(fig, file, cfg)


def plot_partial_dependence(model: Any, X: pd.DataFrame, cfg: Config) -> None:

    file, height = cfg.fig_pdp
    fig, axes = new_grid(2, 4, height, cfg, sharey=True)
    low, high = cfg.pdp_quantiles
    for ax, feature in zip(axes.flat, cfg.features):
        observed = X[feature].dropna()
        grid = np.unique(np.linspace(observed.quantile(low), observed.quantile(high),
                                     cfg.pdp_points))
        means = [risk(model, X.assign(**{feature: value}), cfg).mean() for value in grid]
        ax.plot(grid, means, color=cfg.colours[0])
        ax.axhline(cfg.threshold, color="grey", linestyle=":", linewidth=0.8)
        ax.set_title(feature.replace("_", " "))
        ax.tick_params(labelsize=cfg.font_size - 1)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean predicted risk")
    fig.suptitle("Random Forest partial dependence (dotted line: referral cut-off)")
    save(fig, file, cfg)



def make_figures(results: list[RunResult], df: pd.DataFrame, X: pd.DataFrame, y: np.ndarray,
                 groups: np.ndarray, cfg: Config) -> None:
    plt.rcParams.update({"font.size": cfg.font_size, "axes.titlesize": cfg.font_size})
    plot_confusions(results, cfg)
    plot_decision_curves(results, cfg)
    plot_reliability(results, cfg)
    plot_metrics_by_share(df, cfg)
    refs = {r.row["model"]: r for r in results if r.fitted is not None}
    train, test = split_indices(y, groups, cfg.reference_share, cfg.reference_seed)
    X_tr, y_tr = X.iloc[train], y[train]
    folds = make_folds(X_tr, y_tr, groups[train], cfg.folds, cfg.reference_seed)
    plot_learning_curves(refs, X_tr, y_tr, folds, cfg)
    rf, boost = cfg.models
    plot_partial_dependence(refs[rf].fitted[1], X_tr, cfg)

    plot_shap(refs[boost].fitted[0], X.iloc[test], cfg)


def report_shares(df: pd.DataFrame, cfg: Config) -> None:
    metrics = ["net_benefit", "net_benefit_refer_all", "cost_per_100", "sensitivity",
               "specificity", "mcc", "roc_auc", "log_loss", "brier"]
    summary = df.groupby(["model", "train_share"])[metrics].agg(["mean", "std"])
    summary.to_csv(cfg.results_dir / cfg.summary_file)
    for metric in metrics:
        LOG.info("Test %s, mean and SD over seeds:\n%s", metric,
                 summary[metric].round(3).to_string())
    low, high = min(cfg.shares), max(cfg.shares)
    LOG.info("What the training share changes (%.0f%% -> %.0f%%):", 100 * low, 100 * high)
    for name in cfg.models:
        for metric in ("roc_auc", "log_loss", "cost_per_100"):
            a, b = summary.loc[(name, low), metric], summary.loc[(name, high), metric]

            larger = abs(b["mean"] - a["mean"]) > max(a["std"], b["std"])
            LOG.info("  %-13s %-12s %.3f (SD %.3f) -> %.3f (SD %.3f): change is %s the seed SD",
                     name, metric, a["mean"], a["std"], b["mean"], b["std"],
                     "larger than" if larger else "within")
    sizes = df.groupby("train_share")[["n_train", "n_test"]].mean().round().astype(int)
    LOG.info("A higher share also shrinks the test set, so its estimates get noisier:\n%s",
             sizes.to_string())


def choose(df: pd.DataFrame, cfg: Config) -> tuple[str, list[str]]:
    """Choose by the quantity the decision is about, measured on training rows."""
    nb = df.pivot(index=["train_share", "seed"], columns="model", values="cv_net_benefit")
    means = nb.mean()
    best = str(means.idxmax())
    other = next(m for m in cfg.models if m != best)
    lead = nb[best] - nb[other]

    everyone = df["cv_net_benefit_refer_all"].mean()
    lines = [
        f"Rule: highest mean cross-validated net benefit at {cfg.threshold:.3f}. "
        "Log-loss and test scores do not pick the model.",
        f"CV net benefit: {best} {means[best]:.4f}, {other} {means[other]:.4f}, "
        f"refer everyone {everyone:.4f}, refer nobody 0.",
        f"Paired lead of {best}: {lead.mean():+.4f} (SD {lead.std():.4f}); "
        f"ahead in {int((lead > 0).sum())} of {len(lead)} runs.",
        "The lead is within one SD of the paired differences: treat the models as close to tied."
        if lead.mean() <= lead.std() else
        "The lead is larger than one SD of the paired differences.",
    ]
    if means[best] <= max(everyone, 0):
        return "neither model (no gain over the default policies)", lines
    return best, lines



def report_verdict(df: pd.DataFrame, cfg: Config) -> None:
    fit = df.groupby(["model", "train_share"])[["cv_train_log_loss", "cv_val_log_loss"]].mean()
    fit["gap"] = fit["cv_val_log_loss"] - fit["cv_train_log_loss"]
    LOG.info("Over-fitting check, mean over seeds. Validation folds were also used for tuning, "
             "so validation log-loss is somewhat optimistic.\n%s", fit.round(3).to_string())
    cols = ["cv_train_log_loss", "cv_val_log_loss", "cv_net_benefit", "cv_net_benefit_refer_all",
            "net_benefit", "net_benefit_refer_all", "net_benefit_refer_none", "cost_per_100",
            "cost_per_100_refer_all", "cost_per_100_refer_none", "sensitivity", "specificity"]
    LOG.info("Mean over all shares and seeds (cv_ = training rows, the rest = test rows):\n%s",
             df.groupby("model")[cols].mean().T.round(3).to_string())
    for name in cfg.models:
        sub = df[df["model"] == name]
        LOG.info("%s: training log-loss %.3f, validation log-loss %.3f, test net benefit %.3f, "
                 "test cost per 100 patients %.1f", name, sub["cv_train_log_loss"].mean(),
                 sub["cv_val_log_loss"].mean(), sub["net_benefit"].mean(),

                 sub["cost_per_100"].mean())
    winner, lines = choose(df, cfg)
    for line in lines:
        LOG.info(line)
    LOG.info("MODEL I WOULD USE: %s, referring at predicted risk >= %.3f", winner, cfg.threshold)


def main(cfg: Config) -> None:
    start = time.perf_counter()
    setup_logging(cfg)
    LOG.info("Python %s | scikit-learn %s | xgboost %s | shap %s", sys.version.split()[0],
             sklearn.__version__, xgb.__version__, shap.__version__)
    X, y, groups = load_data(cfg)
    results = run_all(X, y, groups, cfg)
    df = pd.DataFrame([r.row for r in results]).sort_values(["model", "train_share", "seed"])
    df.to_csv(cfg.results_dir / cfg.metrics_file, index=False)

    make_figures(results, df, X, y, groups, cfg)
    report_shares(df, cfg)
    elapsed = time.perf_counter() - start
    level = logging.WARNING if elapsed > cfg.time_limit_s else logging.INFO
    LOG.log(level, "Run time: %.1f minutes (limit %.0f).", elapsed / 60, cfg.time_limit_s / 60)
    report_verdict(df, cfg)


if __name__ == "__main__":
    main(CFG)
