from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import xgboost as xgb

from xgboost import XGBClassifier

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, MissingIndicator
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    cross_val_score,
)
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    confusion_matrix,
    log_loss,
    brier_score_loss,
    roc_auc_score,
    matthews_corrcoef,
    recall_score,
)
from sklearn.inspection import PartialDependenceDisplay


@dataclass(frozen=True)
class Settings:
    input_file: Path = Path("results/clean.csv")
    output_dir: Path = Path("results")
    target: str = "Outcome / Target"

    features: tuple[str, ...] = (
        "Pregnancies",
        "glucose_level (mg/dL)",
        "Blood Pressure",
        "SKIN_THICKNESS",
        "Insulin (mu U/ml)",
        "BMI",
        "Diabetes_Pedigree_Func",
        "Age",
    )

    training_shares: tuple[float, ...] = (0.45, 0.62, 0.78, 0.88)
    seeds: tuple[int, ...] = (11, 22, 33, 44, 55)

    threshold: float = 1 / 6
    fn_cost: float = 5.0
    fp_cost: float = 1.0

    cv_folds: int = 3
    calibration_folds: int = 3

    # Smaller two-stage search grids to reduce total fitting time.
    rf_trees: int = 180
    rf_stage1_depths: tuple[Any, ...] = (None, 8)
    rf_stage1_leaves: tuple[int, ...] = (2, 5)
    rf_stage2_leaves: tuple[int, ...] = (2, 5)
    rf_stage2_splits: tuple[int, ...] = (2, 5)

    xgb_tuning_trees: int = 180
    xgb_max_trees: int = 300
    xgb_early_stopping_rounds: int = 25
    xgb_early_validation_fraction: float = 0.20
    xgb_stage1_depths: tuple[int, ...] = (2, 3)
    xgb_stage1_child_weights: tuple[int, ...] = (1, 5)
    xgb_stage2_learning_rates: tuple[float, ...] = (0.05, 0.10)
    xgb_stage2_lambdas: tuple[float, ...] = (1.0, 5.0)

    # Representative diagnostic plots.
    shap_sample: int = 120
    pdp_sample: int = 100
    pdp_grid_resolution: int = 15
    learning_curve_trees: int = 250
    reliability_bins: int = 8

    n_jobs: int = -1
    figure_dpi: int = 250
    probability_floor: float = 1e-7


CFG = Settings()


def setup_logging() -> None:
    CFG.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                CFG.output_dir / "model.log",
                encoding="utf-8",
            ),
        ],
        force=True,
    )
    warnings.filterwarnings("ignore", category=UserWarning)


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    if not CFG.input_file.exists():
        raise FileNotFoundError(CFG.input_file)

    data = pd.read_csv(CFG.input_file)
    required = list(CFG.features) + [CFG.target]
    absent = [column for column in required if column not in data]

    if absent:
        raise ValueError(f"Missing columns in clean.csv: {absent}")

    X = data[list(CFG.features)].apply(
        pd.to_numeric, errors="coerce"
    )
    y = pd.to_numeric(data[CFG.target], errors="coerce")
    valid = y.isin([0, 1])

    if (~valid).any():
        logging.warning(
            "%d rows excluded because the target is missing or invalid.",
            int((~valid).sum()),
        )

    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].astype(int).reset_index(drop=True)

    if y.nunique() != 2:
        raise ValueError("Both target classes must be present.")

    logging.info("Usable patients: %d", len(X))
    logging.info("Target counts:\n%s", y.value_counts().to_string())
    logging.info(
        "Missing input cells:\n%s",
        X.isna().sum().to_string(),
    )
    return X, y


def make_cv(seed: int) -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=CFG.cv_folds,
        shuffle=True,
        random_state=seed,
    )


def make_forest_pipeline(seed: int) -> Pipeline:
    preprocessing = FeatureUnion([
        (
            "imputed",
            IterativeImputer(
                max_iter=8,
                random_state=seed,
                skip_complete=True,
            ),
        ),
        (
            "missing_flags",
            MissingIndicator(
                features="all",
                error_on_new=False,
            ),
        ),
    ])

    forest = RandomForestClassifier(
        n_estimators=CFG.rf_trees,
        random_state=seed,
        n_jobs=CFG.n_jobs,
        max_features="sqrt",
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("forest", forest),
    ])


def tune_forest(
    X: pd.DataFrame,
    y: pd.Series,
    seed: int,
) -> tuple[Pipeline, float]:
    pipeline = make_forest_pipeline(seed)
    cv = make_cv(seed)

    # Stage 1: tree shape.
    first_grid = {
        "forest__max_depth": list(CFG.rf_stage1_depths),
        "forest__min_samples_leaf": list(CFG.rf_stage1_leaves),
    }

    first = GridSearchCV(
        pipeline,
        first_grid,
        scoring="neg_log_loss",
        cv=cv,
        n_jobs=CFG.n_jobs,
        refit=True,
    )
    first.fit(X, y)

    best_depth = first.best_params_["forest__max_depth"]
    logging.info(
        "RF stage 1 CV log-loss: %.5f",
        -first.best_score_,
    )

    # Stage 2: regularisation settings.
    second_grid = {
        "forest__max_depth": [best_depth],
        "forest__min_samples_leaf": list(CFG.rf_stage2_leaves),
        "forest__min_samples_split": list(CFG.rf_stage2_splits),
    }

    second = GridSearchCV(
        pipeline,
        second_grid,
        scoring="neg_log_loss",
        cv=cv,
        n_jobs=CFG.n_jobs,
        refit=True,
    )
    second.fit(X, y)

    logging.info(
        "RF stage 2 CV log-loss: %.5f",
        -second.best_score_,
    )
    return second.best_estimator_, -float(second.best_score_)


def xgb_parameters(
    seed: int,
    **kwargs: Any,
) -> dict[str, Any]:
    return {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "n_jobs": 1,
        "random_state": seed,
        "verbosity": 0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "gamma": 0.0,
        **kwargs,
    }


def determine_rounds(
    X: pd.DataFrame,
    y: pd.Series,
    seed: int,
    params: dict[str, Any],
) -> int:
    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X,
        y,
        test_size=CFG.xgb_early_validation_fraction,
        random_state=seed,
        stratify=y,
    )

    model = XGBClassifier(
        n_estimators=CFG.xgb_max_trees,
        early_stopping_rounds=CFG.xgb_early_stopping_rounds,
        **xgb_parameters(seed, **params),
    )

    model.fit(
        X_fit,
        y_fit,
        eval_set=[(X_valid, y_valid)],
        verbose=False,
    )

    rounds = int(model.best_iteration) + 1
    logging.info(
        "XGBoost early stopping selected %d boosting rounds.",
        rounds,
    )
    return rounds


def tune_xgboost(
    X: pd.DataFrame,
    y: pd.Series,
    seed: int,
) -> tuple[XGBClassifier, float, int]:
    cv = make_cv(seed)

    base = XGBClassifier(
        n_estimators=CFG.xgb_tuning_trees,
        learning_rate=0.08,
        **xgb_parameters(seed),
    )

    # Stage 1: tree shape.
    first_grid = {
        "max_depth": list(CFG.xgb_stage1_depths),
        "min_child_weight": list(CFG.xgb_stage1_child_weights),
    }

    first = GridSearchCV(
        base,
        first_grid,
        scoring="neg_log_loss",
        cv=cv,
        n_jobs=1,
        refit=True,
    )
    first.fit(X, y)

    logging.info(
        "XGB stage 1 CV log-loss: %.5f",
        -first.best_score_,
    )

    # Stage 2: learning rate and regularisation.
    second_grid = {
        "max_depth": [first.best_params_["max_depth"]],
        "min_child_weight": [
            first.best_params_["min_child_weight"]
        ],
        "learning_rate": list(CFG.xgb_stage2_learning_rates),
        "reg_lambda": list(CFG.xgb_stage2_lambdas),
    }

    second = GridSearchCV(
        base,
        second_grid,
        scoring="neg_log_loss",
        cv=cv,
        n_jobs=1,
        refit=True,
    )
    second.fit(X, y)

    logging.info(
        "XGB stage 2 CV log-loss: %.5f",
        -second.best_score_,
    )

    params = second.best_params_.copy()
    rounds = determine_rounds(X, y, seed, params)

    final = XGBClassifier(
        n_estimators=rounds,
        **xgb_parameters(seed, **params),
    )
    final.fit(X, y)

    return final, -float(second.best_score_), rounds


def choose_calibration(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    seed: int,
) -> tuple[Any, bool, float, float]:
    cv = make_cv(seed)

    raw_loss = -float(np.mean(cross_val_score(
        model,
        X,
        y,
        scoring="neg_log_loss",
        cv=cv,
        n_jobs=1,
    )))

    calibrated = CalibratedClassifierCV(
        estimator=model,
        method="sigmoid",
        cv=StratifiedKFold(
            n_splits=CFG.calibration_folds,
            shuffle=True,
            random_state=seed + 100,
        ),
        ensemble=True,
        n_jobs=1,
    )

    calibrated_loss = -float(np.mean(cross_val_score(
        calibrated,
        X,
        y,
        scoring="neg_log_loss",
        cv=cv,
        n_jobs=1,
    )))

    if calibrated_loss < raw_loss:
        logging.info(
            "Calibration selected: calibrated CV loss %.5f "
            "is below raw CV loss %.5f.",
            calibrated_loss,
            raw_loss,
        )
        calibrated.fit(X, y)
        return calibrated, True, raw_loss, calibrated_loss

    logging.info(
        "Calibration rejected: raw CV loss %.5f "
        "is no worse than calibrated CV loss %.5f.",
        raw_loss,
        calibrated_loss,
    )
    model.fit(X, y)
    return model, False, raw_loss, calibrated_loss


def calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    probabilities = np.clip(
        probabilities,
        CFG.probability_floor,
        1 - CFG.probability_floor,
    )
    predicted = (probabilities >= CFG.threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predicted,
        labels=[0, 1],
    ).ravel()

    n = len(y_true)
    prevalence = float(np.mean(y_true))
    odds = CFG.threshold / (1 - CFG.threshold)

    net_benefit = tp / n - fp / n * odds
    everyone = prevalence - (1 - prevalence) * odds
    total_cost = CFG.fn_cost * fn + CFG.fp_cost * fp

    return {
        "threshold": CFG.threshold,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "net_benefit": float(net_benefit),
        "net_benefit_everyone": float(everyone),
        "net_benefit_nobody": 0.0,
        "cost_per_100": float(100 * total_cost / n),
        "sensitivity": float(
            recall_score(y_true, predicted, zero_division=0)
        ),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "matthews_corrcoef": float(
            matthews_corrcoef(y_true, predicted)
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "log_loss": float(
            log_loss(y_true, probabilities, labels=[0, 1])
        ),
        "brier_score": float(
            brier_score_loss(y_true, probabilities)
        ),
    }


def run_experiment(
    X: pd.DataFrame,
    y: pd.Series,
    share: float,
    seed: int,
    name: str,
) -> tuple[
    dict[str, Any],
    Any,
    Any,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    np.ndarray,
]:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=share,
        random_state=seed,
        stratify=y,
    )

    logging.info(
        "%s | train share %.0f%% | seed %d | train=%d | test=%d",
        name,
        share * 100,
        seed,
        len(X_train),
        len(X_test),
    )

    if name == "Random Forest":
        base_model, tuning_loss = tune_forest(
            X_train, y_train, seed
        )
        rounds = CFG.rf_trees
    else:
        base_model, tuning_loss, rounds = tune_xgboost(
            X_train, y_train, seed
        )

    selected, calibrated, raw_cv, calibrated_cv = choose_calibration(
        base_model,
        X_train,
        y_train,
        seed,
    )

    train_prob = selected.predict_proba(X_train)[:, 1]
    test_prob = selected.predict_proba(X_test)[:, 1]

    metrics = calculate_metrics(
        y_test.to_numpy(),
        test_prob,
    )

    train_loss = float(log_loss(
        y_train,
        np.clip(
            train_prob,
            CFG.probability_floor,
            1 - CFG.probability_floor,
        ),
        labels=[0, 1],
    ))

    record = {
        "model": name,
        "training_share": share,
        "seed": seed,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "tuning_cv_log_loss": tuning_loss,
        "raw_cv_log_loss": raw_cv,
        "calibrated_cv_log_loss": calibrated_cv,
        "calibration_used": calibrated,
        "boosting_rounds": rounds,
        "train_log_loss": train_loss,
        "validation_log_loss": metrics["log_loss"],
        **metrics,
    }

    return (
        record,
        selected,
        base_model,
        X_train,
        y_train,
        y_test,
        test_prob,
    )


def save_plot(fig: plt.Figure, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(
        CFG.output_dir / filename,
        dpi=CFG.figure_dpi,
        bbox_inches="tight",
    )
    plt.close(fig)
    logging.info("Saved %s", filename)


def plot_confusion_matrices(
    predictions: list[dict[str, Any]],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, name in zip(
        axes,
        ("Random Forest", "XGBoost"),
    ):
        relevant = [
            item for item in predictions if item["model"] == name
        ]
        actual = np.concatenate([
            item["y_true"] for item in relevant
        ])
        predicted = np.concatenate([
            item["y_pred"] for item in relevant
        ])

        matrix = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1],
        )

        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["No diabetes", "Diabetes"],
            yticklabels=["No diabetes", "Diabetes"],
            ax=ax,
        )
        ax.set(
            title=name,
            xlabel="Predicted",
            ylabel="Actual",
        )

    save_plot(fig, "05_confusion_matrices.png")


def decision_curve_values(
    y: np.ndarray,
    probabilities: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    values: list[float] = []

    for threshold in thresholds:
        predicted = probabilities >= threshold
        tn, fp, fn, tp = confusion_matrix(
            y,
            predicted,
            labels=[0, 1],
        ).ravel()

        odds = threshold / (1 - threshold)
        values.append(tp / len(y) - fp / len(y) * odds)

    return np.asarray(values)


def plot_decision_curves(
    predictions: list[dict[str, Any]],
) -> None:
    thresholds = np.linspace(0.02, 0.60, 50)
    fig, ax = plt.subplots(figsize=(9, 6))

    all_actual: list[np.ndarray] = []

    for name in ("Random Forest", "XGBoost"):
        relevant = [
            item for item in predictions if item["model"] == name
        ]
        actual = np.concatenate([
            item["y_true"] for item in relevant
        ])
        probabilities = np.concatenate([
            item["probabilities"] for item in relevant
        ])
        all_actual.append(actual)

        curve = decision_curve_values(
            actual,
            probabilities,
            thresholds,
        )
        ax.plot(thresholds, curve, label=name)

    prevalence = float(np.mean(np.concatenate(all_actual)))
    everyone = (
        prevalence
        - (1 - prevalence) * thresholds / (1 - thresholds)
    )

    ax.plot(
        thresholds,
        everyone,
        linestyle="--",
        label="Refer everyone",
    )
    ax.axhline(
        0,
        linestyle=":",
        color="black",
        label="Refer nobody",
    )
    ax.axvline(
        CFG.threshold,
        linestyle="--",
        color="grey",
        label="Referral threshold (1/6)",
    )

    ax.set(
        title="Decision curve analysis",
        xlabel="Referral threshold",
        ylabel="Net benefit",
    )
    ax.legend()
    save_plot(fig, "06_decision_curves.png")


def plot_metrics_by_share(metrics: pd.DataFrame) -> None:
    names = (
        "net_benefit",
        "cost_per_100",
        "sensitivity",
        "specificity",
        "matthews_corrcoef",
        "roc_auc",
        "log_loss",
        "brier_score",
    )

    fig, axes = plt.subplots(4, 2, figsize=(12, 14))

    for ax, metric in zip(axes.flat, names):
        sns.lineplot(
            data=metrics,
            x="training_share",
            y=metric,
            hue="model",
            marker="o",
            errorbar="sd",
            ax=ax,
        )
        ax.set_title(metric.replace("_", " ").title())
        ax.set_xlabel("Training share")

    save_plot(fig, "08_metrics_by_training_share.png")


def plot_reliability(
    y: np.ndarray,
    probabilities: np.ndarray,
    name: str,
) -> None:
    observed, predicted = calibration_curve(
        y,
        probabilities,
        n_bins=CFG.reliability_bins,
        strategy="quantile",
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(
        predicted,
        observed,
        marker="o",
        label=name,
    )
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Ideal",
    )

    ax.set(
        title=f"Reliability plot: {name}",
        xlabel="Mean predicted probability",
        ylabel="Observed diabetes frequency",
    )
    ax.legend()

    filename = (
        "09_reliability_"
        + name.lower().replace(" ", "_")
        + ".png"
    )
    save_plot(fig, filename)


def plot_xgb_learning_curve(
    X: pd.DataFrame,
    y: pd.Series,
    seed: int,
    params: dict[str, Any],
) -> None:
    """Plot training and validation log-loss by boosting round."""
    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X,
        y,
        test_size=CFG.xgb_early_validation_fraction,
        random_state=seed,
        stratify=y,
    )

    model = XGBClassifier(
        n_estimators=CFG.learning_curve_trees,
        **xgb_parameters(seed, **params),
    )

    model.fit(
        X_fit,
        y_fit,
        eval_set=[
            (X_fit, y_fit),
            (X_valid, y_valid),
        ],
        verbose=False,
    )

    history = model.evals_result()
    train_loss = history["validation_0"]["logloss"]
    valid_loss = history["validation_1"]["logloss"]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(train_loss, label="Training")
    ax.plot(valid_loss, label="Validation")

    ax.set(
        title="XGBoost log-loss by boosting round",
        xlabel="Boosting round",
        ylabel="Log-loss",
    )
    ax.legend()
    save_plot(fig, "07_xgb_learning_curve.png")


def plot_shap_native(
    model: XGBClassifier,
    X: pd.DataFrame,
    seed: int,
) -> None:
    """
    Use XGBoost's native pred_contribs rather than TreeExplainer.

    This avoids the SHAP TreeExplainer base_score parsing issue with
    some XGBoost 3.x model representations.
    """
    sample = X.sample(
        n=min(CFG.shap_sample, len(X)),
        random_state=seed,
    )

    booster = model.get_booster()
    matrix = xgb.DMatrix(
        sample,
        feature_names=list(sample.columns),
    )

    contributions = booster.predict(
        matrix,
        pred_contribs=True,
    )

    # The final column is the bias/base-value contribution.
    feature_contributions = contributions[:, :-1]

    if feature_contributions.shape[1] != sample.shape[1]:
        raise ValueError(
            "SHAP contribution count does not match feature count."
        )

    shap.summary_plot(
        feature_contributions,
        sample,
        show=False,
        plot_size=(10, 7),
    )

    plt.tight_layout()
    plt.savefig(
        CFG.output_dir / "10_xgb_shap_summary.png",
        dpi=CFG.figure_dpi,
        bbox_inches="tight",
    )
    plt.close("all")

    logging.info(
        "Saved XGBoost native feature-contribution summary."
    )


def plot_forest_pdp(
    model: Any,
    X: pd.DataFrame,
    seed: int,
) -> None:
    sample = X.sample(
        n=min(CFG.pdp_sample, len(X)),
        random_state=seed,
    )

    features = [
        "glucose_level (mg/dL)",
        "BMI",
        "Age",
        "Diabetes_Pedigree_Func",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    for ax, feature in zip(axes.flat, features):
        PartialDependenceDisplay.from_estimator(
            model,
            sample,
            [feature],
            response_method="predict_proba",
            kind="average",
            grid_resolution=CFG.pdp_grid_resolution,
            ax=ax,
        )
        ax.set_title(f"Forest partial dependence: {feature}")

    save_plot(fig, "11_forest_partial_dependence.png")


def summarise_metrics(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    columns = [
        "net_benefit",
        "net_benefit_everyone",
        "net_benefit_nobody",
        "cost_per_100",
        "sensitivity",
        "specificity",
        "matthews_corrcoef",
        "roc_auc",
        "log_loss",
        "brier_score",
        "train_log_loss",
        "validation_log_loss",
    ]

    summary = metrics.groupby(
        ["model", "training_share"]
    )[columns].agg(["mean", "std"])

    summary.to_csv(CFG.output_dir / "metrics_summary.csv")
    return summary


def report_final_model(metrics: pd.DataFrame) -> None:
    overall = metrics.groupby("model").agg(
        mean_cost=("cost_per_100", "mean"),
        sd_cost=("cost_per_100", "std"),
        mean_net_benefit=("net_benefit", "mean"),
        mean_sensitivity=("sensitivity", "mean"),
        mean_specificity=("specificity", "mean"),
        mean_log_loss=("log_loss", "mean"),
        mean_brier=("brier_score", "mean"),
        mean_train_loss=("train_log_loss", "mean"),
        mean_validation_loss=("validation_log_loss", "mean"),
    )

    logging.info(
        "Overall model comparison:\n%s",
        overall.to_string(),
    )

    # The decision is based on the specified clinical cost, with
    # test log-loss used as the tie-breaker.
    ranked = overall.sort_values(
        ["mean_cost", "mean_log_loss"],
        ascending=True,
    )
    winner = ranked.index[0]
    chosen = ranked.iloc[0]

    logging.info("=" * 65)
    logging.info("FINAL MODEL RECOMMENDATION")
    logging.info(
        "Selected by mean cost per 100, then test log-loss: %s",
        winner,
    )
    logging.info(
        "Mean cost per 100: %.3f (SD %.3f)",
        chosen["mean_cost"],
        chosen["sd_cost"],
    )
    logging.info(
        "Mean net benefit: %.5f",
        chosen["mean_net_benefit"],
    )
    logging.info(
        "Mean sensitivity: %.4f",
        chosen["mean_sensitivity"],
    )
    logging.info(
        "Mean specificity: %.4f",
        chosen["mean_specificity"],
    )
    logging.info(
        "Mean test log-loss: %.5f",
        chosen["mean_log_loss"],
    )
    logging.info(
        "Mean Brier score: %.5f",
        chosen["mean_brier"],
    )
    logging.info(
        "Mean training log-loss: %.5f",
        chosen["mean_train_loss"],
    )
    logging.info(
        "Mean validation/test log-loss: %.5f",
        chosen["mean_validation_loss"],
    )
    logging.info("=" * 65)


def get_xgb_learning_parameters(
    model: XGBClassifier,
) -> dict[str, Any]:
    params = model.get_params()
    keys = (
        "max_depth",
        "min_child_weight",
        "learning_rate",
        "reg_lambda",
        "reg_alpha",
        "gamma",
        "subsample",
        "colsample_bytree",
    )
    return {
        key: params[key]
        for key in keys
        if params.get(key) is not None
    }


def make_prediction_archive(
    name: str,
    y_test: pd.Series,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    return {
        "model": name,
        "y_true": y_test.to_numpy(),
        "y_pred": (
            probabilities >= CFG.threshold
        ).astype(int),
        "probabilities": probabilities,
    }


def run_all_experiments(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[
    pd.DataFrame,
    list[dict[str, Any]],
    dict[tuple[float, int, str], tuple[Any, Any, pd.DataFrame]],
]:
    records: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    saved: dict[
        tuple[float, int, str],
        tuple[Any, Any, pd.DataFrame],
    ] = {}

    total = (
        len(CFG.training_shares)
        * len(CFG.seeds)
        * 2
    )
    run_number = 0

    for share in CFG.training_shares:
        for seed in CFG.seeds:
            for name in ("Random Forest", "XGBoost"):
                run_number += 1
                logging.info(
                    "Starting experiment %d/%d.",
                    run_number,
                    total,
                )

                (
                    record,
                    selected,
                    base_model,
                    X_train,
                    y_train,
                    y_test,
                    probabilities,
                ) = run_experiment(
                    X,
                    y,
                    share,
                    seed,
                    name,
                )

                records.append(record)
                predictions.append(
                    make_prediction_archive(
                        name,
                        y_test,
                        probabilities,
                    )
                )
                saved[(share, seed, name)] = (
                    selected,
                    base_model,
                    X_train,
                )

                logging.info(
                    "%s | share %.2f | seed %d | cost %.3f | "
                    "sensitivity %.3f | specificity %.3f | "
                    "test log-loss %.5f",
                    name,
                    share,
                    seed,
                    record["cost_per_100"],
                    record["sensitivity"],
                    record["specificity"],
                    record["log_loss"],
                )

    return pd.DataFrame(records), predictions, saved


def create_diagnostic_figures(
    saved: dict[
        tuple[float, int, str],
        tuple[Any, Any, pd.DataFrame],
    ],
    X: pd.DataFrame,
    y: pd.Series,
) -> None:
    """Run representative diagnostics independently."""
    share = 0.88
    seed = CFG.seeds[0]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=share,
        random_state=seed,
        stratify=y,
    )

    forest, _, forest_train = saved[
        (share, seed, "Random Forest")
    ]
    xgb_selected, xgb_base, xgb_train = saved[
        (share, seed, "XGBoost")
    ]

    # Save reliability plots independently.
    for name, model in (
        ("Random Forest", forest),
        ("XGBoost", xgb_selected),
    ):
        try:
            probabilities = model.predict_proba(X_test)[:, 1]
            plot_reliability(
                y_test.to_numpy(),
                probabilities,
                name,
            )
        except Exception:
            logging.exception(
                "Could not create reliability plot for %s.",
                name,
            )

    # Save forest PDP before other potentially failing diagnostics.
    try:
        plot_forest_pdp(
            forest,
            forest_train,
            seed,
        )
    except Exception:
        logging.exception(
            "Forest partial-dependence plot could not be created."
        )

    # Learning curve before SHAP, so a SHAP problem cannot prevent it.
    try:
        if isinstance(xgb_base, XGBClassifier):
            plot_xgb_learning_curve(
                xgb_train,
                y_train,
                seed,
                get_xgb_learning_parameters(xgb_base),
            )
        else:
            logging.warning(
                "XGBoost learning curve skipped: fitted base model "
                "is not an XGBClassifier."
            )
    except Exception:
        logging.exception(
            "XGBoost learning curve could not be created."
        )

    # Native XGBoost contributions avoid TreeExplainer's base_score
    # parsing failure with XGBoost 3.x.
    try:
        if isinstance(xgb_base, XGBClassifier):
            plot_shap_native(
                xgb_base,
                xgb_train,
                seed,
            )
        else:
            logging.warning(
                "SHAP summary skipped: fitted base model "
                "is not an XGBClassifier."
            )
    except Exception:
        logging.exception(
            "XGBoost SHAP summary could not be created."
        )


def main() -> None:
    setup_logging()
    logging.info("Starting Random Forest vs XGBoost.")
    logging.info(
        "Referral threshold: %.6f",
        CFG.threshold,
    )
    logging.info(
        "False-negative cost %.1f; false-positive cost %.1f.",
        CFG.fn_cost,
        CFG.fp_cost,
    )

    X, y = load_data()

    metrics, predictions, saved = run_all_experiments(X, y)

    metrics.to_csv(
        CFG.output_dir / "metrics.csv",
        index=False,
    )
    logging.info(
        "Saved %d experiment rows to metrics.csv.",
        len(metrics),
    )

    summary = summarise_metrics(metrics)
    logging.info(
        "Mean and standard deviation by share:\n%s",
        summary.to_string(),
    )

    # Core evaluation figures.
    try:
        plot_confusion_matrices(predictions)
    except Exception:
        logging.exception("Confusion matrices could not be created.")

    try:
        plot_decision_curves(predictions)
    except Exception:
        logging.exception("Decision curves could not be created.")

    try:
        plot_metrics_by_share(metrics)
    except Exception:
        logging.exception("Metrics-by-share plot could not be created.")

    # Representative diagnostic figures.
    create_diagnostic_figures(saved, X, y)

    report_final_model(metrics)

    logging.info(
        "Training share controls how many patients are available "
        "for preprocessing, tuning and fitting. Larger shares leave "
        "fewer patients for held-out validation/test assessment."
    )
    logging.info(
        "Repeated held-out predictions are pooled for confusion "
        "matrices and decision curves. A patient may appear in "
        "more than one test split."
    )
    logging.info("Model comparison completed.")


if __name__ == "__main__":
    main()
