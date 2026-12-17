from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from openpyxl import load_workbook


@dataclass(frozen=True)
class Settings:
    input_file: Path = Path("MLNN_assignment_data_2026A.xlsx")
    sheet_name: str = "Data"
    header_row: int = 2
    expected_rows: int = 776
    output_dir: Path = Path("results")
    columns: tuple[str, ...] = (
        "Pregnancies", "glucose_level (mg/dL)", "Blood Pressure",
        "SKIN_THICKNESS", "Insulin (mu U/ml)", "BMI",
        "Diabetes_Pedigree_Func", "Age", "Outcome / Target",
    )
    features: tuple[str, ...] = (
        "Pregnancies", "glucose_level (mg/dL)", "Blood Pressure",
        "SKIN_THICKNESS", "Insulin (mu U/ml)", "BMI",
        "Diabetes_Pedigree_Func", "Age",
    )
    ranges: tuple[tuple[float, float], ...] = (
        (0, 17), (0, 199), (0, 122), (0, 99),
        (0, 846), (0, 67.1), (0.078, 2.42), (1, 120),
    )
    zero_missing: tuple[str, ...] = (
        "glucose_level (mg/dL)", "Blood Pressure",
        "SKIN_THICKNESS", "Insulin (mu U/ml)", "BMI",
    )
    expected_numeric: tuple[int, ...] = (
        708, 676, 679, 776, 713, 670, 657, 776, 450,
    )
    figure_dpi: int = 300


CFG = Settings()
MISSING = {"", "?", "n/a", "na", "missing", "null", "none"}


def setup_logging() -> None:
    CFG.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                CFG.output_dir / "exploration.log", encoding="utf-8"
            ),
        ],
        force=True,
    )


def read_workbook() -> tuple[list[str], list[list[Any]]]:
    """Read raw cell values; avoid pandas type inference."""
    if not CFG.input_file.exists():
        raise FileNotFoundError(CFG.input_file)
    from openpyxl import load_workbook

    book = load_workbook(
        CFG.input_file, data_only=False, read_only=True
    )
    try:
        if CFG.sheet_name not in book.sheetnames:
            raise ValueError(f"Missing worksheet: {CFG.sheet_name}")
        sheet = book[CFG.sheet_name]
        raw_headers = [
            sheet.cell(CFG.header_row, i).value
            for i in range(1, len(CFG.columns) + 1)
        ]
        headers = [
            str(value).strip() if value is not None else ""
            for value in raw_headers
        ]
        if tuple(headers) != CFG.columns:
            logging.warning(
                "Header mismatch. Expected %s; observed %s",
                CFG.columns, headers,
            )
        rows = [
            list(row)
            for row in sheet.iter_rows(
                min_row=CFG.header_row + 1,
                max_col=len(CFG.columns),
                values_only=True,
            )
            if any(value is not None for value in row)
        ]
    finally:
        book.close()

    if len(rows) != CFG.expected_rows:
        logging.warning(
            "Expected %d patient rows, read %d",
            CFG.expected_rows, len(rows),
        )
    logging.info("Raw patient rows read: %d", len(rows))
    return headers, rows


def missing_token(value: Any) -> bool:
    return value is None or (
        isinstance(value, str) and value.strip().lower() in MISSING
    )


def parse_number(value: Any) -> tuple[float | None, str]:
    if missing_token(value):
        return None, "missing_token"
    if isinstance(value, bool):
        return None, "invalid_format"
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip().strip("\"'")
        if text.lower() == "zero":
            return 0.0, "converted"
        text = re.sub(
            r"\s*(mg/dL|mmHg|kg/m2|kg/m²)\s*$",
            "", text, flags=re.IGNORECASE,
        )
        if re.fullmatch(r"[+-]?\d+,\d+", text):
            text = text.replace(",", ".")
        try:
            number = float(text)
        except ValueError:
            return None, "invalid_format"
    else:
        return None, "invalid_format"
    if not math.isfinite(number):
        return None, "invalid_format"
    return number, "original_numeric" if isinstance(
        value, (int, float)
    ) else "converted"


def parse_target(value: Any) -> tuple[float | None, str]:
    if missing_token(value):
        return None, "missing_token"
    if isinstance(value, bool):
        return float(value), "converted"
    if isinstance(value, (int, float)) and value in (0, 1):
        return float(value), "original_numeric"
    if isinstance(value, str):
        text = value.strip().strip("\"'").lower()
        if text in {"1", "true", "yes", "pos", "positive"}:
            return 1.0, "converted"
        if text in {"0", "false", "no", "neg", "negative"}:
            return 0.0, "converted"
    return None, "invalid_format"


def clean_input_column(
    values: list[Any], column: str, bounds: tuple[float, float]
) -> tuple[list[float | None], dict[str, int]]:
    """Each raw cell is assigned exactly one primary disposition."""
    low, high = bounds
    result: list[float | None] = []
    stats = {
        "original_numeric": 0, "converted": 0, "set_missing": 0,
        "missing_token": 0, "invalid_format": 0,
        "out_of_range": 0, "zero_missing": 0,
    }
    for raw in values:
        number, kind = parse_number(raw)
        if kind == "missing_token":
            stats["missing_token"] += 1
        elif kind == "invalid_format":
            stats["invalid_format"] += 1
        else:
            stats[kind] += 1

        reason = kind
        if number is not None and not low <= number <= high:
            number, reason = None, "out_of_range"
            stats["out_of_range"] += 1
        elif number == 0 and column in CFG.zero_missing:
            number, reason = None, "zero_missing"
            stats["zero_missing"] += 1

        if number is None:
            stats["set_missing"] += 1
            if reason in {"out_of_range", "zero_missing"}:
                logging.warning(
                    "%s: %r set to missing (%s)", column, raw, reason
                )
        result.append(number)

    assert len(result) == len(values)
    assert stats["set_missing"] == (
        stats["missing_token"] + stats["invalid_format"]
        + stats["out_of_range"] + stats["zero_missing"]
    )
    return result, stats


def clean_target_column(
    values: list[Any],
) -> tuple[list[float | None], dict[str, int]]:
    result: list[float | None] = []
    stats = {
        "original_numeric": 0, "converted": 0, "set_missing": 0,
        "missing_token": 0, "invalid_format": 0,
        "out_of_range": 0, "zero_missing": 0,
    }
    for raw in values:
        number, kind = parse_target(raw)
        if kind in {"original_numeric", "converted"}:
            stats[kind] += 1
        else:
            stats[kind] += 1
            stats["set_missing"] += 1
        result.append(number)
    return result, stats


def warn_about_source_counts(
    raw_columns: list[list[Any]],
) -> None:
    """Compare raw Excel cell types with the brief's stated counts."""
    for name, values, expected in zip(
        CFG.columns, raw_columns, CFG.expected_numeric
    ):
        actual = sum(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in values
        )
        if actual != expected:
            logging.warning(
                "%s: brief reports %d numeric cells; raw workbook has %d",
                name, expected, actual,
            )
    if len(raw_columns) != len(CFG.columns):
        logging.warning("Unexpected number of source columns.")


def build_clean_data(
    headers: list[str], rows: list[list[Any]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(headers) != len(CFG.columns):
        raise ValueError("Workbook does not contain the expected columns.")
    if any(len(row) != len(CFG.columns) for row in rows):
        raise ValueError("At least one workbook row has an unexpected width.")

    raw = pd.DataFrame(rows, columns=headers)
    if tuple(raw.columns) != CFG.columns:
        logging.warning("Using expected column order after header validation.")
        raw.columns = CFG.columns

    raw_columns = [raw[column].tolist() for column in CFG.columns]
    warn_about_source_counts(raw_columns)

    cleaned = pd.DataFrame(index=raw.index)
    log_rows: list[dict[str, Any]] = []
    for index, column in enumerate(CFG.features):
        values, stats = clean_input_column(
            raw[column].tolist(), column, CFG.ranges[index]
        )
        cleaned[column] = values
        low, high = CFG.ranges[index]
        zero_rule = (
            "zero is physiologically implausible and set to missing"
            if column in CFG.zero_missing else "zero retained if in range"
        )
        log_rows.append({
            "column": column, **stats,
            "missing_rule": (
                f"Missing tokens; invalid formats; outside [{low}, {high}]; "
                f"{zero_rule}"
            ),
        })

    target, target_stats = clean_target_column(
        raw[CFG.columns[-1]].tolist()
    )
    cleaned[CFG.columns[-1]] = target
    log_rows.append({
        "column": CFG.columns[-1], **target_stats,
        "missing_rule": (
            "Only 0/1, true/false, yes/no, pos/neg, "
            "positive/negative accepted"
        ),
    })
    return cleaned, pd.DataFrame(log_rows)


def report_duplicates(data: pd.DataFrame) -> None:
    count = int(data.duplicated(keep="first").sum())
    logging.info("Exact duplicate rows beyond first occurrence: %d", count)
    logging.info(
        "Retaining duplicates: identical measurements do not establish "
        "that records belong to the same patient."
    )


def validate_data(data: pd.DataFrame) -> None:
    logging.info("Clean data shape: %s", data.shape)
    logging.info("Missing values by column:\n%s", data.isna().sum())
    logging.info("Target counts:\n%s", data[CFG.columns[-1]].value_counts(
        dropna=False
    ))
    if data[CFG.columns[-1]].isna().any():
        logging.warning(
            "Rows with missing targets remain in clean.csv but cannot "
            "be used for supervised modelling."
        )


def save_figure(fig: plt.Figure, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(
        CFG.output_dir / filename, dpi=CFG.figure_dpi,
        bbox_inches="tight",
    )
    plt.close(fig)
    logging.info("Saved figure %s", filename)


def plot_class_balance(data: pd.DataFrame) -> None:
    counts = data[CFG.columns[-1]].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax)
    ax.set(title="Diabetes class balance", xlabel="Outcome (0 / 1)",
           ylabel="Patient count")
    for bars in ax.containers:
        ax.bar_label(bars)
    save_figure(fig, "01_class_balance.png")


def plot_boxplots(data: pd.DataFrame) -> None:
    long = data.melt(
        id_vars=[CFG.columns[-1]], value_vars=list(CFG.features),
        var_name="Feature", value_name="Value",
    ).dropna()
    long["Outcome"] = long[CFG.columns[-1]].map(
        {0: "No diabetes", 1: "Diabetes"}
    )
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, feature in zip(axes.flat, CFG.features):
        subset = long[long["Feature"] == feature]
        sns.boxplot(
            data=subset, x="Outcome", y="Value", ax=ax,
            showfliers=False,
        )
        ax.set_title(feature, fontsize=9)
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelrotation=15)
    save_figure(fig, "02_feature_boxplots.png")


def plot_missingness(data: pd.DataFrame) -> None:
    missing = data[list(CFG.features)].isna().astype(int)
    matrix = missing.T.dot(missing)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues", square=True, ax=ax,
        cbar_kws={"label": "Patients missing both inputs"},
    )
    ax.set_title("Co-occurrence of missing input values")
    ax.tick_params(axis="x", labelrotation=45)
    save_figure(fig, "03_missingness_matrix.png")


def plot_diabetes_bands(data: pd.DataFrame) -> None:
    features = (
        "glucose_level (mg/dL)", "BMI", "Age",
        "Diabetes_Pedigree_Func",
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, feature in zip(axes.flat, features):
        subset = data[[feature, CFG.columns[-1]]].dropna().copy()
        if subset.empty or subset[feature].nunique() < 2:
            logging.warning("Insufficient data to plot bands for %s", feature)
            ax.set_title(feature)
            continue
        subset["Band"] = pd.cut(
            subset[feature], bins=8, duplicates="drop"
        )
        summary = subset.groupby("Band", observed=True)[
            CFG.columns[-1]
        ].agg(["mean", "count"]).reset_index()
        labels = [
            f"{interval.left:.2g}–{interval.right:.2g}"
            for interval in summary["Band"]
        ]
        ax.bar(labels, summary["mean"])
        ax.set(
            title=feature, xlabel="Observed-value band",
            ylabel="Diabetes share", ylim=(0, 1),
        )
        ax.tick_params(axis="x", labelrotation=35, labelsize=8)
    save_figure(fig, "04_diabetes_by_bands.png")


def main() -> None:
    setup_logging()
    logging.info("Starting data cleaning and exploration; no models are trained.")
    headers, rows = read_workbook()
    cleaned, cleaning_log = build_clean_data(headers, rows)
    report_duplicates(cleaned)
    cleaned.to_csv(
        CFG.output_dir / "clean.csv", index=False, na_rep=""
    )
    cleaning_log.to_csv(
        CFG.output_dir / "cleaning_log.csv", index=False
    )
    validate_data(cleaned)
    plot_class_balance(cleaned)
    plot_boxplots(cleaned)
    plot_missingness(cleaned)
    plot_diabetes_bands(cleaned)
    logging.info("Data preparation and exploration completed.")


if __name__ == "__main__":
    main()
