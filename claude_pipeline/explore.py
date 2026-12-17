"""Part 1: clean and explore the diabetes data. No model is trained. Run: python explore.py"""

from __future__ import annotations

import logging
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")


import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd


class Column(NamedTuple):
    """Shape of one column's settings. The values themselves live in Config."""

    raw: str
    clean: str
    label: str
    low: float
    high: float
    zero_is_missing: bool

    integer: bool
    n_numeric: int
    n_string: int
    num_min: float
    num_max: float
    n_zero: int | None = None
    string_forms: tuple[str, ...] = ()
    unit: str = ""
    decimal_comma: bool = False
    words: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class Config:
    input_path: Path = Path("MLNN_assignment_data_2026A.xlsx")
    results_dir: Path = Path("results")

    log_file: str = "explore.log"
    clean_file: str = "clean.csv"
    cleaning_log_file: str = "cleaning_log.csv"
    fig_balance: tuple[str, float] = ("fig_a_class_balance.png", 3.0)       # file, height (in)
    fig_boxplots: tuple[str, float] = ("fig_b_boxplots.png", 5.0)
    fig_missing: tuple[str, float] = ("fig_c_missing_together.png", 5.1)
    fig_bands: tuple[str, float] = ("fig_d_diabetes_by_band.png", 5.6)
    confidence_z: float = 1.96
    band_ylim: tuple[float, float] = (0, 115)
    examples_shown: int = 15
    sheet: str = "Data"
    header_row: int = 2
    n_rows: int = 776
    sentinel: float = -999.0
    placeholders: frozenset[str] = frozenset(
        {"", "?", "n/a", "na", "nan", "missing", "null", "none"}

    )
    columns: tuple[Column, ...] = (
        # Rule: whole number from 0 to 25. Zero is a valid answer.
        Column("Pregnancies ", "pregnancies", "Pregnancies", 0, 25, False, True,
               708, 68, 0, 17, string_forms=(r'"\d"', r"\?")),
        # Rule: 0 is impossible (not measured). Otherwise 10 to 2000 mg/dL.
        Column("glucose_level (mg/dL)", "glucose", "Glucose (mg/dL)", 10, 2000, True, False,
               676, 100, 0, 199, 5,
               (r"\d+(\.\d+)?\s*mg/dL", r"\?", "n/a", "missing", "null"),
               unit=r"mg\s*/\s*dl"),
        # Rule: diastolic pressure. 0 is impossible. Otherwise 20 to 250 mmHg.
        Column("Blood Pressure", "blood_pressure", "Blood pressure (mmHg)", 20, 250, True, False,
               679, 97, 0, 122, 31,
               (r"\d+(\.\d+)?\s*mmHg", "n/a", "-999", "none", r"\?"),
               unit=r"mm\s*hg"),
        # Rule: a skinfold cannot be 0 mm. Otherwise 1 to 120 mm.

        Column("SKIN_THICKNESS", "skin_thickness", "Skin fold (mm)", 1, 120, True, False,
               776, 0, 0, 99, 230),
        # Rule: 0, including the word "zero", means not measured. Otherwise 0.1 to 3000 mu U/ml.
        Column("Insulin (mu U/ml)", "insulin", "Insulin (\u00b5U/ml)", 0.1, 3000, True, False,
               713, 63, 0, 846, 353, ("n/a", "zero"), words=(("zero", 0.0),)),
        # Rule: 0 is impossible. Otherwise 7 to 150 kg/m2.
        Column("BMI", "bmi", "BMI (kg/m\u00b2)", 7, 150, True, False,
               670, 106, 0, 67.1, 9,
               (r"\d+(\.\d+)?\s*kg/m2", r"\d+,\d+", "missing"),
               unit=r"kg\s*/\s*m\s*(?:\^?2|\u00b2)", decimal_comma=True),
        # Rule: the score is strictly positive, and above 10 is not credible.
        Column("Diabetes_Pedigree_Func", "pedigree", "Pedigree score", 0.001, 10, True, False,
               657, 119, 0.078, 2.42, 0,
               (r"\d+,\d+", r'"\d+\.\d+"'), decimal_comma=True),
        # Rule: 1 to 122 years (122 is the oldest verified human age).
        Column(" Age ", "age", "Age (years)", 1, 122, False, False,

               776, 0, -25, 500),
        # Rule: must map to exactly 0 or 1. Anything else is an unknown outcome.
        Column("Outcome / Target", "outcome", "Outcome", 0, 1, False, True,
               450, 326, 0, 1,
               string_forms=(r"0|1|true|false|yes|no|pos|neg|positive|negative",),
               words=(("true", 1.0), ("false", 0.0), ("yes", 1.0), ("no", 0.0),
                      ("pos", 1.0), ("neg", 0.0), ("positive", 1.0), ("negative", 0.0))),
    )
    bands: tuple[tuple[str, str, tuple[float, ...]], ...] = (
        ("glucose", "Glucose (mg/dL)", (100, 120, 140, 160)),
        ("bmi", "BMI (kg/m\u00b2)", (25, 30, 35, 40)),
        ("age", "Age (years)", (25, 30, 40, 50)),
        ("pedigree", "Pedigree score", (0.25, 0.5, 0.75, 1.0)),
    )
    width_in: float = 16 / 2.54
    dpi: int = 300

    font_size: float = 8.0
    colours: tuple[str, str] = ("#0072B2", "#D55E00")
    class_names: tuple[str, str] = ("No diabetes", "Diabetes")


CFG = Config()
LOG = logging.getLogger("explore")
STATUSES = (
    "unchanged", "converted", "missing_placeholder", "missing_empty", "missing_sentinel",
    "missing_zero", "missing_implausible", "missing_unparseable",
)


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


def normalise_header(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def locate_columns(header: tuple[object, ...], cfg: Config) -> list[int]:
    found = [normalise_header(v) for v in header]
    positions = []

    for col in cfg.columns:
        key = normalise_header(col.raw)
        if found.count(key) != 1:
            LOG.error("Header %r found %d times in row %d. Headers seen: %r",
                      col.raw, found.count(key), cfg.header_row, header)
            raise SystemExit(1)
        pos = found.index(key)
        if header[pos] != col.raw:
            LOG.warning("Header differs from description: expected %r, got %r", col.raw, header[pos])
        positions.append(pos)
    if positions != sorted(positions):
        LOG.warning("Columns are not in the described order.")
    extra = [v for i, v in enumerate(header) if v is not None and i not in positions]
    if extra:
        LOG.warning("Undescribed columns, ignored: %r", extra)
    return positions



def read_sheet(cfg: Config) -> pd.DataFrame:
    """Read raw cells with openpyxl. pandas.read_excel would by default turn strings
    such as 'n/a', 'null' and 'None' into NaN before we could count them."""
    book = openpyxl.load_workbook(cfg.input_path, data_only=True)
    if cfg.sheet not in book.sheetnames:
        LOG.error("Sheet %r not found. Sheets present: %s", cfg.sheet, book.sheetnames)
        raise SystemExit(1)
    if len(book.sheetnames) > 1:
        LOG.warning("Workbook has several sheets %s; only %r is read.", book.sheetnames, cfg.sheet)
    rows = list(book[cfg.sheet].iter_rows(min_row=1, min_col=1, values_only=True))
    if len(rows) < cfg.header_row:
        LOG.error("Sheet has only %d rows.", len(rows))
        raise SystemExit(1)
    for number, row in enumerate(rows[: cfg.header_row - 1], start=1):

        if any(v is not None for v in row):
            LOG.warning("Row %d was described as blank but contains %r", number, row)
    positions = locate_columns(rows[cfg.header_row - 1], cfg)
    records, index = [], []
    for number, row in enumerate(rows[cfg.header_row :], start=cfg.header_row + 1):
        values = [row[p] for p in positions]
        if any(v is not None for v in values):
            records.append(values)
            index.append(number)
    if len(records) != cfg.n_rows:
        LOG.warning("Expected %d patient rows, found %d.", cfg.n_rows, len(records))
    if index and index[-1] - index[0] + 1 != len(index):
        LOG.warning("There are blank rows between patient rows.")
    names = [c.clean for c in cfg.columns]
    return pd.DataFrame(records, index=index, columns=names, dtype=object)



def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def audit_column(values: pd.Series, col: Column, cfg: Config) -> None:
    """Compare the untouched cells with what was described."""
    numbers = [float(v) for v in values if is_number(v)]
    strings = [v for v in values if isinstance(v, str)]
    other = len(values) - len(numbers) - len(strings)
    name = col.clean
    if (len(numbers), len(strings)) != (col.n_numeric, col.n_string):
        LOG.warning("%s: expected %d numbers and %d strings, found %d and %d.",
                    name, col.n_numeric, col.n_string, len(numbers), len(strings))
    if other:
        LOG.warning("%s: %d cells are empty or neither number nor string.", name, other)

    if numbers:
        lo, hi = min(numbers), max(numbers)
        if not (math.isclose(lo, col.num_min) and math.isclose(hi, col.num_max)):
            LOG.warning("%s: expected numeric range %g to %g, found %g to %g.",
                        name, col.num_min, col.num_max, lo, hi)
    zeros = numbers.count(0.0)
    if col.n_zero is not None and zeros != col.n_zero:
        LOG.warning("%s: expected %d numeric zeros, found %d.", name, col.n_zero, zeros)
    odd = Counter(
        s for s in strings
        if not any(re.fullmatch(f"(?:{p})", s.strip(), re.IGNORECASE) for p in col.string_forms)
    )
    if odd:
        LOG.warning("%s: %d strings in undescribed forms: %s",
                    name, sum(odd.values()), odd.most_common(cfg.examples_shown))



def text_to_number(text: str, col: Column) -> float | None:
    words = dict(col.words)
    if text in words:
        return words[text]
    if col.unit:
        text = re.sub(rf"\s*(?:{col.unit})$", "", text)
    if col.decimal_comma and re.fullmatch(r"[+-]?\d+,\d+", text):
        text = text.replace(",", ".")
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", text):
        return float(text)
    return None


def rule_violation(number: float, col: Column, cfg: Config) -> str | None:
    if number == cfg.sentinel:

        return "missing_sentinel"
    if col.zero_is_missing and number == 0:
        return "missing_zero"
    if not col.low <= number <= col.high:
        return "missing_implausible"
    if col.integer and not number.is_integer():
        return "missing_implausible"
    return None


def parse_cell(value: object, col: Column, cfg: Config) -> tuple[float, str]:
    if value is None:
        return math.nan, "missing_empty"
    if isinstance(value, bool):
        if col.clean == "outcome":
            return float(value), "converted"

        return math.nan, "missing_unparseable"
    if is_number(value):
        number, status = float(value), "unchanged"
    elif isinstance(value, str):
        text = value.strip().strip("\"'\u201c\u201d\u2018\u2019").strip().lower()
        if text in cfg.placeholders:
            return math.nan, "missing_placeholder"
        parsed = text_to_number(text, col)
        if parsed is None:
            return math.nan, "missing_unparseable"
        number, status = parsed, "converted"
    else:
        return math.nan, "missing_unparseable"
    reason = rule_violation(number, col, cfg)
    return (math.nan, reason) if reason else (number, status)



def clean_data(raw: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean = pd.DataFrame(index=raw.index)
    log_rows = []
    for col in cfg.columns:
        audit_column(raw[col.clean], col, cfg)
        parsed = [parse_cell(v, col, cfg) for v in raw[col.clean]]
        clean[col.clean] = [number for number, _ in parsed]
        counts = Counter(status for _, status in parsed)
        for reason in ("missing_implausible", "missing_unparseable"):
            bad = [(row, v) for row, v, (_, s) in zip(raw.index, raw[col.clean], parsed)
                   if s == reason]
            if bad:
                LOG.warning("%s: %s in %d cells. (Excel row, value): %s",
                            col.clean, reason, len(bad), bad[: cfg.examples_shown])
        entry = {"column": col.clean, "cells": len(parsed)}

        entry |= {s: counts[s] for s in STATUSES}
        entry["missing_total"] = sum(counts[s] for s in STATUSES if s.startswith("missing"))
        log_rows.append(entry)
    return clean, pd.DataFrame(log_rows)


def drop_duplicates(raw: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """Drop later copies of rows identical in every raw cell. Such a copy is almost
    certainly one patient entered twice, and could otherwise land in both train and test.
    Rows that match only after cleaning are weaker evidence, so they are kept."""
    exact = raw.duplicated(keep="first")
    LOG.info("Exact duplicate rows removed: %d (Excel rows %s)",
             int(exact.sum()), raw.index[exact].tolist())
    kept = clean.loc[~exact].copy()
    alike = kept.duplicated(keep=False)
    if alike.any():

        LOG.warning("%d rows match another row only after cleaning. Kept, please inspect "
                    "Excel rows %s", int(alike.sum()), kept.index[alike].tolist())
    return kept


def save(fig: plt.Figure, name: str, cfg: Config) -> None:
    path = cfg.results_dir / name
    fig.savefig(path, dpi=cfg.dpi)
    plt.close(fig)
    LOG.info("Saved %s", path)


def plot_class_balance(df: pd.DataFrame, cfg: Config) -> None:
    name, height = cfg.fig_balance
    counts = df["outcome"].value_counts().reindex([0, 1], fill_value=0)
    total = max(int(counts.sum()), 1)

    fig, ax = plt.subplots(figsize=(cfg.width_in, height), layout="constrained")
    bars = ax.bar(cfg.class_names, counts.values, color=cfg.colours, width=0.6)
    ax.bar_label(bars, labels=[f"{n} ({n / total:.1%})" for n in counts], padding=2)
    ax.set(ylabel="Patients", title=f"Class balance (n = {int(counts.sum())})",
           ylim=(0, max(counts.max(), 1) * 1.15))
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, name, cfg)


def plot_boxplots(df: pd.DataFrame, cfg: Config) -> None:
    name, height = cfg.fig_boxplots
    fig, axes = plt.subplots(2, 4, figsize=(cfg.width_in, height), layout="constrained")
    inputs = [c for c in cfg.columns if c.clean != "outcome"]
    for ax, col in zip(axes.flat, inputs):
        groups = [df.loc[df["outcome"] == k, col.clean].dropna().to_numpy() for k in (0, 1)]
        parts = ax.boxplot(groups, positions=[0, 1], widths=0.6, patch_artist=True,

                           medianprops={"color": "black"}, flierprops={"markersize": 2})
        for box, colour in zip(parts["boxes"], cfg.colours):
            box.set(facecolor=colour, alpha=0.65)
        ax.set_xticks([0, 1], [f"{t}\nn={len(g)}" for t, g in zip(("No", "Yes"), groups)])
        ax.set_title(col.label, fontsize=cfg.font_size - 0.5)
        ax.tick_params(labelsize=cfg.font_size - 1)
    fig.suptitle("Inputs by outcome (No / Yes = diabetes)")
    save(fig, name, cfg)


def plot_missing_together(df: pd.DataFrame, cfg: Config) -> None:
    name, height = cfg.fig_missing
    inputs = [c for c in cfg.columns if c.clean != "outcome"]
    missing = df[[c.clean for c in inputs]].isna().astype(int).to_numpy()
    both = missing.T @ missing
    percent = 100 * both / max(len(df), 1)

    labels = [c.label.split(" (")[0] for c in inputs]
    fig, ax = plt.subplots(figsize=(cfg.width_in, height), layout="constrained")
    top = max(float(percent.max()), 1.0)
    image = ax.imshow(percent, cmap="Blues", vmin=0, vmax=top)
    for (i, j), count in np.ndenumerate(both):
        ax.text(j, i, str(count), ha="center", va="center",
                color="white" if percent[i, j] > 0.55 * top else "black")
    ticks = range(len(inputs))
    ax.set_xticks(ticks, labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(ticks, labels)
    ax.set_title("Patients missing both inputs\n(diagonal: missing that input at all)")
    fig.colorbar(image, ax=ax, label="% of patients", shrink=0.8)
    save(fig, name, cfg)


def wilson_interval(k: int, n: int, z: float) -> tuple[float, float]:

    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(centre - half, 0.0), min(centre + half, 1.0)


def band_labels(edges: tuple[float, ...]) -> list[str]:
    middle = [f"{a:g}\u2013{b:g}" for a, b in zip(edges, edges[1:])]
    return [f"<{edges[0]:g}", *middle, f"\u2265{edges[-1]:g}"]


def draw_band(ax: plt.Axes, df: pd.DataFrame, name: str, title: str,
              edges: tuple[float, ...], cfg: Config) -> None:
    valid = df[[name, "outcome"]].dropna()
    band = np.digitize(valid[name], edges)

    labels = band_labels(edges)
    for i, label in enumerate(labels):
        y = valid.loc[band == i, "outcome"]
        n, k = len(y), int(y.sum())
        LOG.info("  %-16s %-10s n=%3d  diabetes=%3d  share=%s",
                 name, label, n, k, f"{k / n:.1%}" if n else "n/a")
        if n == 0:
            continue
        share = k / n
        low, high = wilson_interval(k, n, cfg.confidence_z)
        ax.bar(i, 100 * share, color=cfg.colours[1], alpha=0.75, width=0.75)
        ax.errorbar(i, 100 * share, color="black", capsize=2, linewidth=0.8,
                    yerr=[[100 * max(share - low, 0)], [100 * max(high - share, 0)]])
        ax.text(i, 100 * high + 2, f"n={n}", ha="center", fontsize=cfg.font_size - 1.5)
    if len(valid):
        ax.axhline(100 * valid["outcome"].mean(), color="grey", linestyle="--", linewidth=0.8)

    ax.set_xticks(range(len(labels)), labels, fontsize=cfg.font_size - 1.5)
    ax.set(title=title, ylim=cfg.band_ylim, xlim=(-0.6, len(labels) - 0.4))
    ax.spines[["top", "right"]].set_visible(False)


def plot_bands(df: pd.DataFrame, cfg: Config) -> None:
    name, height = cfg.fig_bands
    fig, axes = plt.subplots(2, 2, figsize=(cfg.width_in, height), layout="constrained")
    LOG.info("Observed share of diabetes by band:")
    for ax, (column, title, edges) in zip(axes.flat, cfg.bands):
        draw_band(ax, df, column, title, edges, cfg)
    for ax in axes[:, 0]:
        ax.set_ylabel("With diabetes (%)")
    fig.suptitle(f"Observed share of diabetes, with Wilson intervals (z = {cfg.confidence_z:g})\n"
                 "Bands include their lower edge; dashed line = share among measured patients")
    save(fig, name, cfg)



def write_outputs(clean: pd.DataFrame, cleaning_log: pd.DataFrame, cfg: Config) -> None:
    out = clean.copy()
    for col in cfg.columns:
        if col.integer:
            out[col.clean] = out[col.clean].astype("Int64")
    out.to_csv(cfg.results_dir / cfg.clean_file, index=False)
    cleaning_log.to_csv(cfg.results_dir / cfg.cleaning_log_file, index=False)
    LOG.info("Cleaning counts (all rows read, before duplicate removal):\n%s",
             cleaning_log.to_string(index=False))
    LOG.info("Cleaned data summary (after duplicate removal):\n%s",
             clean.describe().T.to_string())
    LOG.info("Class counts: %s", clean["outcome"].value_counts(dropna=False).to_dict())



def main(cfg: Config) -> None:
    setup_logging(cfg)
    LOG.info("Python %s | numpy %s | pandas %s | openpyxl %s | matplotlib %s",
             sys.version.split()[0], np.__version__, pd.__version__,
             openpyxl.__version__, matplotlib.__version__)
    if not cfg.input_path.exists():
        LOG.error("%s not found in %s", cfg.input_path, Path.cwd())
        raise SystemExit(1)
    raw = read_sheet(cfg)
    clean, cleaning_log = clean_data(raw, cfg)
    clean = drop_duplicates(raw, clean)
    unknown = int(clean["outcome"].isna().sum())
    if unknown:
        LOG.warning("%d patients have no usable outcome. Kept in clean.csv, but they "
                    "cannot be used for supervised training.", unknown)
    write_outputs(clean, cleaning_log, cfg)

    plt.rcParams.update({"font.size": cfg.font_size, "axes.titlesize": cfg.font_size + 0.5})
    plot_class_balance(clean, cfg)
    plot_boxplots(clean, cfg)
    plot_missing_together(clean, cfg)
    plot_bands(clean, cfg)
    LOG.info("Done. Send back %s", cfg.results_dir / cfg.log_file)


if __name__ == "__main__":
    main(CFG)
