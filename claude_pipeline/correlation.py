"""Spearman correlation heatmap of the inputs and the outcome. Run: python correlation.py"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns



@dataclass(frozen=True)
class Config:
    data_path: Path = Path("results/clean.csv")
    output_path: Path = Path("results/fig_correlation.png")
    columns: tuple[tuple[str, str], ...] = (
        ("pregnancies", "Pregnancies"),
        ("glucose", "Glucose"),
        ("blood_pressure", "Blood pressure"),
        ("skin_thickness", "Skin fold"),
        ("insulin", "Insulin"),
        ("bmi", "BMI"),
        ("pedigree", "Pedigree score"),
        ("age", "Age"),
        ("outcome", "Outcome"),

    )
    method: str = "spearman"
    title: str = "Spearman correlation (pairwise complete observations)"
    size_in: tuple[float, float] = (16 / 2.54, 13 / 2.54)
    dpi: int = 300
    font_size: float = 8.0
    cmap: str = "RdBu_r"
    value_range: tuple[float, float] = (-1.0, 1.0)
    value_format: str = ".2f"
    line_width: float = 0.5
    label_rotation: float = 45.0
    colourbar_label: str = "Spearman's \u03c1"
    colourbar_shrink: float = 0.8
    log_format: str = "%(levelname)-7s %(message)s"



CFG = Config()
LOG = logging.getLogger("correlation")


def load_data(cfg: Config) -> pd.DataFrame:
    if not cfg.data_path.exists():
        LOG.error("%s not found. Run explore.py first.", cfg.data_path)
        raise SystemExit(1)
    df = pd.read_csv(cfg.data_path)
    names = [name for name, _ in cfg.columns]
    absent = [name for name in names if name not in df.columns]
    if absent:
        LOG.error("Columns missing from %s: %s", cfg.data_path, absent)
        raise SystemExit(1)
    extra = [name for name in df.columns if name not in names]
    if extra:

        LOG.warning("Unexpected columns, ignored: %s", extra)
    return df[names].rename(columns=dict(cfg.columns))


def correlate(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    corr = df.corr(method=cfg.method)
    if corr.isna().any().any():
        LOG.warning("Some correlations are undefined (constant column or too few pairs).")
    observed = df.notna().astype(int)
    pairs = observed.T @ observed
    LOG.info("Patients per correlation: %d to %d", pairs.min().min(), pairs.max().max())
    return corr


def plot(corr: pd.DataFrame, cfg: Config) -> None:
    plt.rcParams.update({"font.size": cfg.font_size, "axes.titlesize": cfg.font_size + 0.5})

    fig, ax = plt.subplots(figsize=cfg.size_in, layout="constrained")
    low, high = cfg.value_range
    sns.heatmap(
        corr, ax=ax, annot=True, fmt=cfg.value_format, cmap=cfg.cmap,
        vmin=low, vmax=high, center=0, square=True, linewidths=cfg.line_width,
        annot_kws={"size": cfg.font_size},
        cbar_kws={"label": cfg.colourbar_label, "shrink": cfg.colourbar_shrink},
    )
    plt.setp(ax.get_xticklabels(), rotation=cfg.label_rotation, ha="right",
             rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=0)
    ax.set_title(cfg.title)
    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.output_path, dpi=cfg.dpi)
    plt.close(fig)
    LOG.info("Saved %s", cfg.output_path)



def main(cfg: Config) -> None:
    logging.basicConfig(level=logging.INFO, format=cfg.log_format,
                        handlers=[logging.StreamHandler(sys.stdout)])
    plot(correlate(load_data(cfg), cfg), cfg)


if __name__ == "__main__":
    main(CFG)
