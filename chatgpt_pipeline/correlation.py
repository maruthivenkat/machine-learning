"""Create a Spearman correlation heatmap for the eight inputs and outcome."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


@dataclass(frozen=True)
class Settings:
    """Input, output, and figure settings."""

    input_path: Path = Path("results/clean.csv")
    output_path: Path = Path("results/fig_correlation.png")
    columns: tuple[str, ...] = (
        "Pregnancies",
        "glucose_level (mg/dL)",
        "Blood Pressure",
        "SKIN_THICKNESS",
        "Insulin (mu U/ml)",
        "BMI",
        "Diabetes_Pedigree_Func",
        "Age",
        "Outcome / Target",
    )
    figure_width_cm: float = 16.0
    figure_height_cm: float = 13.0
    dpi: int = 300


SETTINGS = Settings()


def configure_logging() -> None:
    """Configure console logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )


def load_data(settings: Settings) -> pd.DataFrame:
    """Load the cleaned data and validate required columns."""
    data = pd.read_csv(settings.input_path)
    missing = set(settings.columns) - set(data.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    numeric = data.loc[:, settings.columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    # Shorten labels for a readable heatmap without changing source columns.
    return numeric.rename(
        columns={
            "glucose_level (mg/dL)": "Glucose",
            "Insulin (mu U/ml)": "Insulin",
            "Outcome / Target": "Outcome",
        }
    )


def create_heatmap(data: pd.DataFrame, settings: Settings) -> None:
    """Calculate and save the annotated Spearman correlation heatmap."""
    correlation = data.corr(method="spearman")
    width = settings.figure_width_cm / 2.54
    height = settings.figure_height_cm / 2.54

    figure, axis = plt.subplots(figsize=(width, height))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Spearman correlation"},
        annot_kws={"size": 7},
        ax=axis,
    )

    axis.set_title("Spearman Correlation Matrix")
    axis.tick_params(axis="x", labelrotation=45, labelsize=8)
    axis.tick_params(axis="y", labelrotation=0, labelsize=8)
    figure.tight_layout()

    settings.output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        settings.output_path,
        dpi=settings.dpi,
        bbox_inches="tight",
    )
    plt.close(figure)

    logging.info("Saved correlation heatmap to %s", settings.output_path)


def main() -> None:
    """Run the correlation analysis."""
    configure_logging()
    data = load_data(SETTINGS)
    create_heatmap(data, SETTINGS)


if __name__ == "__main__":
    main()
