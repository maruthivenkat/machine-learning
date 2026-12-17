"""Who is referred, by glucose and age band, over every test split of Claude's pipeline.

Imports the functions in claude_pipeline/model.py (nothing there is changed), repeats its 40 runs, keeps each test
patient's referral decision and reports, per band, the share of diabetic patients missed and of healthy patients
sent for a test. Run from the top folder after claude_pipeline/explore.py:  python referrals_by_band.py
Writes referrals_by_band.csv.
"""
from __future__ import annotations

import dataclasses
import logging
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE / "claude_pipeline" if (HERE / "claude_pipeline").exists() else HERE / "claude_r2"
sys.path.insert(0, str(CODE))
import model  # noqa: E402  (Claude's script, imported for its functions)

BANDS = {"glucose": [0, 100, 120, 140, 160, 1000], "age": [0, 25, 30, 40, 50, 200]}


def collect(cfg: "model.Config") -> pd.DataFrame:
    """One row per test patient per run, with the inputs and the referral decision."""
    features, outcome, groups = model.load_data(cfg)
    frames = []
    for result in model.run_all(features, outcome, groups, cfg):
        row = result.row
        _, test = model.split_indices(outcome, groups, row["train_share"], row["seed"])
        assert (outcome[test] == result.y_test).all(), "test rows do not match the run"
        frame = features.iloc[test].copy()
        frame["model"], frame["diabetic"] = row["model"], result.y_test
        frame["referred"] = (result.p_test >= cfg.threshold).astype(int)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarise(decisions: pd.DataFrame) -> pd.DataFrame:
    """Miss and false-referral rates for each model, input and band."""
    records = []
    for column, edges in BANDS.items():
        bands = pd.cut(decisions[column], edges, right=False)
        for (name, band), part in decisions.groupby(["model", bands], observed=True):
            sick, well = part[part.diabetic == 1], part[part.diabetic == 0]
            label = f"{int(band.left)}-{int(band.right)}"
            records.append({"model": name, "input": column, "band": label, "decisions": len(part),
                            "diabetic": len(sick), "missed_share": 1 - sick.referred.mean(),
                            "healthy": len(well), "healthy_referred_share": well.referred.mean()})
    return pd.DataFrame(records)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")
    cfg = dataclasses.replace(model.CFG, data_path=CODE / "results" / "clean.csv")
    decisions = collect(cfg)
    table = summarise(decisions)
    table.to_csv(HERE / "referrals_by_band.csv", index=False)
    print(table.round(3).to_string(index=False))
    for name, part in decisions.groupby("model"):
        sick, well = part[part.diabetic == 1], part[part.diabetic == 0]
        print(f"{name}: referred {part.referred.mean():.3f} of all decisions, missed {1 - sick.referred.mean():.3f} "
              f"of diabetic, referred {well.referred.mean():.3f} of healthy; median glucose of the missed "
              f"{sick[sick.referred == 0].glucose.median():.0f}, of the referred diabetic "
              f"{sick[sick.referred == 1].glucose.median():.0f}")


if __name__ == "__main__":
    main()
