"""
BIDS Tools
----------
Basic inspection utilities for a BIDS dataset.
These functions are automatically discovered by the Flux-Assistant server.
"""

from pathlib import Path
import pandas as pd


def list_subjects(bids_root: Path):
    """List all subjects in a BIDS dataset."""
    subjects = sorted([p.name for p in (bids_root).glob("sub-*") if p.is_dir()])
    return {"subjects": subjects, "count": len(subjects)}


def summarize_participants(bids_root: Path):
    """
    Summarize participants.tsv — returns participant count, column info,
    and counts by sex/gender if available.
    """
    tsv = bids_root / "participants.tsv"
    if not tsv.exists():
        return {"error": f"No participants.tsv found in {bids_root}"}

    df = pd.read_csv(tsv, sep="\t")

    summary = {
        "n_participants": len(df),
        "columns": list(df.columns),
        "sample": df.head(5).to_dict(orient="records"),
    }

    # Normalize sex/gender columns
    sex_cols = [c for c in df.columns if c.lower() in ["sex", "gender", "participant_sex"]]
    if sex_cols:
        sex_col = sex_cols[0]
        # Normalize codes (1/2, M/F, male/female)
        df[sex_col] = (
            df[sex_col]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace({"1": "male", "2": "female", "m": "male", "f": "female"})
        )
        counts = df[sex_col].value_counts(dropna=False).to_dict()
        summary["sex_distribution"] = counts
    else:
        summary["sex_distribution"] = "No 'sex' or 'gender' column found."

    # Optional: summarize age if available
    age_cols = [c for c in df.columns if c.lower() in ["age", "participant_age"]]
    if age_cols:
        age_col = age_cols[0]
        try:
            df[age_col] = pd.to_numeric(df[age_col], errors="coerce")
            summary["age_summary"] = {
                "mean": round(df[age_col].mean(), 2),
                "min": df[age_col].min(),
                "max": df[age_col].max(),
            }
        except Exception as e:
            summary["age_summary"] = f"Could not compute: {e}"

    return summary


def summarize_modalities(bids_root: Path):
    """
    Count how many subjects have anat/func/dwi folders.
    """
    summary = {"anat": 0, "func": 0, "dwi": 0}
    for sub_dir in bids_root.glob("sub-*"):
        if not sub_dir.is_dir():
            continue
        for key in summary.keys():
            if (sub_dir / key).exists():
                summary[key] += 1
    return summary


def dataset_overview(bids_root: Path):
    """
    High-level overview combining subjects and participants.tsv.
    """
    subs = sorted([p.name for p in bids_root.glob("sub-*") if p.is_dir()])
    n = len(subs)
    overview = {"n_subjects": n, "example": subs[0] if subs else "N/A"}

    tsv = bids_root / "participants.tsv"
    if tsv.exists():
        df = pd.read_csv(tsv, sep="\t")
        overview["participants_columns"] = list(df.columns)

    return overview
