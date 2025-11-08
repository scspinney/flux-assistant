"""
BIDS Tools (PyBIDS Edition)
--------------------------
Accurate BIDS dataset inspection using PyBIDS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from bids import BIDSLayout

from . import register_tool

# -----------------------------------------------------
# GLOBAL BIDSLAYOUT (cached)
# -----------------------------------------------------
_LAYOUT_CACHE: Dict[Path, BIDSLayout] = {}


def get_layout(bids_root: Path) -> BIDSLayout:
    bids_root = Path(bids_root).resolve()
    if bids_root not in _LAYOUT_CACHE:
        _LAYOUT_CACHE[bids_root] = BIDSLayout(
            str(bids_root),
            validate=False,
            derivatives=False,
        )
    return _LAYOUT_CACHE[bids_root]


# -----------------------------------------------------
# list_subjects
# -----------------------------------------------------
def list_subjects(bids_root: Path, return_paths: bool = False) -> Dict[str, Any]:
    layout = get_layout(bids_root)
    subs = sorted(layout.get_subjects())

    if return_paths:
        paths = [str(Path(bids_root) / f"sub-{s}") for s in subs]
        return {"subjects": subs, "paths": paths, "count": len(subs)}

    return {"subjects": subs, "count": len(subs)}


register_tool(
    name="list_subjects",
    func=list_subjects,
    description="List all subjects using PyBIDS.",
    parameters={
        "type": "object",
        "properties": {
            "return_paths": {
                "type": "boolean",
                "description": "Return full subject folder paths.",
                "default": False,
            }
        },
        "required": ["return_paths"],
        "additionalProperties": False,
    },
    guard=lambda env: Path(env["BIDS_ROOT"]).exists(),
)


# -----------------------------------------------------
# summarize_participants
# -----------------------------------------------------
def summarize_participants(
    bids_root: Path,
    include_sample: bool = True,
    include_sex: bool = True,
    include_age: bool = True,
    max_sample_rows: int = 5,
) -> Dict[str, Any]:
    tsv = Path(bids_root) / "participants.tsv"
    if not tsv.exists():
        return {"error": f"No participants.tsv found"}

    try:
        df = pd.read_csv(tsv, sep="\t")
    except Exception as e:
        return {"error": f"Failed to read participants.tsv: {e}"}

    out = {"n_participants": len(df), "columns": list(df.columns)}

    if include_sample:
        out["sample"] = df.head(max_sample_rows).to_dict(orient="records")

    if include_sex:
        sex_cols = [c for c in df.columns if c.lower() in ["sex", "gender", "participant_sex"]]
        if sex_cols:
            col = sex_cols[0]
            cleaned = (
                df[col]
                .astype(str)
                .str.lower()
                .str.strip()
                .replace({"1": "male", "2": "female", "m": "male", "f": "female"})
            )
            out["sex_distribution"] = cleaned.value_counts(dropna=False).to_dict()
        else:
            out["sex_distribution"] = "No sex/gender column."

    if include_age:
        age_cols = [c for c in df.columns if c.lower() in ["age", "participant_age"]]
        if age_cols:
            col = age_cols[0]
            numeric = pd.to_numeric(df[col], errors="coerce")
            out["age_summary"] = {
                "mean": float(numeric.mean()) if numeric.notna().any() else None,
                "min": float(numeric.min()) if numeric.notna().any() else None,
                "max": float(numeric.max()) if numeric.notna().any() else None,
            }
        else:
            out["age_summary"] = "No age column."

    return out


register_tool(
    name="summarize_participants",
    func=summarize_participants,
    description="Summarize participants.tsv.",
    parameters={
        "type": "object",
        "properties": {
            "include_sample": {"type": "boolean", "default": True},
            "include_sex": {"type": "boolean", "default": True},
            "include_age": {"type": "boolean", "default": True},
            "max_sample_rows": {"type": "integer", "default": 5, "minimum": 1, "maximum": 50},
        },
        "required": ["include_sample", "include_sex", "include_age", "max_sample_rows"],
        "additionalProperties": False,
    },
    guard=lambda env: (Path(env["BIDS_ROOT"]) / "participants.tsv").exists(),
)


# -----------------------------------------------------
# summarize_modalities
# -----------------------------------------------------
def summarize_modalities(
    bids_root: Path,
    modalities: Optional[List[str]] = None,
    return_subject_lists: bool = False,
) -> Dict[str, Any]:
    layout = get_layout(bids_root)
    modalities = modalities or ["anat", "func", "dwi"]

    out: Dict[str, Any] = {}
    for mod in modalities:
        files = layout.get(datatype=mod)
        subjects = sorted({
            getattr(f, "entities", {}).get("subject")
            for f in files
            if getattr(f, "entities", None)
        })
        filtered = [s for s in subjects if s]

        entry = {"count": len(filtered)}
        if return_subject_lists:
            entry["subjects"] = filtered

        out[mod] = entry

    return out


register_tool(
    name="summarize_modalities",
    func=summarize_modalities,
    description="Count subjects per modality.",
    parameters={
        "type": "object",
        "properties": {
            "modalities": {
                "type": "array",
                "items": {"type": "string"},
                "default": ["anat", "func", "dwi"],
            },
            "return_subject_lists": {
                "type": "boolean",
                "default": False,
            },
        },
        "required": ["modalities", "return_subject_lists"],
        "additionalProperties": False,
    },
    guard=lambda env: Path(env["BIDS_ROOT"]).exists(),
)


# -----------------------------------------------------
# dataset_overview
# -----------------------------------------------------
def dataset_overview(bids_root: Path, include_columns: bool = True) -> Dict[str, Any]:
    layout = get_layout(bids_root)

    subjects = sorted(layout.get_subjects())
    sessions = sorted(layout.get_sessions())

    out = {
        "n_subjects": len(subjects),
        "subjects": subjects,
        "sessions": sessions,
        "example_subject": subjects[0] if subjects else None,
    }

    if include_columns:
        tsv = Path(bids_root) / "participants.tsv"
        if tsv.exists():
            try:
                df = pd.read_csv(tsv, sep="\t")
                out["participants_columns"] = list(df.columns)
            except Exception as e:
                out["participants_columns_error"] = f"Failed to read participants.tsv: {e}"

    return out


register_tool(
    name="dataset_overview",
    func=dataset_overview,
    description="High-level dataset summary via PyBIDS.",
    parameters={
        "type": "object",
        "properties": {
            "include_columns": {"type": "boolean", "default": True},
        },
        "required": ["include_columns"],
        "additionalProperties": False,
    },
    guard=lambda env: Path(env["BIDS_ROOT"]).exists(),
)
