"""
Unified visualization tool.

This replaces visualize_participants with a generic 'visualize' tool
that dispatches plotting based on a required 'kind' argument.

Contract:
  visualize(kind, params) -> { "image_base64": <str or None>, "error": <str or None> }

Example tool call the LLM will produce:
  {
    "kind": "participants",
    "params": {"age_column": "age", "id_column": "participant_id", "max_rows": 20}
  }
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict

# Non-interactive backend BEFORE pyplot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

import pandas as pd
from fastapi import APIRouter

from . import register_tool


# -----------------------------
# Optional HTTP endpoint router
# -----------------------------
router = APIRouter()


# -----------------------------
# Low-level image utilities
# -----------------------------
def _encode_fig(fig) -> Dict[str, Any]:
    """Encode a Matplotlib figure into base64 PNG."""
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
    except Exception as e:
        try:
            plt.close(fig)
        except Exception:
            pass
        return {"image_base64": None, "error": f"Failed to save figure: {e}"}

    buf.seek(0)
    return {
        "image_base64": base64.b64encode(buf.read()).decode("utf-8"),
        "error": None
    }


# =========================================================
# PLOT TYPE: PARTICIPANTS
# =========================================================
def _plot_participants(bids_root: Path, age_column: str, id_column: str, max_rows: int):
    """Simple participant age plot."""
    root = Path(bids_root)
    tsv = root / "participants.tsv"

    if not tsv.exists():
        return {
            "image_base64": None,
            "error": f"participants.tsv not found at {tsv}"
        }

    try:
        df = pd.read_csv(tsv, sep="\t")
    except Exception as e:
        return {
            "image_base64": None,
            "error": f"Failed to read participants.tsv: {e}"
        }

    if age_column not in df.columns:
        return {"image_base64": None, "error": f"Missing age column '{age_column}'"}

    if id_column not in df.columns:
        return {"image_base64": None, "error": f"Missing ID column '{id_column}'"}

    df = df.head(max_rows).copy()

    ages = (
        pd.to_numeric(df[age_column], errors="coerce")
        .round(0)
        .fillna(0)
        .astype(int)
        .tolist()
    )
    ids = df[id_column].astype(str).tolist()

    # ---- PLOT ----
    try:
        fig, ax = plt.subplots(figsize=(6, 3))
        dfp = pd.DataFrame({"Participant": ids, "Age": ages})

        dfp.plot.bar(
            x="Participant",
            y="Age",
            ax=ax,
            color="#0ea5e9",
            legend=False,
        )

        ax.set_ylabel("Age (years)")
        ax.set_title("Participant Age Distribution", fontsize=12, pad=8)
        ax.tick_params(axis="x", labelrotation=45)
        fig.tight_layout()

        return _encode_fig(fig)

    except Exception as e:
        return {"image_base64": None, "error": f"Plotting failed: {e}"}


# =========================================================
# MAIN DISPATCH TOOL
# =========================================================
def visualize_tool(bids_root: str | Path, kind: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Unified visualization entrypoint.

    Returns:
        { "image_base64": <str or None>, "error": <str or None> }
    """
    try:
        if kind == "participants":
            return _plot_participants(
                bids_root=bids_root,
                age_column=params.get("age_column", "age"),
                id_column=params.get("id_column", "participant_id"),
                max_rows=int(params.get("max_rows", 20)),
            )

        return {"image_base64": None, "error": f"Unknown visualization kind '{kind}'"}

    except Exception as e:
        return {"image_base64": None, "error": f"Visualization failed: {e}"}


# =========================================================
# TOOL REGISTRATION
# =========================================================
register_tool(
    name="visualize",
    func=visualize_tool,
    description="Unified visualization tool. Supports kind='participants' and future plot types.",
    parameters={
        "type": "object",
        "properties": {
            "kind": {
                "type": "string",
                "description": "Type of visualization to generate (e.g., 'participants')."
            },
            "params": {
                "type": "object",
                "description": "Parameters specific to the visualization.",
                "properties": {},              # ✅ MUST BE PRESENT
                "required": [],               # ✅ MUST BE PRESENT
                "additionalProperties": False,  # ✅ REQUIRED FOR OPENAI
                "default": {},
            },
        },
        "required": ["kind", "params"],
        "additionalProperties": False,          # ✅ REQUIRED FOR OPENAI
    },
    guard=lambda env: True,
)
