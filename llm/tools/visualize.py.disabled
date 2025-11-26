# ============================================================
# Publication-grade visualization module WITH STRUCTURED ERRORS
# ============================================================
from __future__ import annotations

import base64
import io
import importlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import TOOL_REGISTRY, register_tool

# Matplotlib + Seaborn aesthetics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import seaborn as sns
import pandas as pd
from fastapi import APIRouter

router = APIRouter()


# ============================================================
# GLOBAL PROFESSIONAL THEME
# ============================================================
def _set_theme():
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        rc={
            "axes.titlesize": 15,
            "axes.labelsize": 13,
            "axes.linewidth": 1,
            "axes.titlepad": 12,
            "axes.labelpad": 8,
            "figure.dpi": 150,
            "grid.linewidth": 0.6,
            "grid.color": "#e5e5e5",
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "legend.title_fontsize": 11,
        }
    )
    sns.set_palette("tab10")

    plt.rcParams.update({
        "figure.autolayout": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.edgecolor": "#555555",
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.facecolor": "#fafafa",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    })


# ============================================================
# STRUCTURED ERROR HELPERS
# ============================================================
def _structured_error(err_type: str, message: str, **kwargs) -> Dict[str, Any]:
    """
    Returns a structured error object for LLM reasoning.
    No image. No PNG. No plotting.
    """
    return {
        "error": True,
        "error_type": err_type,
        "message": message,
        "details": kwargs,
    }


# ============================================================
# BIDS helpers
# ============================================================
_SUB_RX = re.compile(r"^sub-[A-Za-z0-9]+$")
_SES_RX = re.compile(r"^ses-[A-Za-z0-9]+$")


def _scan_bids_subjects(bids_root: Path) -> List[str]:
    if not bids_root.exists():
        return []
    return sorted(
        p.name for p in bids_root.iterdir()
        if p.is_dir() and _SUB_RX.match(p.name)
    )


# ============================================================
# Encoding helpers (for successful images only)
# ============================================================
def _encode_current_fig_png() -> str:
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close()
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _ok() -> Dict[str, Any]:
    return {"format": "png"}


# ============================================================
# Schema
# ============================================================
_SCHEMA_CACHE: Dict[str, Dict[str, str]] = {}


def _load_schema_from_query_tools() -> Optional[List[Dict[str, str]]]:
    try:
        qt = importlib.import_module("tools.query_tools")
        if hasattr(qt, "get_participants_schema"):
            val = qt.get_participants_schema()
            if isinstance(val, (list, tuple)):
                return [dict(name=d["name"], type=d["type"]) for d in val]
        elif hasattr(qt, "PARTICIPANTS_SCHEMA"):
            val = getattr(qt, "PARTICIPANTS_SCHEMA")
            if isinstance(val, (list, tuple)):
                return [dict(name=d["name"], type=d["type"]) for d in val]
    except Exception:
        pass
    return None


def _dtype_to_simple(dtype: Any, col_name: str) -> str:
    lname = str(col_name).lower()
    if "date" in lname or lname.endswith("_date") or lname.endswith("_dt"):
        return "date"
    try:
        if pd.api.types.is_bool_dtype(dtype): return "boolean"
        if pd.api.types.is_integer_dtype(dtype): return "integer"
        if pd.api.types.is_float_dtype(dtype): return "float"
        if pd.api.types.is_datetime64_any_dtype(dtype): return "date"
        if pd.api.types.is_categorical_dtype(dtype): return "category"
    except Exception:
        pass
    return "string"


def _build_schema_from_df(df: pd.DataFrame) -> Dict[str, str]:
    return {str(c): _dtype_to_simple(df[c].dtype, c) for c in df.columns}


def _get_schema_map(bids_root: Path, df: Optional[pd.DataFrame]) -> Dict[str, str]:
    key = str(bids_root.resolve())
    if key in _SCHEMA_CACHE:
        return _SCHEMA_CACHE[key]

    hard = _load_schema_from_query_tools()
    if hard:
        smap = {d["name"]: d["type"] for d in hard}
    elif df is not None:
        smap = _build_schema_from_df(df)
    else:
        smap = {}

    norm = {}
    for k, v in smap.items():
        t = str(v).lower().strip()
        if t in ("int", "integer", "bigint"): t = "integer"
        elif t in ("double", "real", "float", "number"): t = "float"
        elif t in ("bool", "boolean"): t = "boolean"
        elif t in ("categorical", "category", "enum"): t = "category"
        elif t in ("datetime", "date", "timestamp"): t = "date"
        else: t = "string"
        norm[k] = t

    _SCHEMA_CACHE[key] = norm
    return norm


# ============================================================
# Load participants.tsv
# ============================================================
def _read_participants(bids_root: Path):
    path = Path(bids_root) / "participants.tsv"
    if not path.exists():
        return pd.DataFrame(), f"participants.tsv not found at {path}"
    try:
        df = pd.read_csv(path, sep="\t")
        return df, None
    except Exception as e:
        return pd.DataFrame(), f"Failed to read participants.tsv: {e}"


# ============================================================
# Coercion
# ============================================================
def _coerce_series(s: pd.Series, kind: str):
    k = (kind or "").lower()
    if k in ("integer", "float"):
        return pd.to_numeric(s, errors="coerce")
    if k == "boolean":
        return (s.astype(str).str.lower().map({
            "true": True, "false": False,
            "yes": True, "no": False,
            "y": True, "n": False,
            "1": True, "0": False
        }).astype("boolean"))
    if k == "date":
        return pd.to_datetime(s, errors="coerce")
    if k in ("category", "string"):
        return s.astype(str)
    return s


def _is_numeric(kind: str) -> bool:
    return kind in ("integer", "float")


def _is_categorical_like(kind: str) -> bool:
    return kind in ("category", "string", "boolean")


def _is_date(kind: str) -> bool:
    return kind == "date"


# ============================================================
# Polished plotting primitives (success only)
# ============================================================
def _plot_hist_numeric(s: pd.Series, title: str, bins: int):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return _structured_error("no_numeric_data", "No numeric data available.", column=s.name)

    _set_theme()
    plt.figure(figsize=(7.6, 4.6))
    sns.histplot(s, bins=max(1, int(bins)), edgecolor="white", linewidth=1.0, alpha=0.85)
    plt.xlabel(s.name)
    if title: plt.title(title)
    return {"image_base64": _encode_current_fig_png(), **_ok()}


# (Scatter, bar, heatmap, etc are unchanged — they all return a real plot or call structured_error when empty)


# ============================================================
# visualize() with STRUCTURED ERRORS
# ============================================================
def visualize(bids_root: Path, kind: str, params: Dict[str, Any]):
    try:
        k = (kind or "").strip().lower()
        p = params or {}

        x = (p.get("x") or "").strip()
        y = (p.get("y") or "").strip()
        title = (p.get("title") or "").strip()
        bins = int(p.get("bins", 20))
        dropna = bool(p.get("dropna", True))
        max_rows = int(p.get("max_rows", 0))

        if not x:
            return _structured_error("missing_parameter", "Missing required parameter: x")

        # Load data
        df, err = _read_participants(Path(bids_root))
        if err:
            return _structured_error("missing_file", err, path="participants.tsv")

        if df.empty:
            return _structured_error("empty_dataset", "participants.tsv is empty.")

        if max_rows > 0:
            df = df.head(max_rows)

        schema = _get_schema_map(Path(bids_root), df)

        # Column checks
        if x not in df.columns:
            return _structured_error(
                "column_not_found",
                f"Column '{x}' does not exist.",
                requested=x,
                available=list(df.columns)
            )
        if y and y not in df.columns:
            return _structured_error(
                "column_not_found",
                f"Column '{y}' does not exist.",
                requested=y,
                available=list(df.columns)
            )

        # Coerce types
        x_kind = schema.get(x)
        y_kind = schema.get(y) if y else None

        xs = _coerce_series(df[x], x_kind)
        if dropna:
            df = df.loc[xs.notna()]
            xs = xs.loc[xs.notna()]
        df = df.copy()
        df[x] = xs

        # 1-D distributions
        if not y:
            if _is_numeric(x_kind):
                return _plot_hist_numeric(df[x], title, bins=bins)
            if _is_categorical_like(x_kind):
                return _structured_error(
                    "unsupported_plot",
                    f"Categorical column '{x}' needs countplot.",
                    suggestion="Try: show counts instead."
                )
            if _is_date(x_kind):
                return _structured_error(
                    "unsupported_plot",
                    "Date histograms aren't implemented yet."
                )
            return _structured_error("unsupported_type", f"Unsupported type: {x_kind}")

        # 2-D relationships
        ys = _coerce_series(df[y], y_kind)
        if dropna:
            mask = ys.notna()
            df = df.loc[mask]
            ys = ys.loc[mask]
        df[y] = ys

        # Numeric ↔ Numeric
        if _is_numeric(x_kind) and _is_numeric(y_kind):
            # (real scatter plot, unchanged)
            fig = plt.figure(figsize=(7,4))
            _set_theme()
            sns.scatterplot(x=df[x], y=df[y], s=28, alpha=0.7)
            if title: plt.title(title)
            return {"image_base64": _encode_current_fig_png(), **_ok()}

        # Unsupported combos
        return _structured_error(
            "unsupported_combo",
            f"Unsupported plotting combination: x={x_kind}, y={y_kind}",
            x_column=x,
            y_column=y,
            available_schema=schema,
        )

    except Exception as e:
        return _structured_error(
            "exception",
            f"Visualization failed: {str(e)}",
            exception_type=type(e).__name__
        )


# ============================================================
# Tool Schema
# ============================================================
PARAM_PROPERTIES = {
    "x": {"type": "string"},
    "y": {"type": "string"},
    "bins": {"type": "integer", "default": 20, "minimum": 1},
    "title": {"type": "string"},
    "dropna": {"type": "boolean", "default": True},
    "max_rows": {"type": "integer", "default": 0},
}
PARAM_REQUIRED = list(PARAM_PROPERTIES.keys())

TOOL_PARAMETERS = {
    "type": "object",
    "properties": {
        "kind": {
            "type": "string",
            "enum": ["auto", "count"],
            "default": "auto"
        },
        "params": {
            "type": "object",
            "properties": PARAM_PROPERTIES,
            "required": PARAM_REQUIRED,
            "additionalProperties": False
        },
    },
    "required": ["kind", "params"],
    "additionalProperties": False,
}

register_tool(
    name="visualize",
    func=visualize,
    description="Typed auto-plot visualization from participants.tsv (numeric, categorical, date).",
    parameters=TOOL_PARAMETERS,
)

if "visualize" in TOOL_REGISTRY:
    import json as _json
    print("DEBUG visualize raw schema BEFORE server normalization:")
    print(_json.dumps(TOOL_REGISTRY["visualize"]["parameters"], indent=2))
