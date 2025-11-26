# llm/executor.py
from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from tools import register_tool
from executor_opspec import ALL_OPS_META

ALL_OPS = list(ALL_OPS_META.keys())
__all__ = ["ALL_OPS", "ALL_OPS_META", "executor_run"]


# ============================================================
# Atomic library discovery
# ============================================================
def _safe_import(modpath: str):
    try:
        import importlib
        return importlib.import_module(modpath)
    except Exception:
        return None


_ATOMIC_MODULES = [
    "atomic.dataframe_ops",
    "atomic.math_ops",
    "atomic.plots_ops",
    "atomic.logic_ops",
    "atomic.bids_ops",
]


def _collect_atomic_registry() -> Dict[str, Any]:
    """
    Discover all @atomic ops.
    Built-ins are handled separately in _BUILTIN_ATOMICS.
    """
    registry: Dict[str, Any] = {}

    for modname in _ATOMIC_MODULES:
        mod = _safe_import(modname)
        if not mod:
            continue

        # Prefer explicit ATOMIC_OPS dict if present
        ops = getattr(mod, "ATOMIC_OPS", None)
        if isinstance(ops, dict):
            for k, v in ops.items():
                if callable(v):
                    registry[k] = v

        # Otherwise scan for @atomic-tagged functions
        for name in dir(mod):
            if name.startswith("_"):
                continue
            fn = getattr(mod, name)
            if callable(fn) and getattr(fn, "__atomic__", False):
                registry[name] = fn

    return registry


# ============================================================
# Hybrid table I/O
# ============================================================
def _load_participants(bids_root: Path) -> pd.DataFrame:
    for candidate in ("participants.tsv", "participants.tsv.gz", "participants.csv"):
        p = bids_root / candidate
        if p.exists():
            if p.suffix == ".gz" or p.name.endswith(".tsv.gz"):
                return pd.read_csv(p, sep="\t", compression="gzip")
            if p.suffix == ".tsv":
                return pd.read_csv(p, sep="\t")
            return pd.read_csv(p)
    raise FileNotFoundError("participants file not found in BIDS root")


def _read_inline_table(obj: Any) -> pd.DataFrame:
    if obj is None:
        raise ValueError("inline table is None")

    if isinstance(obj, list):
        return pd.DataFrame(obj)

    if isinstance(obj, dict) and "columns" in obj and "rows" in obj:
        return pd.DataFrame(obj["rows"], columns=obj["columns"])

    if isinstance(obj, str):
        from io import StringIO
        return pd.read_csv(StringIO(obj))

    raise ValueError("Unsupported inline table format")


def _table_preview(df: pd.DataFrame, n: int = 12) -> Dict[str, Any]:
    return {
        "columns": list(map(str, df.columns)),
        "n_rows": int(len(df)),
        "head": df.head(n).to_dict(orient="records"),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
    }


# ============================================================
# Execution State
# ============================================================
@dataclass
class ExecState:
    bids_root: Path
    tables: Dict[str, pd.DataFrame] = field(default_factory=dict)
    scalars: Dict[str, Any] = field(default_factory=dict)
    images: Dict[str, str] = field(default_factory=dict)
    logs: List[Dict[str, Any]] = field(default_factory=list)

    def log(self, **kw):
        self.logs.append(kw)


# ============================================================
# Planning validation
# ============================================================
_STEP_REQUIRED = {"op"}
_VAR_RX = re.compile(r"^\$[A-Za-z_][A-Za-z0-9_]*$")


def _validate_plan(plan: List[dict]) -> Tuple[bool, str]:
    if not isinstance(plan, list) or not plan:
        return False, "plan must be a non-empty list"
    for i, step in enumerate(plan):
        if not isinstance(step, dict):
            return False, f"step {i} is not an object"
        miss = _STEP_REQUIRED - set(step.keys())
        if miss:
            return False, f"step {i} missing fields: {sorted(miss)}"
        if not isinstance(step["op"], str):
            return False, f"step {i} 'op' must be string"
        if "assign" in step and not isinstance(step["assign"], str):
            return False, f"step {i} 'assign' must be string"
        if "args" in step and not isinstance(step["args"], dict):
            return False, f"step {i} 'args' must be object"
    return True, ""


# ============================================================
# Arg resolution
# ============================================================
def _resolve_value(v: Any, st: ExecState):
    if isinstance(v, str) and _VAR_RX.match(v):
        name = v[1:]
        if name in st.tables:
            return st.tables[name]
        if name in st.scalars:
            return st.scalars[name]
        if name in st.images:
            return st.images[name]
        return None

    if isinstance(v, list):
        return [_resolve_value(x, st) for x in v]
    if isinstance(v, dict):
        return {k: _resolve_value(val, st) for k, val in v.items()}
    return v


# ============================================================
# Built-in ops
# ============================================================
def _builtin_load_participants(st: ExecState, **kwargs):
    return _load_participants(st.bids_root)


def _builtin_inline_table(st: ExecState, **kwargs):
    return _read_inline_table(kwargs.get("table"))


def _builtin_head(st: ExecState, table: pd.DataFrame, n: int = 10, **_):
    return table.head(int(n))


def _builtin_describe(st: ExecState, table: pd.DataFrame, **_):
    return (
        table.describe(include="all")
        .transpose()
        .reset_index()
        .rename(columns={"index": "column"})
    )


def _builtin_to_markdown(st: ExecState, table: pd.DataFrame, max_rows: int = 50, **_):
    df = table.head(int(max_rows))
    return df.to_markdown(index=False)


def _builtin_save_image(st: ExecState, image_base64: str, name: str):
    st.images[name] = image_base64
    return {"saved": name}


def _builtin_count(st: ExecState, table: pd.DataFrame, column: Optional[str] = None, **_):
    """
    Returns the total number of rows if column is None.
    Or number of non-null values in `column`.
    """
    if column is None:
        return int(len(table))
    else:
        return int(table[column].notna().sum())

_BUILTIN_ATOMICS = {
    "load_participants": _builtin_load_participants,
    "inline_table": _builtin_inline_table,
    "head": _builtin_head,
    "describe": _builtin_describe,
    "to_markdown": _builtin_to_markdown,
    "save_image": _builtin_save_image,
    "count": _builtin_count,  
}



# ============================================================
# Auto-repair args
# ============================================================
def _auto_repair_args(op, args, meta):
    if op == "plot_hist" and "column" not in args:
        for k, v in list(args.items()):
            if isinstance(v, str) and k not in ("table", "bins"):
                args["column"] = v
                args.pop(k)
                break
    return args


# ============================================================
# Dispatcher (corrected: Option A)
# ============================================================
class AtomicDispatcher:
    def __init__(self):
        # Merge discovered atomic ops + built-in ops
        self.registry = {**_collect_atomic_registry(), **_BUILTIN_ATOMICS}

    def call(self, st: ExecState, op: str, args: Dict[str, Any]):
        if op not in self.registry:
            return {"error": f"unknown op '{op}'", "available": sorted(self.registry.keys())}

        fn = self.registry[op]

        try:
            # ============================================================
            # Option A:
            # - Built-in ops → fn(st, **args)
            # - Atomic ops   → fn(**args)
            # ============================================================
            if getattr(fn, "__atomic__", False):
                return fn(**args)
            else:
                return fn(st, **args)

        except TypeError as e:
            return {"error": f"bad arguments for '{op}': {e}"}
        except Exception as e:
            return {
                "error": f"'{op}' crashed: {e}",
                "exception": type(e).__name__,
            }


_DISPATCHER = AtomicDispatcher()
ALL_OPS = sorted(_DISPATCHER.registry.keys())


# ============================================================
# Executor core
# ============================================================
def executor_run(
    bids_root: Path,
    plan: List[Dict[str, Any]],
    inputs: Optional[Dict[str, Any]] = None,
    returns: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:

    ok, msg = _validate_plan(plan)
    if not ok:
        return {"error": f"invalid plan: {msg}"}

    st = ExecState(bids_root=Path(bids_root))
    disp = _DISPATCHER

    # Load input tables
    inputs = inputs or {}
    for name, src in (inputs.get("tables") or {}).items():
        try:
            st.tables[name] = _read_inline_table(src)
        except Exception as e:
            return {"error": f"failed to read table '{name}': {e}"}

    for k, v in (inputs.get("scalars") or {}).items():
        st.scalars[k] = v

    # Execute plan
    for i, raw_step in enumerate(plan):
        op = raw_step["op"]
        args = _resolve_value(raw_step.get("args", {}), st)
        assign = raw_step.get("assign")

        meta = ALL_OPS_META.get(op, {})
        args = _auto_repair_args(op, args, meta)

        out = disp.call(st, op, args)

        st.log(
            step=i,
            op=op,
            args=args,
            status=("ok" if not (isinstance(out, dict) and "error" in out) else "error"),
        )

        if isinstance(out, dict) and out.get("error"):
            return {
                "error": True,
                "message": f"step {i} '{op}' failed",
                "details": out,
                "logs": st.logs,
            }

        # Assign result
        if assign:
            if isinstance(out, pd.DataFrame):
                st.tables[assign] = out
            elif isinstance(out, dict) and "image_base64" in out:
                st.images[assign] = out["image_base64"]
            else:
                st.scalars[assign] = out

    # Previews for UI
    # ============================================================
    # FINAL RETURN BLOCK (STRICT, NO NaN/INF, ONLY REQUESTED VARS)
    # ============================================================

    returns = returns or {}
    vars_to_return = returns.get("vars") or []
    format_pref = returns.get("format", "auto")

    # Build minimal return structure
    final = {}

    for var in vars_to_return:
        if var in st.images:
            final[var] = {"image_base64": st.images[var]}
        elif var in st.tables:
            # only preview tables, never full tables
            final[var] = _table_preview(st.tables[var])
        elif var in st.scalars:
            final[var] = st.scalars[var]

    # Scrub NaN / Inf from all values
    import math
    def _scrub(o):
        if isinstance(o, float):
            if not math.isfinite(o):
                return None
            return o
        if isinstance(o, dict):
            return {k: _scrub(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_scrub(x) for x in o]
        return o

    final = _scrub(final)

    return {
        "ok": True,
        "result": final,
        "logs": st.logs,
    }



# ============================================================
# Tool Registration
# ============================================================
_EXECUTOR_PARAMETERS = {
    "type": "object",
    "properties": {
        "plan": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string"},
                    "args": {"type": "object", "default": {}, "additionalProperties": True},
                    "assign": {"type": "string"},
                },
                "required": ["op"],
                "additionalProperties": True,
            },
        },
        "inputs": {
            "type": "object",
            "properties": {
                "tables": {"type": "object", "additionalProperties": True, "default": {}},
                "scalars": {"type": "object", "additionalProperties": True, "default": {}},
            },
            "additionalProperties": False,
            "default": {},
        },
        "returns": {
            "type": "object",
            "properties": {
                "vars": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
                "format": {
                    "type": "string",
                    "enum": ["auto", "tables", "scalars", "images"],
                    "default": "auto",
                },
            },
            "additionalProperties": False,
            "default": {},
        },
    },
    "required": ["plan"],
    "additionalProperties": False,
}

register_tool(
    name="executor_run",
    func=executor_run,
    description="Plan+Execute runtime. Executes a JSON 'plan' against atomic ops and returns artifacts.",
    parameters=_EXECUTOR_PARAMETERS,
)
