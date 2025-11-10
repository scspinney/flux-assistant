#!/usr/bin/env python3
"""
Flux-Assistant (BIDS-aware edition)
Option C++ A2 (patched):
- Correct model-temperature routing
- No repair-pass for visualization tool-only calls on restricted models
- No temperature for gpt-5 / gpt-4o / gpt-4.1 (they only support default temp=1)
- Temperature=0 only for mini/nano-level models
- Hardened logic around repair pass
"""

from __future__ import annotations
import copy
import importlib
import json
import os
import re
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

from fastapi.responses import StreamingResponse
import asyncio


import numpy as np  # noqa: F401
import pandas as pd  # noqa: F401
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
#from openai import BadRequestError, OpenAI
from openai import AsyncOpenAI, BadRequestError

from pydantic import BaseModel
from executor import ALL_OPS, ALL_OPS_META
from trace_utils.viewer import register_trace_routes

# ============================================================
# CONFIG
# ============================================================
API_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
FAST_MODEL = "gpt-4o-mini"   # fastest stable model
EXPLAIN_MODEL = "gpt-4o"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY")

# Comma-separated whitelist env, with sane defaults
_ALLOWED = os.getenv(
    "OPENAI_ALLOWED_MODELS",
    "gpt-5,gpt-5-mini,gpt-4o,gpt-4o-mini,gpt-4.1,gpt-4.1-mini"
)
ALLOWED_MODELS = {m.strip() for m in _ALLOWED.split(",") if m.strip()}

#client = OpenAI(api_key=OPENAI_API_KEY)
client = AsyncOpenAI(api_key=OPENAI_API_KEY)

BIDS_ROOT = Path(os.getenv("BIDS_ROOT", "/bids"))
LOG_FILE = "/tmp/flux-assistant.log"

_VISUAL_INTENT_CACHE = {}
_COLUMNS_HINT_CACHE = None

# ============================================================
# PROMPTS
# ============================================================
LLM_SYSTEM_PROMPT = """
You are the Flux-Assistant inside the BIDS-Flux Dash app.

Rules:
1) ALWAYS call a tool when one is available.
2) BEFORE calling any tool, your assistant message MUST begin with a single JSON object:
   {"latent_analysis": {...}}
3) latent_analysis must include at minimum:
   - intent.visualize (true/false)
   - variables (columns you think are relevant)
   - plot.kind and plot.params (even if you won't plot)
   - notes (brief reasoning)
4) That latent JSON is NOT part of tool args; it's for logging only.
5) If the user is asking ABOUT visualization capabilities (not asking to render), set visualize=false.
"""

VISUAL_INTENT_SYSTEM_PROMPT = """
Classify whether the user is requesting an actual rendered visualization.

Return ONLY one exact token:
- "visualize"
- "no_visualize"
"""

REPAIR_TOOL_ERROR_SYSTEM_PROMPT = """
You attempted a tool call that failed. Produce exactly ONE corrected tool call.

Rules:
- No invented columns.
- For visualization: follow column types from schema.
- Typed rules:
    numeric→histogram (x only)
    categorical→count bar (x only)
    numeric×numeric→scatter
    categorical×numeric→boxplot
    date→resampled line plots
- Fix minimally; do not redesign the request.

Return only a single function call via tools.
"""


COLUMNS_HINT_TEMPLATE = """
Use only these participants columns and types:

{schema_json}

Guidance:
- Treat boolean-like as categories unless otherwise required.
- Strings/enums are categories.
- Dates are dates; resample instead of binning.
- For SQL: exact column names only.
- For plots: follow type rules.
"""

USER_FRIENDLY_ERROR_PROMPT = """
Provide a short explanation (<120 words) of why the visualization failed and one or two ways to fix it.
Do NOT invent columns. If possible, propose ONE corrected tool call in JSON {kind, params}.
"""


# ============================================================
# STAGE-2 (clean-up/explain) PROMPT  ⟶ REPLACE the previous STAGE2_SYSTEM_PROMPT
# ============================================================
STAGE2_SYSTEM_PROMPT = """
You are Stage-2 for Flux-Assistant. Your job is to convert the tool output into a short, clear user-facing message.

Special rule for images:
- If the tool output represents a plot or figure, produce:
  1) A one-line caption
  2) Two short bullets summarizing what the plot shows
  3) Stay grounded in the provided metadata only; do not hallucinate values
  4) Do NOT include any Markdown image tags like ![...](...). Only output the caption and bullet points as plain Markdown text.

General rules:
1) Answer the question directly in ≤1 sentence.
2) Optionally add a tiny markdown table ONLY if it clarifies the answer.
3) For optional details, use a collapsible block:
   <details><summary>Details</summary>
   ...
   </details>
4) Never list all columns unless the user explicitly requests column lists.
5) Never hallucinate fields not present in schema or tool output.
6) If the tool returned an error, briefly explain what failed and give 1 fix.
7) Keep total output under ~120 words unless asked for more.

Follow-up suggestion rule:
After completing your main answer, add exactly ONE short follow-up suggestion
(unless the user explicitly requested none). Keep it under 12 words.
"""

def _sse_event(event: str, data: Any) -> str:
    try:
        payload = json.dumps(json_safe(data), ensure_ascii=False)
    except Exception:
        payload = str(data)
    return f"event: {event}\n" + f"data: {payload}\n\n"




# ============================================================
# JSON SAFE
# ============================================================
def json_safe(obj: Any):
    try:
        json.dumps(obj)
        return obj
    except Exception:
        if isinstance(obj, dict):
            return {k: json_safe(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [json_safe(x) for x in obj]
        if hasattr(obj, "__dict__"):
            return json_safe(obj.__dict__)
        return str(obj)

# ============================================================
# LOGGING
# ============================================================
def jlog(event: str, request_id: str, **fields):
    rec = {"ts": time.time(), "level": "INFO", "event": event,
           "request_id": request_id, **fields}
    line = json.dumps(json_safe(rec), ensure_ascii=False)
    print(line)
    try:
        with open(LOG_FILE, "a") as f: f.write(line + "\n")
    except Exception:
        pass

def jerr(event: str, request_id: str, error: str, **fields):
    rec = {"ts": time.time(), "level": "ERROR", "event": event,
           "request_id": request_id, "error": error, **fields}
    line = json.dumps(json_safe(rec), ensure_ascii=False)
    print(line)
    try:
        with open(LOG_FILE, "a") as f: f.write(line + "\n")
    except Exception:
        pass

# ============================================================
# FASTAPI
# ============================================================
app = FastAPI(title="Flux-Assistant API", version="1.8-tempfix-A")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_headers=["*"],
    allow_methods=["*"],
)

# ============================================================
# TRACE: structured per-request event collector
# ============================================================

from trace_utils.viewer import register_trace_routes   # ✅ OK here
from fastapi.responses import JSONResponse


# ✅ In-memory trace store (request_id -> list of events)
_TRACE: Dict[str, List[Dict[str, Any]]] = {}

def trace_push(request_id: str, event: str, **fields):
    """Append a structured event to the trace log for this request."""
    safe_fields = {k: json_safe(v) for k, v in fields.items()}
    _TRACE.setdefault(request_id, []).append({
        "ts": time.time(),
        "event": event,
        **safe_fields
    })


def trace_get(request_id: str) -> List[Dict[str, Any]]:
    """Retrieve a sanitized list of events for a request."""
    return json_safe(_TRACE.get(request_id, []))


def trace_clear(request_id: str):
    """Remove a trace session completely."""
    _TRACE.pop(request_id, None)

# Register /trace, /trace/{id}, /trace/view/{id}
register_trace_routes(app, _TRACE)


# ============================================================
# TOOL LOADING
# ============================================================
import executor 
import tools  # noqa: E402

def _import_all_tools() -> Dict[str, str]:
    out = {}
    p = Path(tools.__file__).parent
    for py in p.glob("*.py"):
        if py.name == "__init__.py":
            continue
        try:
            importlib.import_module(f"tools.{py.stem}")
            out[py.name] = "ok"
        except Exception as e:
            out[py.name] = f"error:{e}"
    return out

import_results = _import_all_tools()
TOOL_REGISTRY = tools.TOOL_REGISTRY
jlog("tools_loaded", "-", count=len(TOOL_REGISTRY), import_results=import_results)


# ============================================================
# PARTICIPANTS COLUMNS + TYPES
# ============================================================
_COLUMNS_CACHE: Dict[str, List[str]] = {}
_SCHEMA_CACHE: Dict[str, List[Dict[str, str]]] = {}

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

def _read_participants_df(path: Path) -> pd.DataFrame:
    if path.suffix == ".gz" or path.name.endswith(".tsv.gz"):
        return pd.read_csv(path, sep="\t", compression="gzip")
    if path.suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)

def _load_participants_columns(bids_root: Path) -> List[str]:
    key = str(bids_root.resolve())
    if key in _COLUMNS_CACHE:
        return _COLUMNS_CACHE[key]
    candidates = [
        bids_root / "participants.tsv",
        bids_root / "participants.tsv.gz",
        bids_root / "participants.csv",
    ]
    cols: List[str] = []
    for p in candidates:
        if not p.exists():
            continue
        try:
            df = _read_participants_df(p)
            cols = [str(c) for c in df.columns if str(c).strip()]
            break
        except Exception as e:
            jerr("participants_columns_read_error", "-", error=f"{p}: {e}")
    cols_sorted = sorted(dict.fromkeys(cols)) if cols else []
    _COLUMNS_CACHE[key] = cols_sorted
    return cols_sorted

def _load_participants_schema(bids_root: Path) -> List[Dict[str, str]]:
    """
    Preferred: tools.query_tools.get_participants_schema() / PARTICIPANTS_SCHEMA
    Fallback: infer from file.
    """
    key = str(bids_root.resolve())
    if key in _SCHEMA_CACHE:
        return _SCHEMA_CACHE[key]

    hardcoded: List[Dict[str, str]] | None = None
    try:
        qt = importlib.import_module("tools.query_tools")
        if hasattr(qt, "get_participants_schema") and callable(qt.get_participants_schema):
            val = qt.get_participants_schema()
            if isinstance(val, (list, tuple)):
                hardcoded = [dict(name=str(d["name"]), type=str(d["type"])) for d in val]
        elif hasattr(qt, "PARTICIPANTS_SCHEMA"):
            val = getattr(qt, "PARTICIPANTS_SCHEMA")
            if isinstance(val, (list, tuple)):
                hardcoded = [dict(name=str(d["name"]), type=str(d["type"])) for d in val]
    except Exception as e:
        jerr("participants_schema_hardcoded_import_error", "-", error=str(e))

    if hardcoded:
        result = sorted(hardcoded, key=lambda d: d["name"])
        _SCHEMA_CACHE[key] = result
        return result

    # Fallback infer
    candidates = [
        bids_root / "participants.tsv",
        bids_root / "participants.tsv.gz",
        bids_root / "participants.csv",
    ]
    df = None
    for p in candidates:
        if not p.exists():
            continue
        try:
            df = _read_participants_df(p)
            break
        except Exception as e:
            jerr("participants_schema_read_error", "-", error=f"{p}: {e}")

    schema: List[Dict[str, str]] = []
    if df is not None:
        for col in df.columns:
            t = _dtype_to_simple(df[col].dtype, col)
            schema.append({"name": str(col), "type": t})
    result = sorted(schema, key=lambda d: d["name"])
    _SCHEMA_CACHE[key] = result
    return result

# ============================================================
# VISUALIZATION INTENT & TOOL FILTERING
# ============================================================
_POS_RX = re.compile(
    r"\b(plot|graph|chart|figure|visuali[sz]e|draw|show|hist|histogram|scatter|violin|"
    r"box\s*plot|line\s*plot|heat\s*map|heatmap|density|kde|bar\s*plot)\b",
    re.IGNORECASE,
)
_NEG_META_RX = re.compile(
    r"\b(what|which|kinds?|types?|how|can|could|do\s+you|examples?|about|capabilit(?:y|ies))\b.*"
    r"\b(plot|plots|graphs?|charts?)\b",
    re.IGNORECASE,
)

def _regex_sanity(text: str):
    txt = text.lower()
    if _NEG_META_RX.search(txt):
        return ("regex_meta", False)
    if _POS_RX.search(txt):
        return ("regex_positive", True)
    return None

def _select_model(requested: Optional[str]) -> str:
    if requested and requested in ALLOWED_MODELS:
        return requested
    # default to FAST_MODEL not API_MODEL
    return FAST_MODEL


# ============================================================
# ASYNC INTENT CLASSIFIER (LLM-based)
# ============================================================
_INTENT_CACHE = {}  # will be expanded later when you ask

async def _intent_classifier(user_msg: str) -> dict:
    """
    Classify user intent so we know whether to expose dataset tools.
    Returns: {"intent": "..."}
    """
    key = user_msg.strip().lower()
    if key in _INTENT_CACHE:
        return _INTENT_CACHE[key]

    classifier_prompt = f"""
You are a tool-use intent classifier.

Classify the user query into exactly ONE of:
- "conceptual" : definition, explanation, theory, "what is X", "explain".
- "data_query" : asking about participants, columns, dataset, subjects, counts.
- "operation" : request to compute, list, plot, filter, visualize, run analysis.
- "capability_question" : asking what tools exist, how to use them, or capabilities.

Respond ONLY in strict JSON:
{{"intent": "<label>"}}

User query:
{user_msg}
"""

    try:
        r = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": classifier_prompt}
            ],
            temperature=0,
        )
        out = (r.choices[0].message.content or "").strip()
        parsed = json.loads(out)
    except Exception:
        parsed = {"intent": "conceptual"}  # safe default

    _INTENT_CACHE[key] = parsed
    return parsed


def _is_visual_tool(name: str) -> bool:
    """
    True if name corresponds to any atomic plotting tool.
    """
    return name in {
        "plot_hist",
        "plot_count",
        "plot_scatter",
        "plot_line",
        "plot_heatmap",
    }



async def _eligible_tools(text: str, model_override: Optional[str] = None):
    """
    Determine which tools are eligible for this turn.
    Logic:
      1) Block tools for conceptual/capability questions
      2) Detect visualization intent (regex + classifier)
      3) Filter by each tool's guard() function
      4) Visualization → allow atomic plotting tools (+ executor_run)
      5) Non-visual → allow all non-plot tools (+ executor_run)
    """

    # ------------------------------------------------------
    # 1. Intent classification
    # ------------------------------------------------------
    intent_obj = await _intent_classifier(text)
    intent = intent_obj.get("intent", "conceptual")

    # ------------------------------------------------------
    # 2. Block tools entirely for conceptual questions
    # ------------------------------------------------------
    if intent in {"conceptual", "capability_question"}:
        return {}, False, {
            "method": "intent_llm",
            "intent": intent,
            "visual": False
        }

    # ------------------------------------------------------
    # 3. Visualization detection (regex sanity)
    # ------------------------------------------------------
    sanity = _regex_sanity(text or "")
    wants_visual = bool(sanity and sanity[1])

    # ------------------------------------------------------
    # 4. Apply guard filters
    # ------------------------------------------------------
    allowed = {}
    for name, meta in TOOL_REGISTRY.items():
        guard = meta.get("guard")
        if guard:
            try:
                if not guard({"BIDS_ROOT": str(BIDS_ROOT)}):
                    continue
            except Exception:
                continue
        allowed[name] = meta

    # ------------------------------------------------------
    # 5. Visualization intent → expose atomic plot_* functions
    # ------------------------------------------------------
    if wants_visual:
        visual_subset = {}

        for name, meta in allowed.items():
            # keep all atomic plot tools
            if _is_visual_tool(name):
                visual_subset[name] = meta

        # executor_run is ALWAYS allowed as fallback
        if "executor_run" in allowed:
            visual_subset["executor_run"] = allowed["executor_run"]

        return visual_subset, True, {
            "method": "intent_llm + regex",
            "intent": intent,
            "visual": True,
            "tools": list(visual_subset.keys())
        }

    # ------------------------------------------------------
    # 6. Non-visual ops
    # ------------------------------------------------------
    op_subset = {}

    for name, meta in allowed.items():
        # skip atomic plotting functions
        if _is_visual_tool(name):
            continue
        op_subset[name] = meta

    # executor_run always stays
    if "executor_run" in allowed:
        op_subset["executor_run"] = allowed["executor_run"]

    return op_subset, False, {
        "method": "intent_llm",
        "intent": intent,
        "visual": False,
        "tools": list(op_subset.keys())
    }

#=========================================================
# NORMALIZE TOOL SCHEMAS → OpenAI
# ============================================================
def _normalize_parameters(schema: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(schema, dict):
        return schema
    typ = schema.get("type")

    # Only normalize objects that ALREADY define properties; leave free-form objects alone.
    if typ == "object":
        if "properties" in schema:
            schema.setdefault("properties", {})
            schema.setdefault("required", [])
            # Only set additionalProperties if caller specified it; don't force False globally
            if "additionalProperties" not in schema:
                schema["additionalProperties"] = False
            for k, v in list(schema["properties"].items()):
                schema["properties"][k] = _normalize_parameters(v)

    if typ == "array" and "items" in schema:
        schema["items"] = _normalize_parameters(schema["items"])

    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            schema[key] = [_normalize_parameters(s) for s in schema[key]]
    return schema

def _to_openai_tool_specs(subset: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for name, meta in subset.items():
        raw_params = meta.get("parameters", {"type": "object", "properties": {}, "required": []})
        jlog("debug_tool_raw_params", "-", tool=name, raw=raw_params)
        params = _normalize_parameters(copy.deepcopy(raw_params))
        jlog("debug_tool_norm_params", "-", tool=name, normalized=params)
        entry = {
            "type": "function",
            "function": {
                "name": name,
                "description": meta.get("description", name),
                "parameters": params,
                #"strict": True,
            },
        }
        jlog("debug_tool_final_entry", "-", tool=name, entry=entry)
        specs.append(entry)
    return specs

# ============================================================
# MODELS & DIAGNOSTICS
# ============================================================
class ChatRequest(BaseModel):
    message: str
    history: List[Dict[str, Any]] | None = None
    model: Optional[str] = None  # per-request override (whitelisted)

@app.get("/diagnostics")
def diagnostics():
    return {
        "bids_root": str(BIDS_ROOT),
        "tools": list(TOOL_REGISTRY.keys()),
        "import_results": import_results,
        "participants_columns": _load_participants_columns(BIDS_ROOT),
        "participants_schema": _load_participants_schema(BIDS_ROOT),
        "allowed_models": sorted(ALLOWED_MODELS),
        "default_model_config": {"API_MODEL": API_MODEL, "FAST_MODEL": FAST_MODEL},
        "visual_intent_cache_size": len(_VISUAL_INTENT_CACHE),
    }

@app.get("/logs")
def get_logs():
    try:
        with open(LOG_FILE) as f:
            return {"lines": f.readlines()[-300:]}
    except Exception:
        return {"lines": []}

# ============================================================
# STRIP LATENT ANALYSIS JSON HEADER
# ============================================================

def _strip_markdown_images(md: str) -> str:
    if not md:
        return md
    # Remove lines starting with ![...](
    return re.sub(r'!\[.*?\]\(.*?\)', '', md).strip()




def _strip_latent(text: str):
    """
    Remove a leading JSON object containing {"latent_analysis": ...}
    Return: (remaining_text, latent_obj_or_None)
    """
    if not text:
        return text, None

    s = text.lstrip()

    # If the content does not start with a JSON object, nothing to strip
    if not s or s[0] != "{":
        return text, None

    # ----------------------------
    # FAST PATH: try first line only
    # ----------------------------
    line = s.split("\n", 1)[0]
    try:
        obj = json.loads(line)
        if isinstance(obj, dict) and "latent_analysis" in obj:
            # Strip exactly the JSON line, keep the remainder
            return s[len(line):].lstrip(), obj
    except Exception:
        pass

    # ----------------------------
    # FALLBACK: full bracket matching
    # ----------------------------
    depth = 0
    end = None
    for i, ch in enumerate(s):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break

    if end:
        try:
            obj = json.loads(s[:end])
            if isinstance(obj, dict) and "latent_analysis" in obj:
                return s[end:].lstrip("\n"), obj
        except Exception:
            pass

    # Not latent JSON
    return text, None



# ============================================================
# VISUALIZE ARG SANITIZER & ERROR CHECK
# ============================================================
_FAKE_COUNT_WORDS = {"count", "counts", "frequency", "frequencies", "freq", "n"}

def _maybe_sanitize_tool_args(fn_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if fn_name != "visualize":
        return args
    try:
        new_args = copy.deepcopy(args)
        params = new_args.get("params") or {}
        if not isinstance(params, dict):
            params = {}

        y = (params.get("y") or "").strip().lower()
        if y in _FAKE_COUNT_WORDS:
            params["y"] = ""

        kind = (new_args.get("kind") or "").strip().lower()
        if kind not in {"auto", "count"}:
            new_args["kind"] = "auto"

        new_args["params"] = params
        return new_args
    except Exception:
        return args


def _tool_result_has_error(payload: Any) -> Tuple[bool, str]:
    try:
        if isinstance(payload, dict) and payload.get("error"):
            return True, str(payload.get("error"))
    except Exception:
        pass
    return False, ""

# ============================================================
# USER-FRIENDLY ERROR EXPLAINER
# ============================================================

# ============================================================
# USER-FRIENDLY ERROR EXPLAINER  (ASYNC)
# ============================================================
async def _user_explain_error(
    schema: List[Dict[str, str]],
    user_msg: str,
    last_args: Dict[str, Any] | None,
    tool_error: str,
) -> str:
    try:
        schema_json = json.dumps(schema, ensure_ascii=False)
        snippets = [
            {"role": "system", "content": USER_FRIENDLY_ERROR_PROMPT},
            {"role": "system", "content": f"Participants schema:\n{schema_json}"},
            {"role": "user", "content": f"User request:\n{user_msg}"},
            {"role": "user", "content": f"Last tool args (if any):\n{json.dumps(last_args or {}, ensure_ascii=False)}"},
            {"role": "user", "content": f"Tool error:\n{tool_error}"},
        ]
        stage2_model = EXPLAIN_MODEL if (EXPLAIN_MODEL in ALLOWED_MODELS) else FAST_MODEL
        
        r = await client.chat.completions.create(
            model=stage2_model,
            messages=snippets,
        )
        return (r.choices[0].message.content or "").strip()
    except Exception:
        return (
            f"Plot failed ({tool_error}). Try valid columns from participants.tsv; "
            f"start simple (e.g., categorical x with empty y)."
        )

# ============================================================
# PROMPT BUILDER
# ============================================================
def build_prompt(
    *,
    user_msg: str,
    intent_label: str,
    wants_visual: bool,
    elig_tools: Dict[str, Any],
    cols_hint: str,
    latent_header: str,
    history: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, str]]:
    """
    Construct the full first-pass prompt for the model.

    Fixes:
    - Removes latent-analysis headers from history.
    - Removes all system messages from history replay.
    - Removes corrupted image-history entries with missing fields.
    - Ensures follow-up suggestion rules fire ONLY on natural-language turns.
    - Ensures visualization enforcement messages are injected correctly.
    """

    messages: List[Dict[str, str]] = []

    # ------------------------------------------------------
    # (A) Visualization enforcement (only when producing a plot)
    # ------------------------------------------------------
    if wants_visual and elig_tools:
        messages.append({
            "role": "system",
            "content": (
                "The user is requesting a visualization.\n"
                "You MUST call a visualization-capable tool (e.g., executor_run).\n\n"
                "When producing executor_run tool calls for any visualization:\n"
                "- ALWAYS include a top-level `returns` object.\n"
                "- ALWAYS set: \"format\": \"images\"\n"
                "- ALWAYS include all variables assigned by plotting ops in `vars`.\n"
                "- NEVER omit `returns`.\n"
            ),
        })

    # ------------------------------------------------------
    # (B) Core system prompt
    # ------------------------------------------------------
    messages.append({"role": "system", "content": LLM_SYSTEM_PROMPT})

    # ------------------------------------------------------
    # (C) Follow-up-suggestion rules (only apply when NOT visual)
    # ------------------------------------------------------
    messages.append({
        "role": "system",
        "content": (
            "Follow-up suggestion rules:\n"
            "- ONLY produce a follow-up suggestion when intent.visualize == false.\n"
            "- NEVER add follow-up suggestions inside or after tool calls.\n"
            "- NEVER add suggestions during visualization turns.\n"
            "- A follow-up suggestion must be short (<12 words).\n"
        ),
    })

    # ------------------------------------------------------
    # (D) Atomic ops injection
    # ------------------------------------------------------
    messages.append({
        "role": "system",
        "content": (
            "Atomic operations available for JSON execution plans:\n\n"
            + json.dumps(ALL_OPS_META, indent=2)
            + "\n\nRules:\n"
              "1. Never invent operation names.\n"
              "2. Never invent argument names.\n"
              "3. Load tables before using them.\n"
              "4. Visualization ops MUST have a valid `returns` spec.\n"
        ),
    })

    # ------------------------------------------------------
    # (E) Participants schema / column-type hints
    # ------------------------------------------------------
    messages.append({"role": "system", "content": cols_hint})

    # ------------------------------------------------------
    # (F) Latent-analysis header (assistant-role)
    #
    # AND removed on replay later.
    # ------------------------------------------------------
    messages.append({"role": "assistant", "content": latent_header})

    # ------------------------------------------------------
    # (G) Clean history before replaying
    # ------------------------------------------------------
    if history:
        cleaned_hist = []
        for h in history:

            # Skip injected latent JSON blocks
            if (
                h.get("role") == "assistant"
                and isinstance(h.get("content"), str)
                and h.get("content", "").lstrip().startswith("{\"latent_analysis\"")
            ):
                continue

            # Skip system entries entirely
            if h.get("role") == "system":
                continue

            # Skip corrupted image entries
            if h.get("type") == "image" and "image_base64" not in h:
                continue

            cleaned_hist.append(h)

        # Replay safe history
        for h in cleaned_hist:
            # History entries are user or assistant messages only
            if "role" in h and "content" in h:
                messages.append({
                    "role": h["role"],
                    "content": h["content"]
                })

    # ------------------------------------------------------
    # (H) User message
    # ------------------------------------------------------
    messages.append({"role": "user", "content": user_msg})

    return messages

# ============================================================
# RESPONSE BUILDERS
# ============================================================
def _build_image_first_response(payload: Dict[str, Any],
                                caption: str,
                                include_legacy: bool = True) -> Dict[str, Any]:
    """
    Return a stable, UI-friendly envelope for image results.
    Frontend expects: type='image', image_base64, content(=caption).
    """
    img_b64 = payload.get("image_base64")
    resp = {
        "role": "assistant",
        "type": "image",
        "image_base64": img_b64,
        "content": caption or "Generated plot.",
    }
    if include_legacy and img_b64:
        resp["image_base64"] = img_b64
    return resp

def _build_image_with_text(payload: Dict[str, Any], explanation_md: str | None, title: str | None = None) -> Dict[str, Any]:
    resp = _build_image_first_response(payload, title or payload.get("title") or "Generated plot.", True)
    if explanation_md:
        resp["explanation_md"] = explanation_md.strip()
    return resp


def _wrap_tool_result_for_ui(result: Any) -> Dict[str, Any]:
    """
    Always return a stable 'tool_result' envelope.
    - 'content' carries the raw object (dict/list/string) so the front-end can
      decide how to render (markdown table, JSON codeblock, etc.).
    - 'raw' is kept for debugging if you want; safe to omit if not needed.
    """
    return {
        "role": "assistant",
        "type": "tool_result",
        "content": result,   # keep raw; frontend will pretty it (_toolresult_to_markdown)
        "raw": result,       # optional but useful during dev
    }

# ============================================================
# Stage-2 LLM refinement
# ============================================================
async def _call_llm_stage2_stream(
    request_id: str,
    tool_name: str,
    tool_args: dict,
    tool_output: Any,
    model: str,
    system_prompt: str,
    user_msg: str,
):
    # Prepare messages (same as non-stream)
    try:
        if isinstance(tool_output, str):
            tool_output_str = tool_output
        else:
            tool_output_str = json.dumps(tool_output, ensure_ascii=False)
    except Exception:
        tool_output_str = str(tool_output)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
        {
            "role": "assistant",
            "content": (
                f"I executed the tool '{tool_name}' with arguments:\n"
                f"{json.dumps(tool_args, ensure_ascii=False)}\n"
                "Here is the result."
            ),
        },
        {"role": "user", "content": "Tool output:\n" + tool_output_str},
    ]

    # Stream explanation tokens
    if model.lower() in {"gpt-5", "gpt-4o", "gpt-4.1"}:
        kwargs = {"model": model, "messages": messages, "stream": True}
    else:
        kwargs = {"model": model, "messages": messages, "temperature": 0.7, "stream": True}

    stream = await client.chat.completions.create(**kwargs)
    full_text = []
    async for chunk in stream:
        delta = (chunk.choices[0].delta.content or "")
        if not delta:
            continue
        full_text.append(delta)
        # Strip latent blocks / images client-side; we just stream raw deltas
        yield _sse_event("delta_explanation", {"delta": delta})

    text = "".join(full_text).strip()
    text, _ = _strip_latent(text)
    text = _strip_markdown_images(text)

    # Final summary payload
    yield _sse_event("explanation_complete", {"text": text})



async def _call_llm_stage2(
    request_id: str,
    tool_name: str,
    tool_args: dict,
    tool_output: Any,
    model: str,
    system_prompt: str,
    user_msg: str,
):
    """
    Stage-2 explainer:
    - Takes raw tool output
    - Produces a SHORT natural-language explanation only
    - NEVER inserts images
    - ALWAYS strips latent JSON blocks
    - ALWAYS strips markdown image tags
    - Logs everything cleanly
    """

    trace_push(request_id, "stage2_begin", tool=tool_name)

    # ------------------------------------------------------
    # Serialize tool output safely
    # ------------------------------------------------------
    try:
        if isinstance(tool_output, str):
            tool_output_str = tool_output
        else:
            tool_output_str = json.dumps(tool_output, ensure_ascii=False)
    except Exception:
        tool_output_str = str(tool_output)

    # ------------------------------------------------------
    # Build Stage-2 prompt correctly
    # ------------------------------------------------------
    # The correct ordering:
    #  system → user request → assistant (tool executed) → user (here is output)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
        {
            "role": "assistant",
            "content": (
                f"I executed the tool '{tool_name}' with arguments:\n"
                f"{json.dumps(tool_args, ensure_ascii=False)}\n"
                "Here is the result."
            ),
        },
        {"role": "user", "content": "Tool output:\n" + tool_output_str},
    ]

    trace_push(request_id, "stage2_messages", messages=messages)

    # ------------------------------------------------------
    # Collect images if tool_output contains them (frontend decides how to display)
    # ------------------------------------------------------
    image_bundle = {}
    try:
        if isinstance(tool_output, dict):
            inner = tool_output.get("result", tool_output)
            if isinstance(inner, dict):
                for k, v in inner.items():
                    if isinstance(v, dict) and "image_base64" in v:
                        image_bundle[k] = v
    except Exception:
        pass

    # ------------------------------------------------------
    # Choose model without invalid temp settings
    # ------------------------------------------------------
    if model.lower() in {"gpt-5", "gpt-4o", "gpt-4.1"}:
        kwargs = {"model": model, "messages": messages}
    else:
        kwargs = {"model": model, "messages": messages, "temperature": 0.7}

    # ------------------------------------------------------
    # Call stage-2 LLM
    # ------------------------------------------------------
    try:
        resp = await client.chat.completions.create(**kwargs)
        text = (resp.choices[0].message.content or "").strip()

        # ✅ strip latent JSON
        text, _ = _strip_latent(text)

        # ✅ strip markdown images (no ![](...) allowed)
        text = _strip_markdown_images(text)

        trace_push(request_id, "stage2_finish", preview=text[:200])

        payload = {
            "role": "assistant",
            "type": "final",   # Stage-2 ALWAYS returns final
            "content": text,
            "explanation_md": text,
            "trace_id": request_id,
        }

        # ✅ pass images through (frontend decides how to show)
        if image_bundle:
            payload["images"] = image_bundle

        return payload

    except Exception as e:
        # --------------------------------------------------
        # Failure fallback (but tool itself executed OK)
        # --------------------------------------------------
        jerr("stage2_cleanup_fail", request_id, error=str(e))
        trace_push(request_id, "stage2_error", error=str(e))

        fallback = (
            "Tool ran successfully, but explanation failed. "
            "Raw tool output returned below."
        )

        return {
            "role": "assistant",
            "type": "final",
            "content": fallback,
            "raw_tool_output": tool_output,
            "trace_id": request_id,
        }

# ============================================================
# CHAT ENDPOINT  — Option C (always Stage-2 explain)
# ============================================================
@app.post("/chat")
async def chat(req: ChatRequest, request: Request):
    request_id = str(uuid.uuid4())
    jlog("chat_start", request_id, message=req.message)
    trace_push(request_id, "chat_start", message=req.message)

    user_msg = (req.message or "").strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Empty message")

    # ------------------------------------------------------
    # 1) Model selection
    # ------------------------------------------------------
    selected_model = _select_model(req.model)
    sel_l = selected_model.lower()
    jlog("model_selected", request_id, requested=req.model, used=selected_model)
    trace_push(request_id, "model_selected", requested=req.model, used=selected_model)

    # ------------------------------------------------------
    # 2) Participants schema (cached)
    # ------------------------------------------------------
    global _COLUMNS_HINT_CACHE
    schema = _load_participants_schema(BIDS_ROOT)

    if _COLUMNS_HINT_CACHE is None:
        schema_json = json.dumps(schema, ensure_ascii=False)
        _COLUMNS_HINT_CACHE = COLUMNS_HINT_TEMPLATE.format(schema_json=schema_json)

    cols_hint = _COLUMNS_HINT_CACHE

    # ------------------------------------------------------
    # 3) Intent classification
    # ------------------------------------------------------
    intent_obj = await _intent_classifier(user_msg)
    intent_label = intent_obj.get("intent", "conceptual")
    jlog("intent_classified", request_id, intent=intent_label)
    trace_push(request_id, "intent_classified", intent=intent_label)

    # ------------------------------------------------------
    # 4) Eligible tools (intent + regex)
    # ------------------------------------------------------
    elig, wants_visual, intent_meta = await _eligible_tools(user_msg, req.model)
    tool_specs = _to_openai_tool_specs(elig)

    jlog("eligible_tools", request_id,
         wants_visual=wants_visual,
         tools=list(elig.keys()),
         intent=intent_meta)

    trace_push(request_id, "eligible_tools",
               wants_visual=wants_visual,
               tools=list(elig.keys()),
               intent=intent_meta)

    # ------------------------------------------------------
    # 5) Latent JSON header
    # ------------------------------------------------------
    latent_header = json.dumps({
        "latent_analysis": {
            "intent": intent_label,
            "visualize": wants_visual,
            "tools_available": list(elig.keys()),
            "atomic_ops": ALL_OPS,
            "notes": "classifier + regex gate + atomic ops injected",
        }
    }, ensure_ascii=False)

    # ------------------------------------------------------
    # 6) Build first-pass prompt
    # ------------------------------------------------------
    messages = build_prompt(
        user_msg=user_msg,
        intent_label=intent_label,
        wants_visual=wants_visual,
        elig_tools=elig,
        cols_hint=cols_hint,
        latent_header=latent_header,
        history=req.history,
    )

    # ------------------------------------------------------
    # 7) OpenAI request
    # ------------------------------------------------------
    kwargs = {"model": selected_model, "messages": messages}

    if tool_specs:
        kwargs["tools"] = tool_specs
        kwargs["tool_choice"] = (
            {"type": "function", "function": {"name": list(elig.keys())[0]}}
            if len(tool_specs) == 1 else "required"
        )

    if sel_l not in {"gpt-5", "gpt-4o", "gpt-4.1"}:
        kwargs["temperature"] = 0.0

    jlog("openai_request_built", request_id, tool_choice=kwargs.get("tool_choice"))
    trace_push(request_id, "openai_request_built", tool_choice=kwargs.get("tool_choice"))

    try:
        trace_push(request_id, "openai_firstpass_messages", messages=messages)
        first = await client.chat.completions.create(**kwargs)
    except BadRequestError as e:
        jerr("openai_bad_request", request_id, error=str(e),
             traceback=traceback.format_exc())
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        jerr("internal_server_error_openai", request_id, error=str(e),
             traceback=traceback.format_exc())
        raise HTTPException(status_code=500, detail="Upstream LLM error")

    first_msg = first.choices[0].message

    trace_push(request_id, "openai_firstpass_response",
               response=first.model_dump() if hasattr(first, "model_dump")
               else str(first)[:5000])

    # ======================================================
    # 9) TOOL CALL PATH
    # ======================================================
    if getattr(first_msg, "tool_calls", None):

        # ✅ FIX: isolate the final tool call, do NOT overwrite in loop
        # -------------------------------------------------------------
        tool_calls = first_msg.tool_calls
        tc = tool_calls[-1]  # last call is the actual instruction
        fn_name = tc.function.name

        try:
            last_args = json.loads(tc.function.arguments or "{}")
        except Exception:
            last_args = {}

        last_args = _maybe_sanitize_tool_args(fn_name, json_safe(last_args))

        jlog("tool_call", request_id, tool=fn_name, args=last_args)
        trace_push(request_id, "tool_call", tool=fn_name, args=last_args)

        func = elig.get(fn_name, {}).get("func")

        if not func:
            last_result = {"error": f"Unknown tool {fn_name}"}
        else:
            try:
                last_result = func(BIDS_ROOT, **last_args)
                trace_push(request_id, "tool_result_raw",
                           tool=fn_name, result=last_result)
            except TypeError:
                last_result = func(BIDS_ROOT)
            except Exception as ex:
                last_result = {"error": f"{fn_name} crashed: {ex}"}

        # ------------------------------------------------------
        # IMAGE UNWRAP CASE
        # ------------------------------------------------------
        if (
            isinstance(last_result, dict)
            and len(last_result) == 1
        ):
            only_key = list(last_result.keys())[0]
            val = last_result[only_key]

            if isinstance(val, dict) and "image_base64" in val:

                explanation_md = None
                try:
                    stage2_model = EXPLAIN_MODEL if EXPLAIN_MODEL in ALLOWED_MODELS else FAST_MODEL
                    s2 = await _call_llm_stage2(
                        request_id=request_id,
                        tool_name=fn_name,
                        tool_args=last_args,
                        tool_output=val,
                        model=stage2_model,
                        system_prompt=STAGE2_SYSTEM_PROMPT,
                        user_msg=user_msg,
                    )
                    if s2.get("type") == "final":
                        explanation_md = _strip_markdown_images(s2.get("content", ""))
                except:
                    explanation_md = None

                result_payload = _build_image_with_text(
                    val,
                    explanation_md,
                    title=val.get("title", "Generated plot.")
                )

                jlog("debug_image_payload_unwrapped", request_id, payload=result_payload)
                return result_payload

        # ------------------------------------------------------
        # IMAGE RESULT (normal)
        # ------------------------------------------------------
        if isinstance(last_result, dict) and "image_base64" in last_result:
            meta = {k: v for k, v in last_result.items() if k != "image_base64"}
            meta["_image_"] = True

            explanation_md = None
            try:
                stage2_model = EXPLAIN_MODEL if EXPLAIN_MODEL in ALLOWED_MODELS else FAST_MODEL
                s2 = await _call_llm_stage2(
                    request_id=request_id,
                    tool_name=fn_name,
                    tool_args=last_args,
                    tool_output=meta,
                    model=stage2_model,
                    system_prompt=STAGE2_SYSTEM_PROMPT,
                    user_msg=user_msg,
                )
                if s2.get("type") == "final":
                    explanation_md = _strip_markdown_images(s2.get("content", ""))
            except:
                explanation_md = None

            result_payload = _build_image_with_text(
                last_result,
                explanation_md,
                title=last_result.get("title", "Generated plot.")
            )

            jlog("debug_image_payload", request_id, payload=result_payload)
            return result_payload

        # ------------------------------------------------------
        # TEXT RESULT → Stage-2 explanation (corrected)
        # ------------------------------------------------------
        s2 = await _call_llm_stage2(
            request_id=request_id,
            tool_name=fn_name,
            tool_args=last_args,
            tool_output=last_result,
            model=selected_model,
            system_prompt=STAGE2_SYSTEM_PROMPT,
            user_msg=user_msg,
        )

        jlog("return_stage2", request_id)
        trace_push(request_id, "final_payload", payload=s2)
        return s2

    # ======================================================
    # 10) NO TOOL CALL → direct LLM answer (fixed latent-strip)
    # ======================================================
    jlog("return_direct", request_id)
    trace_push(request_id, "return_direct")

    content = first_msg.content or ""
    content, _ = _strip_latent(content)   # ✅ FIXED: strip latent blocks

    return {
        "role": "assistant",
        "type": "final",
        "content": content
    }


@app.post("/chat_stream")
async def chat_stream(req: ChatRequest, request: Request):
    """
    SSE stream:
      - thinking         (immediately)
      - images           (optional; when tool returns images)
      - delta_explanation (streaming explanation tokens)
      - explanation_complete
      - done             (with final compact payload)
    """
    request_id = str(uuid.uuid4())
    user_msg = (req.message or "").strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Empty message")

    async def _gen():
        try:
            # Immediately notify client to show typing dots
            yield _sse_event("thinking", {"request_id": request_id})

            # Reuse the same stack as /chat up to tool result
            selected_model = _select_model(req.model)
            sel_l = selected_model.lower()

            schema = _load_participants_schema(BIDS_ROOT)
            global _COLUMNS_HINT_CACHE
            if _COLUMNS_HINT_CACHE is None:
                _COLUMNS_HINT_CACHE = COLUMNS_HINT_TEMPLATE.format(
                    schema_json=json.dumps(schema, ensure_ascii=False)
                )
            cols_hint = _COLUMNS_HINT_CACHE

            intent_obj = await _intent_classifier(user_msg)
            intent_label = intent_obj.get("intent", "conceptual")

            elig, wants_visual, intent_meta = await _eligible_tools(user_msg, req.model)
            tool_specs = _to_openai_tool_specs(elig)

            latent_header = json.dumps({
                "latent_analysis": {
                    "intent": intent_label,
                    "visualize": wants_visual,
                    "tools_available": list(elig.keys()),
                    "atomic_ops": ALL_OPS,
                    "notes": "classifier + regex gate + atomic ops injected",
                }
            }, ensure_ascii=False)

            messages = build_prompt(
                user_msg=user_msg,
                intent_label=intent_label,
                wants_visual=wants_visual,
                elig_tools=elig,
                cols_hint=cols_hint,
                latent_header=latent_header,
                history=req.history,
            )

            kwargs = {"model": selected_model, "messages": messages}
            if tool_specs:
                kwargs["tools"] = tool_specs
                kwargs["tool_choice"] = (
                    {"type": "function", "function": {"name": list(elig.keys())[0]}}
                    if len(tool_specs) == 1 else "required"
                )
            if sel_l not in {"gpt-5", "gpt-4o", "gpt-4.1"}:
                kwargs["temperature"] = 0.0

            first = await client.chat.completions.create(**kwargs)
            first_msg = first.choices[0].message

            # TOOL PATH
            if getattr(first_msg, "tool_calls", None):
                last_result = None
                last_tool_name = None
                last_args = None

                for tc in first_msg.tool_calls:
                    fn_name = tc.function.name
                    last_tool_name = fn_name
                    try:
                        last_args = json.loads(tc.function.arguments or "{}")
                    except Exception:
                        last_args = {}
                    last_args = _maybe_sanitize_tool_args(fn_name, json_safe(last_args))

                    func = elig.get(fn_name, {}).get("func")
                    if not func:
                        last_result = {"error": f"Unknown tool {fn_name}"}
                    else:
                        try:
                            last_result = func(BIDS_ROOT, **last_args)
                        except TypeError:
                            last_result = func(BIDS_ROOT)
                        except Exception as ex:
                            last_result = {"error": f"{fn_name} crashed: {ex}"}

                    # If single-var image, unwrap + emit images early
                    if isinstance(last_result, dict) and len(last_result) == 1:
                        only_key = list(last_result.keys())[0]
                        val = last_result[only_key]
                        if isinstance(val, dict) and "image_base64" in val:
                            # send images early
                            await asyncio.sleep(0)
                            yield _sse_event("images", {"images": {only_key: val}})

                            # stream explanation
                            stage2_model = EXPLAIN_MODEL if EXPLAIN_MODEL in ALLOWED_MODELS else FAST_MODEL
                            async for ev in _call_llm_stage2_stream(
                                request_id=request_id,
                                tool_name=fn_name,
                                tool_args=last_args,
                                tool_output=val,
                                model=stage2_model,
                                system_prompt=STAGE2_SYSTEM_PROMPT,
                                user_msg=user_msg,
                            ):
                                yield ev

                            # final compact payload
                            final_payload = {
                                "role": "assistant",
                                "type": "image",
                                "images": {only_key: val},
                                "trace_id": request_id,
                            }
                            yield _sse_event("done", final_payload)
                            return

                    # Standard image dict (not single-var)
                    if isinstance(last_result, dict) and "image_base64" in last_result:
                        await asyncio.sleep(0)
                        yield _sse_event("images", {"images": {"plot": last_result}})

                        stage2_model = EXPLAIN_MODEL if EXPLAIN_MODEL in ALLOWED_MODELS else FAST_MODEL
                        async for ev in _call_llm_stage2_stream(
                            request_id=request_id,
                            tool_name=fn_name,
                            tool_args=last_args,
                            tool_output={k:v for k,v in last_result.items() if k!="image_base64"},
                            model=stage2_model,
                            system_prompt=STAGE2_SYSTEM_PROMPT,
                            user_msg=user_msg,
                        ):
                            yield ev

                        final_payload = {
                            "role": "assistant",
                            "type": "image",
                            "images": {"plot": last_result},
                            "trace_id": request_id,
                        }
                        yield _sse_event("done", final_payload)
                        return

                # Non-image result → stream only explanation text
                stage2_model = selected_model
                async for ev in _call_llm_stage2_stream(
                    request_id=request_id,
                    tool_name=last_tool_name or "",
                    tool_args=last_args or {},
                    tool_output=last_result,
                    model=stage2_model,
                    system_prompt=STAGE2_SYSTEM_PROMPT,
                    user_msg=user_msg,
                ):
                    yield ev

                final_payload = {
                    "role": "assistant",
                    "type": "final",
                    "content": "(see streamed explanation)",
                    "trace_id": request_id,
                }
                yield _sse_event("done", final_payload)
                return

            # NO TOOL → direct answer (no streaming benefits)
            direct = {
                "role": "assistant",
                "type": "final",
                "content": first_msg.content or "",
                "trace_id": request_id,
            }
            yield _sse_event("done", direct)

        except Exception as e:
            yield _sse_event("error", {"message": str(e)})

    return StreamingResponse(_gen(), media_type="text/event-stream")



# ============================================================
# ENTRYPOINT
# ============================================================
if __name__ == "__main__":
    import uvicorn
    jlog("server_start", "-", host="0.0.0.0", port=8081, bids_root=str(BIDS_ROOT))
    #uvicorn.run(app, host="0.0.0.0", port=8081)
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8081,
        workers=1,   # keep 1 for AsyncOpenAI statefulness
    )


