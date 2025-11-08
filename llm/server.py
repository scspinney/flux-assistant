#!/usr/bin/env python3
"""
Flux-Assistant (BIDS-aware edition)
FastAPI backend that connects OpenAI function-calling with local BIDS tools.

Includes:
- LLM-based visualization intent classifier
- Strict routing: visualization queries expose ONLY visualize tools
- Complete structured logging with json-safe conversion
- Diagnostics/logs endpoints
"""

from __future__ import annotations

import importlib
import json
import os
import re
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np  # noqa: F401
import pandas as pd  # noqa: F401
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI, BadRequestError

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------
API_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("❌ Missing OPENAI_API_KEY")

BIDS_ROOT = Path(os.getenv("BIDS_ROOT", "/bids"))
client = OpenAI(api_key=OPENAI_API_KEY)

LOG_FILE = "/tmp/flux-assistant.log"


# ---------------------------------------------------------
# JSON-safe conversion
# ---------------------------------------------------------
def json_safe(obj: Any):
    """Convert any object (including OpenAI SDK classes) into JSON-safe structures."""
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


# ---------------------------------------------------------
# Structured logging
# ---------------------------------------------------------
def jlog(event: str, request_id: str, **fields):
    record = {"ts": time.time(), "level": "INFO", "event": event, "request_id": request_id, **fields}
    safe_record = json_safe(record)
    line = json.dumps(safe_record, ensure_ascii=False)
    print(line)
    try:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


def jerr(event: str, request_id: str, error: str, **fields):
    record = {
        "ts": time.time(),
        "level": "ERROR",
        "event": event,
        "request_id": request_id,
        "error": error,
        **fields,
    }
    safe_record = json_safe(record)
    line = json.dumps(safe_record, ensure_ascii=False)
    print(line)
    try:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


# ---------------------------------------------------------
# FastAPI init
# ---------------------------------------------------------
app = FastAPI(title="Flux-Assistant API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Load tools
# ---------------------------------------------------------
import tools  # noqa: E402


def _import_all_tools() -> Dict[str, str]:
    results: Dict[str, str] = {}
    tools_path = Path(tools.__file__).parent
    for py in tools_path.glob("*.py"):
        if py.name == "__init__.py":
            continue
        try:
            importlib.import_module(f"tools.{py.stem}")
            results[py.name] = "ok"
        except Exception as e:
            results[py.name] = f"error: {e}"
    return results


import_results = _import_all_tools()
TOOL_REGISTRY = tools.TOOL_REGISTRY

jlog("tools_loaded", "-", count=len(TOOL_REGISTRY), import_results=import_results)

# Optional visualization router: prefer unified visualize.py, fall back to visualize_participants.py
_router_registered = False
for mod_name in ("tools.visualize", "tools.visualize_participants"):
    if _router_registered:
        break
    try:
        mod = importlib.import_module(mod_name)
        if hasattr(mod, "router"):
            app.include_router(mod.router, prefix="")
            _router_registered = True
            jlog("visualize_router_registered", "-", status="ok", module=mod_name)
    except Exception as e:
        jerr("visualize_router_fail", "-", error=f"{mod_name}: {e}")

# ---------------------------------------------------------
# Guards / env
# ---------------------------------------------------------
def _env() -> Dict[str, str]:
    return {"BIDS_ROOT": str(BIDS_ROOT)}


# ---------------------------------------------------------
# Intent: visualization vs normal
# ---------------------------------------------------------
def _llm_decides_visual(text: str) -> bool:
    """Uses LLM to classify visualization intent; falls back to regex on failure."""
    try:
        cls = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an intent classifier. "
                        "Output ONLY one word: 'visualize' if the user wants a plot; "
                        "'no_visualize' otherwise. "
                        "If asking ABOUT plots, answer 'no_visualize'."
                    ),
                },
                {"role": "user", "content": text},
            ],
        )
        result = (cls.choices[0].message.content or "").strip().lower()
        return result == "visualize"
    except Exception as e:
        jerr("intent_decision_failed", "-", error=str(e))
        return bool(re.search(r"\b(plot|graph|visuali[sz]e|chart|draw|figure|histogram)\b", text.lower()))


def _is_visual_tool(name: str) -> bool:
    """Accept unified 'visualize' and any 'visualize_*' tools."""
    return name == "visualize" or name.startswith("visualize_")


# ---------------------------------------------------------
# Eligible tool selection (strict routing)
# ---------------------------------------------------------
def _eligible_tools(user_text: str) -> Tuple[Dict[str, Dict[str, Any]], bool]:
    wants_visual = _llm_decides_visual(user_text)
    out: Dict[str, Dict[str, Any]] = {}

    for name, meta in TOOL_REGISTRY.items():
        # Apply guard if present
        guard_ok = True
        if callable(meta.get("guard")):
            try:
                guard_ok = bool(meta["guard"](_env()))
            except Exception:
                guard_ok = False
        if not guard_ok:
            continue

        if wants_visual:
            # Show ONLY visualization tools
            if _is_visual_tool(name):
                out[name] = meta
        else:
            # Exclude visualization tools on non-visual queries
            if not _is_visual_tool(name):
                out[name] = meta

    return out, wants_visual


# ---------------------------------------------------------
# Tool spec builder for OpenAI
# ---------------------------------------------------------
def _to_openai_tool_specs(registry_subset: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for name, meta in registry_subset.items():
        specs.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": meta.get("description", f"{name} tool"),
                    "parameters": meta.get("parameters", {"type": "object", "properties": {}, "required": []}),
                    "strict": True,
                },
            }
        )
    return specs


# ---------------------------------------------------------
# Models
# ---------------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    history: List[Dict[str, Any]] | None = None


# ---------------------------------------------------------
# Diagnostics endpoints
# ---------------------------------------------------------
@app.get("/diagnostics")
def diagnostics():
    return {
        "bids_root": str(BIDS_ROOT),
        "n_tools": len(TOOL_REGISTRY),
        "tools": sorted(list(TOOL_REGISTRY.keys())),
        "import_results": import_results,
    }


@app.get("/logs")
def get_logs():
    try:
        with open(LOG_FILE) as f:
            lines = f.readlines()[-300:]
        return {"lines": lines}
    except FileNotFoundError:
        return {"lines": []}


# ---------------------------------------------------------
# Core chat
# ---------------------------------------------------------
@app.post("/chat")
def chat(req: ChatRequest, request: Request):
    request_id = str(uuid.uuid4())
    t_all = time.monotonic()

    jlog("http_request_start", request_id, method="POST", path="/chat")
    user_msg = (req.message or "").strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Empty message")
    jlog("chat_start", request_id, message=user_msg)

    try:
        # Determine eligible tools
        elig, wants_visual = _eligible_tools(user_msg)
        jlog("eligible_tools", request_id, wants_visual=wants_visual, tools=list(elig.keys()))

        tool_specs = _to_openai_tool_specs(elig)

        # Build messages
        messages = [
            {
                "role": "system",
                "content": (
                    "You are the Flux-Assistant inside the BIDS-Flux Dash app. "
                    "If ANY eligible tool exists, you MUST call it. "
                    "NEVER answer directly."
                ),
            }
        ]
        if req.history:
            messages.extend(req.history)
        messages.append({"role": "user", "content": user_msg})

        call_kwargs: Dict[str, Any] = {
            "model": API_MODEL,
            "messages": messages,
            "temperature": 0.2,
        }

        if tool_specs:
            call_kwargs["tools"] = tool_specs
            # Deterministic tool selection
            if len(tool_specs) == 1:
                only_name = list(elig.keys())[0]
                call_kwargs["tool_choice"] = {"type": "function", "function": {"name": only_name}}
            else:
                call_kwargs["tool_choice"] = "required"

        jlog(
            "openai_request_built",
            request_id,
            n_tools=len(tool_specs),
            tool_choice=call_kwargs.get("tool_choice"),
        )

        # FIRST PASS
        t0 = time.monotonic()
        first = client.chat.completions.create(**call_kwargs)
        jlog("openai_first_pass_done", request_id, duration=time.monotonic() - t0)

        first_msg = first.choices[0].message

        # Tool execution
        tool_outputs: List[Dict[str, Any]] = []
        if getattr(first_msg, "tool_calls", None):
            for tc in first_msg.tool_calls:
                fn_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except Exception:
                    args = {}

                args = json_safe(args)
                fn = elig.get(fn_name, {}).get("func")

                jlog("tool_call", request_id, tool=fn_name, args=args)

                t_tool = time.monotonic()
                if fn is None:
                    result = {"error": f"Unknown tool: {fn_name}"}
                else:
                    try:
                        result = fn(BIDS_ROOT, **args)
                    except TypeError:
                        # Fallback for tools that only accept (bids_root)
                        result = fn(BIDS_ROOT)
                    except Exception as ex:
                        result = {"error": f"Tool {fn_name} crashed: {ex}"}

                tool_outputs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": fn_name,
                        "content": json.dumps(json_safe(result)),
                    }
                )
                jlog("tool_done", request_id, tool=fn_name, duration=time.monotonic() - t_tool)

        # Short-circuit for images (first tool output)
        if tool_outputs:
            try:
                payload = json.loads(tool_outputs[0]["content"])
                if isinstance(payload, dict) and "image_base64" in payload:
                    jlog("short_circuit_image", request_id)
                    return payload
            except Exception:
                pass

            # SECOND PASS (summarize tool outputs)
            t1 = time.monotonic()
            second = client.chat.completions.create(
                model=API_MODEL,
                messages=messages + [first_msg] + tool_outputs,
                temperature=0.2,
            )
            jlog("openai_second_pass_done", request_id, duration=time.monotonic() - t1)

            reply = (second.choices[0].message.content or "").strip()
            # If the model returned a JSON with image_base64, pass it through
            try:
                parsed = json.loads(reply)
                if isinstance(parsed, dict) and "image_base64" in parsed:
                    jlog("return_image_model", request_id)
                    return parsed
            except Exception:
                pass

            jlog("return_summary", request_id)
            return {"response": reply}

        # No tool calls produced -> return model’s direct message (rare)
        jlog("return_direct", request_id)
        return {"response": (first_msg.content or "").strip()}

    except BadRequestError as e:
        jerr("openai_bad_request", request_id, error=str(e), traceback=traceback.format_exc())
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        jerr("internal_server_error", request_id, error=str(e), traceback=traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        jlog("http_request_end", request_id, status=200, total=time.monotonic() - t_all)


# ---------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    jlog("server_start", "-", host="0.0.0.0", port=8081, bids_root=str(BIDS_ROOT))
    uvicorn.run(app, host="0.0.0.0", port=8081)
