#!/usr/bin/env python3
"""
Flux-Assistant (BIDS-aware edition)
-----------------------------------
FastAPI-based backend that connects OpenAI reasoning with local BIDS dataset tools.
Supports tool chaining, visualization, and data-aware responses.
"""

import os, importlib, inspect, json, traceback
from pathlib import Path
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

# ───────────────────────────────────────────────
# JSON serialization helper
# ───────────────────────────────────────────────
def safe_json_dumps(obj, **kwargs):
    """Safely dump objects containing numpy or pandas types to JSON."""
    def convert(o):
        if isinstance(o, (np.integer, np.int64)):
            return int(o)
        if isinstance(o, (np.floating, np.float32, np.float64)):
            return float(o)
        if isinstance(o, (np.ndarray,)):
            return o.tolist()
        return str(o)
    return json.dumps(obj, default=convert, **kwargs)

# ───────────────────────────────────────────────
# 1. Setup
# ───────────────────────────────────────────────
app = FastAPI(title="Flux-Assistant API", version="0.4")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("❌ Missing OPENAI_API_KEY environment variable")

BIDS_ROOT = Path(os.getenv("BIDS_ROOT", "/bids"))
client = OpenAI(api_key=OPENAI_API_KEY)

# ───────────────────────────────────────────────
# 2. Dynamic tool loading
# ───────────────────────────────────────────────
TOOLS = {}
TOOLS_DIR = Path(__file__).parent / "tools"

def load_tools():
    """Dynamically import all callable functions from /tools."""
    global TOOLS
    if not TOOLS_DIR.exists():
        print(f"⚠️ No tools directory found at {TOOLS_DIR}")
        return
    for tool_file in TOOLS_DIR.glob("*.py"):
        mod = importlib.import_module(f"tools.{tool_file.stem}")
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            TOOLS[name] = fn
    print(f"🔧 Loaded {len(TOOLS)} tools: {list(TOOLS.keys())}")

load_tools()

def build_function_specs():
    """Generate OpenAI-compatible tool specifications for auto function-calling."""
    specs = []
    for name, fn in TOOLS.items():
        specs.append({
            "type": "function",
            "function": {
                "name": name,
                "description": f"Run the local {name} tool on the BIDS dataset.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "args": {
                            "type": "object",
                            "description": "Optional arguments for the tool."
                        }
                    },
                    "required": []
                }
            }
        })
    return specs

# ───────────────────────────────────────────────
# 3. Register tool-specific FastAPI routers
# ───────────────────────────────────────────────
try:
    from tools import visualize_participants
    app.include_router(visualize_participants.router, prefix="")
except Exception:
    print("⚠️ visualize_participants router not found (non-fatal)")

# ───────────────────────────────────────────────
# 4. Models
# ───────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    history: list[dict] | None = None  # [{"role": "user", "content": "..."}]

# ───────────────────────────────────────────────
# 5. Utility BIDS helpers
# ───────────────────────────────────────────────
def list_subjects():
    return sorted([p.name for p in BIDS_ROOT.glob("sub-*") if p.is_dir()])

def count_participants():
    tsv = BIDS_ROOT / "participants.tsv"
    if not tsv.exists():
        return f"No participants.tsv found in {BIDS_ROOT}"
    df = pd.read_csv(tsv, sep="\t")
    return f"Dataset contains {len(df)} participants."

def list_modalities(sub=None):
    target = BIDS_ROOT / (sub or "sub-001")
    if not target.exists():
        return f"Subject {sub} not found."
    mods = [p.name for p in target.glob("*") if p.is_dir()]
    return f"Modalities for {target.name}: {', '.join(mods)}."

def summarize_bids():
    subs = list_subjects()
    n = len(subs)
    example = subs[0] if n else "N/A"
    summary = f"{n} subjects detected. Example: {example}. "
    tsv = BIDS_ROOT / "participants.tsv"
    if tsv.exists():
        df = pd.read_csv(tsv, sep="\t")
        summary += f"participants.tsv columns: {', '.join(df.columns)}"
    return summary

# ───────────────────────────────────────────────
# 6. API Routes
# ───────────────────────────────────────────────
@app.get("/")
def root():
    """Root health check."""
    return {
        "status": "Flux-Assistant running",
        "bids_root": str(BIDS_ROOT),
        "tools": list(TOOLS.keys())
    }

@app.get("/healthz")
def health():
    return {
        "status": "ok",
        "bids_root": str(BIDS_ROOT),
        "exists": BIDS_ROOT.exists(),
        "tools": list(TOOLS.keys())
    }

@app.get("/tools")
def list_tools():
    return {"available_tools": list(TOOLS.keys())}

# @app.post("/chat")
# def chat(req: ChatRequest):
#     """
#     Handles natural-language queries via OpenAI function-calling,
#     executes local BIDS tools, and performs a reasoning follow-up.
#     """
#     message = req.message.strip()
#     if not message:
#         raise HTTPException(status_code=400, detail="Message cannot be empty")

#     try:
#         # 1️⃣ Build LLM input
#         function_specs = build_function_specs()
#         messages = [{
#             "role": "system",
#             "content": (
#                 "You are the Flux-Assistant integrated in the BIDS-Flux Dash app. "
#                 "You have access to local Python tools for inspecting BIDS datasets. "
#                 "When the user asks about data, use these tools as needed. "
#                 "If multiple tools are relevant, call them sequentially. "
#                 "If a tool returns an image_base64 field, include that image inline in your final response."
#             ),
#         }]
#         if req.history:
#             messages.extend(req.history)
#         messages.append({"role": "user", "content": message})

#         # 2️⃣ First reasoning pass
#         completion = client.chat.completions.create(
#             model="gpt-4o-mini",
#             messages=messages,
#             tools=function_specs,
#             tool_choice="auto",
#             temperature=0.4,
#         )

#         choice = completion.choices[0]
#         msg = choice.message

#         print("───────────────────────────────────────────────")
#         print("🧠 RAW MODEL RESPONSE (FIRST PASS):")
#         print(json.dumps(choice.to_dict(), indent=2)[:4000])
#         print("───────────────────────────────────────────────")

#         # 3️⃣ Tool execution
#         tool_outputs = []
#         if msg.tool_calls:
#             for call in msg.tool_calls:
#                 try:
#                     name = call.function.name
#                     args = json.loads(call.function.arguments or "{}")
#                     fn = TOOLS.get(name)
#                     if not fn:
#                         continue
#                     print(f"⚙️ Model invoked tool: {name}")

#                     # visualize_participants special case
#                     try:
#                         if name == "visualize_participants":
#                             from tools.visualize_participants import ParticipantData
#                             tsv = BIDS_ROOT / "participants.tsv"
#                             if tsv.exists():
#                                 df = pd.read_csv(tsv, sep="\t")
#                                 ages = df["age"].astype(float).tolist() if "age" in df.columns else list(range(10, 10 + len(df)))
#                                 ids = df["participant_id"].astype(str).tolist() if "participant_id" in df.columns else [f"sub-{i+1:03}" for i in range(len(ages))]
#                             else:
#                                 ages, ids = [10, 12, 14, 16], ["sub1", "sub2", "sub3", "sub4"]
#                             payload = ParticipantData(ages=ages, ids=ids)
#                             result = fn(payload)
#                         else:
#                             result = fn(BIDS_ROOT, **args.get("args", {}))
#                     except TypeError:
#                         result = fn(BIDS_ROOT)

#                     print("🧩 Raw result from tool:", str(result)[:400])

#                     # Use safe JSON dump to handle numpy types
#                     if isinstance(result, dict) and "image_base64" in result:
#                         tool_outputs.append({
#                             "role": "tool",
#                             "tool_call_id": call.id,
#                             "name": name,
#                             "content": safe_json_dumps(result),  # preserve raw base64
#                         })
#                     else:
#                         tool_outputs.append({
#                             "role": "tool",
#                             "tool_call_id": call.id,
#                             "name": name,
#                             "content": safe_json_dumps(result, indent=2)
#                                 if isinstance(result, (dict, list))
#                                 else str(result),
#                         })
#                 except Exception as e:
#                     print(f"⚠️ Tool {call.function.name} failed: {e}")

#         # 4️⃣ Second reasoning pass
#         if tool_outputs:
#             print("🧠 Sending tool outputs to model...")
#             followup = client.chat.completions.create(
#                 model="gpt-4o-mini",
#                 messages=messages + [msg] + tool_outputs,
#                 temperature=0.4,
#             )
#             reply = followup.choices[0].message.content
#             print("───────────────────────────────────────────────")
#             print("🧠 RAW MODEL RESPONSE (SECOND PASS):")
#             print(json.dumps(followup.to_dict(), indent=2)[:4000])
#             print("───────────────────────────────────────────────")

#             try:
#                 parsed = json.loads(reply)
#                 if isinstance(parsed, dict) and "image_base64" in parsed:
#                     return parsed
#             except Exception:
#                 pass

#             return {"response": reply.strip() if reply else "(no reply)"}

#         return {"response": msg.content.strip() if msg.content else "(no reply)"}

#     except Exception as e:
#         tb = traceback.format_exc()
#         print("🔥 INTERNAL SERVER ERROR 🔥")
#         print(tb)
#         raise HTTPException(status_code=500, detail=f"{e}\n{tb}")

@app.post("/chat")
def chat(req: ChatRequest):
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        function_specs = build_function_specs()
        messages = [{
            "role": "system",
            "content": (
                "You are the Flux-Assistant integrated in the BIDS-Flux Dash app. "
                "You have access to local Python tools for inspecting BIDS datasets. "
                "When the user asks about data, use these tools if appropriate."
            ),
        }]
        if req.history:
            messages.extend(req.history)
        messages.append({"role": "user", "content": message})

        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=function_specs,
            tool_choice="auto",
            temperature=0.4,
        )

        choice = completion.choices[0]
        msg = choice.message
        print("───────────────────────────────────────────────")
        print("🧠 RAW MODEL RESPONSE (SINGLE PASS):")
        print(json.dumps(choice.to_dict(), indent=2)[:4000])
        print("───────────────────────────────────────────────")

        # ───────────────────────────────────────────────
        # Replace this part ↓
        # ───────────────────────────────────────────────
        if msg.tool_calls:
            call = msg.tool_calls[0]
            name = call.function.name
            args = json.loads(call.function.arguments or "{}")
            fn = TOOLS.get(name)
            if not fn:
                return {"response": f"Tool '{name}' not found."}

            print(f"⚙️ Model invoked tool: {name}")

            try:
                if name == "visualize_participants":
                    from tools.visualize_participants import ParticipantData
                    tsv = BIDS_ROOT / "participants.tsv"
                    if tsv.exists():
                        df = pd.read_csv(tsv, sep="\t")
                        ages = df["age"].astype(float).tolist() if "age" in df.columns else list(range(10, 10 + len(df)))
                        ids = df["participant_id"].astype(str).tolist() if "participant_id" in df.columns else [f"sub-{i+1:03}" for i in range(len(ages))]
                    else:
                        ages, ids = [10, 12, 14, 16], ["sub1", "sub2", "sub3", "sub4"]
                    payload = ParticipantData(ages=ages, ids=ids)
                    result = fn(payload)
                else:
                    result = fn(BIDS_ROOT, **args.get("args", {}))
            except TypeError:
                result = fn(BIDS_ROOT)

            print("🧩 Raw result from tool:", str(result)[:400])

            if isinstance(result, dict) and "image_base64" in result:
                return result
            return {"response": safe_json_dumps(result, indent=2)}

        # ───────────────────────────────────────────────
        # Keep this part ↓
        # ───────────────────────────────────────────────
        return {"response": msg.content.strip() if msg.content else "(no reply)"}

    except Exception as e:
        tb = traceback.format_exc()
        print("🔥 INTERNAL SERVER ERROR 🔥")
        print(tb)
        raise HTTPException(status_code=500, detail=f"{e}\n{tb}")


# ───────────────────────────────────────────────
# Entrypoint
# ───────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print(f"🚀 Starting Flux-Assistant on 0.0.0.0:8081 with BIDS root {BIDS_ROOT}")
    uvicorn.run(app, host="0.0.0.0", port=8081)
