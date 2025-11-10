# tools/__init__.py
"""
Unified tool registry for Flux-Assistant.

This module provides:
- A global TOOL_REGISTRY dict
- A standard register_tool() function
- Auto-import of all tool modules inside tools/
"""

from __future__ import annotations
from typing import Callable, Dict, Any
import importlib
import pkgutil

# ============================================================
# GLOBAL REGISTRY
# ============================================================

TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {}


# ============================================================
# REGISTER FUNCTION
# ============================================================

def register_tool(
    name: str,
    func: Callable,
    description: str,
    parameters: dict,
    triggers: list[str] | None = None,
    guard: Callable[[dict], bool] | None = None,
):
    """
    Register a tool for use by the assistant.

    name: str                      Tool name (OpenAI-visible)
    func: callable                 Function that executes the tool
    description: str               Human/LLM-readable description
    parameters: dict               JSONSchema describing arguments
    triggers: list[str]            Keywords that hint the LLM this tool is relevant
    guard: callable(ctx) -> bool   Enable/disable tool based on runtime context
    """
    TOOL_REGISTRY[name] = {
        "func": func,
        "description": description,
        "parameters": parameters,
        "triggers": triggers or [],
        "guard": guard or (lambda ctx: True),
    }


# ============================================================
# AUTO-IMPORT ALL TOOL MODULES
# ============================================================

# Dynamically import every tool module inside tools/ directory EXCEPT __init__.py
#
# This means:
#   - load_table, list_columns → tools/query_tools.py
#   - executor_run → tools/executor_tools.py
#   - plotting wrappers → tools/plot_tools.py      <-- YOU will create this file
#   - MRIQC tools → tools/mriqc_tools.py
#   - summary tools → tools/summary_tools.py
#
# Each module calls register_tool() to populate TOOL_REGISTRY.
#

package_path = __path__  # this package's directory

for module_info in pkgutil.iter_modules(package_path):
    if module_info.name == "__init__":
        continue
    try:
        importlib.import_module(f"{__name__}.{module_info.name}")
    except Exception as e:
        # Do not crash the whole system; server logs failures anyway.
        print(f"[tools] Failed to import {module_info.name}: {e}")


__all__ = ["TOOL_REGISTRY", "register_tool"]
