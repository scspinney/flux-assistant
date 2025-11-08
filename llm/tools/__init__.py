# tools/__init__.py
from typing import Callable, Dict, Any

# ✅ This name must match what server.py imports
TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {}

def register_tool(
    name: str,
    func: Callable,
    description: str,
    parameters: dict,
    triggers: list[str] | None = None,
    guard: Callable[[dict], bool] | None = None,
):
    TOOL_REGISTRY[name] = {
        "func": func,
        "description": description,
        "parameters": parameters,
        "triggers": triggers or [],
        "guard": guard,
    }
