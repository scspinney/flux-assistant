# tools/__init__.py
from typing import Callable, Dict, Any

TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {}

def register_tool(
    name: str,
    func: Callable,
    description: str,
    parameters: dict,
    triggers: list[str] | None = None,
    guard: Callable[[dict], bool] | None = None,
):
    if name in TOOL_REGISTRY:
        raise ValueError(f"Tool '{name}' already registered")

    TOOL_REGISTRY[name] = {
        "func": func,
        "description": description,
        "parameters": parameters,
        "triggers": triggers or [],
        "guard": guard,
    }
