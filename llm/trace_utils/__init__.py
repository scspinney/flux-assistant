"""
trace_utils package

Contains utilities for viewing and exposing trace logs:
- viewer.py : HTML trace viewer + route registration helper
"""

from .viewer import register_trace_routes

__all__ = ["register_trace_routes"]
