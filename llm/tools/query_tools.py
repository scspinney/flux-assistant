# tools/query_tools.py
import duckdb
import pandas as pd
from pathlib import Path
from pydantic import BaseModel, Field

from . import register_tool

# -----------------------------
# Hardcoded participants schema
# -----------------------------
PARTICIPANTS_SCHEMA = [
    {"name": "participant_id", "type": "string"},
    {"name": "family_id", "type": "integer"},
    {"name": "site_id", "type": "integer"},
    {"name": "site_name", "type": "string"},
    {"name": "age", "type": "integer"},
    {"name": "sex", "type": "category"},
    {"name": "handedness", "type": "category"},
    {"name": "diagnosis_group", "type": "category"},
    {"name": "visit_count", "type": "integer"},
    {"name": "scan_quality", "type": "category"},
    {"name": "tiv_mm3", "type": "float"},
    {"name": "gm_vol_mm3", "type": "float"},
    {"name": "wm_vol_mm3", "type": "float"},
    {"name": "cortical_thickness_mm", "type": "float"},
    {"name": "motion_fd_mean", "type": "float"},
    {"name": "motion_fd_perc", "type": "float"},
    {"name": "timepoint", "type": "integer"},
    {"name": "enrollment_date", "type": "date"},
    {"name": "ethnicity", "type": "category"},
    {"name": "income_bracket", "type": "category"},
    {"name": "education_parent", "type": "category"},
    {"name": "houshold_size", "type": "integer"},  # keep spelling to match dataset if applicable
    {"name": "device_type", "type": "category"},
    {"name": "has_medication", "type": "boolean"},
    {"name": "has_clinical_notes", "type": "boolean"},
    {"name": "sleep_hours", "type": "float"},
    {"name": "performance_iq", "type": "float"},
    {"name": "processing_speed", "type": "float"},
    {"name": "working_memory", "type": "float"},
    {"name": "attention_score", "type": "float"},
    {"name": "behavior_score", "type": "float"},
]

def get_participants_schema():
    """Accessor for downstream modules (server/visualize)."""
    return PARTICIPANTS_SCHEMA

# -----------------------------
# list_participants_schema tool
# -----------------------------
def list_participants_schema(bids_root: Path):
    # Prefer the hardcoded schema above; fall back to inference in visualize if needed.
    try:
        from .visualize import _load_participants_schema  # lazy import
        schema = _load_participants_schema(Path(bids_root))
        if schema:
            return {"schema": schema}
    except Exception:
        pass
    return {"schema": PARTICIPANTS_SCHEMA}

register_tool(
    name="list_participants_schema",
    func=list_participants_schema,
    description="Return all columns and inferred datatypes from participants.tsv.",
    parameters={
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
    triggers=["schema", "columns", "fields", "variables"],
)

# -----------------------------
# SQL tool
# -----------------------------
class SQLArgs(BaseModel):
    sql: str = Field(..., description="An SQL query to run on BIDS tables.")

def sql_query(bids_root, sql: str):
    """
    Execute FULL SQL using DuckDB over BIDS tables.
    """
    bids_root = Path(bids_root)
    tables = {}
    for name, filename in [
        ("participants", "participants.tsv"),
        ("sessions", "sessions.tsv"),
        ("scans", "scans.tsv"),
    ]:
        path = bids_root / filename
        if path.exists():
            try:
                df = pd.read_csv(path, sep="\t")
                tables[name] = df
            except Exception as e:
                return {"error": f"Failed to load {filename}: {e}"}
    if not tables:
        return {"error": "No TSV tables found in BIDS root."}

    con = duckdb.connect(database=":memory:")
    for name, df in tables.items():
        con.register(name, df)
    try:
        result_df = con.execute(sql).df()
    except Exception as e:
        return {"error": f"SQL error: {str(e)}"}

    return {
        "rows": result_df.to_dict(orient="records"),
        "columns": list(result_df.columns),
        "row_count": len(result_df),
    }

register_tool(
    name="sql_query",
    func=sql_query,
    description="Execute unrestricted SQL queries on BIDS TSV tables.",
    parameters=SQLArgs.schema(),
    triggers=["sql", "query", "table", "select", "join"],
)
