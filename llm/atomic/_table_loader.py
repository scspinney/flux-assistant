# llm/atomic/_table_loader.py
from pathlib import Path
import pandas as pd

def load_default_participants(bids_root: str | Path = "/data/bids"):
    """
    Load the default participants.tsv table.
    Safe fallback for atomic functions when table=None.
    """
    root = Path(bids_root)
    p = root / "participants.tsv"

    if not p.exists():
        raise FileNotFoundError(f"participants.tsv not found at {p}")

    try:
        return pd.read_csv(p, sep="\t")
    except Exception as e:
        raise RuntimeError(f"Failed to load participants.tsv: {e}")
