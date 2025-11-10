from __future__ import annotations
from pathlib import Path
from bids.layout.writable import parse_file_entities  # correct lightweight parser

def atomic(fn):
    fn.__atomic__ = True
    return fn

@atomic
def bids_parse_filename(*, filename: str):
    return parse_file_entities(filename)

@atomic
def bids_get_entity(*, entities: dict, key: str):
    return entities.get(key, None)

@atomic
def bids_has_entity(*, entities: dict, key: str):
    return key in entities

@atomic
def bids_extract_sub(*, filename: str):
    ents = parse_file_entities(filename)
    return ents.get("subject", None)

@atomic
def bids_extract_ses(*, filename: str):
    ents = parse_file_entities(filename)
    return ents.get("session", None)

@atomic
def bids_is_modality(*, filename: str, modality: str):
    return modality.lower() in [p.lower() for p in Path(filename).parts]

@atomic
def bids_find_files(*, root: str, entities: dict, suffix: str = None, extension: str = None):
    from bids import BIDSLayout
    layout = BIDSLayout(root, validate=False)

    query = dict(entities)

    if suffix:
        query["suffix"] = suffix
    if extension:
        query["extension"] = extension.lstrip(".")

    files = layout.get(**query)
    return [f.path for f in files]

@atomic
def bids_get_metadata(*, root: str, file_path: str):
    from bids import BIDSLayout
    layout = BIDSLayout(root, validate=False)
    return layout.get_metadata(file_path) or {}

@atomic
def bids_construct_path(*, entities: dict, suffix: str, extension: str = "nii.gz"):
    parts = []
    order = ["subject", "session", "task", "acquisition", "run"]
    for key in order:
        if key in entities:
            prefix = key[:3] if key != "subject" else "sub"
            parts.append(f"{prefix}-{entities[key]}")
    fname = "_".join(parts) + f"_{suffix}.{extension}"
    return fname
