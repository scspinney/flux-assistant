from pathlib import Path
import json

def summarize_bids_structure(root="/data/superdemo_real/bids"):
    root = Path(root)
    if not root.exists():
        return "Dataset not found."

    subjects = [p for p in root.glob("sub-*") if p.is_dir()]
    count = len(subjects)
    modalities = set()
    sessions = {}

    for sub in subjects:
        ses_dirs = [s.name for s in sub.glob("ses-*") if s.is_dir()]
        sessions[sub.name] = ses_dirs or ["N/A"]
        for f in sub.rglob("*.nii.gz"):
            mod = f.name.split("_")[-1].replace(".nii.gz", "")
            modalities.add(mod)

    return {
        "n_subjects": count,
        "modalities": sorted(modalities),
        "subjects": sorted(s.name for s in subjects),
        "sessions": sessions,
    }


def answer_bids_question(question: str, root="/data/superdemo_real/bids"):
    """Naive keyword-based answer generator — can be replaced by GPT function calling."""
    info = summarize_bids_structure(root)
    if isinstance(info, str):
        return info

    q = question.lower()
    if "how many" in q and "subject" in q:
        return f"There are {info['n_subjects']} subjects in this BIDS dataset."
    elif "which" in q and "subject" in q:
        return f"Subjects: {', '.join(info['subjects'][:10])}{'...' if len(info['subjects'])>10 else ''}"
    elif "modalit" in q:
        return f"Modalities found: {', '.join(info['modalities'])}."
    elif "session" in q:
        samples = [f"{k}: {v}" for k,v in list(info['sessions'].items())[:5]]
        return "Example sessions:\n" + "\n".join(samples)
    else:
        return "I'm connected to the dataset, but I need a more specific question."
