# flux-assistant/llm/tools/visualize_participants.py

from fastapi import APIRouter
from pydantic import BaseModel
import matplotlib.pyplot as plt
import io, base64
import pandas as pd

# Define the router object that FastAPI can mount
router = APIRouter()

# Define request model
class ParticipantData(BaseModel):
    ages: list[int]
    ids: list[str]

# Register route on the router
@router.post("/visualize_participants")
def visualize_participants(data: ParticipantData):
    df = pd.DataFrame({"Participant": data.ids, "Age": data.ages})
    fig, ax = plt.subplots(figsize=(6, 3))
    df.plot.bar(x="Participant", y="Age", ax=ax, color="#0ea5e9", legend=False)
    ax.set_ylabel("Age (years)")
    ax.set_xlabel("")
    ax.set_title("Participant Age Distribution", fontsize=12, pad=10)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)

    return {"image_base64": encoded}
