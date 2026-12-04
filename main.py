
from pathlib import Path
from itertools import product
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="FraudLens Bayesian Network",
    version="1.0.1",
    telemetry={
        "tracing": False,
        "metrics": False,
        "logs": False
    }
)

if not STATIC_DIR.is_dir():
    raise RuntimeError(f"Static folder not found: {STATIC_DIR}")

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class Model(BaseModel):
    prior_fraud: float = Field(0.02, ge=0, le=1)
    p_high_given_fraud: float = Field(0.65, ge=0, le=1)
    p_high_given_legit: float = Field(0.08, ge=0, le=1)
    p_location_given_fraud: float = Field(0.55, ge=0, le=1)
    p_location_given_legit: float = Field(0.05, ge=0, le=1)
    p_device_given_fraud: float = Field(0.70, ge=0, le=1)
    p_device_given_legit: float = Field(0.10, ge=0, le=1)
    flag_cpt: Dict[str, float]


def joint(f, a, l, d, r, m):
    pf = m.prior_fraud if f else 1 - m.prior_fraud

    pa1 = m.p_high_given_fraud if f else m.p_high_given_legit
    pl1 = m.p_location_given_fraud if f else m.p_location_given_legit
    pd1 = m.p_device_given_fraud if f else m.p_device_given_legit

    pa = pa1 if a else 1 - pa1
    pl = pl1 if l else 1 - pl1
    pd = pd1 if d else 1 - pd1

    key = f"{int(f)}{int(a)}{int(l)}{int(d)}"

    pr1 = m.flag_cpt[key]
    pr = pr1 if r else 1 - pr1

    return pf * pa * pl * pd * pr


def infer(m):
    expected_keys = {
        f"{f}{a}{l}{d}"
        for f, a, l, d in product([0, 1], repeat=4)
    }

    if set(m.flag_cpt.keys()) != expected_keys:
        raise ValueError("Invalid flag CPT: exactly 16 binary combinations are required.")

    total = {
        (f, a, l, d, r): joint(f, a, l, d, r, m)
        for f, a, l, d, r in product([0, 1], repeat=5)
    }

    def cond(num, den):
        return num / den if den > 0 else None

    # Question 1: P(F=1 | R=1)
    den1 = sum(p for (f, a, l, d, r), p in total.items() if r)
    num1 = sum(p for (f, a, l, d, r), p in total.items() if f and r)

    # Question 2: P(F=1 | A=1,L=1,D=1)
    den2 = sum(p for (f, a, l, d, r), p in total.items() if a and l and d)
    num2 = sum(p for (f, a, l, d, r), p in total.items() if f and a and l and d)

    # Question 3: P(R=1 | F=0,A=1,D=1)
    den3 = sum(p for (f, a, l, d, r), p in total.items() if not f and a and d)
    num3 = sum(p for (f, a, l, d, r), p in total.items() if not f and a and d and r)

    return {
        "p_fraud_given_flagged": cond(num1, den1),
        "p_fraud_given_all_risks": cond(num2, den2),
        "p_flagged_given_legit_high_device": cond(num3, den3),
        "evidence": {
            "p_flagged": den1,
            "p_all_three_risks": den2,
            "p_legit_high_device": den3
        },
        "normalization": sum(total.values())
    }


@app.get("/")
def home():
    index_file = STATIC_DIR / "index.html"

    if not index_file.is_file():
        raise HTTPException(status_code=500, detail="index.html not found in static folder")

    return FileResponse(str(index_file))


@app.get("/api/defaults")
def defaults():
    cpt = {}

    for f, a, l, d in product([0, 1], repeat=4):
        score = 0.02 + 0.24*f + 0.18*a + 0.16*l + 0.20*d
        cpt[f"{f}{a}{l}{d}"] = min(score, 0.98)

    return Model(flag_cpt=cpt).model_dump()


@app.post("/api/infer")
def api_infer(model: Model):
    try:
        return infer(model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
