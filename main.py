from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Dict, List
from itertools import product

app = FastAPI(title="FraudLens Bayesian Network", version="1.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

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
    pf = m.prior_fraud if f else 1-m.prior_fraud
    pa1 = m.p_high_given_fraud if f else m.p_high_given_legit
    pl1 = m.p_location_given_fraud if f else m.p_location_given_legit
    pd1 = m.p_device_given_fraud if f else m.p_device_given_legit
    pa = pa1 if a else 1-pa1
    pl = pl1 if l else 1-pl1
    pd = pd1 if d else 1-pd1
    key = f"{int(f)}{int(a)}{int(l)}{int(d)}"
    pr1 = m.flag_cpt[key]
    pr = pr1 if r else 1-pr1
    return pf*pa*pl*pd*pr

def infer(m):
    total = {(f,a,l,d,r): joint(f,a,l,d,r,m)
             for f,a,l,d,r in product([0,1], repeat=5)}
    def cond(num, den):
        return num/den if den else None
    # (i) P(F=1 | R=1)
    den1=sum(p for (f,a,l,d,r),p in total.items() if r)
    num1=sum(p for (f,a,l,d,r),p in total.items() if f and r)
    # (ii) P(F=1 | A=1,L=1,D=1)
    den2=sum(p for (f,a,l,d,r),p in total.items() if a and l and d)
    num2=sum(p for (f,a,l,d,r),p in total.items() if f and a and l and d)
    # (iii) P(R=1 | F=0,A=1,D=1), marginalize over L
    den3=sum(p for (f,a,l,d,r),p in total.items() if not f and a and d)
    num3=sum(p for (f,a,l,d,r),p in total.items() if not f and a and d and r)
    return {
      "p_fraud_given_flagged":cond(num1,den1),
      "p_fraud_given_all_risks":cond(num2,den2),
      "p_flagged_given_legit_high_device":cond(num3,den3),
      "evidence":{"p_flagged":den1,"p_all_three_risks":den2,
                  "p_legit_high_device":den3},
      "normalization":sum(total.values())
    }

@app.get("/")
def home(): return FileResponse("static/index.html")

@app.post("/api/infer")
def api_infer(model: Model):
    return infer(model)

@app.get("/api/defaults")
def defaults():
    cpt={}
    for f,a,l,d in product([0,1], repeat=4):
        # A deliberately illustrative conditional flagging table.
        score=0.02 + 0.24*f + 0.18*a + 0.16*l + 0.20*d
        cpt[f"{f}{a}{l}{d}"]=min(score,0.98)
    return Model(flag_cpt=cpt).model_dump()
