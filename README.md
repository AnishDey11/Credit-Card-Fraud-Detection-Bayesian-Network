# FraudLens — Credit Card Fraud Detection with a Bayesian Network

A FastAPI + HTML/CSS/JavaScript application that performs exact Bayesian inference for the three assignment questions.

## Run on Windows
1. Install Python 3.10 or newer.
2. Extract the project ZIP.
3. Double-click `run.bat` (or run it from Command Prompt).
4. Open http://127.0.0.1:8000 if it does not open automatically.

## Run manually
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

## Bayesian network
- `F`: transaction is fraudulent (prior probability).
- `A`: amount is unusually high.
- `L`: transaction location is unusual.
- `D`: device is unfamiliar.
- `R`: transaction is flagged for review.

Graph: `F → A`, `F → L`, `F → D`, and `{F,A,L,D} → R`.

The model factorizes as:
`P(F,A,L,D,R) = P(F) P(A|F) P(L|F) P(D|F) P(R|F,A,L,D)`.

The app enumerates all 32 assignments of the five binary variables, sums their joint probabilities, and computes the requested conditional probabilities. In question (iii), location is unobserved and is correctly marginalized out.

## Editable parameters
All seven prior/likelihood values and all 16 entries in the flagging CPT are editable in the browser. Values are probabilities from 0 to 1. Click **Run inference** after editing.

## Important academic note
The starting numbers are illustrative assumptions, not real bank data or calibrated fraud rates. Replace them with estimates learned from historical labeled transactions before treating outputs as operational. This is a teaching model, not a production fraud system.
