# Step 2: put the saved model behind a web page
import skops.io as sio
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI()
model = sio.load("model.skops")             # loads only known-safe types

class Loan(BaseModel):                      # the inputs we accept, with limits
    income: float = Field(ge=15, le=150)
    loan: float = Field(ge=1, le=30)
    emi: float = Field(ge=0, le=40)

@app.post("/predict")                       # the page sends numbers here
def predict(d: Loan):
    p = model.predict_proba([[d.income, d.loan, d.emi]])[0][1]
    return {"approve": bool(p >= 0.5), "chance": round(float(p) * 100, 1)}

PAGE = """<!doctype html>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan demo</title>
<style>
body{font-family:sans-serif;max-width:380px;margin:30px auto;padding:0 16px}
input,button{width:100%;box-sizing:border-box;padding:12px;margin:6px 0 14px;font-size:16px}
button{background:#111;color:#fff;border:0;border-radius:6px}
#out{font-size:20px;font-weight:bold}
</style>
<h2>Loan approval demo</h2>
<p>Practice model on made-up data. Not real advice.</p>
<form id="f">
Monthly income (thousand &#8377;, 15-150)
<input name="income" type="number" step="any" min="15" max="150" value="60" required>
Loan amount (lakh &#8377;, 1-30)
<input name="loan" type="number" step="any" min="1" max="30" value="10" required>
Current EMI (thousand &#8377;, 0-40)
<input name="emi" type="number" step="any" min="0" max="40" value="5" required>
<button>Check</button>
</form>
<div id="out"></div>
<script>
f.onsubmit = async e => {
  e.preventDefault();                       // don't reload the page
  const body = JSON.stringify(Object.fromEntries(new FormData(f)));
  const r = await fetch("/predict", {method:"POST", headers:{"Content-Type":"application/json"}, body});
  if (!r.ok) { out.textContent = "Check your inputs."; return; }
  const d = await r.json();
  out.textContent = (d.approve ? "Likely approved" : "Likely rejected") + " (" + d.chance + "%)";
};
</script>"""

@app.get("/", response_class=HTMLResponse)  # opening the site shows the page
def home():
    return PAGE
