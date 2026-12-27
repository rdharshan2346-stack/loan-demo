# Step 1: train a tiny model on made-up loan data and save it
import numpy as np
import skops.io as sio                      # safer than pickle for saving models
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)             # same "random" data every run
n = 1000
income = rng.uniform(15, 150, n)            # monthly income, thousand rupees
loan = rng.uniform(1, 30, n)                # loan amount, lakh rupees
emi = rng.uniform(0, 40, n)                 # current monthly EMI, thousand rupees
X = np.column_stack([income, loan, emi])

# Invented rule plus noise: more income helps, bigger loan and EMI hurt
score = 0.06 * income - 0.18 * loan - 0.10 * emi + rng.normal(0, 1, n)
y = (score > 0).astype(int)                 # 1 = approve, 0 = reject

# Pipeline = scale the numbers first, then classify
model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X[:800], y[:800])                 # learn from 800 rows
print("accuracy on 200 unseen rows:", round(model.score(X[800:], y[800:]), 3))

sio.dump(model, "model.skops")
