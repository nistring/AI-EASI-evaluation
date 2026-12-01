"""SD of the three dermatologists' regional scores (unweighted) and EASI per patient, mean over the 14 patients, as reported
in the original manuscript's Table 4 next to the model's MAE. Output: runs/analysis/wb/expert_sd.csv. CPU only.
Usage (repo root): python analysis_wb/expert_sd.py"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb_eval as W  # noqa: E402  (chdirs to the repo root)

exp, _ = W.load_experts()
T = {e: W.aggregate(exp, f"{e}_EASI") for e in ("E1", "E2", "E3")}
per_patient_sd = pd.concat([T[e] for e in T], keys=list(T)).groupby(level=1).std(ddof=1)
out = per_patient_sd.mean().rename("expert_sd").to_frame()
out["n_patients"] = len(per_patient_sd)
out.index.name = "region"
Path("runs/analysis/wb").mkdir(parents=True, exist_ok=True)
out.to_csv("runs/analysis/wb/expert_sd.csv")
print(out.round(2).to_string())
