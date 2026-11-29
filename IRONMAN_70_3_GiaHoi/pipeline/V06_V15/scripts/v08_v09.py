from pathlib import Path
import argparse
import json
import re
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--fit", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parents[3]
out = Path(__file__).resolve().parents[1] / "out"
khue = root / "reference/khue" / "v1"
raw = root / "data/v1/ironman_cleaned_final.csv"
notebook = json.loads((khue / "ML_model.ipynb").read_text(encoding="utf-8"))
source = lambda i: "".join(notebook["cells"][i]["source"])
print("V08/V09", raw, khue / "ML_model.ipynb", flush=True)
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import pycountry_convert as pc
env = dict(pd=pd, np=np, HAS_PC=True, pc=pc, LabelEncoder=LabelEncoder,
           mean_absolute_error=mean_absolute_error, mean_squared_error=mean_squared_error,
           r2_score=r2_score)
exec(source(2)[source(2).index("VALID_AG ="):], env)
counts = []
references = iter([1186229,1182774,1182774,1173112,1149658,1138682])
for line in source(4).splitlines():
    if line.startswith("df_raw ="):
        env["df_raw"] = pd.read_csv(raw)
        counts.append(("raw", len(env["df_raw"]), next(references)))
    elif re.match(r"^(df|Q1|Q99)\s*=", line):
        exec(line, env)
        if re.match(r"^df\s*=\s*df\[", line):
            counts.append((line, len(env["df"]), next(references)))
for stage, frame in [("train", env["df"].loc[lambda d:d.EventYear.between(2004,2020)]),
                     ("test", env["df"].loc[lambda d:d.EventYear.between(2021,2023)])]:
    counts.append((stage,len(frame),814715 if stage=="train" else 323967))
    if stage=="test":
        counts.extend((str(y), int(frame.EventYear.eq(y).sum()), ref)
                      for y,ref in zip(range(2021,2024),[92233,119016,112718]))
literal = pd.read_csv(raw,usecols=["CountryISO2"],keep_default_na=False)
namibia = literal.CountryISO2.eq("NA")
df = env["df"]
counts += [("Namibia raw literal NA",int(namibia.sum()),None),
           ("Namibia raw parsed missing",int(env["df_raw"].loc[namibia,"CountryISO2"].isna().sum()),None),
           ("Namibia retained after filters",int(namibia.loc[df.index].sum()),None)]
table = pd.DataFrame(counts,columns=["stage","actual","reference"])
table["difference"] = table.actual-table.reference
table.to_csv(out/"v1_count_reproduction.csv",index=False,encoding="utf-8-sig")
print(table.to_string(index=False),flush=True)
if args.fit:
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    env.update(LinearRegression=LinearRegression, RandomForestRegressor=RandomForestRegressor)
    exec(source(6), env)
    print("V1 Namibia continent",env["df"].loc[namibia.loc[df.index],"Continent"].unique(),flush=True)
    exec(source(8), env)
    reported = pd.read_csv(khue/"metrics_reported.csv")
    rows=[]
    for cell, letter, checkpoint in [(10,"A","C0"),(12,"B","C2")]:
        for model in ["LR","RF"]:
            prefix=model.lower()
            block=source(cell)
            start=block.index(f"{prefix}_{letter} =")
            end=block.index("\n",block.index(f"metrics_{prefix}_{letter} =",start))
            exec(block[start:end],env)
            result=env[f"metrics_{prefix}_{letter}"]
            ref=reported.loc[reported.checkpoint.eq(checkpoint)&reported.model.eq(model),"mae_minutes"].item()
            rows.append((checkpoint,model,ref,result["MAE_min"],result["MAE_min"]-ref))
            pd.DataFrame(rows,columns=["checkpoint","model","reported_mae","rerun_mae","delta_mae"]).to_csv(out/"v1_mae_reproduction.csv",index=False)

