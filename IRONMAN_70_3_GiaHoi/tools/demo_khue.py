"""Try the three released Khue point models using a fictional athlete."""
import argparse

from prepare_data import ROOT, inputs, matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", choices=("I","II"), default="II")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    import json
    import pandas as pd
    from catboost import CatBoostRegressor

    directory = ROOT / "reference/khue"
    config = json.loads((directory / "config/run.json").read_text(encoding="utf-8"))
    manifest = {row["path"]: row for row in inputs()}
    athlete = {"gender":"F", "ageband":35, "countryiso":"US", "eventlocation":"IRONMAN 70.3 Florida",
               "eventyear":2019 if args.evaluation == "I" else 2022, "swimtime":2100, "biketime":9600}
    print("CatBoost_ref · fictional input · predicted total FinishTime")
    for checkpoint in ("C0","C1","C2"):
        model_file = directory / f"models/{args.evaluation}_{checkpoint}.cbm"
        relative = model_file.relative_to(ROOT).as_posix()
        if not matches(model_file, manifest[relative]):
            raise SystemExit(f"Missing or mismatched checkpoint model: {relative}. See data/inputs.csv.")
        columns = config["features_pre"] + config["checkpoints"][checkpoint]
        row = pd.DataFrame([athlete], columns=columns)
        model = CatBoostRegressor()
        model.load_model(str(model_file))
        if model.feature_names_ != columns:
            raise ValueError(f"Wrong feature order for {checkpoint}")
        seconds = model.predict(row, thread_count=args.threads).item()
        print(f"{args.evaluation} / {checkpoint}: {seconds:.3f} seconds ({seconds/60:.3f} minutes)")


if __name__ == "__main__":
    main()
