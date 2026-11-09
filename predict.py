"""Predict torrefied solid yield for new runs with the saved best model.

    uv run python predict.py new_runs.csv [-o predictions.csv]

The input CSV needs the model's feature columns (see results/best_model.joblib "features";
missing composition values are allowed and imputed). Temperature in °C, time in minutes,
composition and proximate analysis in wt %, HHV in MJ/kg.
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from torrefy import config as C


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()

    bundle = joblib.load(C.RESULTS / "best_model.joblib")
    df = pd.read_csv(args.csv)
    missing = [f for f in bundle["features"] if f not in df]
    if missing:
        raise SystemExit(f"missing columns: {missing}")
    lo, hi = C.TEMP_RANGE
    outside = ~df["torrefaction_temp"].between(lo, hi)
    if outside.any():
        print(f"warning: {outside.sum()} rows outside the {lo}-{hi} °C training range")
    df["predicted_solid_yield"] = bundle["model"].predict(df[bundle["features"]]).astype(float).round(2)
    print(f"model: {bundle['name']} ({bundle['method']} tuned)")
    if args.output:
        df.to_csv(args.output, index=False)
        print(f"wrote {args.output}")
    else:
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
