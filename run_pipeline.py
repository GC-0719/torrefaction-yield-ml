"""Run the pipeline: uv run python run_pipeline.py [clean|features|selection|impute|baseline|tune|sensitivity|stats|data_effect|all]"""
import argparse
import time

STEPS = ["clean", "features", "selection", "impute", "baseline", "tune", "sensitivity", "stats", "data_effect"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", nargs="*", default=["all"], choices=STEPS + ["all"])
    parser.add_argument("--quick", action="store_true", help="small budgets for a fast smoke test")
    args = parser.parse_args()
    steps = STEPS if "all" in args.steps else args.steps

    for step in steps:
        t0 = time.time()
        print(f"\n===== {step} =====")
        if step == "clean":
            from torrefy import data
            data.run()
        elif step == "features":
            from torrefy import features
            features.run()
        elif step == "selection":
            from torrefy import features
            features.run_selection()
        elif step == "impute":
            from torrefy import impute
            impute.run_study(quick=args.quick)
        elif step == "baseline":
            from torrefy import evaluate
            evaluate.run_baseline()
        elif step == "tune":
            from torrefy import tuning
            tuning.run(quick=args.quick)
        elif step == "sensitivity":
            from torrefy import sensitivity
            sensitivity.run(quick=args.quick)
        elif step == "stats":
            from torrefy import stats
            stats.run(quick=args.quick)
        elif step == "data_effect":
            from torrefy import stats
            stats.run_data_effect()
        print(f"[{step} done in {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
