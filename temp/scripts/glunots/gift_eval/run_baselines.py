#!/usr/bin/env python
import os
import pandas as pd
from gift_eval.data import Dataset
from gift_eval.baselines.feedforward import zero_shot as ff_zero_shot

def main():
    # 1) where your splits live
    data_root = os.getenv("GIFT_EVAL", "temp/datasets/gift_eval")
    # 2) where to save the CSV
    out_dir   = os.getenv("BASELINE_OUT", "temp/benchmarks/gift_eval/feedforward")
    os.makedirs(out_dir, exist_ok=True)

    # 3) load the benchmark
    ds = Dataset(root_path=data_root)

    # 4) run the zero‑shot feedforward baseline
    results = ff_zero_shot(ds)  # list of dicts, one per series

    # 5) write the 98×15 CSV
    df = pd.DataFrame(results)
    df.to_csv(f"{out_dir}/all_results.csv", index=False)
    print(f"✅ FeedForward baseline results → {out_dir}/all_results.csv")

if __name__ == "__main__":
    main()
