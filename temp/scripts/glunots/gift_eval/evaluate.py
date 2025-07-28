# temp/scripts/gluonts/gift_eval/evaluate.py
from gift_eval import run_evaluation

if __name__ == "__main__":
    run_evaluation(
        preds_file="temp/exp/gift_eval_preds.pt",
        dataset="validation",
        output_path="temp/exp/gift_eval_metrics.json",
    )
    print("✅ Saved metrics to temp/exp/gift_eval_metrics.json")
