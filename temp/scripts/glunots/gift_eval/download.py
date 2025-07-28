# temp/scripts/gluonts/gift_eval/download.py
from datasets import load_dataset
import os

if __name__ == "__main__":
    splits = load_dataset("Salesforce/GiftEval")
    out = "temp/datasets/gift_eval"
    for split in ["train", "validation", "test"]:
        path = os.path.join(out, split)
        os.makedirs(path, exist_ok=True)
        splits[split].save_to_disk(path)
    print("✅ Downloaded splits to", out)
