# src/data/gift_eval_loader.py
import os
from datasets import load_from_disk
from gluonts.dataset.common import ListDataset, TrainDatasets

def load_gift_eval_datasets(root: str, freq: str = None):
    """
    Returns a TrainDatasets(train, test) for Gift‑Eval.
    Expects splits in:
      {root}/train/, {root}/validation/, {root}/test/
    We'll treat the 'validation' split as your test set.
    """
    # you can optionally infer freq from the first item
    def _to_list(ds):
        return ListDataset(
          [
            {"start": row["start_timestamp"], "target": row["values"]}
            for row in ds
          ],
          freq=ds[0]["freq"] if freq is None else freq,
        )

    ds_train = load_from_disk(os.path.join(root, "train"))
    ds_val   = load_from_disk(os.path.join(root, "validation"))
    return TrainDatasets(
      train=_to_list(ds_train),
      test =_to_list(ds_val),
    )
