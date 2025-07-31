from gluonts.dataset.loader import TrainDataLoader, InferenceDataLoader
from gluonts.dataset.split import OffsetSplitter
from gluonts.itertools import Cached
from gluonts.torch.batchify import batchify
from torch.utils.data import DataLoader
from src.data.time_lib import data_provider, unify_batch, UnifiedLoader
from src.utils.data_utils import prepare_dataset_and_transforms
from src.utils import create_splitter
from gluonts.dataset.field_names import FieldName
from src.utils import MaskInput

def make_timelib_loaders(args):
    # original TimeLib
    train_ds, train_raw = data_provider(args, "train")
    val_ds,   val_raw   = data_provider(args, "val")
    test_ds,  test_raw  = data_provider(args, "test")

    # wrap to dict batches
    train_dl = UnifiedLoader(train_raw, unify_batch)
    val_dl   = UnifiedLoader(val_raw,   unify_batch)
    test_dl  = UnifiedLoader(test_raw,  unify_batch)
    return train_dl, val_dl, test_dl

def make_gluon_loaders(cfg):
    # GluonTS branch
    train_data, transformed_data, dataset, model, transformation = prepare_dataset_and_transforms(cfg)
    # split out val if you like, e.g.:
    splitter = OffsetSplitter(offset=- (cfg.context_length + cfg.prediction_length))
    train_ts, val_ts = splitter.split(dataset.train)
    train_trans  = transformation.apply(train_ts, is_train=True)
    val_trans    = transformation.apply(val_ts,   is_train=False)
    test_trans   = transformation.apply(dataset.test,  is_train=False)

    train_dl = TrainDataLoader(Cached(train_trans),
                               batch_size=cfg.batch_size,
                               stack_fn=batchify,
                               transform=create_splitter(cfg.context_length, cfg.prediction_length, "train"),
                               num_batches_per_epoch=cfg.num_batches_per_epoch)
    val_dl   = InferenceDataLoader(Cached(val_trans),
                                   batch_size=cfg.batch_size,
                                   stack_fn=batchify,
                                   transform=create_splitter(cfg.context_length, cfg.prediction_length, "val"))
    test_dl  = InferenceDataLoader(Cached(test_trans),
                                   batch_size=cfg.batch_size,
                                   stack_fn=batchify,
                                   transform=create_splitter(cfg.context_length, cfg.prediction_length, "val"))
    return train_dl, val_dl, test_dl


def make_gluon_loaders_from_train_test(train_ds, test_ds, cfg):
    """
    Wrap a pair of GluonTS ListDatasets into your Train/Val/Test PyTorch loaders.
    """
    # Treat `test_ds` as your validation + test split
    val_ds = test_ds

    train_dl = TrainDataLoader(
        Cached(train_ds),
        batch_size=cfg.data.batch_size,
        stack_fn=batchify,
        transform=create_splitter(
            cfg.data.context_length,
            cfg.data.prediction_length,
            "train",
        ),
        num_batches_per_epoch=cfg.data.num_batches_per_epoch,
    )

    val_dl = InferenceDataLoader(
        Cached(val_ds),
        batch_size=cfg.data.batch_size,
        stack_fn=batchify,
        transform=create_splitter(
            cfg.data.context_length,
            cfg.data.prediction_length,
            "val",
        ),
    )

    # use the same val_dl for test
    return train_dl, val_dl, val_dl