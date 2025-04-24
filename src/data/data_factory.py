from .data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_M4, PSMSegLoader, \
    MSLSegLoader, SMAPSegLoader, SMDSegLoader, SWATSegLoader, UEAloader
from .uea import collate_fn
from torch.utils.data import DataLoader

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'custom': Dataset_Custom,
    'm4': Dataset_M4,
    'PSM': PSMSegLoader,
    'MSL': MSLSegLoader,
    'SMAP': SMAPSegLoader,
    'SMD': SMDSegLoader,
    'SWAT': SWATSegLoader,
    'UEA': UEAloader
}


def data_provider(args, flag):
    Data = data_dict[args.dataset]
    timeenc = 0 if args.embed != 'timeF' else 1

    shuffle_flag = False if (flag == 'test' or flag == 'TEST') else True
    drop_last = False
    batch_size = args.batch_size
    freq = args.freq

    if args.setup == 'anomaly_detection':
        drop_last = False
        data_set = Data(
            args = args,
            root_path=args.root_path,
            win_size=args.seq_len,
            flag=flag,
        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)
        return data_set, data_loader
    elif args.setup == 'classification':
        drop_last = False
        data_set = Data(
            args = args,
            root_path=args.root_path,
            flag=flag,
        )

        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            collate_fn=lambda x: collate_fn(x, max_len=args.seq_len)
        )
        return data_set, data_loader
    else:
        if args.dataset == 'm4':
            drop_last = False
        data_set = Data(
            args = args,
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            seasonal_patterns=args.seasonal_patterns
        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers or 8,
            pin_memory=True,
            drop_last=drop_last,
            collate_fn=unify_batch)
        return data_set, data_loader

import numpy as np
import torch
def unify_batch(batch):
    xs, ys, xms, yms = zip(*batch)
    # stack into NumPy
    xs_np  = np.stack(xs , axis=0).astype(np.float32)  # [B, seq_len, 1]
    ys_np  = np.stack(ys , axis=0).astype(np.float32)  # [B, pred_len, 1]
    xms_np = np.stack(xms, axis=0).astype(np.float32)  # [B, seq_len, feat_dim]
    yms_np = np.stack(yms, axis=0).astype(np.float32)  # [B, pred_len, feat_dim]

    # convert to torch
    past_target        = torch.from_numpy(xs_np)  # [B, seq_len, 1]
    future_target      = torch.from_numpy(ys_np)  # [B, pred_len, 1]
    past_time_feat     = torch.from_numpy(xms_np)
    future_time_feat   = torch.from_numpy(yms_np)
    past_observed      = torch.ones_like(past_target)
    future_observed    = torch.zeros_like(future_target)
    stats_np = np.stack([
        xs_np.mean(axis=1),
        xs_np.std(axis=1, ddof=0).clip(min=1e-5),
    ], axis=1).astype(np.float32)           # [B,2]
    stats = torch.from_numpy(stats_np)      # [B,2]

    return {
        "past_target":          past_target,
        "future_target":        future_target,
        "past_observed_values": past_observed,
        "future_observed_values": future_observed,
        "past_time_feat":       past_time_feat,
        "future_time_feat":     future_time_feat,
        "feat_static_cat":      None,
        "feat_static_real":     None,
        "stats":                stats,
    }
        
class UnifiedLoader:
    """
    Wraps any DataLoader that yields (x, y, x_mark, y_mark)
    and applies `unify_fn` to turn it into your dict.
    """
    def __init__(self, loader, unify_fn):
        self.loader = loader
        self.unify_fn = unify_fn

    def __iter__(self):
        for batch in self.loader:
            yield self.unify_fn(batch)

    def __len__(self):
        return len(self.loader)