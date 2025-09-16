#!/usr/bin/env python
import os, json, csv, argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import time
from dotenv import load_dotenv
from gift_eval.data import Dataset
from gluonts.ev.metrics import (
    MSE, MAE, MASE, MAPE, SMAPE, MSIS,
    RMSE, NRMSE, ND, MeanWeightedSumQuantileLoss
)
from gluonts.model import evaluate_model
from gluonts.torch.model.simple_feedforward import SimpleFeedForwardEstimator
from gluonts.time_feature import get_seasonality
from gluonts.model import evaluate_model
from gluonts.torch.model.simple_feedforward import SimpleFeedForwardEstimator
import csv
import os
import time
from gluonts.time_feature import get_seasonality
from gift_eval.data import Dataset

# 导入原有的所有函数和类
from run_gift_eval import *

def process_single_task(task_info):
    """处理单个任务的函数，用于多进程并行"""
    name, freq, term, args = task_info
    
    try:
        print(f"\n=== Task: {name}/{freq}/{term} ===")
        
        # 设置设备
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        
        # 加载数据集
        root = os.getenv("GIFT_EVAL")
        base = os.path.join(root, name)
        use_freq = (freq is not None) and os.path.isdir(os.path.join(base, freq))
        ds_name_full = f"{name}/{freq}" if use_freq else name

        probe = Dataset(name=ds_name_full, term=term, to_univariate=False)
        to_univariate = False if probe.target_dim == 1 else True
        ds = Dataset(name=ds_name_full, term=term, to_univariate=to_univariate)
        pred_len = ds.prediction_length
        seq_len = 336
        stride = args.stride or pred_len

        # 训练数据
        train_ds = GiftWindows(ds.training_dataset, seq_len=seq_len, pred_len=pred_len, stride=stride)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

        # 模型
        sample_item = next(iter(ds.training_dataset))
        C = to_tensor_target(sample_item).shape[1]
        model = god_dynamight(
            input_dim=C,
            hidden_dim=args.hidden_dim,
            output_dim=C,
            step_emb=0,
            num_residual_blocks=args.num_layers,
            num_features=0,
            num_components=args.num_components,
            residual_block="dwglu",
            dropout=args.dropout,
            init_skip=True,
            stick_alpha=1.0,
            seq_len=seq_len,
            pred_len=pred_len,
            latent_dim=32,
            pretrain_mode=True,
        )

        # 训练
        train_model(model, train_loader, device, epochs=args.epochs, lr=1e-4)

        # 根据数据集特性设置lead_time
        lead_time = get_lead_time(name, freq or "D", term)
        print(f"[Config] Dataset: {name}/{freq}/{term}, Lead time: {lead_time}")
        
        # 使用自定义预测器直接生成 Forecast 列表
        predictor = GodDynamightPredictor(
            model=model,
            prediction_length=pred_len,
            lead_time=lead_time,
            ctx_len=seq_len,
            device=str(device),
            num_samples=100,
        )
        
        season_length = get_seasonality(ds.freq)
        res = evaluate_model(
            predictor,
            test_data=ds.test_data,
            metrics=metrics,
            batch_size=1024,
            axis=None,
            mask_invalid_label=True,
            allow_nan_forecast=False,
            seasonality=season_length,
        )

        # 定义变量
        ds_config = f"{name}/{freq or 'None'}/{term}"
        model_name = "god-dynamight"
        ds_key = name.lower()
        
        # 创建输出目录和CSV文件路径
        out_dir = args.results_dir
        os.makedirs(out_dir, exist_ok=True)
        out_csv = os.path.join(out_dir, "all_results.csv")
        
        # 加载数据集属性
        DP = os.path.join(os.getenv("GIFT_EVAL"), "dataset_properties.json")
        dataset_properties_map = json.load(open(DP))
        
        # Append the results to the CSV file
        with open(out_csv, "a", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(
                [
                    ds_config,
                    model_name,
                    res["MSE[mean]"][0],
                    res["MSE[0.5]"][0],
                    res["MAE[0.5]"][0],
                    res["MASE[0.5]"][0],
                    res["MAPE[0.5]"][0],
                    res["sMAPE[0.5]"][0],
                    res["MSIS"][0],
                    res["RMSE[mean]"][0],
                    res["NRMSE[mean]"][0],
                    res["ND[0.5]"][0],
                    res["mean_weighted_sum_quantile_loss"][0],
                    dataset_properties_map.get(ds_key, {}).get("domain", "Unknown"),
                    dataset_properties_map.get(ds_key, {}).get("num_variates", to_tensor_target(sample_item).shape[1]),
                ]
            )

        print(f"✓ Completed: {ds_config}")
        return {"task": ds_config, "status": "success", "results": res}
        
    except Exception as e:
        print(f"✗ Failed: {name}/{freq}/{term} - {str(e)}")
        return {"task": f"{name}/{freq}/{term}", "status": "failed", "error": str(e)}

def main_parallel():
    """并行版本的主函数"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=str, default=None,
                    help="逗号分隔的 name/freq/term 或 name/term；留空则自动遍历 $GIFT_EVAL 全部可用任务")
    ap.add_argument("--results_dir", type=str, default="results/god-dynamight")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--stride", type=int, default=None,
                    help="训练窗步长，默认=prediction_length")
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--num_layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--num_components", type=int, default=7)
    ap.add_argument("--tree_depth", type=int, default=3)
    ap.add_argument("--leaf_kernel", type=int, default=5)
    ap.add_argument("--overlap", type=int, default=8)
    ap.add_argument("--ctx_len", type=int, default=336)
    ap.add_argument("--tasks_csv", type=str, default=None, help="CSV 文件路径，包含一列名为 'dataset' 的数据集列表")
    ap.add_argument("--max_tasks", type=int, default=None, help="可选：只跑前 N 个任务做快速冒烟测试。")
    ap.add_argument("--seq_len", type=int, default=336)
    ap.add_argument("--skip", type=int, default=0, help="跳过前 N 个任务")
    ap.add_argument("--take", type=int, default=None, help="只取前 K 个任务")
    ap.add_argument("--start_from", type=str, default=None, help="从某个 'name/freq/term' 开始")
    ap.add_argument("--skip_names", type=str, default="", help="逗号分隔，需要排除的任务名")
    ap.add_argument("--resume_from_results", action="store_true",
                    help="从已存在的 results CSV 中读取已完成任务并跳过")
    ap.add_argument("--log_file", type=str, default=None, help="Optional: write all stdout/stderr to this log file")
    # 新增并行参数
    ap.add_argument("--num_workers", type=int, default=4, help="并行进程数")
    ap.add_argument("--gpu_per_worker", type=float, default=1.0, help="每个进程使用的GPU内存比例")
    args = ap.parse_args()

    # 加载环境变量
    load_dotenv()
    
    # 获取任务列表
    if args.tasks_csv:
        tasks = load_tasks_from_csv(args.tasks_csv)
    elif args.tasks:
        tasks = [parse_task(t.strip()) for t in args.tasks.split(",")]
    else:
        tasks = list_all_tasks(os.getenv("GIFT_EVAL"))
    
    # 应用过滤和限制
    tasks = apply_task_filters(tasks, args)
    
    print(f"Total tasks to process: {len(tasks)}")
    print(f"Using {args.num_workers} parallel workers")
    
    # 准备任务信息
    task_infos = [(name, freq, term, args) for name, freq, term in tasks]
    
    # 创建输出目录
    os.makedirs(args.results_dir, exist_ok=True)
    
    # 初始化CSV文件
    out_csv = os.path.join(args.results_dir, "all_results.csv")
    if not os.path.exists(out_csv):
        with open(out_csv, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                "dataset", "model", "eval_metrics/MSE[mean]", "eval_metrics/MSE[0.5]",
                "eval_metrics/MAE[0.5]", "eval_metrics/MASE[0.5]", "eval_metrics/MAPE[0.5]",
                "eval_metrics/sMAPE[0.5]", "eval_metrics/MSIS", "eval_metrics/RMSE[mean]",
                "eval_metrics/NRMSE[mean]", "eval_metrics/ND[0.5]", "eval_metrics/mean_weighted_sum_quantile_loss",
                "domain", "num_variates"
            ])
    
    # 并行处理任务
    start_time = time.time()
    completed = 0
    failed = 0
    
    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        # 提交所有任务
        future_to_task = {executor.submit(process_single_task, task_info): task_info for task_info in task_infos}
        
        # 处理完成的任务
        for future in as_completed(future_to_task):
            task_info = future_to_task[future]
            try:
                result = future.result()
                if result["status"] == "success":
                    completed += 1
                    print(f"✓ [{completed}/{len(tasks)}] {result['task']}")
                else:
                    failed += 1
                    print(f"✗ [{failed} failed] {result['task']}: {result['error']}")
            except Exception as e:
                failed += 1
                print(f"✗ [{failed} failed] {task_info[0]}/{task_info[1]}/{task_info[2]}: {str(e)}")
    
    # 输出最终结果
    total_time = time.time() - start_time
    print(f"\n=== 并行处理完成 ===")
    print(f"总任务数: {len(tasks)}")
    print(f"成功完成: {completed}")
    print(f"失败: {failed}")
    print(f"总耗时: {total_time:.2f}秒")
    print(f"平均每任务: {total_time/len(tasks):.2f}秒")
    print(f"结果保存在: {out_csv}")

if __name__ == "__main__":
    main_parallel()
