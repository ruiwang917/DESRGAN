import torch
import argparse
from torch.utils.data import DataLoader
from torchvision import transforms
from datetime import datetime
import numpy as np
import os
import properscoring as ps

from data.dataset import ACCESS_AWAP_eval
from utils.loss_ensemble import (
    mae, mae_mean, mae_median,
    bias, bias_median,
    rmse,
    bias_relative, bias_relative_median,
)


def write_log(log, log_path):
    print(log)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as f:
        f.write(log + "\n")


def save_metric(values, output_dir, metric_key, year, lead):
    out_dir = os.path.join(output_dir, metric_key, str(year))
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, f"lead_time{lead}_whole"), np.mean(values, axis=0))


def evaluate_year(year, args):
    log_path = os.path.join(args.output_dir, "eval.txt")
    write_log(f"Evaluating year {year}", log_path)

    lr_transforms = transforms.Compose([transforms.ToTensor()])
    hr_transforms = transforms.Compose([transforms.ToTensor()])

    # Build dataset once — filesystem scan and coordinate read happen here.
    # Lead time is updated in-place each iteration to avoid redundant rescans.
    args.leading_time_we_use = 0
    data_set = ACCESS_AWAP_eval(
        datetime(year, 1, 1), datetime(year, 12, 31),
        lr_transform=lr_transforms, hr_transform=hr_transforms,
        shuffle=False, args=args,
    )

    for lead in range(args.days):
        data_set.leading_time_we_use = lead
        data_set.filename_list = data_set.get_filename_with_time_order(data_set.file_ACCESS_dir)

        # drop_last=True ensures every batch has exactly batch_size samples,
        # so range(batch_size // ensemble) is always correct
        test_loader = DataLoader(
            data_set, batch_size=args.batch_size,
            shuffle=False, num_workers=args.n_threads, drop_last=True,
        )

        metrics = {
            "mae": [],
            "mae_mean": [],
            "mae_median": [],
            "bias": [],
            "bias_median": [],
            "rmse": [],
            "crps": [],
            "bias_relative_median/0.5": [],
            "bias_relative_median/1": [],
            "bias_relative_median/2": [],
            "bias_relative_median/2.9": [],
            "bias_relative/3": [],
            "bias_relative_median/4": [],
        }

        with torch.no_grad():
            for pr, hr, _, _, _ in test_loader:
                pr_np = pr.cpu().numpy()
                hr_np = hr.cpu().numpy()

                for i in range(args.batch_size // args.ensemble):
                    a = np.squeeze(pr_np[i * args.ensemble:(i + 1) * args.ensemble])
                    b = np.squeeze(hr_np[i * args.ensemble])

                    metrics["mae"].append(mae(a, b))
                    metrics["mae_mean"].append(mae_mean(a, b))
                    metrics["mae_median"].append(mae_median(a, b))
                    metrics["bias"].append(bias(a, b))
                    metrics["bias_median"].append(bias_median(a, b))
                    metrics["rmse"].append(rmse(a, b))
                    metrics["crps"].append(ps.crps_ensemble(b, np.transpose(a, (1, 2, 0))))
                    metrics["bias_relative_median/0.5"].append(bias_relative_median(a, b, constant=0.5))
                    metrics["bias_relative_median/1"].append(bias_relative_median(a, b, constant=1))
                    metrics["bias_relative_median/2"].append(bias_relative_median(a, b, constant=2))
                    metrics["bias_relative_median/2.9"].append(bias_relative_median(a, b, constant=2.9))
                    metrics["bias_relative/3"].append(bias_relative(a, b, constant=3))
                    metrics["bias_relative_median/4"].append(bias_relative_median(a, b, constant=4))

        for key, values in metrics.items():
            save_metric(values, args.output_dir, key, year, lead)

        write_log(f"  lead={lead}: saved {len(metrics)} metrics", log_path)


def get_args():
    parser = argparse.ArgumentParser(description="Evaluate DESRGAN on precipitation downscaling")

    parser.add_argument('--n_threads', type=int, default=0,
                        help='Number of data loader worker threads')
    parser.add_argument('--batch_size', type=int, default=44,
                        help='Batch size (must be divisible by --ensemble)')
    parser.add_argument('--ensemble', type=int, default=11,
                        help='Number of ensemble members to use (max 11)')
    parser.add_argument('--days', type=int, default=7,
                        help='Number of leading times to evaluate')
    parser.add_argument('--years', type=int, nargs='+', default=[2002, 2007, 2012],
                        help='Years to evaluate')
    parser.add_argument('--file_ACCESS_dir', type=str, required=True,
                        help='Directory of DESRGAN outputs from test.py (expects e01/…, e02/… subdirs)')
    parser.add_argument('--file_AWAP_dir', type=str, required=True,
                        help='Directory containing AWAP observation files')
    parser.add_argument('--output_dir', type=str, default='./eval_results',
                        help='Directory to save evaluation metric arrays')

    return parser.parse_args()


def main():
    args = get_args()
    print(f"DESRGAN eval | ensemble={args.ensemble} | batch={args.batch_size} | days={args.days}")

    for year in args.years:
        evaluate_year(year, args)
        print(f"{year} done")


if __name__ == '__main__':
    main()
