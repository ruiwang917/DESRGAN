import argparse
import glob
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import xarray as xr

from models import generator as arch
from config import DEVICE as device, LON_MIN, LON_MAX, LAT_MIN, LAT_MAX, HR_SIZE, LR_SIZE, ENSEMBLE_MEMBERS


def load_model(checkpoint_path):
    model = arch.RRDBNetx4x2(1, 1, 64, 23, gc=32).to(device)
    saved = torch.load(checkpoint_path, map_location=device)
    # train.py saves the full model object; unwrap DataParallel if needed
    src = saved.module if hasattr(saved, 'module') else saved
    model.load_state_dict(src.state_dict(), strict=True)
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model, range(torch.cuda.device_count()))
    model.eval()
    return model


def run_timestep(model, pr_slice, lon_mask, lat_mask):
    """Crop, resize, run model, and return output in mm/day."""
    data_au = pr_slice[lat_mask, :][:, lon_mask].astype(np.float32)
    data_au = cv2.resize(data_au, LR_SIZE, interpolation=cv2.INTER_CUBIC)

    batch = torch.from_numpy(data_au[np.newaxis, np.newaxis]).to(device)
    output = model(batch).cpu().numpy()

    output = np.clip(np.squeeze(output[0]), 0., 1.)
    output = cv2.resize(output, HR_SIZE, interpolation=cv2.INTER_CUBIC)
    return np.clip(output, 0., 1.)


def process_file(model, fn, en, out_dir):
    with xr.open_dataset(fn) as raw:
        pr = raw['pr'].values * 86400        # m/s -> mm/day
        lon = raw['lon'].values
        lat = raw['lat'].values
        time_values = raw['time'].values[:217]

    pr = np.log1p(np.clip(pr, 0, 1000)) / 7

    lon_mask = (lon >= LON_MIN) & (lon <= LON_MAX)
    lat_mask = (lat >= LAT_MIN) & (lat <= LAT_MAX)
    new_lon = np.linspace(lon[lon_mask][0], lon[lon_mask][-1], HR_SIZE[0], dtype=np.float32)
    new_lat = np.linspace(lat[lat_mask][0], lat[lat_mask][-1], HR_SIZE[1], dtype=np.float32)

    outputs = []
    with torch.no_grad():
        for t_idx, t_val in enumerate(time_values):
            output = run_timestep(model, pr[t_idx], lon_mask, lat_mask)
            outputs.append(xr.DataArray(
                np.expm1(output * 7),
                dims=("lat", "lon"),
                coords={"lat": new_lat, "lon": new_lon, "time": t_val},
                name='pr',
            ))

    save_dir = os.path.join(out_dir, en)
    os.makedirs(save_dir, exist_ok=True)
    startdate = str(time_values[0])[:10]
    savepath = os.path.join(save_dir, f"{startdate}_{en}.nc")
    xr.concat(outputs, dim="time").to_netcdf(savepath)
    print(f"  saved {savepath}")


def get_args():
    parser = argparse.ArgumentParser(description='Run DESRGAN inference on ACCESS data')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to generator checkpoint (.pth)')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Root directory of ACCESS files (expects e01/…, e02/… subdirs)')
    parser.add_argument('--output_dir', type=str, default='./test_output',
                        help='Directory to save output NC files')
    parser.add_argument('--ensemble', type=str, nargs='+', default=ENSEMBLE_MEMBERS,
                        help='Ensemble members to process')
    parser.add_argument('--years', type=int, nargs='+', default=[2009, 2011],
                        help='Years to include (matched against filename)')
    return parser.parse_args()


def main():
    args = get_args()

    model_name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    out_dir = os.path.join(args.output_dir, model_name)

    model = load_model(args.checkpoint)
    allfiles = glob.glob(os.path.join(args.input_dir, 'e*', '*.nc'))

    for en in args.ensemble:
        files = sorted(
            f for f in allfiles
            if en in f and any(f"da_pr_{y}" in f for y in args.years)
        )
        print(f"{en}: {len(files)} files")
        for fn in files:
            process_file(model, fn, en, out_dir)


if __name__ == '__main__':
    main()
