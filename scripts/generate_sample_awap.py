"""Generate synthetic AWAP-format NetCDF files for local development and testing."""
import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import gaussian_filter

from config import HR_SIZE


def get_args():
    parser = argparse.ArgumentParser(description="Generate synthetic AWAP NetCDF files for testing.")
    parser.add_argument('--output_dir', type=str, default='./awap', help='Output directory')
    parser.add_argument('--start_year', type=int, default=2002)
    parser.add_argument('--end_year', type=int, default=2003)
    parser.add_argument('--sigma', type=int, default=15,
                        help='Gaussian smoothing sigma; higher = larger rain patches')
    return parser.parse_args()


def generate_rain_field(sigma):
    """Return a (1, lat, lon) synthetic precipitation array in mm/day."""
    lon_size, lat_size = HR_SIZE   # HR_SIZE is (width, height) = (886, 691)
    noise = np.random.rand(1, lat_size, lon_size)
    rain = gaussian_filter(noise, sigma=(0, sigma, sigma))
    rain = (rain - rain.min()) / (rain.max() - rain.min())
    return rain.astype(np.float32) * 100


def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)

    lon_size, lat_size = HR_SIZE
    date_range = pd.date_range(
        start=f"{args.start_year}-01-01",
        end=f"{args.end_year}-12-31",
        freq='D',
    )

    for current_date in date_range:
        data = generate_rain_field(args.sigma)
        ds = xr.Dataset(
            {"precip": (("time", "lat", "lon"), data)},
            coords={
                "time": [current_date],
                "lat": np.arange(lat_size),
                "lon": np.arange(lon_size),
            }
        )
        filename = os.path.join(args.output_dir, current_date.strftime("%Y%m%d") + ".nc")
        ds.to_netcdf(filename, encoding={'precip': {'zlib': True, 'complevel': 1}})
        print(f"  wrote {filename}")


if __name__ == "__main__":
    main()
