import xarray as xr
import numpy as np
import os
import pandas as pd
from scipy.ndimage import gaussian_filter


def generate_realistic_rain(lat, lon, sigma=10):
    # 1. 生成原始随机噪声
    noise = np.random.rand(1, lat, lon)
    # 2. 使用高斯滤波器平滑，sigma 决定了降雨团块的大小
    # sigma 越大，降水分布越平滑、团块越大
    rain = gaussian_filter(noise, sigma=(0, sigma, sigma))
    # 3. 归一化并增强对比度（让降水看起来更集中）
    rain = (rain - rain.min()) / (rain.max() - rain.min())
    return rain.astype(np.float32) * 100


def generate_daily_nc_files(start_year=2002, end_year=2003, output_dir="../awap"):
    if not os.path.exists(output_dir): os.makedirs(output_dir)
    lat, lon = 688, 880
    date_range = pd.date_range(start=f"{start_year}-01-01", end=f"{end_year}-12-31", freq='D')

    print("开始生成具有空间相关性的真实感降水数据...")
    for current_date in date_range:
        # 生成平滑后的降水
        data = generate_realistic_rain(lat, lon, sigma=15)

        ds = xr.Dataset(
            {"precip": (("time", "lat", "lon"), data)},
            coords={"time": [current_date], "lat": np.arange(lat), "lon": np.arange(lon)}
        )

        filename = os.path.join(output_dir, current_date.strftime("%Y%m%d") + ".nc")
        ds.to_netcdf(filename, encoding={'precip': {'zlib': True, 'complevel': 1}})


if __name__ == "__main__":
    generate_daily_nc_files()