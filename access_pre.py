import os
import argparse
import xarray as xr
import numpy as np
import cv2
from mpl_toolkits.basemap import maskoceans


def get_args():
    parser = argparse.ArgumentParser(description="Process ACCESS-S1 climate data.")
    parser.add_argument('--input_dir', type=str, default='./access', help='Path to raw data')
    parser.add_argument('--output_dir', type=str, default='./pre_processed', help='Path to save output')
    parser.add_argument('--scale', type=float, default=1.5, help='Upscaling factor')
    parser.add_argument('--leading_time', type=int, default=7, help='Leading time to process')
    return parser.parse_args()


def process_file(file_path, save_path, args):
    """Process a single NetCDF file."""
    with xr.open_dataset(file_path) as ds_raw:
        ds_raw = ds_raw.fillna(0)

        # Spatial subsetting based on user requirements
        lat_mask = (ds_raw.lat >= -44.525) & (ds_raw.lat <= -9.975)
        lon_mask = (ds_raw.lon >= 111.975) & (ds_raw.lon <= 156.275)
        ds_au = ds_raw.sel(lat=ds_raw.lat[lat_mask], lon=ds_raw.lon[lon_mask])

        # Prepare interpolation grid
        new_w = int(ds_au.lon.size * args.scale)
        new_h = int(ds_au.lat.size * args.scale)
        new_lon = np.linspace(ds_au.lon[0], ds_au.lon[-1], new_w, dtype=np.float32)
        new_lat = np.linspace(ds_au.lat[0], ds_au.lat[-1], new_h, dtype=np.float32)
        lons_m, lats_m = np.meshgrid(new_lon, new_lat)

        processed_data = []
        # Process leading time steps
        for time_step in ds_au.time[:args.leading_time]:
            data = ds_au.sel(time=time_step)['pr'].values

            # Interpolation and Masking
            resized = cv2.resize(data, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            resized = np.clip(resized, 0, None)
            masked = maskoceans(lons_m, lats_m, resized, resolution='c', grid=1.25)
            processed_data.append(masked)

        # Construct Dataset
        ds_total = xr.DataArray(
            np.array(processed_data),
            dims=("time", "lat", "lon"),
            coords={"time": ds_au.time[:args.leading_time], "lat": new_lat, "lon": new_lon},
            name='pr'
        ).to_dataset()

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        ds_total.to_netcdf(save_path)


def main():
    args = get_args()
    ensembles = [f"e{i:02d}" for i in range(1, 12)]

    for exx in ensembles:
        input_folder = os.path.join(args.input_dir, exx)
        if not os.path.exists(input_folder): continue

        for file in os.listdir(input_folder):
            print(f"Processing: {exx}/{file}")
            process_file(os.path.join(input_folder, file),
                         os.path.join(args.output_dir, exx, file), args)


if __name__ == "__main__":
    main()