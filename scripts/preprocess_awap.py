"""Split AWAP precipitation files into daily NetCDF files."""
import argparse
import os
import xarray as xr


def get_args():
    parser = argparse.ArgumentParser(description="Split AWAP yearly files into daily NetCDF files.")
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Directory containing AWAP yearly NetCDF files')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save daily output files')
    parser.add_argument('--start_year', type=int, default=1990,
                        help='Start year (inclusive)')
    parser.add_argument('--end_year', type=int, default=2012,
                        help='End year (inclusive)')
    return parser.parse_args()


def process_file(filepath, output_dir):
    with xr.open_dataset(filepath) as ds_raw:
        lat = ds_raw["lat"].values
        lon = ds_raw["lon"].values

        for i in ds_raw['time'].values:
            ds_day = ds_raw.sel(time=i)['precip']
            da = xr.DataArray(
                ds_day.values,
                dims=("lat", "lon"),
                coords={"lat": lat, "lon": lon, "time": i},
                name='precip',
            )
            date_str = str(i)[:10].replace('-', '')
            xr.concat([da], "time").to_netcdf(os.path.join(output_dir, date_str + ".nc"))


def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)

    for fname in sorted(os.listdir(args.input_dir)):
        if not fname.startswith("precip_total"):
            continue
        year_str = fname[18:22] if len(fname) > 22 else ""
        if not year_str.isdigit() or not (args.start_year <= int(year_str) <= args.end_year):
            continue

        print(f"Processing: {fname}")
        process_file(os.path.join(args.input_dir, fname), args.output_dir)


if __name__ == "__main__":
    main()
