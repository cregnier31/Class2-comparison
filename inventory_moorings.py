#!/usr/bin/env python
"""Inventory numeric time-dependent variables in mooring NetCDF files."""

import argparse
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import xarray as xr


def inventory_moorings(path):
    files = sorted(Path(path).glob("*.nc"))
    inventory = defaultdict(list)
    errors = []
    print(f"Directory: {path}")
    print(f"Number of files: {len(files)}")

    for i, filename in enumerate(files):
        if i % 100 == 0:
            print(f"Processing {i + 1}/{len(files)}")
        try:
            with xr.open_dataset(filename) as ds:
                depth_min = np.nan
                depth_max = np.nan
                if "DEPH" in ds.variables:
                    depth = ds["DEPH"].values
                    valid = depth[np.isfinite(depth)]
                    if valid.size > 0:
                        depth_min = float(valid.min())
                        depth_max = float(valid.max())

                sampling = np.nan
                nb_times = 0
                if "TIME" in ds.variables:
                    time = ds["TIME"].values.ravel()
                    nb_times = time.size
                    if np.issubdtype(time.dtype, np.datetime64):
                        time = np.unique(time[~np.isnat(time)])
                        if time.size > 1:
                            delta = np.diff(time) / np.timedelta64(1, "m")
                            sampling = float(np.median(delta))

                for var in ds.data_vars:
                    if var.endswith(("_QC", "_DM")):
                        continue
                    if var in (
                        "TIME", "LATITUDE", "LONGITUDE", "DEPH",
                        "PRES", "POSITION", "DC_REFERENCE",
                    ):
                        continue
                    data = ds[var]
                    if not np.issubdtype(data.dtype, np.number):
                        continue
                    if not any("TIME" in dim.upper() for dim in data.dims):
                        continue
                    inventory[var].append({
                        "file": filename.name,
                        "variable": var,
                        "long_name": data.attrs.get("long_name", ""),
                        "standard_name": data.attrs.get("standard_name", ""),
                        "units": data.attrs.get("units", ""),
                        "dimensions": str(data.dims),
                        "shape": str(data.shape),
                        "qc_available": var + "_QC" in ds.variables,
                        "depth_available": "DEPH" in ds.variables,
                        "pressure_available": "PRES" in ds.variables,
                        "depth_min": depth_min,
                        "depth_max": depth_max,
                        "nb_times": nb_times,
                        "sampling_minutes": sampling,
                    })
        except Exception as exc:
            errors.append({"file": filename.name, "error": str(exc)})
            print(f"ERROR: {filename.name}: {exc}")
    return inventory, errors


def summarize_inventory(inventory):
    summary = []
    print("\n" + "=" * 70)
    print("MOORING OBSERVATION INVENTORY")
    print("=" * 70)
    for var, records in sorted(
        inventory.items(), key=lambda item: len(item[1]), reverse=True
    ):
        df = pd.DataFrame(records)
        units = sorted(df["units"].unique())
        dimensions = sorted(df["dimensions"].unique())
        sampling = Counter(df["sampling_minutes"].dropna())
        print(f"\nVariable: {var}")
        print(f"  Description: {df['long_name'].iloc[0]}")
        print(f"  Number of files: {len(df)}")
        print(f"  Units: {units}")
        print(f"  Dimensions: {dimensions}")
        print(f"  Files with QC: {df['qc_available'].sum()}/{len(df)}")
        print(
            f"  Depth range: {df['depth_min'].min():.2f} - "
            f"{df['depth_max'].max():.2f} m"
        )
        print(f"  Sampling (minutes): {sampling.most_common(5)}")
        summary.append({
            "variable": var,
            "long_name": df["long_name"].iloc[0],
            "nb_files": len(df),
            "units": " | ".join(units),
            "dimensions": " | ".join(dimensions),
            "nb_files_qc": df["qc_available"].sum(),
            "nb_files_depth": df["depth_available"].sum(),
            "nb_files_pressure": df["pressure_available"].sum(),
            "depth_min": df["depth_min"].min(),
            "depth_max": df["depth_max"].max(),
            "sampling_minutes": str(sampling.most_common(5)),
        })
    return pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description="Inventory of mooring observations")
    parser.add_argument("--path", required=True, help="Directory containing mooring NetCDF files")
    parser.add_argument("--output", default="inventory", help="Output directory")
    args = parser.parse_args()
    if not Path(args.path).is_dir():
        parser.error(f"Invalid directory: {args.path}")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    inventory, errors = inventory_moorings(args.path)
    summary = summarize_inventory(inventory)
    details = [record for records in inventory.values() for record in records]
    summary.to_csv(output / "inventory_summary.csv", index=False)
    pd.DataFrame(details).to_csv(output / "inventory_details.csv", index=False)
    pd.DataFrame(errors, columns=["file", "error"]).to_csv(
        output / "inventory_errors.csv", index=False
    )
    print("\n" + "=" * 70)
    print(f"Number of variables: {len(inventory)}")
    print(f"Number of file errors: {len(errors)}")
    print(f"Results saved in: {output.resolve()}")


if __name__ == "__main__":
    main()
