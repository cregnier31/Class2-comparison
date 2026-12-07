#!/usr/bin/env python
"""Build a physical mooring position catalogue and global coverage maps."""
import argparse
import multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr

VARIABLES = ["TEMP", "PSAL", "EWCT", "NSCT", "HCSP", "HCDT"]


def read_position(task):
    filename, variables = task
    result = {"file": filename.name,
              "station": filename.stem.split("_MO_")[-1]}
    result.update({v: int(v in variables) for v in VARIABLES})
    try:
        with xr.open_dataset(filename, decode_times=False) as ds:
            lat = np.asarray(ds["LATITUDE"].values, dtype=float)
            lon = np.asarray(ds["LONGITUDE"].values, dtype=float)
            lat = lat[np.isfinite(lat) & (np.abs(lat) <= 90)]
            lon = lon[np.isfinite(lon) & (np.abs(lon) <= 360)]
            if not lat.size or not lon.size:
                raise ValueError("No valid latitude or longitude")
            radians = np.deg2rad(lon)
            result["latitude"] = float(lat.mean())
            result["longitude"] = float(np.rad2deg(np.arctan2(
                np.sin(radians).mean(), np.cos(radians).mean())))
            result["error"] = ""
    except Exception as exc:
        result.update(latitude=np.nan, longitude=np.nan, error=str(exc))
    return result


def plot_positions(df, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    valid = df.dropna(subset=["latitude", "longitude"])
    projection = ccrs.Robinson()
    transform = ccrs.PlateCarree()
    fig, axes = plt.subplots(2, 2, figsize=(16, 10),
                             subplot_kw={"projection": projection})
    categories = [
        ("TEMP", "Temperature", "#d62728", "o"),
        ("PSAL", "Salinity", "#1f77b4", "^"),
        ("currents", "Horizontal currents", "#2ca02c", "s"),
    ]

    def scatter(ax, key, label, color, marker, size=12):
        subset = valid[valid[key] == 1]
        ax.scatter(subset.longitude, subset.latitude, s=size,
                   color=color, marker=marker, alpha=0.8,
                   linewidths=0.25, edgecolors="white",
                   transform=transform, zorder=5,
                   label=f"{label} (n={len(subset)})")
        return len(subset)

    for ax in axes.flat:
        ax.set_global()
        ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#eaf3f8")
        ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#dddddd")
        ax.coastlines(resolution="110m", linewidth=0.5)
        ax.gridlines(crs=transform, linewidth=0.4, color="gray",
                     alpha=0.5, linestyle="--",
                     xlocs=np.arange(-180, 181, 60),
                     ylocs=np.arange(-60, 61, 30))
    for ax, (key, label, color, marker) in zip(axes.flat, categories):
        count = scatter(ax, key, label, color, marker)
        ax.set_title(f"{label} — {count} files", loc="left", fontweight="bold")
    ax = axes.flat[3]
    for key, label, color, marker in categories:
        scatter(ax, key, label, color, marker)
    ax.set_title(f"Combined coverage — {len(valid)} files", loc="left",
                 fontweight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.15),
              ncol=3, fontsize=8, frameon=False)
    fig.suptitle("Physical mooring observation coverage", fontsize=18)
    fig.text(0.5, 0.02,
             "Variable availability, not QC-approved coverage. "
             "Representative mean position per file; categories may overlap.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    for suffix in (".png", ".pdf"):
        target = output.with_suffix(suffix)
        fig.savefig(target, dpi=300, bbox_inches="tight")
        print(f"Map saved: {target}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", required=True)
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", default="mooring_positions.csv")
    parser.add_argument("--no-map", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    df = pd.read_csv(args.inventory)
    df = df[df.variable.isin(VARIABLES)]
    tasks = [(Path(args.path) / name, set(group.variable))
             for name, group in df.groupby("file")]
    if not tasks:
        parser.error("No physical observation files in inventory")
    print(f"Selected {len(tasks)} files", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as executor:
        for i, result in enumerate(executor.map(read_position, tasks, chunksize=4), 1):
            results.append(result)
            if i % 50 == 0 or i == len(tasks):
                print(f"Processed {i}/{len(tasks)}", flush=True)
    positions = pd.DataFrame(results)
    positions["currents"] = ((positions.EWCT.eq(1) & positions.NSCT.eq(1)) |
                             (positions.HCSP.eq(1) & positions.HCDT.eq(1))).astype(int)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    positions.to_csv(output, index=False)
    print(f"Catalogue saved: {output}")
    print(f"Position errors: {positions.error.ne('').sum()}")
    if not args.no_map:
        plot_positions(positions, output.with_name(output.stem + "_map"))


if __name__ == "__main__":
    main()
