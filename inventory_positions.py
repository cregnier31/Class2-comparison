#!/usr/bin/env python
"""Build a physical mooring position catalogue and global coverage maps."""
import argparse
import multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr

VARIABLES = ["TEMP", "PSAL", "EWCT", "NSCT", "HCSP", "HCDT", "SLEV"]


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

    from cartopy.io import shapereader
    from shapely.geometry import Point
    from shapely.ops import unary_union
    from shapely.prepared import prep
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

    if "SLEV" not in df.columns:
        raise ValueError("Catalogue lacks SLEV; rebuild positions from the existing inventory.")
    valid = df.dropna(subset=["latitude", "longitude"]).copy()
    if valid.empty:
        raise ValueError("No valid mooring positions. Inspect the error column in the catalogue.")
    land_path = shapereader.natural_earth(resolution="10m", category="physical", name="land")
    land = prep(unary_union(list(shapereader.Reader(land_path).geometries())))
    on_land = [land.covers(Point(lon, lat)) for lon, lat in zip(valid.longitude, valid.latitude)]
    valid["on_land"] = np.asarray(on_land, dtype=bool)
    rejected = valid[valid.on_land]
    rejected.to_csv(output.with_name(output.stem + "_land_excluded.csv"), index=False)
    valid = valid.loc[~valid.on_land].copy()
    print(f"Land positions excluded from maps: {len(rejected)}")
    projection = ccrs.EckertIV()
    transform = ccrs.PlateCarree()
    fig, axes = plt.subplots(3, 2, figsize=(24, 19),
                             subplot_kw={"projection": projection})
    categories = [
        ("TEMP", "Temperature", "#d62728", "o"),
        ("PSAL", "Salinity", "#1f77b4", "^"),
        ("currents", "Horizontal currents", "#2ca02c", "s"),
        ("SLEV", "Sea level", "#9467bd", "D"),
    ]

    def scatter(ax, key, label, color, marker, size=22):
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
        ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#bdbdbd")
        ax.coastlines(resolution="110m", linewidth=0.5)
        gl = ax.gridlines(crs=transform, linewidth=0.5, color="gray",
                          alpha=0.6, linestyle="--", draw_labels=True,
                          xlocs=np.arange(-180, 181, 30),
                          ylocs=np.arange(-80, 81, 20),
                          x_inline=False, y_inline=False)
        gl.top_labels = False
        gl.right_labels = False
        gl.geo_labels = False
        gl.rotate_labels = False
        gl.xlabel_style = {"size": 16}
        gl.ylabel_style = {"size": 16}
        gl.xformatter = LongitudeFormatter()
        gl.yformatter = LatitudeFormatter()
    for ax, (key, label, color, marker) in zip(axes.flat, categories):
        count = scatter(ax, key, label, color, marker)
        ax.set_title(f"{label} — {count} files", loc="left", fontweight="bold", fontsize=20, pad=16)
    ax = axes.flat[4]
    axes.flat[5].set_visible(False)
    for key, label, color, marker in categories:
        scatter(ax, key, label, color, marker)
    ax.set_title(f"All physical moorings — {len(valid)} files", loc="left",
                 fontweight="bold", fontsize=20, pad=16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.23),
              ncol=2, fontsize=14, frameon=False)
    fig.suptitle("Physical mooring observation coverage", fontsize=26)
    fig.text(0.5, 0.02,
             "Variable availability, not QC-approved coverage. "
             "Representative mean position per file; land positions excluded; categories may overlap.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.10, top=0.92,
                        wspace=0.14, hspace=0.32)
    for suffix in (".png", ".pdf"):
        target = output.with_suffix(suffix)
        fig.savefig(target, dpi=300, bbox_inches="tight")
        print(f"Map saved: {target}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path")
    parser.add_argument("--inventory")
    parser.add_argument("--plot-only", action="store_true", help="Plot an existing --output CSV without reading NetCDF files")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", default="mooring_positions.csv")
    parser.add_argument("--no-map", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.plot_only:
        output = Path(args.output)
        plot_positions(pd.read_csv(output), output.with_name(output.stem + "_map"))
        return
    if not args.path or not args.inventory:
        parser.error("--path and --inventory are required unless --plot-only is used")
    df = pd.read_csv(args.inventory)
    df = df[df.variable.isin(VARIABLES)]
    tasks = [(Path(args.path) / name, set(group.variable))
             for name, group in df.groupby("file")]
    if not tasks:
        parser.error("No physical observation files in inventory")
    if not Path(args.path).is_dir():
        parser.error(f"Observation directory is not accessible: {args.path}")
    missing = [str(filename) for filename, _ in tasks if not filename.is_file()]
    if len(missing) == len(tasks):
        parser.error(f"None of the selected files exist. First missing file: {missing[0]}")
    if missing:
        print(f"Warning: {len(missing)} selected files are missing; first: {missing[0]}", flush=True)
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
    errors = positions.loc[positions.error.ne("")]
    print(f"Position errors: {len(errors)}")
    if not errors.empty:
        print(errors.error.value_counts().head(5).to_string())
        errors.to_csv(output.with_name(output.stem + "_errors.csv"), index=False)
    if len(errors) == len(positions):
        raise SystemExit("All position reads failed; existing catalogue preserved. See errors CSV.")
    positions.to_csv(output, index=False)
    print(f"Catalogue saved: {output}")
    if not args.no_map:
        plot_positions(positions, output.with_name(output.stem + "_map"))


if __name__ == "__main__":
    main()
