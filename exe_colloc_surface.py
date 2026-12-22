#!/usr/bin/env python
"""Hourly surface Class2 collocation on native model T/U/V grids.

Hindcast only. Output uses the legacy model-only Class2 structure with a
separate observation/QC companion. Model coordinates and velocity orientation must be verified.
"""
import argparse
import logging
import sys
import time
import dask
from mpi4py import MPI
import configparser
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree
from modules.observations import read_physical_mooring, select_surface
from modules.class2_output import write_class2

FIELDS = {
    "SST": ("temperature", "tos", "2DT-oce"),
    "SSS": ("salinity", "sos", "2DT-oce"),
    "U": ("u", "uos", "2DU-oce"),
    "V": ("v", "vos", "2DV-oce"),
}


logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                    format="%(asctime)s %(levelname)-8s | %(name)s | %(message)s")
logger = logging.getLogger("CLASS2_SURFACE")


def xyz(lon, lat):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon),
                     np.sin(lat)), axis=-1)


def model_grid(ds, field):
    for lon, lat in (("nav_lon", "nav_lat"), ("longitude", "latitude"),
                     ("lon", "lat")):
        if lon in ds and lat in ds:
            lo, la = xr.broadcast(ds[lon], ds[lat])
            dims = tuple(d for d in field.dims if d != "time_counter")
            if set(lo.dims) != set(dims):
                raise ValueError("Model coordinate dimensions do not match field")
            return lo.transpose(*dims), la.transpose(*dims), dims
    raise ValueError("Native model longitude/latitude not found")


def station_name(path, month):
    station = path.stem.split("_MO_", 1)[-1]
    if station.endswith("_" + month):
        station = station[:-(len(month) + 1)]
    return station


def run_field(args, cfg, key, obs_files, comm):
    rank = comm.Get_rank()
    started = time.monotonic()
    if rank == 0:
        logger.info(f'{key}: START')
    quantity, variable, suffix = FIELDS[key]
    start = pd.Timestamp(args.month + "01")
    end = start + pd.offsets.MonthBegin(1)
    root = Path(cfg["input_dir"]["dir_mod_hebdo"])
    naming = cfg["nomenclature_file"]
    prefix = naming["system"] + naming["grid"] + "_1h" + naming["mean"] + "_"
    files = sorted({p for day in pd.date_range(start, end - pd.Timedelta(days=1))
                    for p in root.glob(prefix + day.strftime("%Y%m%d") + "*" + suffix + "*.nc")}) if rank == 0 else None
    files = comm.bcast(files, root=0)
    if rank == 0:
        logger.info(f'{key}: {len(files)} model files discovered; opening datasets')
    if not files:
        raise FileNotFoundError(f"No {suffix} files under {root} for {args.month}")
    output = Path(args.output) / args.system / args.month / key
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    comm.Barrier()
    with xr.open_mfdataset(files, combine="by_coords", data_vars="minimal",
                           coords="minimal", compat="override") as ds:
        field = ds[variable]
        lo, la, dims = model_grid(ds, field)
        # Build one spatial index per shared-memory node, not per rank.
        node = comm.Split_type(MPI.COMM_TYPE_SHARED)
        if node.Get_rank() == 0:
            first = field.isel(time_counter=0).transpose(*dims).values
            lon_grid, lat_grid = lo.values, la.values
            wet = np.isfinite(first) & (np.abs(first) < 1e20)
            wet &= np.isfinite(lon_grid) & np.isfinite(lat_grid)
            flat = np.flatnonzero(wet)
            if not flat.size:
                raise ValueError("No valid model grid cells")
            tree = cKDTree(xyz(lon_grid.ravel()[flat], lat_grid.ravel()[flat]))
        # Query only the small station-position catalogue on the node leader.
        # Each rank prepares its own observations below.
        pending = []
        
        field = field.sortby("time_counter")
        times = pd.DatetimeIndex(field.time_counter.values)
        if not times.is_unique:
            raise ValueError("Duplicate model timestamps")
        errors = []
        station_rows = []
        written = set()
        count = 0
        diagnostics = dict(inspected=0, absent_variable=0, no_valid_qc_depth=0,
                           no_surface_data=0, no_data_in_month=0, no_model_pairs=0)
        for path in obs_files:
            diagnostics['inspected'] += 1
            row = dict(file=path.name, station=station_name(path, args.month),
                       variable=key, rank=rank, status="skipped",
                       reason="absent_variable", stage="read_observations")
            station_rows.append(row)
            try:
                obs = read_physical_mooring(path, quantity,
                    allow_derived_currents=args.derived_currents)
                if obs is not None:
                    row.update(source_variables=obs.attrs.get("source_variables"),
                               depth_qc_available=obs.attrs.get("depth_qc_available"),
                               n_after_qc_depth=int(obs.observation.notnull().sum().item()))
                if obs is None:
                    diagnostics['absent_variable'] += 1
                    continue
                if not obs.observation.notnull().any().item():
                    row.update(reason="no_valid_qc_depth", stage="quality_control")
                    diagnostics['no_valid_qc_depth'] += 1
                    continue
                row["stage"] = "surface_selection"
                obs = select_surface(obs, args.max_depth)
                row["n_surface"] = int(obs.observation.notnull().sum().item())
                if not obs.observation.notnull().any().item():
                    row["reason"] = "no_surface_data"
                    diagnostics['no_surface_data'] += 1
                    continue
                row["stage"] = "month_selection"
                obs = obs.where((obs.time >= np.datetime64(start)) &
                                (obs.time < np.datetime64(end)), drop=True)
                row["n_in_month"] = int(obs.observation.notnull().sum().item())
                if not obs.observation.notnull().any().item():
                    row["reason"] = "no_data_in_month"
                    diagnostics['no_data_in_month'] += 1
                    continue
                row["stage"] = "observation_position"
                lat = float(obs.latitude.mean(skipna=True))
                lon_rad = np.deg2rad(obs.longitude.values)
                lon = float(np.rad2deg(np.arctan2(np.nanmean(np.sin(lon_rad)),
                                                  np.nanmean(np.cos(lon_rad)))))
                if not np.isfinite(lat) or not np.isfinite(lon):
                    raise ValueError("Invalid observation position")
                row.update(longitude=lon, latitude=lat, stage="spatial_matching",
                           status="pending", reason="")
                pending.append((path, obs, lon, lat, row))
            except Exception as exc:
                row.update(status="error", reason="exception", error=str(exc))
                errors.append({"file": path.name, "error": str(exc)})
        prepared = comm.reduce(len(pending), op=MPI.SUM, root=0)
        if rank == 0:
            logger.info(f'{key}: {prepared} moorings passed observation screening; spatial matching')
        positions = [(lon, lat) for _, _, lon, lat, _ in pending]
        batches = node.gather(positions, root=0)
        matches = None
        if node.Get_rank() == 0:
            matches = []
            for batch in batches:
                result = []
                for lon, lat in batch:
                    chord, idx = tree.query(xyz(lon, lat))
                    ij = np.unravel_index(flat[idx], wet.shape)
                    result.append((chord, ij, float(lon_grid[ij]), float(lat_grid[ij])))
                matches.append(result)
            del tree, flat, wet, first, lon_grid, lat_grid
        local_matches = node.scatter(matches, root=0)
        node.Free()
        comm.Barrier()
        if rank == 0:
            logger.info(f'{key}: spatial matching complete; extracting model series and writing NetCDF')
        for (path, obs, lon, lat, row), (chord, ij, model_lon, model_lat) in zip(pending, local_matches):
            try:
                km = 6371 * 2 * np.arcsin(min(1., chord / 2))
                row.update(distance_km=float(km), model_longitude=model_lon,
                           model_latitude=model_lat)
                if km > args.max_distance_km:
                    row["reason"] = "distance_exceeded"
                    raise ValueError(f"Nearest wet cell too far: {km:.2f} km")
                row["stage"] = "time_matching"
                series = field.isel(dict(zip(dims, ij)))
                ot = pd.DatetimeIndex(obs.time.values)
                indices = times.get_indexer(ot, method="nearest",
                    tolerance=pd.Timedelta(minutes=args.tolerance_minutes))
                finite_obs = np.isfinite(obs.observation.values)
                row["n_time_matches"] = int(np.sum((indices >= 0) & finite_obs))
                safe = np.maximum(indices, 0)
                row["stage"] = "model_extraction"
                values = series.isel(time_counter=xr.DataArray(safe, dims="time")).values
                values = np.asarray(values, dtype=float)
                values[(indices < 0) | (np.abs(values) >= 1e20)] = np.nan
                mt = times.values[safe].copy()
                mt[indices < 0] = np.datetime64("NaT")
                row["n_model_pairs"] = int(np.sum(np.isfinite(values) & finite_obs))
                if not row["n_model_pairs"]:
                    row.update(status="skipped", reason=(
                        "no_time_matches" if not row["n_time_matches"] else "no_model_pairs"))
                    diagnostics["no_model_pairs"] += 1
                    continue
                obs.attrs.update(model_variable=variable, model_grid=suffix,
                    model_longitude=model_lon, model_latitude=model_lat,
                    distance_km=float(km), model_system=args.system,
                    max_depth_m=args.max_depth, tolerance_minutes=args.tolerance_minutes)
                row["stage"] = "write_output"
                station = row["station"]
                obs_code = {"SST": "TEMP", "SSS": "PSAL", "U": "EWCT", "V": "NSCT"}[key]
                name = f"{station}_MOD_TS_GLOMFC-PU_{args.month}_{obs_code}.nc"
                if name in written:
                    raise ValueError(f"Duplicate station output name: {name}")
                obs.attrs["station"] = station
                obs_path = write_class2(output / name, obs, values, mt, key,
                    field.attrs.get("units", ""), start.strftime("%Y%m%d"),
                    (end - pd.Timedelta(days=1)).strftime("%Y%m%d"), lon, lat)
                written.add(name)
                count += 1
                row.update(status="written", reason="", output_file=name,
                           observation_file=str(obs_path.relative_to(output)), stage="complete")
            except Exception as exc:
                row.update(status="error", reason=row["reason"] or "exception",
                           error=str(exc))
                errors.append({"file": path.name, "error": str(exc)})
        diagnostics.update(outputs=count, errors=len(errors))
        gathered = comm.gather((diagnostics, errors, station_rows), root=0)
        total = None
        if rank == 0:
            totals = {k: sum(d[k] for d, _, _ in gathered) for k in diagnostics}
            all_errors = [e for _, batch, _ in gathered for e in batch]
            rows = [r for _, _, batch in gathered for r in batch]
            columns = ["file", "station", "variable", "rank", "status", "reason",
                       "stage", "source_variables", "depth_qc_available",
                       "n_after_qc_depth", "n_surface", "n_in_month",
                       "longitude", "latitude", "distance_km", "model_longitude",
                       "model_latitude", "n_time_matches", "n_model_pairs",
                       "output_file", "observation_file", "error"]
            pd.DataFrame(rows, columns=columns).sort_values(["station", "file"]).to_csv(
                output / "station_diagnostics.csv", index=False)
            logger.info("%s: station diagnostics written to %s", key,
                        output / "station_diagnostics.csv")
            pd.DataFrame(all_errors, columns=["file", "error"]).to_csv(output / "errors.csv", index=False)
            pd.DataFrame([totals]).to_csv(output / "diagnostics.csv", index=False)
            logger.info(f"{key}: {totals}")
            if totals["errors"]:
                logger.warning("%s: %s station errors; see %s", key, totals["errors"], output / "errors.csv")
            logger.info(f"{key}: FINISHED in {time.monotonic()-started:.1f} seconds")
            total = totals["outputs"]
        return comm.bcast(total, root=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("system")
    p.add_argument("month")
    p.add_argument("--variables", nargs="+", choices=list(FIELDS), default=list(FIELDS))
    p.add_argument("--obs-path")
    p.add_argument("--output", required=True)
    p.add_argument("--max-depth", type=float, default=6.)
    p.add_argument("--max-distance-km", type=float, default=15.)
    p.add_argument("--tolerance-minutes", type=float, default=30.)
    p.add_argument("--derived-currents", action="store_true")
    p.add_argument("--geographic-currents", action="store_true",
                   help="Confirm uos/vos are geographic east/north components")
    args = p.parse_args()
    if any(k in ("U", "V") for k in args.variables) and not args.geographic_currents:
        p.error("Verify model current orientation, then pass --geographic-currents")
    cfg = configparser.ConfigParser()
    if not cfg.read(Path(__file__).parent / "cfg" / f"config_{args.system}_CL2.cfg"):
        p.error("Model configuration not found")
    root = Path(args.obs_path or Path(cfg["input_dir"]["dir_obs"]) / args.month)
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    obs_files = sorted(root.glob("*.nc")) if rank == 0 else None
    obs_files = comm.bcast(obs_files, root=0)
    if not obs_files:
        p.error(f"No observation files under {root}")
    # Keep identical station names on the same rank to prevent output collisions.
    groups = {}
    for path in obs_files:
        station = station_name(path, args.month)
        groups.setdefault(station, []).append(path)
    local_files = [p for i, group in enumerate(groups.values())
                   if i % comm.Get_size() == rank for p in group]
    if rank == 0:
        logger.info("MPI ranks: %s, observation files: %s", comm.Get_size(), len(obs_files))
    with dask.config.set(scheduler="synchronous"):
        started = time.monotonic()
        results = {}
        for key in args.variables:
            results[key] = run_field(args, cfg, key, local_files, comm)
        total = sum(results.values())
    if rank == 0:
        logger.info(f"FINAL SUMMARY: {args.system} {args.month}, {comm.Get_size()} MPI ranks")
        for key, count in results.items():
            logger.info(f"  {key}: {count} NetCDF files")
        logger.info(f"Total: {total} files; elapsed {(time.monotonic()-started)/60:.2f} minutes")
        logger.info(f"Output: {Path(args.output) / args.system / args.month}")
        logger.info("COMPLETED" if all(results.values()) else ("COMPLETED WITH EMPTY VARIABLES" if total else "FAILED: no collocations"))
    if not total:
        raise SystemExit("No collocations produced; inspect station_diagnostics.csv and errors.csv")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        logger.exception("Fatal error on MPI rank %s", MPI.COMM_WORLD.Get_rank())
        MPI.COMM_WORLD.Abort(1)
