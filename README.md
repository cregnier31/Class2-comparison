# Class2 comparison — hourly surface moorings

Monthly validation of GLO12 ocean model surface fields against Copernicus In Situ mooring observations on Belenos. The surface workflow supports temperature, salinity and currents, writing model-only Class2 NetCDF files and separate observation/QC companions.

## Quick start (Belenos)

From the repository working directory:

```bash
git pull origin main
MONTH=202611
SYSTEM=GLO12V4

sbatch exe_belenos_class2_mooring_GLO12_PQD.py \
    --month "$MONTH" --system "$SYSTEM" \
    --variables SST SSS U V \
    --geographic-currents --derived-currents
```

**Only pass `--geographic-currents` after confirming that model uos/vos are geographic eastward/northward components.** This flag is a confirmation, not a grid rotation. RAMA observation metadata confirms the speed/direction conversion described below; it does not establish model orientation.

Wait for the SLURM job to finish successfully before running the plots:

```bash
python Plot_maps_CL2_surface.py --system "$SYSTEM" --month "$MONTH"
python Plot_CLASS2_currents.py --system "$SYSTEM" --month "$MONTH"
python Plot_CLASS2_temporal.py --system "$SYSTEM" --month "$MONTH" --latitude-band 10
```

Use the same Python environment as the collocation job (see below). No new collocation is needed when changing plot options.

## 1. Code organization

| File | Purpose |
| --- | --- |
| `cfg/config_GLO12V4_CL2.cfg` | Model and observation paths, model filename convention |
| `inventory_moorings.py` | Inventory observation variables and metadata |
| `inventory_positions.py` | Extract station positions and map observation availability |
| `modules/observations.py` | Read observations, QC filtering, derived currents and surface selection |
| `exe_colloc_surface.py` | MPI hourly model equivalents and station NetCDF generation |
| `modules/class2_output.py` | Legacy model-only Class2 layout and observation/QC companion writer |
| `exe_belenos_class2_mooring_GLO12_PQD.py` | SLURM launcher |
| `Plot_maps_CL2_surface.py` | Monthly station scores, maps, regional summaries; shared paired-data utilities |
| `Plot_CLASS2_currents.py` | Individual current roses, U/V distributions, time series and mooring locator |
| `Plot_CLASS2_temporal.py` | Daily heatmaps, regional evolution and paginated station comparisons |
| `exe_colloc_mooring_multi.py` | Legacy workflow, not used by default |

## 2. Environment and input paths

The launcher defaults to:

```bash
/home/ext/mr/smer/regnierc/anaconda3/envs/env_py38_bis/bin/python
```

Use an environment with numpy, pandas, xarray, a NetCDF backend, dask, scipy, mpi4py, matplotlib, cartopy and shapely. The launcher expects a compatible mpirun beside the Python executable. Cartopy maps require Natural Earth data accessible locally or downloadable. SLURM and ncdump are useful for submission and inspection.

GLO12V4 defaults:

| Input | Path |
| --- | --- |
| Observations | `/scratch/work/regnierc/data/MOORINGS/013_030/YYYYMM/` |
| Hourly model | `/scratch/work/regnierc/SORT/HEBDO/GLO12V4/hdct/` |
| Surface output root | `/scratch/work/regnierc/CLASS2/SURFACE/` |

The model input directory is taken from `dir_mod_hebdo` in the selected system configuration. Hourly filenames are selected using the configured system/grid/mean prefix, dates within the month and field suffix. The launcher also exposes GLO12V5, but the examples here target GLO12V4.

## 3. Optional observation inventory

```bash
MONTH=202611
OBS_PATH=/scratch/work/regnierc/data/MOORINGS/013_030/${MONTH}
OUT_PATH=inventory/${MONTH}

python inventory_moorings.py --path "$OBS_PATH" --output "$OUT_PATH" \
    --mode fast --workers 12

python inventory_positions.py --path "$OBS_PATH" \
    --inventory "$OUT_PATH/inventory_details.csv" --workers 12 \
    --output "$OUT_PATH/mooring_positions.csv"
```

Fast mode inventories metadata; full mode performs more detailed inspection. Outputs include inventory_summary.csv, inventory_details.csv, inventory_errors.csv, station positions and availability maps. The position-map land exclusion is geographical, not a model wet-cell mask. Inventory availability does not guarantee that a station passes the collocation QC.

## 4. Observation processing

The physical reader accepts the following flags by default:

| Variable | Meaning | Accepted QC |
| --- | --- | --- |
| TEMP | In-situ temperature | 1, 2, 3 |
| PSAL | Practical salinity | 1, 2, 3 |
| EWCT | Eastward velocity | 1, 2, 3 |
| NSCT | Northward velocity | 1, 2, 3 |
| HCSP | Horizontal current speed | 1, 2, 3 |
| HCDT | Current direction | 1, 2, 3 |
| DEPH | Measurement depth | 1, 7 |

Depth QC 7 permits nominal sensor depths (for example 0.5 m). If DEPH_QC is absent, finite nonnegative depths are used without a depth QC filter. Measurement QC variables are required. The reader checks units and dimensions, masks invalid measurements, and selects the shallowest valid measurement between 0 and 6 m independently at each observation time. No vertical interpolation is performed.

Example: mooring 1301001 has valid TEMP_QC=1 at 0.5 m with DEPH_QC=7; that level now passes the QC filter. The original QC flags and accepted flag sets are retained in the output.

### Derived currents (RAMA)

Direct EWCT/NSCT components take precedence. With `--derived-currents`, an absent component can be calculated from HCSP and HCDT when both exist:

- U = HCSP × sin(HCDT × pi / 180)
- V = HCSP × cos(HCDT × pi / 180)

RAMA metadata identifies HCDT as current **to** direction relative to true north, in degrees, and HCSP as speed in m/s. Both measurement QC flags must be in 1, 2, 3, speed nonnegative, direction within 0–360 degrees and depths equal. The depth QC and surface limits above also apply. Verify the direction convention for other platforms. Derived output has source_variables="HCSP,HCDT".

## 5. Model equivalents and MPI

| Output field | Observation | Model variable | File suffix |
| --- | --- | --- | --- |
| SST | TEMP | tos | 2DT-oce |
| SSS | PSAL | sos | 2DT-oce |
| U | EWCT or derived | uos | 2DU-oce |
| V | NSCT or derived | vos | 2DV-oce |

The executable opens hourly model files for the month, uses native model longitude/latitude coordinates, builds a spherical KD-tree from finite first-record grid values (absolute value below 1e20), and selects the nearest candidate to the mean mooring position. Longitude is averaged circularly. The maximum great-circle distance is 15 km. This is a nearest-cell extraction, not spatial interpolation. The candidate mask is based on valid field values, not an explicit NEMO wet mask; finite land values may require additional screening.

For each observation timestamp, the nearest model timestamp within 30 minutes is selected. Unmatched model values are missing. No temporal interpolation, thermodynamic conversion or model current rotation is performed. Surface model fields are compared with shallow observations.

MPI distributes station groups across ranks; one rank per shared-memory node builds the spatial tree and matches the positions for that node. Each rank writes its own station files. The default SLURM allocation is 12 nodes × 12 tasks, one CPU per task, 4h30, partition normal256, account cmems. Adjust allocation to available resources. Thread counts are limited to one and Dask uses the synchronous scheduler.

### Launcher options

| Option | Default / meaning |
| --- | --- |
| --month | 202611 (YYYYMM) |
| --system | GLO12V4 |
| --variables | SST SSS U V |
| --max-depth | 6 m |
| --max-distance-km | 15 km |
| --tolerance-minutes | 30 min |
| --obs-path | Override monthly observation directory |
| --output | Override surface output root |
| --python-bin | Belenos environment above |
| --workdir | SLURM submission directory |
| --derived-currents | Optional speed/direction fallback |
| --geographic-currents | Required confirmation for U/V |

SST-only example:

```bash
sbatch exe_belenos_class2_mooring_GLO12_PQD.py \
    --month 202611 --system GLO12V4 --variables SST
```

Direct execution inside a suitable allocation is also possible:

```bash
mpirun -np 4 python exe_colloc_surface.py GLO12V4 202611 \
    --variables SST SSS --output /scratch/work/regnierc/CLASS2/SURFACE/
```

The surface workflow is hourly only. Legacy daily/forecast processing is separate.

## 6. Output files and monitoring

```text
/scratch/work/regnierc/CLASS2/SURFACE/GLO12V4/202611/
├── SST/
│   ├── *_MOD_TS_GLOMFC-PU_202611_TEMP.nc
│   ├── observations/
│   │   └── *_OBS_TS_GLOMFC-PU_202611_TEMP.nc
│   ├── diagnostics.csv
│   ├── station_diagnostics.csv
│   └── errors.csv
├── SSS/
├── U/
├── V/
└── statistics/
    ├── *_statistics_202611.csv
    ├── *_maps_202611.png / pdf
    ├── *_basins_202611.csv / png / pdf
    ├── current_stations/
    └── temporal/
        ├── lat10deg/
        └── lat5deg/
```

Each field directory contains one model-only file per successfully collocated station, named STATION_MOD_TS_GLOMFC-PU_YYYYMM_OBSCODE.nc, and a matching observation/QC file in observations/ named STATION_OBS_TS_GLOMFC-PU_YYYYMM_OBSCODE.nc. The model system is identified by the parent directory and file metadata.

The model file preserves the historical Class2 dimensions: unlimited time, depth=1, forecasts=4 (0, 12, 60, 204 hours). Only lead 0 contains data; unavailable forecast leads are filled with missing values. Both files encode time in hours since 1950-01-01 with Gregorian calendar. The model variable is thetao for SST (legacy identifier, source tos and sea_surface_temperature metadata), sos for SSS, uos for U and vos for V. The singleton model depth is a nominal median valid observation depth, as a reference to the observations, not a vertically interpolated model depth. Model values remain surface-only.

Observation companions contain TEMP/PSAL/EWCT/NSCT, the relevant measurement QC flags (including HCSP_QC/HCDT_QC for derived currents), DEPH, DEPH_QC, LATITUDE, LONGITUDE and model_time (nearest model timestamp). Auxiliary TIME_QC, POSITION_QC, LATITUDE_QC, LONGITUDE_QC, PRES and PRES_QC are preserved when present and alignable; they do not impose new QC filters. Actual time-dependent measurement depths remain in the companion. Files share the same observation time axis; the plotting reader joins the two and selects forecast lead zero. Older combined files remain readable. diagnostics.csv, errors.csv and station_diagnostics.csv record outcomes for each variable.

```bash
squeue -u "$USER"
tail -f CLASS2_SURFACE_JOBID.o
cd /scratch/work/regnierc/CLASS2/SURFACE/GLO12V4/202611/
cat SST/diagnostics.csv
head SST/errors.csv
ls SST/*1301001*.nc
ncdump -h SST/*1301001*.nc | grep accepted
```

Replace JOBID with the submitted job number. The expected QC metadata is accepted_qc="1,2,3" and accepted_depth_qc="1,7". Inspect diagnostics for absent variables, no valid QC/depth, no surface data, no data in month, no model pairs and errors.

To find derived current files:

```bash
for f in U/*.nc; do
    if ncdump -h "$f" | grep -q 'source_variables = "HCSP,HCDT"'; then
        echo "$f"
    fi
done
```

**Reruns:** existing station files are not automatically purged. The legacy filename no longer includes the model system, so use a fresh --output directory when migrating from combined output to avoid duplicates. After changing QC or collocation settings, use a fresh --output root or archive the previous monthly directory before rerunning. Otherwise stale files can contaminate statistics. Pass the same new root to all plot scripts via --root.

## 7. Monthly statistics and maps

```bash
python Plot_maps_CL2_surface.py --system GLO12V4 --month 202611
```

Scalar scores use paired samples: bias (model minus observation), RMSD, MAE, centered RMSD (standard deviation of the error), Pearson correlation, explained variance = 100 × (1 − variance(error)/variance(observation)), and scatter index. The maps use six panels in three columns and two rows with Eckert IV projection. Correlation is bounded from −1 to 1; explained variance below −100% is saturated in the plot, not altered in CSV.

Combined current scores include vector RMSD, centered vector RMSD, speed statistics, complex correlation magnitude and rotation, directional MAE and kinetic-energy ratio. U/V are joined on observation time with compatible source, depth, position and model timestamp. Default minimum station pairs: 24; depth tolerance: 0.1 m; minimum speed for direction: 0.05 m/s in both model and observation.

Regional summaries use station medians and interquartile ranges. By default the basin classification is approximate; use --region-mask with a trusted CMEMS polygon pickle for more accurate regions. --no-maps generates CSV summaries without figures.

## 8. Individual current diagnostics

```bash
python Plot_CLASS2_currents.py --system GLO12V4 --month 202611
```

Output: statistics/current_stations/.

For each eligible station: observation and model current roses (16 sectors, common speed classes and radial scale), difference rose, U/V distributions with covariance ellipses, speed scatter, small mooring locator map and statistics. A separate time series figure compares U, V, speed and direction error at original paired timestamps. A multipage PDF and station statistics/error CSVs are generated.

## 9. Temporal evolution by basin and latitude

```bash
python Plot_CLASS2_temporal.py --system GLO12V4 --month 202611 --latitude-band 10
python Plot_CLASS2_temporal.py --system GLO12V4 --month 202611 --latitude-band 5
```

Outputs are separated under statistics/temporal/lat10deg/ and lat5deg/. Products for SST, SSS, U, V and CURRENT include:

- Daily station-time bias and RMSD heatmaps; directional MAE for CURRENT.
- Global, basin-wide and basin/latitude-band daily medians with 25th–75th percentile envelopes and station counts.
- Regional daily error figures with 7-day rolling means of daily median errors.
- Best/worst 12 stations ranked by monthly RMSD, and all-station PDF pages (12 per page).
- Station daily CSV, regional daily CSV, station index and error CSV.

Defaults: 24 monthly pairs, 4 daily pairs, 10-degree latitude bands (5 optional). Daily model/observation means use the same paired samples; regional summaries weight stations equally. Changing station coverage can influence regional evolution; inspect station counts. Sparse bands are retained. Current speed is averaged from instantaneous magnitudes, while current RMSD uses vector differences. Direction errors exclude calm pairs. Daily means do not resolve tides; use the individual current script for hourly detail.

The fallback basin sectors are approximate, not official ocean boundaries. A trusted polygon pickle can be supplied using --region-mask /path/to/mask.p; temporal classification uses the first matching non-GLOBAL polygon, so use nonoverlapping basin polygons for consistent results.

## 10. Validation notes

Check model geographic current orientation, input units, station counts, error logs and representative plots before interpreting results. Run the split-writer/reader regression test with `python -m unittest discover -s tests -p test_class2_output.py`. The latest QC and temporal changes require validation on Belenos. All scripts expose --help for their available options.
