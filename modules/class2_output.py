"""Write the original model-only Class2 layout and a matched observation file."""
from pathlib import Path
from uuid import uuid4

import numpy as np
import xarray as xr

# thetao is the historical Class2 name for temperature, even for tos input.
FIELDS = {
    "SST": ("thetao", "TEMP", "Temperature", "sea_surface_temperature"),
    "SSS": ("sos", "PSAL", "Salinity", "sea_surface_salinity"),
    "U": ("uos", "EWCT", "Eastward current", "eastward_sea_water_velocity"),
    "V": ("vos", "NSCT", "Northward current", "northward_sea_water_velocity"),
}
TIME_ENCODING = dict(dtype="float64", units="hours since 1950-01-01 00:00:00",
                     calendar="gregorian", _FillValue=None)


def observation_path(model_path):
    path = Path(model_path)
    return path.parent / "observations" / path.name.replace("_MOD_TS_", "_OBS_TS_", 1)


def clean_attrs(array):
    # Source coordinate/ancillary references are not valid after subsetting.
    return {k: v for k, v in array.attrs.items()
            if k not in ("coordinates", "ancillary_variables", "_FillValue",
                         "missing_value", "scale_factor", "add_offset")}


def write_class2(model_path, obs, values, model_times, key, model_units,
                 start_date, end_date, lon, lat):
    """Write paired monthly files without repeating the collocation.

    Model depth is a nominal observation depth (legacy convention); the
    model field is evaluated at the surface and exact depths remain in OBS.
    """
    model_path = Path(model_path)
    obs_path = observation_path(model_path)
    obs_path.parent.mkdir(parents=True, exist_ok=True)
    model_name, obs_name, long_name, standard_name = FIELDS[key]
    time = np.asarray(obs.time.values)
    values = np.asarray(values, dtype="float32")
    valid_depths = np.asarray(obs.depth.values)[np.isfinite(obs.observation.values)]
    nominal_depth = float(np.nanmedian(valid_depths))
    token = uuid4().hex
    attrs = dict(obs.attrs)
    attrs.update(pair_id=token, contact="qualif@mercator-ocean.fr",
                 start_date=start_date, end_date=end_date,
                 longitude_east=f"{lon:.6f}", latitude_north=f"{lat:.6f}",
                 forecasts_units="hours", field_type="mean",
                 forecasts_value_0="Hourly surface model (no forecast lead series)",
                 model_output_variable=model_name, observation_output_variable=obs_name)
    if attrs.get("model_system") == "GLO12V4":
        attrs["product"] = "GLOBAL_ANALYSIS_FORECAST_PHY_001_024"
    # Keep the four historical lead slots. Only lead zero is populated by
    # this hourly workflow; forecasts are deliberately missing, never copied.
    leads = [0., 12., 60., 204.]
    model_values = np.full((len(time), 1, len(leads)), np.nan, dtype="float32")
    model_values[:, 0, 0] = values
    attrs.update(forecasts_value_12="FC01-FREE (not available)",
                 forecasts_value_60="FC03-FREE (not available)",
                 forecasts_value_204="FC09-FREE (not available)")
    model = xr.Dataset(
        {model_name: (("time", "depth", "forecasts"), model_values)},
        coords={"time": time, "depth": [nominal_depth], "forecasts": leads},
        attrs=dict(attrs, observation_file=str(obs_path.relative_to(model_path.parent))))
    model.forecasts.attrs.update(long_name="forecast lead time", units="hours")
    model.depth.attrs.update(axis="Z", _CoordinateAxisType="Height",
                             _CoordinateZisPositive="down", long_name="Depth",
                             standard_name="depth", positive="down", units="m",
                             unit_long="Meters",
                             comment="Median valid observation depth; model field is surface-only")
    time_attrs = dict(axis="T", standard_name="time", _CoordinateAxisType="Time",
                      long_name="time")
    model.time.attrs.update(time_attrs)
    model[model_name].attrs.update(long_name=long_name, standard_name=standard_name,
                                    units=model_units, comment="Nearest valid surface model grid point",
                                    source_variable=attrs["model_variable"])
    finite = values[np.isfinite(values)]
    if finite.size:
        model[model_name].attrs.update(valid_min=finite.min(), valid_max=finite.max())

    # Preserve the selected physical measurements and their corresponding
    # flags; use original observation variable names, not model values.
    mapping = {"observation": obs_name, "observation_qc": obs_name + "_QC",
               "depth": "DEPH", "depth_qc": "DEPH_QC", "latitude": "LATITUDE",
               "longitude": "LONGITUDE", "speed_qc": "HCSP_QC",
               "direction_qc": "HCDT_QC"}
    observed = xr.Dataset(coords={"time": time},
                          attrs=dict(attrs, model_file=model_path.name))
    for src, dst in mapping.items():
        if src in obs:
            a = obs[src].broadcast_like(obs.observation).transpose("time")
            observed[dst] = ("time", a.values, clean_attrs(a))
    for qc_name in ("TIME_QC", "POSITION_QC", "LATITUDE_QC", "LONGITUDE_QC", "PRES", "PRES_QC"):
        if qc_name in obs:
            a = obs[qc_name].broadcast_like(obs.observation).transpose("time")
            observed[qc_name] = ("time", a.values, clean_attrs(a))
    qc_names = [n for n in (obs_name + "_QC", "HCSP_QC", "HCDT_QC") if n in observed]
    if qc_names:
        observed[obs_name].attrs["ancillary_variables"] = " ".join(qc_names)
    if "DEPH_QC" in observed:
        observed.DEPH.attrs["ancillary_variables"] = "DEPH_QC"
    observed.time.attrs.update(time_attrs)
    if "TIME_QC" in observed:
        observed.time.attrs["ancillary_variables"] = "TIME_QC"
    if "PRES" in observed and "PRES_QC" in observed:
        observed.PRES.attrs["ancillary_variables"] = "PRES_QC"
    observed["model_time"] = ("time", np.asarray(model_times))
    observed.model_time.attrs["long_name"] = "Timestamp of nearest model sample"
    # Both files share the observation timestamp and calendar. model_time
    # remains match metadata in OBS and is not an observation variable.
    model_encoding = {"time": dict(TIME_ENCODING), "depth": {"_FillValue": None},
                      "forecasts": {"_FillValue": None},
                      model_name: {"dtype": "float32", "_FillValue": np.float32(1e35)}}
    obs_encoding = {"time": dict(TIME_ENCODING), "model_time": dict(TIME_ENCODING, _FillValue=np.nan)}

    tmp_model = model_path.with_name("." + model_path.name + "." + token + ".tmp")
    tmp_obs = obs_path.with_name("." + obs_path.name + "." + token + ".tmp")
    try:
        # Prepare both files before publishing either. Model is published last.
        observed.to_netcdf(tmp_obs, format="NETCDF4", unlimited_dims=["time"],
                           encoding=obs_encoding)
        model.to_netcdf(tmp_model, format="NETCDF4", unlimited_dims=["time"],
                        encoding=model_encoding)
        tmp_obs.replace(obs_path)
        tmp_model.replace(model_path)
    finally:
        for path in (tmp_obs, tmp_model):
            if path.exists():
                path.unlink()
    return obs_path
