"""Physical mooring observation reader, independent of model and MPI.

Return a loaded xarray Dataset with time and level dimensions.
Preserve in-situ temperature and practical salinity; model-specific
thermodynamic conversions belong in the collocation layer.
"""
import numpy as np
import xarray as xr


VARIABLES = {
    "TEMP": ("temperature", "degrees_C"),
    "PSAL": ("salinity", "0.001"),
    "EWCT": ("u", "m s-1"),
    "NSCT": ("v", "m s-1"),
    "HCSP": ("speed", "m s-1"),
    "HCDT": ("direction", "degree"),
}


def _aligned(array, template):
    extra = set(array.dims) - set(template.dims)
    for dim in extra:
        if array.sizes[dim] != 1:
            raise ValueError("Unexpected dimension: " + dim)
        array = array.isel({dim: 0}, drop=True)
    return array.broadcast_like(template).transpose(*template.dims)


def _valid_qc(qc, accepted_qc):
    """Accept equivalent numeric and character QC flags, including decoded floats."""
    if qc.dtype.kind in "biuf":
        return qc.isin(list(accepted_qc))
    return qc.astype(str).str.strip().isin(
        [str(q) for q in accepted_qc] + [str(float(q)) for q in accepted_qc])


def _measurement(ds, name, accepted_qc, accepted_depth_qc=(1, 7)):
    data = ds[name]
    if set(data.dims) not in ({"TIME"}, {"TIME", "DEPTH"}):
        raise ValueError("Unsupported dimensions for " + name)
    expected = VARIABLES[name][1]
    if data.attrs.get("units") != expected:
        raise ValueError("Unexpected units for " + name + ": " +
                         str(data.attrs.get("units")))
    qc = _aligned(ds[name + "_QC"], data)
    # Handle both numeric and character QC flags.
    valid = _valid_qc(qc, accepted_qc)
    data = data.where(valid & np.isfinite(data))
    depth = _aligned(ds["DEPH"], data)
    if depth.attrs.get("units") not in ("m", "meter", "metre", "meters", "metres"):
        raise ValueError("DEPH must be in metres")
    depth = depth.where(np.isfinite(depth) & (depth >= 0))
    if "DEPH_QC" in ds:
        dq = _aligned(ds["DEPH_QC"], data)
        depth = depth.where(_valid_qc(dq, accepted_depth_qc))
    else:
        dq = xr.full_like(depth, np.nan, dtype=float)
    data = data.where(depth.notnull())
    result = xr.Dataset({"observation": data, "observation_qc": qc,
                         "depth": depth, "depth_qc": dq})
    if "DEPTH" not in result.dims:
        result = result.expand_dims({"DEPTH": [0]}, axis=-1)
    result = result.transpose("TIME", "DEPTH")
    return result


def read_physical_mooring(filename, quantity, accepted_qc=None,
                          allow_derived_currents=False, accepted_depth_qc=(1, 7)):
    """Read one quantity: temperature, salinity, u or v.

    Return None when the required source is absent. Raise on unsupported
    structures or units. Derived currents are opt-in until direction
    convention is verified. Direct components take precedence.
    """
    sources = {"temperature": "TEMP", "salinity": "PSAL",
               "u": "EWCT", "v": "NSCT"}
    if quantity not in sources:
        raise ValueError("Unsupported quantity: " + quantity)
    # Accept good, probably good and potentially correctable physical data.
    if accepted_qc is None:
        accepted_qc = (1, 2, 3)
    with xr.open_dataset(filename) as ds:
        name = sources[quantity]
        if name in ds:
            result = _measurement(ds, name, accepted_qc, accepted_depth_qc)
            source = name
        elif (quantity in ("u", "v") and allow_derived_currents
              and "HCSP" in ds and "HCDT" in ds):
            speed = _measurement(ds, "HCSP", accepted_qc, accepted_depth_qc)
            direction = _measurement(ds, "HCDT", accepted_qc, accepted_depth_qc)
            speed, direction = xr.align(speed, direction, join="exact")
            angle = direction.observation
            valid = ((speed.observation >= 0) & (angle >= 0) &
                     (angle <= 360) & (speed.depth == direction.depth))
            radians = np.deg2rad(angle)
            component = np.sin(radians) if quantity == "u" else np.cos(radians)
            result = speed.copy()
            result["observation"] = (speed.observation * component).where(valid)
            result["direction_qc"] = direction.observation_qc
            result["speed_qc"] = speed.observation_qc
            result = result.drop_vars("observation_qc")
            source = "HCSP,HCDT"
        else:
            return None
        for coord in ("LATITUDE", "LONGITUDE"):
            if coord not in ds:
                raise ValueError("Missing " + coord)
            position = ds[coord]
            if not set(position.dims).issubset(result.dims):
                for dim in set(position.dims) - set(result.dims):
                    if position.sizes[dim] != 1:
                        raise ValueError("Unsupported position dimensions")
                    position = position.isel({dim: 0}, drop=True)
            result[coord.lower()] = position
        # Preserve auxiliary position/time QC for the observation companion.
        # These flags are metadata only; they do not change the selection.
        for qc_name in ("TIME_QC", "POSITION_QC", "LATITUDE_QC", "LONGITUDE_QC", "PRES", "PRES_QC"):
            if qc_name in ds:
                try:
                    result[qc_name] = _aligned(ds[qc_name], result.observation)
                except ValueError:
                    # Nonstandard QC dimensions cannot be aligned to records.
                    # Retain this fact, without rejecting an otherwise valid station.
                    result.attrs["unmapped_" + qc_name] = str(ds[qc_name].dims)
        result = result.rename({"TIME": "time", "DEPTH": "level"})
        result.observation.attrs["units"] = VARIABLES[name][1]
        result.depth.attrs.update(units="m", positive="down")
        result.attrs.update(quantity=quantity, source_variables=source,
                            source_file=str(filename),
                            accepted_qc=",".join(map(str, accepted_qc)),
                            accepted_depth_qc=",".join(map(str, accepted_depth_qc)),
                            depth_qc_available=str("DEPH_QC" in ds))
        return result.load()


def select_surface(observations, max_depth=6.0):
    """Select the shallowest valid measurement at each time."""
    valid = (observations.observation.notnull() &
             (observations.depth >= 0) &
             (observations.depth <= max_depth))
    depth = observations.depth.where(valid)
    index = depth.fillna(np.inf).argmin("level")
    selected = observations.isel(level=index)
    return selected.where(valid.any("level"))
