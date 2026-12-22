"""Run with python -m unittest discover -s tests -p test_class2_output.py."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import xarray as xr
from modules.class2_output import FIELDS, write_class2
from Plot_maps_CL2_surface import read


class Class2OutputTest(unittest.TestCase):
    def test_roundtrip(self):
        for key, (model_name, obs_name, _, _) in FIELDS.items():
            with self.subTest(key=key), tempfile.TemporaryDirectory() as work:
                time = np.array(["2026-11-01T00:00", "2026-11-01T00:20",
                                 "2026-11-01T00:40"], dtype="datetime64[ns]")
                obs = xr.Dataset(
                    {"observation": ("time", [10., 11., 12.]),
                     "observation_qc": ("time", [1., 2., 3.]),
                     "depth": ("time", [0.5, 2., 3.]),
                     "depth_qc": ("time", [7., 1., 1.]),
                     "latitude": ("time", [45., 45., 45.]),
                     "longitude": ("time", [-4., -4., -4.])},
                    coords={"time": time},
                    attrs=dict(station="TEST", source_file="TEST.nc",
                               source_variables=obs_name, model_system="GLO12V4",
                               model_variable={"SST":"tos","SSS":"sos","U":"uos","V":"vos"}[key]))
                mt = time.copy()
                mt[1] = np.datetime64("NaT")
                path = Path(work) / ("TEST_MOD_TS_GLOMFC-PU_202611_" + obs_name + ".nc")
                companion = write_class2(path, obs, [10.5, np.nan, 12.5],
                                         mt, key, "test_units", "20261101",
                                         "20261130", -4., 45.)
                with xr.open_dataset(path) as d:
                    self.assertEqual(d[model_name].dims, ("time","depth","forecasts"))
                    self.assertEqual(set(d.data_vars), {model_name})
                    self.assertEqual(d.encoding["unlimited_dims"], {"time"})
                    np.testing.assert_array_equal(d.forecasts, [0.,12.,60.,204.])
                    self.assertTrue(np.isnan(d[model_name].isel(forecasts=slice(1,None))).all())
                    self.assertEqual(float(d.depth[0]), 2.)
                with xr.open_dataset(companion) as o:
                    self.assertNotIn(model_name, o.data_vars)
                    np.testing.assert_array_equal(o[obs_name+"_QC"], [1.,2.,3.])
                    np.testing.assert_array_equal(o.DEPH, [0.5,2.,3.])
                station, frame, _, _ = read(path)
                self.assertEqual(station, "TEST")
                np.testing.assert_array_equal(frame.observation, [10.,12.])
                np.testing.assert_array_equal(frame.model, [10.5,12.5])
                np.testing.assert_array_equal(frame.depth, [0.5,3.])


if __name__ == "__main__":
    unittest.main()
