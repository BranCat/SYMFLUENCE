import netCDF4 as nc
import numpy as np

# Input FUSE file
fuse_file = "/anvil/projects/x-ees250064/symfluence-FH/SYMFLUENCE_data/domain_GAGE_ID_1064801/fuse_local/simulations/run_1/FUSE/GAGE_ID_1064801_c1551_runs_best.nc"

# Output file for mizuRoute (same folder)
out_file = "/anvil/projects/x-ees250064/symfluence-FH/SYMFLUENCE_data/domain_GAGE_ID_1064801/fuse_local/simulations/run_1/FUSE/GAGE_ID_1064801_c1551_mizuRoute_input.nc"

with nc.Dataset(fuse_file, "r") as src:
    # q_instnt shape: (time, param_set, lat, lon) -> squeeze to (time,)
    q = src.variables["q_instnt"][:, 0, 0, 0]
    q = np.ma.filled(q, fill_value=np.nan)

    # Read original units to preserve them
    q_units = src.variables["q_instnt"].units

    time_var = src.variables["time"][:]
    time_units = src.variables["time"].units

with nc.Dataset(out_file, "w") as dst:
    # Create dimensions
    dst.createDimension("time", len(time_var))
    dst.createDimension("gru", 1)

    # Time variable
    t = dst.createVariable("time", "f4", ("time",))
    t[:] = time_var
    t.units = time_units
    t.calendar = "standard"

    # gruId variable (HRU ID — must match topology.nc)
    gru = dst.createVariable("gruId", "i4", ("gru",))
    gru[:] = [1064801]

    # q_instnt variable: shape (time, gru) — no unit conversion, values kept as-is
    q_out = dst.createVariable("q_instnt", "f4", ("time", "gru"),
                                fill_value=-9999.0)
    q_out[:, 0] = q
    q_out.long_name = "instantaneous runoff"
    q_out.units = q_units   # preserve original units from source file

print("Done! Output:", out_file)