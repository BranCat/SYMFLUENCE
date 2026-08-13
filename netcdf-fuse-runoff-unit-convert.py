import netCDF4 as nc
import numpy as np

fuse_file = "/anvil/projects/x-ees250064/symfluence-FH/SYMFLUENCE_data/domain_GAGE_ID_1064801/fuse_local/simulations/run_1/FUSE/GAGE_ID_1064801_c1551_runs_best.nc"
out_file = "/anvil/projects/x-ees250064/symfluence-FH/SYMFLUENCE_data/domain_GAGE_ID_1064801/fuse_local/simulations/run_1/FUSE/GAGE_ID_1064801_c1551_mizuRoute_input.nc"

with nc.Dataset(fuse_file, "r") as src:
    q = src.variables["q_instnt"][:, 0, 0, 0]
    q = np.ma.filled(q, fill_value=np.nan)

    # Convert mm/day → m/s (same units as SUMMA output)
    q_ms = q / 1000.0 / 86400.0

    time_var = src.variables["time"][:]
    time_units = src.variables["time"].units

with nc.Dataset(out_file, "w") as dst:
    dst.createDimension("time", len(time_var))
    dst.createDimension("gru", 1)

    # Time variable
    t = dst.createVariable("time", "f4", ("time",))
    t[:] = time_var
    t.units = time_units
    t.calendar = "standard"

    # gru index variable (matches SUMMA structure)
    gru_idx = dst.createVariable("gru", "i4", ("gru",))
    gru_idx[:] = [1]
    gru_idx.long_name = "gruId in the input file"
    gru_idx.units = "-"

    # gruId variable — int64 to match SUMMA
    gru = dst.createVariable("gruId", "i8", ("gru",))
    gru[:] = [1]
    gru.long_name = "ID defining the grouped (basin) response unit"
    gru.units = "-"

    # q_instnt in m/s — matches SUMMA units
    q_out = dst.createVariable("q_instnt", "f8", ("time", "gru"),
                                fill_value=-9999.0)
    q_out[:, 0] = q_ms
    q_out.long_name = "instantaneous runoff"
    q_out.units = "m s-1"

print("Done! Output:", out_file)