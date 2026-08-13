import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta

# Base folder — change this one line to move everything
base_dir = "/anvil/projects/x-ees250064/symfluence-FH/SYMFLUENCE_data/domain_GAGE_ID_1064801/fuse_local/simulations/run_1/FUSE"

# 1. Open the file
fpath = f"{base_dir}/GAGE_ID_1064801_c1551_runs_def.nc"

with nc.Dataset(fpath, "r") as ds:
    q = ds.variables["q_instnt"][:, 1, 0, 0]
    q = np.ma.filled(q, fill_value=np.nan)

    time_raw = ds.variables["time"][:]
    epoch = datetime(1970, 1, 1)
    dates = [epoch + timedelta(days=float(t)) for t in time_raw]

# 2. Plot
fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(dates, q, color="steelblue", linewidth=0.8, label="q_instnt (param_set=1)")
ax.set_xlabel("Date")
ax.set_ylabel("Instantaneous Runoff (mm timestep-1)")
ax.set_title("FUSE Instantaneous Runoff - param_set index 1\n(GAGE_ID_1064801, c1551)")
ax.legend(loc="upper right")

ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
fig.autofmt_xdate()

ax.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()

# 3. Save to same folder as input
out_png = f"{base_dir}/q_instnt_param1.png"
fig.savefig(out_png, dpi=150, bbox_inches="tight")
print("Saved ->", out_png)
plt.close()
