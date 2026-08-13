import numpy as np
import netCDF4 as nc

topology_path = (
    "/anvil/projects/x-ees250064/symfluence-FH/SYMFLUENCE_data/domain_Swan_river_t1/summa_sim_local/settings/mizuRoute/topology.nc"
)

ds = nc.Dataset(topology_path, "r+")

area_hru = ds["area"][:]   # m^2, shape (51,)

# --- Hydraulic geometry scaling ---
# Bankfull Q estimated from drainage area
c_q, exp_q = 0.00056, 0.75
Q_bf = c_q * area_hru ** exp_q   # m^3/s

# Leopold & Maddock power laws
W = 2.7  * Q_bf ** 0.5    # bankfull width  (m)
D = 0.27 * Q_bf ** 0.4    # bankfull depth  (m)

for name, data, desc, units in [
    ("BKF_width", W, "Bankfull width",  "m"),
    ("BKF_depth", D, "Bankfull depth",  "m"),
]:
    var = ds.createVariable(name, "f8", ("seg",))
    var[:] = data
    var.long_name = desc
    var.units = units

ds.close()
print("topology.nc updated")