import rasterio
import geopandas as gpd

dem_path = "/anvil/projects/x-ees250064/symfluence-FH/SYMFLUENCE_data/domain_upper_yukon_river/data/attributes/elevation/dem/domain_upper_yukon_river_elv.tif"
net_path = "/anvil/projects/x-ees250064/symfluence-FH/SYMFLUENCE_data/domain_upper_yukon_river/shapefiles/processed-clipped/river_network/upper_yukon_river_riverNetwork_semidistributed_process.shp"

with rasterio.open(dem_path) as src:
    net = gpd.read_file(net_path)
    geom = net.set_index("LINKNO").loc[189, "geometry"]
    coords = list(geom.coords)
    print(f"Link 189 has {len(coords)} vertices")

    elevs = [next(src.sample([c]))[0] for c in coords]
    print("Min elevation:", min(elevs))
    print("Max elevation:", max(elevs))
    print("True elevation drop (max-min):", max(elevs) - min(elevs))
    print("Start elev:", elevs[0], " End elev:", elevs[-1])
    print("\nAll elevations:")
    for c, e in zip(coords, elevs):
        print(f"  {c} -> {e}")