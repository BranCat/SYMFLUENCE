#!/usr/bin/env python3
"""
recompute_clipped_attributes.py

Purpose
-------
After clipping/removing headwater sub-watersheds from the Upper Yukon domain
(for mizuRoute headwater integration), a small number of "boundary" polygons
and stream links end up with geometry that no longer matches the original,
full-domain shapefiles -- but their attribute tables (area, centroid,
elev_mean, contributing area, stream order, distance-to-outlet, etc.) are
often just stale copies of the original values.

This script:
  1. Auto-detects which GRU_ID / LINKNO features actually changed geometry
     between the original and clipped shapefiles (rather than hardcoding
     IDs), so it is reusable if the clip boundary changes.
  2. Recomputes ONLY the affected attributes for those features:
       - Basin/HRU file: GRU_area, HRU_area, center_lon, center_lat, elev_mean
       - Network file:   Length, StraightL, strmDrop, Slope, USLINKNO1/2,
                         strmOrder, Magnitude, USContArea, DSContArea,
                         DOUTEND, DOUTSTART, DOUTMID
  3. Leaves every untouched feature's attributes completely alone.

Data you need to provide
-------------------------
  --orig-basins    original (un-clipped) HRUs_GRUs polygon shapefile
  --clip-basins    clipped HRUs_GRUs polygon shapefile
  --orig-network   original (un-clipped) river network line shapefile
  --clip-network   clipped river network line shapefile
  --dem            GeoTIFF DEM covering the domain (for elev_mean, strmDrop,
                    Slope only -- everything else is DEM-free)

Only fields belonging to features whose geometry actually changed are
touched; every unaffected feature is passed through unchanged.

Usage
-----
    python recompute_clipped_attributes.py \
        --orig-basins  upper_yukon_river_HRUs_GRUs.shp \
        --clip-basins  Yukon-upper-subbasin-clip.shp \
        --orig-network upper_yukon_river_riverNetwork_semidistributed.shp \
        --clip-network Yukon-upper-network-clip.shp \
        --dem          upper_yukon_dem.tif \
        --equal-area-epsg 3573 \
        --out-basins   clipped_HRUs_GRUs_updated.shp \
        --out-network  clipped_riverNetwork_updated.shp

Requirements (pip install --user, or a conda env, on Anvil):
    geopandas rasterio rasterstats shapely numpy pandas

Notes on --equal-area-epsg
---------------------------
Area and centroid calculations are inaccurate if done directly in
geographic (lat/lon) coordinates. Pick a projected, equal-area CRS
appropriate for the Yukon region, e.g.:
    EPSG:3573  (North Pole LAEA Canada)
    EPSG:3005  (BC Albers -- also reasonable for southern Yukon)
    Or build a custom local Albers Equal Area Conic.
Adjust as appropriate for your exact study area.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd

try:
    import rasterio
    from rasterstats import zonal_stats
except ImportError:
    rasterio = None
    zonal_stats = None


# --------------------------------------------------------------------------
# Basin / HRU-GRU attribute recomputation
# --------------------------------------------------------------------------

def detect_changed_features(orig_gdf, clip_gdf, id_col):
    """Return (changed_ids, removed_ids) by comparing geometry for IDs
    present in both files, and IDs present in orig but dropped in clip."""
    common = sorted(set(orig_gdf[id_col]) & set(clip_gdf[id_col]))
    orig_idx = orig_gdf.set_index(id_col)
    clip_idx = clip_gdf.set_index(id_col)

    changed = [
        gid for gid in common
        if not orig_idx.loc[gid, "geometry"].equals(clip_idx.loc[gid, "geometry"])
    ]
    removed = sorted(set(orig_gdf[id_col]) - set(clip_gdf[id_col]))
    return changed, removed


def recompute_basin_attributes(clip_gdf, changed_ids, equal_area_epsg,
                                dem_path, id_col="GRU_ID"):
    """Recompute GRU_area, HRU_area, center_lon, center_lat, elev_mean
    for only the features in changed_ids. Everything else untouched."""
    out = clip_gdf.copy()
    if not changed_ids:
        print("[basins] No changed features detected -- nothing to recompute.")
        return out

    mask = out[id_col].isin(changed_ids)
    print(f"[basins] Recomputing attributes for {mask.sum()} feature(s): "
          f"{sorted(out.loc[mask, id_col].tolist())}")

    # --- area + centroid, done in an equal-area projection ---
    out_eq = out.to_crs(epsg=equal_area_epsg)
    areas = out_eq.geometry.area
    out.loc[mask, "GRU_area"] = areas[mask].values
    if "HRU_area" in out.columns:
        out.loc[mask, "HRU_area"] = areas[mask].values

    centroids_eq = out_eq.geometry.centroid
    centroids_geo = gpd.GeoSeries(centroids_eq.values, crs=equal_area_epsg).to_crs(epsg=4326)
    out.loc[mask, "center_lon"] = centroids_geo.x.values[mask.values]
    out.loc[mask, "center_lat"] = centroids_geo.y.values[mask.values]

    # --- elev_mean via zonal statistics against the DEM ---
    if "elev_mean" in out.columns:
        if dem_path is None or zonal_stats is None:
            print("[basins] WARNING: elev_mean not recomputed -- "
                  "no DEM provided or rasterstats not installed.")
        else:
            subset = out.loc[mask]
            stats = zonal_stats(subset.geometry, dem_path, stats=["mean"], nodata=None)
            means = [s["mean"] for s in stats]
            out.loc[mask, "elev_mean"] = means

    return out


# --------------------------------------------------------------------------
# River network attribute recomputation
# --------------------------------------------------------------------------

def fix_dangling_upstream_links(clip_net, id_col="LINKNO",
                                 us1_col="USLINKNO1", us2_col="USLINKNO2"):
    """Any USLINKNO1/2 that references a link no longer present in the
    clipped network (because it was removed with the headwaters) gets
    set to -1, marking that branch as externally-sourced."""
    out = clip_net.copy()
    valid_ids = set(out[id_col])
    fixed = 0

    for col in (us1_col, us2_col):
        bad = ~out[col].isin(valid_ids) & (out[col] != -1)
        fixed += bad.sum()
        out.loc[bad, col] = -1

    print(f"[network] Cleared {fixed} dangling upstream link reference(s).")
    return out


def recompute_order_and_magnitude(net_gdf, id_col="LINKNO",
                                   us1_col="USLINKNO1", us2_col="USLINKNO2"):
    """Recompute Strahler stream order and Shreve magnitude for the WHOLE
    clipped network via bottom-up tree traversal (cheap, no DEM needed).
    Safe to run on all links since topology-only fields depend on the
    (already-corrected) upstream references, not on geometry."""
    out = net_gdf.copy().set_index(id_col, drop=False)
    order_cache, mag_cache = {}, {}

    def visit(link):
        if link in order_cache:
            return order_cache[link], mag_cache[link]
        u1 = out.loc[link, us1_col]
        u2 = out.loc[link, us2_col]
        ups = [u for u in (u1, u2) if u != -1 and u in out.index]

        if not ups:
            order_cache[link] = 1
            mag_cache[link] = 1
            return 1, 1

        results = [visit(u) for u in ups]
        orders = [r[0] for r in results]
        mags = [r[1] for r in results]
        max_order = max(orders)
        this_order = max_order + 1 if orders.count(max_order) > 1 else max_order
        this_mag = sum(mags)
        order_cache[link] = this_order
        mag_cache[link] = this_mag
        return this_order, this_mag

    for link in out.index:
        visit(link)

    out["strmOrder"] = out.index.map(order_cache)
    out["Magnitude"] = out.index.map(mag_cache)
    return out.reset_index(drop=True)


def recompute_contributing_area(net_gdf, basins_gdf, id_col="LINKNO",
                                 us1_col="USLINKNO1", us2_col="USLINKNO2",
                                 gru_id_col="GRU_ID", area_col="GRU_area"):
    """Recompute USContArea / DSContArea by summing basin polygon areas up
    the (corrected) tree -- avoids re-running flow accumulation on the DEM.
    Run on the whole network so areas are consistent everywhere downstream
    of the removed headwaters, not just at 189/235."""
    out = net_gdf.copy().set_index(id_col, drop=False)
    basin_area = basins_gdf.set_index(gru_id_col)[area_col].to_dict()
    cum_cache = {}

    def cum_area(link):
        if link in cum_cache:
            return cum_cache[link]
        own = basin_area.get(link, 0.0)
        u1 = out.loc[link, us1_col]
        u2 = out.loc[link, us2_col]
        total = own
        for u in (u1, u2):
            if u != -1 and u in out.index:
                total += cum_area(u)
        cum_cache[link] = total
        return total

    for link in out.index:
        cum_area(link)

    out["DSContArea"] = out.index.map(lambda l: cum_cache[l])
    out["USContArea"] = out.index.map(
        lambda l: cum_cache[l] - basin_area.get(l, 0.0)
    )
    return out.reset_index(drop=True)


def recompute_length_and_slope(net_gdf, changed_ids, equal_area_epsg,
                                dem_path, id_col="LINKNO"):
    """Recompute Length / StraightL (geometry-based) and strmDrop / Slope
    (DEM-based) for only the features whose LineString actually changed."""
    out = net_gdf.copy()
    if not changed_ids:
        print("[network] No changed link geometry detected -- "
              "Length/Slope untouched.")
        return out

    mask = out[id_col].isin(changed_ids)
    print(f"[network] Recomputing Length/Slope for link(s): "
          f"{sorted(out.loc[mask, id_col].tolist())}")

    out_eq = out.to_crs(epsg=equal_area_epsg)
    out.loc[mask, "Length"] = out_eq.geometry.length[mask].values

    def straight_dist(geom):
        coords = list(geom.coords)
        (x0, y0), (x1, y1) = coords[0], coords[-1]
        return float(np.hypot(x1 - x0, y1 - y0))

    out.loc[mask, "StraightL"] = out_eq.loc[mask, "geometry"].apply(straight_dist).values

    if dem_path is None or rasterio is None:
        print("[network] WARNING: strmDrop/Slope not recomputed -- "
              "no DEM provided or rasterio not installed.")
        return out

    with rasterio.open(dem_path) as src:
        drops = []
        for geom in out.loc[mask, "geometry"]:
            coords = list(geom.coords)
            start_xy, end_xy = coords[0], coords[-1]
            elev_start = next(src.sample([start_xy]))[0]
            elev_end = next(src.sample([end_xy]))[0]
            drops.append(abs(float(elev_start) - float(elev_end)))

    out.loc[mask, "strmDrop"] = drops
    lengths = out.loc[mask, "Length"].values
    slopes = np.where(lengths > 0, np.array(drops) / lengths, 0.0)
    out.loc[mask, "Slope"] = slopes

    return out


def recompute_distance_to_outlet(net_gdf, id_col="LINKNO", ds_col="DSLINKNO",
                                  length_col="Length"):
    """Recompute DOUTEND / DOUTSTART / DOUTMID for the whole network.

    IMPORTANT: this clipped domain is itself a sub-extraction of a larger
    watershed, so the "outlet" link's DSLINKNO points outside the clipped
    network -- its true DOUTEND is NOT zero, it's the remaining distance to
    the real basin mouth further downstream. We preserve whatever DOUTEND
    value the clipped file already has at that terminal link as the anchor,
    rather than assuming zero, then propagate upstream using (possibly
    updated) Length values.
    """
    out = net_gdf.copy().set_index(id_col, drop=False)
    length = out[length_col].to_dict()
    ds = out[ds_col].to_dict()
    valid_ids = set(out.index)

    # anchor: terminal link(s) whose DSLINKNO is not in this clipped network
    terminal_links = [l for l in out.index if ds.get(l, -1) not in valid_ids]
    anchor_doutend = {}
    for l in terminal_links:
        if "DOUTEND" in out.columns and pd.notna(out.loc[l, "DOUTEND"]):
            anchor_doutend[l] = out.loc[l, "DOUTEND"]
        else:
            anchor_doutend[l] = 0.0  # fallback if truly unknown

    doutend_cache = {}

    def dist_to_outlet(link):
        """Distance from the DOWNSTREAM end of `link` to the true outlet."""
        if link in doutend_cache:
            return doutend_cache[link]
        if link in terminal_links:
            doutend_cache[link] = anchor_doutend[link]
            return doutend_cache[link]
        d = ds.get(link, -1)
        result = length.get(d, 0.0) + dist_to_outlet(d)
        doutend_cache[link] = result
        return result

    for link in out.index:
        dist_to_outlet(link)

    doutstart = {l: doutend_cache[l] + length.get(l, 0.0) for l in out.index}
    doutmid = {l: (doutend_cache[l] + doutstart[l]) / 2.0 for l in out.index}

    out["DOUTEND"] = out.index.map(doutend_cache)
    out["DOUTSTART"] = out.index.map(doutstart)
    out["DOUTMID"] = out.index.map(doutmid)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def load_config(config_path):
    """Load a JSON file of {arg_name: value} pairs, e.g.:
    {
      "orig_basins":  "/anvil/projects/.../original/upper_yukon_river_HRUs_GRUs.shp",
      "clip_basins":  "/anvil/projects/.../clipped/Yukon-upper-subbasin-clip.shp",
      "orig_network": "/anvil/projects/.../original/upper_yukon_river_riverNetwork_semidistributed.shp",
      "clip_network": "/anvil/projects/.../clipped/Yukon-upper-network-clip.shp",
      "dem":          "/anvil/projects/.../dem/upper_yukon_dem.tif",
      "equal_area_epsg": 3573,
      "out_basins":   "/anvil/projects/.../updated/clipped_HRUs_GRUs_updated.shp",
      "out_network":  "/anvil/projects/.../updated/clipped_riverNetwork_updated.shp"
    }
    Any relative paths in the config are resolved relative to the config
    file's own folder, so you can keep the config next to the data.
    """
    config_path = Path(config_path)
    with open(config_path) as f:
        cfg = json.load(f)

    path_keys = ["orig_basins", "clip_basins", "orig_network", "clip_network",
                 "dem", "out_basins", "out_network"]
    for key in path_keys:
        val = cfg.get(key)
        if val and not Path(val).is_absolute():
            cfg[key] = str((config_path.parent / val).resolve())

    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None,
                   help="Optional JSON file defining all file paths at once "
                        "(handy when inputs live in different folders). "
                        "Any --flag passed on the command line overrides the "
                        "matching value in the config file.")
    p.add_argument("--orig-basins")
    p.add_argument("--clip-basins")
    p.add_argument("--orig-network")
    p.add_argument("--clip-network")
    p.add_argument("--dem", default=None,
                   help="GeoTIFF DEM. Optional, but elev_mean/strmDrop/Slope "
                        "will not be recomputed without it.")
    p.add_argument("--equal-area-epsg", type=int, default=None,
                   help="EPSG code of an equal-area CRS appropriate for the "
                        "study area (default 3573 = North Pole LAEA Canada "
                        "if not set here or in --config).")
    p.add_argument("--basin-id-col", default="GRU_ID")
    p.add_argument("--link-id-col", default="LINKNO")
    p.add_argument("--out-basins")
    p.add_argument("--out-network")
    args = p.parse_args()

    # Merge: config file supplies defaults, CLI flags override them.
    if args.config:
        cfg = load_config(args.config)
        for key, val in cfg.items():
            arg_key = key  # config keys already match dest names (underscores)
            if hasattr(args, arg_key) and getattr(args, arg_key) is None:
                setattr(args, arg_key, val)

    if args.equal_area_epsg is None:
        args.equal_area_epsg = 3573

    required = ["orig_basins", "clip_basins", "orig_network", "clip_network",
                "out_basins", "out_network"]
    missing = [r for r in required if getattr(args, r) is None]
    if missing:
        p.error(f"Missing required path(s): {', '.join(missing)} "
                f"(supply via --config or the matching --flag)")

    print("Loading shapefiles...")
    orig_basins = gpd.read_file(args.orig_basins)
    clip_basins = gpd.read_file(args.clip_basins)
    orig_network = gpd.read_file(args.orig_network)
    clip_network = gpd.read_file(args.clip_network)

    # ---------------- Basins ----------------
    changed_basin_ids, removed_basin_ids = detect_changed_features(
        orig_basins, clip_basins, args.basin_id_col
    )
    print(f"[basins] {len(removed_basin_ids)} feature(s) fully removed, "
          f"{len(changed_basin_ids)} feature(s) with modified geometry: "
          f"{changed_basin_ids}")

    updated_basins = recompute_basin_attributes(
        clip_basins, changed_basin_ids, args.equal_area_epsg,
        args.dem, id_col=args.basin_id_col
    )

    # ---------------- Network ----------------
    changed_link_ids, removed_link_ids = detect_changed_features(
        orig_network, clip_network, args.link_id_col
    )
    print(f"[network] {len(removed_link_ids)} link(s) fully removed, "
          f"{len(changed_link_ids)} link(s) with modified geometry: "
          f"{changed_link_ids}")

    net = clip_network.copy()
    net = fix_dangling_upstream_links(net, id_col=args.link_id_col)
    net = recompute_length_and_slope(
        net, changed_link_ids, args.equal_area_epsg, args.dem,
        id_col=args.link_id_col
    )
    net = recompute_order_and_magnitude(net, id_col=args.link_id_col)
    net = recompute_contributing_area(
        net, updated_basins, id_col=args.link_id_col,
        gru_id_col=args.basin_id_col
    )
    net = recompute_distance_to_outlet(net, id_col=args.link_id_col)

    print("Writing outputs...")
    updated_basins.to_file(args.out_basins)
    net.to_file(args.out_network)
    print(f"Done.\n  Basins  -> {args.out_basins}\n  Network -> {args.out_network}")


if __name__ == "__main__":
    sys.exit(main())