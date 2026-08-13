#!/usr/bin/env python3
"""
generate_river_basins.py

Purpose
-------
Generates a "riverBasins" shapefile from an HRUs_GRUs shapefile by keeping
the same polygon geometry but trimming the attribute table down to just the
routing-relevant fields: GRU_ID, GRU_area, gru_to_seg. This matches the
schema used by mizuRoute-style riverBasins_semidistributed files, which are
a stripped-down copy of the fuller HRUs_GRUs attribute table (no elev_mean,
center_lon/lat, HRU_ID, hru_type, etc.).

What it does
------------
  1. Reads the source HRUs_GRUs shapefile.
  2. Keeps only GRU_ID, GRU_area, gru_to_seg, geometry.
  3. Optionally matches column dtypes to a reference riverBasins shapefile,
     if you provide one, so the output is byte-compatible with an existing
     file (e.g. int32 IDs instead of int64).
  4. Optionally cross-checks gru_to_seg against a river network shapefile's
     LINKNO column, to catch any mismatch before you rely on the output.
  5. Writes the trimmed shapefile.

Usage
-----
    python generate_river_basins.py \
        --hru-grus upper_yukon_river_HRUs_GRUs_process.shp \
        --out-riverbasins upper_yukon_river_riverBasins_semidistributed_process.shp \
        --reference-schema upper_yukon_river_riverBasins_semidistributed.shp \
        --network upper_yukon_river_riverNetwork_semidistributed_process.shp

Or with a config file (handy when inputs live in different folders):
    python generate_river_basins.py --config config.json

Config file keys (all optional except hru_grus / out_riverbasins):
    {
      "hru_grus":          "/path/to/HRUs_GRUs_process.shp",
      "out_riverbasins":   "/path/to/riverBasins_process.shp",
      "reference_schema":  "/path/to/original_riverBasins.shp",
      "network":           "/path/to/riverNetwork_process.shp",
      "basin_id_col":      "GRU_ID",
      "area_col":          "GRU_area",
      "seg_col":           "gru_to_seg",
      "link_id_col":       "LINKNO"
    }

Requirements: geopandas
"""

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd


def load_config(config_path):
    config_path = Path(config_path)
    with open(config_path) as f:
        cfg = json.load(f)

    path_keys = ["hru_grus", "out_riverbasins", "reference_schema", "network"]
    for key in path_keys:
        val = cfg.get(key)
        if val and not Path(val).is_absolute():
            cfg[key] = str((config_path.parent / val).resolve())
    return cfg


def build_river_basins(hru_gdf, basin_id_col, area_col, seg_col):
    """Trim an HRUs_GRUs GeoDataFrame down to the riverBasins schema."""
    required = [basin_id_col, area_col, seg_col]
    missing = [c for c in required if c not in hru_gdf.columns]
    if missing:
        raise ValueError(
            f"Source HRUs_GRUs file is missing required column(s): {missing}. "
            f"Available columns: {list(hru_gdf.columns)}"
        )

    river_basins = hru_gdf[required + ["geometry"]].copy()
    river_basins = river_basins.set_geometry("geometry")
    river_basins.crs = hru_gdf.crs
    return river_basins


def match_reference_dtypes(river_basins, reference_path, basin_id_col, area_col, seg_col):
    """Cast columns to match an existing reference riverBasins shapefile's
    dtypes, so the output is compatible with downstream tools expecting
    e.g. int32 rather than int64."""
    ref = gpd.read_file(reference_path)
    for col in [basin_id_col, area_col, seg_col]:
        if col in ref.columns:
            river_basins[col] = river_basins[col].astype(ref[col].dtype)
        else:
            print(f"[warn] Reference schema file has no column '{col}' -- "
                  f"leaving dtype as-is.")
    return river_basins


def check_against_network(river_basins, network_path, seg_col, link_id_col):
    """Sanity check: gru_to_seg should match a real LINKNO in the network
    file for every basin. Reports mismatches rather than raising, so you
    can decide whether they matter."""
    net = gpd.read_file(network_path)
    if link_id_col not in net.columns:
        print(f"[warn] Network file has no column '{link_id_col}' -- "
              f"skipping cross-check.")
        return

    valid_links = set(net[link_id_col])
    bad = river_basins[~river_basins[seg_col].isin(valid_links)]
    if len(bad):
        print(f"[warn] {len(bad)} basin(s) have '{seg_col}' values with no "
              f"matching '{link_id_col}' in the network file: "
              f"{bad[seg_col].tolist()}")
    else:
        print(f"[check] All {len(river_basins)} basins have a matching "
              f"network link ({seg_col} <-> {link_id_col}). Good.")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None,
                   help="Optional JSON file defining all paths at once. "
                        "Any --flag on the command line overrides the "
                        "matching config value.")
    p.add_argument("--hru-grus")
    p.add_argument("--out-riverbasins")
    p.add_argument("--reference-schema", default=None,
                   help="Optional existing riverBasins shapefile to match "
                        "column dtypes against.")
    p.add_argument("--network", default=None,
                   help="Optional river network shapefile to cross-check "
                        "gru_to_seg against LINKNO.")
    p.add_argument("--basin-id-col", default="GRU_ID")
    p.add_argument("--area-col", default="GRU_area")
    p.add_argument("--seg-col", default="gru_to_seg")
    p.add_argument("--link-id-col", default="LINKNO")
    args = p.parse_args()

    if args.config:
        cfg = load_config(args.config)
        arg_map = {
            "hru_grus": "hru_grus",
            "out_riverbasins": "out_riverbasins",
            "reference_schema": "reference_schema",
            "network": "network",
            "basin_id_col": "basin_id_col",
            "area_col": "area_col",
            "seg_col": "seg_col",
            "link_id_col": "link_id_col",
        }
        for cfg_key, arg_key in arg_map.items():
            if cfg_key in cfg and getattr(args, arg_key) is None:
                setattr(args, arg_key, cfg[cfg_key])

    if args.hru_grus is None or args.out_riverbasins is None:
        p.error("Both --hru-grus and --out-riverbasins are required "
                "(supply via --config or the matching --flag)")

    print(f"Reading {args.hru_grus} ...")
    hru_gdf = gpd.read_file(args.hru_grus)
    print(f"  {len(hru_gdf)} feature(s), columns: {list(hru_gdf.columns)}")

    river_basins = build_river_basins(
        hru_gdf, args.basin_id_col, args.area_col, args.seg_col
    )

    if args.reference_schema:
        print(f"Matching dtypes to reference schema {args.reference_schema} ...")
        river_basins = match_reference_dtypes(
            river_basins, args.reference_schema,
            args.basin_id_col, args.area_col, args.seg_col
        )

    if args.network:
        print(f"Cross-checking against network file {args.network} ...")
        check_against_network(
            river_basins, args.network, args.seg_col, args.link_id_col
        )

    print(f"Writing {args.out_riverbasins} ...")
    river_basins.to_file(args.out_riverbasins)
    print(f"Done. {len(river_basins)} feature(s) written with columns: "
          f"{list(river_basins.columns)}")


if __name__ == "__main__":
    sys.exit(main())