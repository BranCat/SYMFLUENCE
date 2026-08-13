import os
import glob
import subprocess
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────────────
MERIT_ELV_DIR = "/anvil/datasets/geospatial/MERIT_Hydro/elv"

OUTPUT_PATH = (
    "/anvil/projects/x-ees250064/symfluence-FH/SYMFLUENCE_data/domain_Hay_River_lower_1/data/attributes/elevation/dem/domain_Hay_River_lower_1_elv.tif"
)

# Bounding box from config: BOUNDING_BOX_COORDS (north/west/south/east)
NORTH =  60.746250
WEST  = -118.597917
SOUTH =  58.787083
EAST  = -115.763750

# MERIT outer tile size (30x30 degree directories)
OUTER_TILE_SIZE = 30
# ──────────────────────────────────────────────────────────────────────────────


def run(cmd):
    """Run a shell command, print it, and check for errors."""
    print(f"\n>> {' '.join(str(c) for c in cmd)}")
    subprocess.run(cmd, check=True)


def parse_tile_bounds(tile_name):
    """
    Parse a 30-degree tile directory name like 'elv_n30w120' into
    (lat_min, lat_max, lon_min, lon_max).

    Naming convention: SW corner of the tile.
      n30w120 → lat 30–60°N, lon 120–90°W
    """
    name = tile_name.split("_", 1)[-1]   # 'elv_n30w120' → 'n30w120'

    lat_part = name[:3]                   # 'n30'
    lat_val  = int(lat_part[1:])
    lat_min  = lat_val if lat_part[0] == 'n' else -lat_val
    lat_max  = lat_min + OUTER_TILE_SIZE

    lon_part = name[3:]                   # 'w120'
    lon_val  = int(lon_part[1:])
    lon_min  = -lon_val if lon_part[0] == 'w' else lon_val
    lon_max  = lon_min + OUTER_TILE_SIZE

    return lat_min, lat_max, lon_min, lon_max


def tile_overlaps_bbox(tile_name):
    """Return True if this 30-degree tile overlaps the target bounding box."""
    lat_min, lat_max, lon_min, lon_max = parse_tile_bounds(tile_name)
    return (lat_min < NORTH and lat_max > SOUTH and
            lon_min < EAST  and lon_max > WEST)


def find_tifs(directory):
    """Recursively find all .tif files under a directory."""
    return sorted(glob.glob(
        os.path.join(directory, "**", "*.tif"), recursive=True
    ))


def clip_dem(tif_files, output_path):
    """Merge tif tiles into a VRT mosaic, then clip to bounding box."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    vrt_path = "/tmp/merit_merged.vrt"

    print(f"\nStep 1/2 — Building mosaic from {len(tif_files)} tile(s)...")
    run(["gdalbuildvrt", vrt_path] + tif_files)

    print(f"\nStep 2/2 — Clipping to bounding box and saving...")
    run([
        "gdal_translate",
        "-projwin", str(WEST), str(NORTH), str(EAST), str(SOUTH),
        "-co", "COMPRESS=DEFLATE",
        "-co", "TILED=YES",
        "-co", "BIGTIFF=YES",
        vrt_path,
        output_path
    ])


def main():
    print("=" * 60)
    print("MERIT-Hydro DEM Extraction")
    print(f"  Source dir : {MERIT_ELV_DIR}")
    print(f"  Output     : {OUTPUT_PATH}")
    print(f"  BBox       : N{NORTH} W{WEST} S{SOUTH} E{EAST}")
    print("=" * 60)

    # ── Step 1: find relevant 30-degree tile directories ──────────────────────
    all_dirs = sorted([
        d for d in os.listdir(MERIT_ELV_DIR)
        if os.path.isdir(os.path.join(MERIT_ELV_DIR, d))
    ])

    relevant_dirs = [d for d in all_dirs if tile_overlaps_bbox(d)]

    print(f"\nTotal 30° tile dirs available : {len(all_dirs)}")
    print(f"Relevant tile dirs for bbox   : {relevant_dirs}")

    if not relevant_dirs:
        raise RuntimeError(
            "No tile directories overlap the bounding box. "
            "Check NORTH/SOUTH/WEST/EAST values."
        )

    # ── Step 2: collect 5-degree .tif files inside relevant dirs ─────────────
    tif_files = []
    for d in relevant_dirs:
        found = find_tifs(os.path.join(MERIT_ELV_DIR, d))
        print(f"\n  {d}/ → {len(found)} .tif file(s) found")
        for f in found:
            print(f"    {os.path.basename(f)}")
        tif_files.extend(found)

    if not tif_files:
        raise RuntimeError(
            "No .tif files found inside relevant tile directories."
        )

    print(f"\nTotal tiles to merge and clip : {len(tif_files)}")

    # ── Step 3: merge and clip ────────────────────────────────────────────────
    clip_dem(tif_files, OUTPUT_PATH)

    print(f"\n{'=' * 60}")
    print(f"Done! DEM saved to:")
    print(f"  {OUTPUT_PATH}")
    print(f"\nNext steps in your config:")
    print(f"  FORCE_RUN_ALL_STEPS: False  ← skip DEM re-download")
    print(f"  DATA_ACCESS: cloud          ← use cloud for soil/land class")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
