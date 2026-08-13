import os
import subprocess

# ── Configuration ──────────────────────────────────────────────────────────────
NALCMS_TIF = (
    "/anvil/datasets/geospatial/NALCMS"
    "/Land_cover_2020_30m_TIF"
    "/NA_NALCMS_landcover_2020_30m"
    "/data/NA_NALCMS_landcover_2020_30m.tif"
)

OUTPUT_PATH = (
    "/anvil/projects/x-ees250064/symfluence-FH/SYMFLUENCE_data"
    "/domain_Yukon_1/attributes/landclass"
    "/domain_Yukon_1_lc.tif"
)

# Bounding box (must match your DEM config exactly)
NORTH =  70.000000
WEST  = -170.000000
SOUTH =  55.000000
EAST  = -125.000000

# ──────────────────────────────────────────────────────────────────────────────

def run(cmd):
    """Run a shell command, print it, and check for errors."""
    print(f"\n>> {' '.join(str(c) for c in cmd)}")
    subprocess.run(cmd, check=True)


def clip_landclass(input_tif, output_path):
    """
    Reproject NALCMS from its native Lambert projection to WGS84 and
    clip to the bounding box — all in one gdalwarp call.

      -t_srs EPSG:4326   → output in WGS84 geographic coordinates
      -te W S E N        → output extent in the TARGET CRS (WGS84 degrees)
      -r near            → nearest-neighbour resampling (categorical data)
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    run([
        "gdalwarp",
        "-t_srs", "EPSG:4326",
        "-te",    str(WEST), str(SOUTH), str(EAST), str(NORTH),
        "-r",     "near",
        "-co",    "COMPRESS=DEFLATE",
        "-co",    "TILED=YES",
        "-co",    "BIGTIFF=YES",
        input_tif,
        output_path,
    ])


def main():
    print("=" * 60)
    print("NALCMS Land Cover Extraction  (2020, 30 m)")
    print(f"  Source : {NALCMS_TIF}")
    print(f"  Output : {OUTPUT_PATH}")
    print(f"  BBox   : N{NORTH} W{WEST} S{SOUTH} E{EAST}")
    print("=" * 60)

    if not os.path.isfile(NALCMS_TIF):
        raise FileNotFoundError(
            f"Source file not found:\n  {NALCMS_TIF}\n"
            "Check that the NALCMS path is correct."
        )

    print("\nReprojecting + clipping (single continent-wide file — may take a few minutes)...")
    clip_landclass(NALCMS_TIF, OUTPUT_PATH)

    print(f"\n{'=' * 60}")
    print(f"Done! Land cover saved to:")
    print(f"  {OUTPUT_PATH}")
    print(f"\nNALCMS 19-class legend:")
    print(f"   1  Temperate/Sub-polar Needleleaf Forest")
    print(f"   2  Sub-polar Taiga/Needleleaf Forest")
    print(f"   3  Tropical/Sub-tropical Broadleaf Evergreen Forest")
    print(f"   4  Tropical/Sub-tropical Broadleaf Deciduous Forest")
    print(f"   5  Temperate/Sub-polar Broadleaf Deciduous Forest")
    print(f"   6  Mixed Forest")
    print(f"   7  Tropical/Sub-tropical Shrubland")
    print(f"   8  Temperate/Sub-polar Shrubland")
    print(f"   9  Tropical/Sub-tropical Grassland")
    print(f"  10  Temperate/Sub-polar Grassland")
    print(f"  11  Sub-polar/Polar Shrubland-Lichen-Moss")
    print(f"  12  Sub-polar/Polar Grassland-Lichen-Moss")
    print(f"  13  Sub-polar/Polar Barren-Lichen-Moss")
    print(f"  14  Wetland")
    print(f"  15  Cropland")
    print(f"  16  Barren Land")
    print(f"  17  Urban and Built-up")
    print(f"  18  Water")
    print(f"  19  Snow and Ice")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()