"""
qa_qc_yukon_forcing.py

Comprehensive QA/QC for Yukon ERA5 remapped SUMMA forcing data.

4 checks:
  1. EASYMORE remapping weights & HRU coverage
       - Weight sum per HRU (should be ≈ 1.0)
       - Number of ERA5 grid cells per HRU
       - Area fraction of each HRU covered by ERA5
  2. Raw ERA5 vs EASYMORE remapped comparison
       - Manually reconstruct weighted average from raw ERA5 grid
       - Scatter plot vs EASYMORE output for summer and winter months
  3. Spatial maps of time-mean forcing variables
       - 7-variable choropleth maps plotted on HRU polygons
       - Summer (July) and winter (January) snapshots
  4. Elevation-based physical consistency
       - Temperature lapse rate (should be ~ -6.5 K/km)
       - Pressure gradient (should decrease with elevation)

Outputs saved to --outdir:
  qa_yukon_report.txt
  qa_yukon_weights.png
  qa_yukon_raw_vs_remapped.png
  qa_yukon_spatial_summer.png
  qa_yukon_spatial_winter.png
  qa_yukon_elevation.png

Usage:
  python qa_qc_yukon_forcing.py
  python qa_qc_yukon_forcing.py --outdir /custom/output/path

Requirements:
  pip install netCDF4 numpy pandas matplotlib geopandas scipy
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from scipy import stats

try:
    import geopandas as gpd
    HAS_GPD = True
except ImportError:
    HAS_GPD = False
    print("[WARN] geopandas not found — spatial map checks will be skipped")


# ─────────────────────────────────────────────────────────────────
# Configuration — all paths for domain_Yukon_new
# ─────────────────────────────────────────────────────────────────

BASE = "/anvil/projects/x-ees250064/symfluence-FH/SYMFLUENCE_data/domain_Yukon_new"

REMAPPED_DIR = Path(f"{BASE}/data/forcing/SUMMA_input")
MERGED_DIR   = Path(f"{BASE}/data/forcing/merged_path")
REMAP_NC     = Path(f"{BASE}/shapefiles/catchment_intersection/with_forcing/"
                     "Yukon_new_ERA5_HRU_ID_remapping.nc")
DEM_SHP      = Path(f"{BASE}/shapefiles/catchment_intersection/with_dem/"
                     "catchment_with_dem.shp")
HRU_SHP      = Path(f"{BASE}/shapefiles/catchment/semidistributed/run_1/"
                     "Yukon_new_HRUs_GRUs.shp")

# Sample months for checks 2 & 3 (summer + winter)
SAMPLE_MONTHS = ["201407", "201401"]

VARS = ["airtemp", "airpres", "windspd", "spechum", "pptrate", "SWRadAtm", "LWRadAtm"]

VAR_LABELS = {
    "airtemp":  "Air Temp (K)",
    "airpres":  "Air Pressure (Pa)",
    "windspd":  "Wind Speed (m s⁻¹)",
    "spechum":  "Specific Humidity (kg kg⁻¹)",
    "pptrate":  "Precip Rate (kg m⁻² s⁻¹)",
    "SWRadAtm": "SW Radiation (W m⁻²)",
    "LWRadAtm": "LW Radiation (W m⁻²)",
}

VAR_CMAPS = {
    "airtemp":  "RdBu_r",
    "airpres":  "viridis",
    "windspd":  "YlOrRd",
    "spechum":  "Blues",
    "pptrate":  "Blues",
    "SWRadAtm": "YlOrRd",
    "LWRadAtm": "RdYlBu_r",
}


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def find_remapped(yyyymm):
    y, m = yyyymm[:4], yyyymm[4:]
    p = REMAPPED_DIR / f"Yukon_new_ERA5_remapped_{y}-{m}-01-00-00-00.nc"
    return p if p.exists() else None


def find_merged(yyyymm):
    p = MERGED_DIR / f"domain_Yukon_new_ERA5_merged_{yyyymm}.nc"
    return p if p.exists() else None


def load_remap_df():
    """Load EASYMORE remapping file into a tidy DataFrame."""
    with Dataset(REMAP_NC, "r") as ds:
        df = pd.DataFrame({
            "hru_id":        ds.variables["ID_t"][:].data.astype(int),
            "era5_lat":      ds.variables["lat_s"][:].data.astype(float),
            "era5_lon":      ds.variables["lon_s"][:].data.astype(float),
            "weight":        ds.variables["weight"][:].data.astype(float),
            "ap1":           ds.variables["AP1"][:].data.astype(float),
            "easymore_case": ds.variables["easymore_case"][:].data.astype(int),
        })
    return df


def season_label(yyyymm):
    mo = int(yyyymm[4:])
    if mo in [6, 7, 8]:   return "Summer"
    if mo in [12, 1, 2]:  return "Winter"
    if mo in [3, 4, 5]:   return "Spring"
    return "Autumn"


# ─────────────────────────────────────────────────────────────────
# Check 1 — EASYMORE Weights & HRU Coverage
# ─────────────────────────────────────────────────────────────────

def check_weights(outdir, report):
    report.append("\n" + "=" * 60)
    report.append("CHECK 1: EASYMORE Remapping Weights & HRU Coverage")
    report.append("=" * 60)

    if not REMAP_NC.exists():
        report.append(f"  FAIL: remapping file not found: {REMAP_NC}")
        return

    df = load_remap_df()

    grp     = df.groupby("hru_id")
    wsum    = grp["weight"].sum()
    n_cells = grp["weight"].count()
    ap1_sum = grp["ap1"].sum()

    n_hru     = len(wsum)
    n_ok      = int((np.abs(wsum - 1.0) <  0.01).sum())
    n_warn    = int(((np.abs(wsum - 1.0) >= 0.01) & (np.abs(wsum - 1.0) < 0.05)).sum())
    n_fail    = int((np.abs(wsum - 1.0) >= 0.05).sum())

    report.append(f"  Total HRUs in remapping file : {n_hru}")
    report.append(f"  Weight sum ≈ 1.00  (< 1%)   : {n_ok}  [OK]")
    report.append(f"  Weight sum off 1–5%          : {n_warn}  [WARN]")
    report.append(f"  Weight sum off > 5%          : {n_fail}  [FAIL]")
    report.append(f"  ERA5 cells/HRU  min={n_cells.min()}  max={n_cells.max()}  "
                  f"mean={n_cells.mean():.1f}")
    report.append(f"  EASYMORE case distribution   : "
                  f"{dict(df['easymore_case'].value_counts().sort_index())}")

    if n_fail > 0:
        bad = wsum[np.abs(wsum - 1.0) >= 0.05].index.tolist()
        report.append(f"  !! FAIL HRU IDs: {bad}")
    else:
        report.append("  [OK] All weights normalised to 1.0 — area-weighted remapping is correct")

    # ── Plot ─────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    ax = axes[0]
    _d = wsum.values
    _r = (_d.min()-max(0.01,(_d.max()-_d.min())*0.1), _d.max()+max(0.01,(_d.max()-_d.min())*0.1))
    ax.hist(_d, bins=min(30, max(2, len(set(round(v,6) for v in _d)))), range=_r, color="#2166ac", edgecolor="white", linewidth=0.5)
    ax.axvline(1.0, color="red", linewidth=1.5, linestyle="--", label="Ideal = 1.0")
    ax.set_xlabel("Sum of weights per HRU"); ax.set_ylabel("HRU count")
    ax.set_title("Weight Sum per HRU"); ax.legend(fontsize=9)

    ax = axes[1]
    _d2 = n_cells.values.astype(float)
    _r2 = (_d2.min()-0.5, _d2.max()+0.5)
    ax.hist(_d2, bins=min(20, max(2, int(_d2.max()-_d2.min())+1)), range=_r2, color="#4dac26", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("ERA5 grid cells per HRU"); ax.set_ylabel("HRU count")
    ax.set_title("ERA5 Cells per HRU")

    ax = axes[2]
    _d3 = ap1_sum.values * 100
    _r3 = (_d3.min()-max(0.01,(_d3.max()-_d3.min())*0.1), _d3.max()+max(0.01,(_d3.max()-_d3.min())*0.1))
    ax.hist(_d3, bins=min(30, max(2, len(set(round(v,4) for v in _d3)))), range=_r3, color="#d73027", edgecolor="white", linewidth=0.5)
    ax.axvline(100, color="black", linewidth=1.5, linestyle="--", label="100% coverage")
    ax.set_xlabel("HRU area covered by ERA5 (%)"); ax.set_ylabel("HRU count")
    ax.set_title("HRU Area Coverage (AP1 sum)"); ax.legend(fontsize=9)

    fig.suptitle("CHECK 1: EASYMORE Weights & HRU Coverage", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path = outdir / "qa_yukon_weights.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    report.append(f"  → {out_path.name}")
    print(f"[DONE] Check 1 — weights: {out_path.name}")


# ─────────────────────────────────────────────────────────────────
# Check 2 — Raw ERA5 vs Remapped Comparison
# ─────────────────────────────────────────────────────────────────

def check_raw_vs_remapped(outdir, report):
    report.append("\n" + "=" * 60)
    report.append("CHECK 2: Raw ERA5 vs EASYMORE Remapped Comparison")
    report.append("=" * 60)

    df_remap = load_remap_df()

    valid_months = []
    for yyyymm in SAMPLE_MONTHS:
        mp = find_merged(yyyymm)
        rp = find_remapped(yyyymm)
        if mp and rp:
            valid_months.append((yyyymm, mp, rp))
        else:
            report.append(f"  WARN: files for {yyyymm} not found — skipping")

    if not valid_months:
        report.append("  FAIL: no sample months available for comparison")
        return

    n_months = len(valid_months)
    fig, axes = plt.subplots(len(VARS), n_months, figsize=(6 * n_months, 4 * len(VARS)))
    if n_months == 1:
        axes = axes[:, np.newaxis]

    for col_i, (yyyymm, merged_path, remapped_path) in enumerate(valid_months):
        slabel = season_label(yyyymm)
        report.append(f"\n  Sample: {yyyymm[:4]}-{yyyymm[4:]} ({slabel})")

        # Load ERA5 raw grid (time-mean)
        with Dataset(merged_path, "r") as ds:
            era5_lats = ds.variables["latitude"][:].data.astype(float)
            era5_lons = ds.variables["longitude"][:].data.astype(float)
            raw_tmean = {}
            for v in VARS:
                if v in ds.variables:
                    data = ds.variables[v][:].data.astype(float)
                    data[data == -999.0] = np.nan
                    raw_tmean[v] = np.nanmean(data, axis=0)   # (n_lat, n_lon)

        # Load remapped file (time-mean)
        with Dataset(remapped_path, "r") as ds:
            hru_ids    = ds.variables["hruId"][:].data.astype(int)
            remap_tmean = {}
            for v in VARS:
                if v in ds.variables:
                    data = ds.variables[v][:].data.astype(float)
                    remap_tmean[v] = np.nanmean(data, axis=0)  # (n_hru,)

        # Pre-compute nearest ERA5 row/col for every remapping entry (vectorised)
        remap_lats = df_remap["era5_lat"].values
        remap_lons = df_remap["era5_lon"].values
        row_idx = np.argmin(np.abs(era5_lats[:, None] - remap_lats[None, :]), axis=0)
        col_idx = np.argmin(np.abs(era5_lons[:, None] - remap_lons[None, :]), axis=0)

        remap_hru_arr = df_remap["hru_id"].values
        remap_w_arr   = df_remap["weight"].values

        # Compute manual weighted average per HRU for each variable
        manual = {v: np.full(len(hru_ids), np.nan) for v in VARS}

        for hi, hru_id in enumerate(hru_ids):
            mask = remap_hru_arr == hru_id
            if not mask.any():
                continue
            ri = row_idx[mask]
            ci = col_idx[mask]
            w  = remap_w_arr[mask]

            for v in VARS:
                if v not in raw_tmean:
                    continue
                vals = raw_tmean[v][ri, ci]
                ok   = np.isfinite(vals)
                if ok.sum() > 0:
                    manual[v][hi] = np.sum(w[ok] * vals[ok]) / np.sum(w[ok])

        # Scatter plots
        for row_i, v in enumerate(VARS):
            ax = axes[row_i, col_i]
            x  = manual[v]
            y  = remap_tmean.get(v, np.full(len(hru_ids), np.nan))
            ok = np.isfinite(x) & np.isfinite(y)

            if ok.sum() < 3:
                ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
                continue

            ax.scatter(x[ok], y[ok], s=30, alpha=0.75, color="#2166ac", zorder=3)
            lo = min(x[ok].min(), y[ok].min())
            hi_val = max(x[ok].max(), y[ok].max())
            ax.plot([lo, hi_val], [lo, hi_val], "r--", linewidth=1.2, zorder=5, label="1:1")

            r2   = float(np.corrcoef(x[ok], y[ok])[0, 1] ** 2)
            rmse = float(np.sqrt(np.mean((x[ok] - y[ok]) ** 2)))
            bias = float(np.mean(y[ok] - x[ok]))

            ax.text(0.04, 0.96,
                    f"R²   = {r2:.4f}\nRMSE = {rmse:.3e}\nBias = {bias:.3e}",
                    transform=ax.transAxes, fontsize=8, va="top",
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="grey", pad=3))

            if row_i == 0:
                ax.set_title(f"{yyyymm[:4]}-{yyyymm[4:]} ({slabel})",
                             fontsize=10, fontweight="bold")
            ax.set_xlabel("Manual weighted avg (raw ERA5)", fontsize=8)
            ax.set_ylabel("EASYMORE remapped", fontsize=8)
            ax.legend(fontsize=7, loc="lower right")

            # Variable label on leftmost column
            if col_i == 0:
                ax.set_ylabel(f"{VAR_LABELS[v]}\n(EASYMORE)", fontsize=8)

            status = "OK" if r2 > 0.999 else "WARN" if r2 > 0.99 else "FAIL"
            report.append(f"    {v:<12} R²={r2:.4f}  RMSE={rmse:.3e}  bias={bias:.3e}  [{status}]")

    fig.suptitle(
        "CHECK 2: Raw ERA5 vs EASYMORE Remapped (HRU time-mean)\n"
        "Each dot = one HRU  |  Red = 1:1 line  |  R² ≈ 1 confirms correct remapping",
        fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_path = outdir / "qa_yukon_raw_vs_remapped.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    report.append(f"  → {out_path.name}")
    print(f"[DONE] Check 2 — raw vs remapped: {out_path.name}")


# ─────────────────────────────────────────────────────────────────
# Check 3 — Spatial Maps
# ─────────────────────────────────────────────────────────────────

def check_spatial_maps(outdir, report):
    report.append("\n" + "=" * 60)
    report.append("CHECK 3: Spatial Maps of Time-Mean Forcing Variables")
    report.append("=" * 60)

    if not HAS_GPD:
        report.append("  SKIP: geopandas not installed")
        return
    if not DEM_SHP.exists():
        report.append(f"  FAIL: DEM shapefile not found: {DEM_SHP}")
        return

    gdf = gpd.read_file(DEM_SHP).rename(columns={"HRU_ID": "hru_id"})

    for yyyymm in SAMPLE_MONTHS:
        rpath = find_remapped(yyyymm)
        if rpath is None:
            report.append(f"  WARN: remapped file for {yyyymm} not found — skipping map")
            continue

        slabel = season_label(yyyymm)
        month_str = f"{yyyymm[:4]}-{yyyymm[4:]}"

        with Dataset(rpath, "r") as ds:
            hru_ids = ds.variables["hruId"][:].data.astype(int)
            df_vals = pd.DataFrame({"hru_id": hru_ids})
            for v in VARS:
                if v in ds.variables:
                    data = ds.variables[v][:].data.astype(float)
                    df_vals[v] = np.nanmean(data, axis=0)

        gdf_plot = gdf.merge(df_vals, on="hru_id", how="left")

        fig, axes = plt.subplots(2, 4, figsize=(22, 11))
        axes = axes.flatten()

        for i, v in enumerate(VARS):
            ax = axes[i]
            if v not in gdf_plot.columns or gdf_plot[v].isna().all():
                ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
                ax.set_title(VAR_LABELS[v], fontsize=10)
                continue
            gdf_plot.plot(column=v, ax=ax, cmap=VAR_CMAPS.get(v, "viridis"),
                          legend=True,
                          legend_kwds={"shrink": 0.65, "pad": 0.01, "label": VAR_LABELS[v]},
                          edgecolor="#555555", linewidth=0.3,
                          missing_kwds={"color": "lightgrey", "label": "No data"})
            ax.set_title(VAR_LABELS[v], fontsize=10, fontweight="bold")
            ax.tick_params(labelsize=7)
            ax.set_xlabel("Longitude", fontsize=8)
            ax.set_ylabel("Latitude", fontsize=8)

        # 8th panel: elevation
        ax = axes[7]
        if "elev_mean" in gdf_plot.columns:
            gdf_plot.plot(column="elev_mean", ax=ax, cmap="terrain",
                          legend=True,
                          legend_kwds={"shrink": 0.65, "pad": 0.01, "label": "Elevation (m)"},
                          edgecolor="#555555", linewidth=0.3)
            ax.set_title("HRU Mean Elevation (m)", fontsize=10, fontweight="bold")
            ax.tick_params(labelsize=7)
        else:
            axes[7].set_visible(False)

        fig.suptitle(
            f"CHECK 3: Spatial Maps — {month_str} ({slabel}) Time-Mean  |  "
            f"Yukon Basin, {len(hru_ids)} HRUs",
            fontsize=13, fontweight="bold")
        fig.tight_layout()
        out_path = outdir / f"qa_yukon_spatial_{slabel.lower()}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        report.append(f"  [{slabel}] {month_str} → {out_path.name}")
        print(f"[DONE] Check 3 — spatial map ({slabel}): {out_path.name}")


# ─────────────────────────────────────────────────────────────────
# Check 4 — Elevation-Based Physical Consistency
# ─────────────────────────────────────────────────────────────────

def check_elevation(outdir, report):
    report.append("\n" + "=" * 60)
    report.append("CHECK 4: Elevation-Based Physical Consistency")
    report.append("=" * 60)

    if not DEM_SHP.exists():
        report.append(f"  FAIL: DEM shapefile not found: {DEM_SHP}")
        return

    if HAS_GPD:
        gdf_dem = gpd.read_file(DEM_SHP)[["HRU_ID", "elev_mean"]].rename(
            columns={"HRU_ID": "hru_id"})
    else:
        report.append("  WARN: geopandas not available — trying to load elevation from NC files")
        gdf_dem = None

    # Sample every 3rd remapped file to keep runtime reasonable
    all_files = sorted(REMAPPED_DIR.glob("Yukon_new_ERA5_remapped_*.nc"))
    sampled   = all_files[::3]
    report.append(f"  Using {len(sampled)} files (every 3rd of {len(all_files)}) "
                  f"for elevation analysis")

    records = []
    for fpath in sampled:
        try:
            with Dataset(fpath, "r") as ds:
                hids = ds.variables["hruId"][:].data.astype(int)
                rec  = {"hru_id": hids}
                for v in ["airtemp", "airpres"]:
                    if v in ds.variables:
                        data = ds.variables[v][:].data.astype(float)
                        rec[v] = np.nanmean(data, axis=0)
                records.append(pd.DataFrame(rec))
        except Exception as e:
            report.append(f"  WARN: could not read {fpath.name} — {e}")

    if not records:
        report.append("  FAIL: no data loaded for elevation check")
        return

    df_all  = pd.concat(records, ignore_index=True)
    df_mean = df_all.groupby("hru_id")[["airtemp", "airpres"]].mean().reset_index()

    if gdf_dem is not None:
        df_merged = df_mean.merge(gdf_dem, on="hru_id", how="inner")
    else:
        report.append("  FAIL: elevation data unavailable")
        return

    elev = df_merged["elev_mean"].values

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (vname, ylabel, unit_factor, unit_str, ok_range) in zip(axes, [
        ("airtemp", "Mean Air Temperature (K)", 1000.0, "K/km", (-8.0, -4.0)),
        ("airpres", "Mean Air Pressure (Pa)",   1.0,    "Pa/m", (None, -5.0)),
    ]):
        vals  = df_merged[vname].values
        valid = np.isfinite(elev) & np.isfinite(vals)

        if valid.sum() < 3:
            ax.text(0.5, 0.5, "Insufficient data", transform=ax.transAxes, ha="center")
            continue

        ax.scatter(elev[valid], vals[valid], s=45, alpha=0.75, color="#2166ac",
                   edgecolors="white", linewidth=0.4, zorder=3)

        slope, intercept, r, p, _ = stats.linregress(elev[valid], vals[valid])
        x_fit = np.linspace(elev[valid].min(), elev[valid].max(), 200)
        slope_display = slope * unit_factor
        ax.plot(x_fit, slope * x_fit + intercept, color="#d73027", linewidth=2,
                label=f"Slope = {slope_display:.3f} {unit_str}\nR² = {r**2:.3f}")

        ax.set_xlabel("Mean HRU Elevation (m)", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(f"{vname} vs Elevation", fontsize=12, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)

        # Determine status
        if vname == "airtemp":
            ok_lo, ok_hi = ok_range
            status = "OK" if ok_lo < slope_display < ok_hi else "WARN"
            report.append(f"  Temperature lapse rate : {slope_display:.3f} K/km  "
                          f"(expected ≈ −6.5 K/km)  [{status}]")
            report.append(f"  R² = {r**2:.4f},  p-value = {p:.2e}")
        else:
            ok_thr = ok_range[1]
            status = "OK" if slope < ok_thr else "WARN"
            report.append(f"  Pressure gradient      : {slope:.3f} Pa/m  "
                          f"(expected negative)  [{status}]")
            report.append(f"  R² = {r**2:.4f},  p-value = {p:.2e}")

    fig.suptitle(
        "CHECK 4: Elevation-Based Physical Consistency\n"
        "(multi-month mean across sampled files; red line = regression fit)",
        fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = outdir / "qa_yukon_elevation.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    report.append(f"  → {out_path.name}")
    print(f"[DONE] Check 4 — elevation: {out_path.name}")


# ─────────────────────────────────────────────────────────────────
# Report writer
# ─────────────────────────────────────────────────────────────────

def write_report(outdir, report_lines):
    header = [
        "=" * 65,
        "  Yukon ERA5 Forcing Data — Comprehensive QA/QC Report",
        f"  Domain   : domain_Yukon_new",
        f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  HRUs     : 87  |  Variables: {', '.join(VARS)}",
        "=" * 65,
    ]
    footer = ["", "=" * 65, "END OF REPORT"]
    text = "\n".join(header + report_lines + footer)
    out_path = outdir / "qa_yukon_report.txt"
    out_path.write_text(text)
    print(f"\n[DONE] Report saved : {out_path.name}")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive QA/QC for Yukon ERA5 remapped SUMMA forcing data."
    )
    parser.add_argument(
        "--outdir", default=None,
        help="Output directory (default: SUMMA_input folder next to forcing files)"
    )
    args = parser.parse_args()

    outdir = Path(args.outdir) if args.outdir else REMAPPED_DIR
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  Yukon ERA5 Forcing — Comprehensive QA/QC")
    print(f"  Output dir : {outdir}")
    print(f"  Sample months: {SAMPLE_MONTHS}")
    print("=" * 65 + "\n")

    # Quick sanity check on key paths
    for label, path in [("Remapped dir", REMAPPED_DIR),
                         ("Merged dir",   MERGED_DIR),
                         ("Remap NC",     REMAP_NC),
                         ("DEM shapefile",DEM_SHP)]:
        status = "OK" if path.exists() else "NOT FOUND"
        print(f"  {label:<18}: {status}  ({path})")
    print()

    report = []

    check_weights(outdir, report)
    check_raw_vs_remapped(outdir, report)
    check_spatial_maps(outdir, report)
    check_elevation(outdir, report)
    write_report(outdir, report)

    print("\n" + "=" * 65)
    print("  All QA/QC checks complete.")
    print(f"  Outputs saved to: {outdir}")
    print("=" * 65)


if __name__ == "__main__":
    main()