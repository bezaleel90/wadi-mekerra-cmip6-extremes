# Datasets (`data/`)

All basin-masked, analysis-ready NetCDF4 (zlib-compressed `float32`) and vector datasets required to reproduce every table, workbook sheet, and figure in **HWR-26090314** are included directly in this directory:

- `basin_wgs84.gpkg` — Wadi Mekerra watershed boundary polygon (HydroBASINS level 12; geodesic area `3,616.8 km²`, WGS84).
- `era5_masked.nc` — ERA5-Land daily precipitation (`precip_mm`) and 2 m air temperature (`temp_C`) over 1985–2014 on the 62 active `0.08983°` basin grid cells (Muñoz-Sabater et al., 2021).
- `era5_gev_bootstrap_baseline.csv` — 2,000-resample block-bootstrap 30-year baseline GEV return levels (`xi_obs = +0.182`, SE `0.168`).
- `cmip6_historical/` — Raw bilinearly interpolated (`*_historical_62cells_raw.nc`) and locally 3-month moving-window EQM-corrected (`*_historical_62cells_corrected.nc`) 1985–2014 daily precipitation, `tasmax`, and `tasmin` for all six NEX-GDDP-CMIP6 models (`CNRM-CM6-1`, `EC-Earth3`, `GFDL-ESM4`, `IPSL-CM6A-LR`, `MPI-ESM1-2-HR`, `MRI-ESM2-0`; Thrasher et al., 2022).
- `cmip6_future/` — Locally 3-month moving-window QDM-corrected 2041–2060 daily projections (`*_ssp245_62cells_corrected.nc`, `*_ssp585_62cells_corrected.nc`) for all six models under SSP2-4.5 and SSP5-8.5.

## Upstream Data Provenance
- **ERA5-Land:** Copernicus Climate Data Store (https://cds.climate.copernicus.eu)
- **NEX-GDDP-CMIP6:** NASA Earth Exchange / Google Earth Engine (`NASA/GDDP-CMIP6`)
- **HydroBASINS Level 12:** HydroSHEDS (https://www.hydrosheds.org)

## Downloading the Pre-Processed NetCDF Archive
The complete 19-file NetCDF4 archive (wadi_mekerra_datasets_v4.zip, ~135 MB) is attached to [Release v1.0.0](https://github.com/bezaleel90/wadi-mekerra-cmip6-extremes/releases/tag/v1.0.0). Unzip it in the repository root to populate data/ before running python src/run_wadimekerra_v4_analysis.py.
