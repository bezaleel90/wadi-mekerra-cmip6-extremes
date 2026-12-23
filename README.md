# Wadi Mekerra Basin CMIP6 Extreme Rainfall, Drought, Compound Hot–Dry & Runoff Analysis

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)

Official reproducible code, basin datasets, and verified analysis workbook for Manuscript **HWR-26090314** (*Hydrology and Water Resources*):

> **Projected extreme rainfall and drought in the Wadi Mekerra basin, Algeria, from bias-corrected CMIP6 projections and short-record GEV analysis**  
> **Wallelgn Melese**\*, Abdelhadi Ammari, Alrashid Mahdi, Mousab Osman, and Amina Balla  
> *Pan African University Institute for Water and Energy Sciences (PAUWES), Tlemcen, Algeria; GEE Research Laboratory, National Higher School of Hydraulics (ENSH), Blida, Algeria*  
> \*Corresponding author: `wallelgn.tema@student.pauwes.dz`

---

## Repository Structure

```text
wadi-mekerra-cmip6-extremes/
├── src/
│   ├── run_wadimekerra_v4_analysis.py       # Master end-to-end analysis & Excel workbook generator
│   └── generate_v4_publication_figures.py   # 300-DPI publication figure & Voronoi/RBF map generator
├── data/
│   ├── basin_wgs84.gpkg                     # HydroBASINS level 12 polygon (3,616.8 km²)
│   ├── era5_masked.nc                       # ERA5-Land 1985–2014 daily reference (62 active cells)
│   ├── era5_gev_bootstrap_baseline.csv      # 2,000-draw baseline GEV bootstrap table
│   ├── cmip6_historical/                    # 6 NEX-GDDP-CMIP6 models (raw + EQM-corrected, 1985–2014)
│   ├── cmip6_future/                        # 6 models × SSP2-4.5 & SSP5-8.5 (QDM-corrected, 2041–2060)
│   └── README.md                            # Dataset provenance and variable dictionary
├── outputs/
│   ├── WadiMekerra_HWR-26090314_Analysis_Workbook.xlsx   # Complete 18-sheet verified Excel workbook
│   └── tables_csv/                          # All 18 verified CSV tables (Tables 3–15, S1, 62-cell grid)
├── CITATION.cff
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Key Verified Results (Like-for-Like vs. Each Model's Own 1985–2014 Historical Run)

| Indicator | Baseline / Hist. Median | SSP2-4.5 (2041–2060) | SSP5-8.5 (2041–2060) |
| :--- | :---: | :---: | :---: |
| Mean annual precipitation (*P*) | 411.1 mm/yr (ERA5: 415.6) | **−9.5%** (366.1 mm/yr) | **−24.9%** (310.2 mm/yr) |
| 100-yr daily rainfall — Boutoutaou scaling | 77.3 mm (base GEV; Tell pt: 106.3) | **−4.9%** [−12.0%, +2.4%] | **−13.3%** [−19.9%, −5.9%] |
| 100-yr daily rainfall — Direct GEV (fixed $\xi_{\text{obs}}=+0.182$) | 84.3 mm (20-yr ctrl) | **−1.2%** [−39.4%, +64.5%] | **−12.2%** [−46.6%, +45.2%] |
| Symmetric shape sensitivity ($\xi_{\text{obs}} \pm 1\,\text{SE}$) | +0.014 / +0.350 | **+6.8% / −4.9%** | **−8.4% / −17.5%** |
| ETCCDI `R95p` / `RX1day` | 82.5 mm / 28.9 mm | **−5.2%** / **+9.6%** | **−25.1%** / **−4.8%** (−4.6% unrounded) |
| Months in 12-mo drought (capped `SPEI-12`, Th / Hg) | 18.6% / 17.0% | **62.5%** / **59.6%** | **85.5%** / **79.7%** |
| Compound hot–dry (`T > Q90` + `SPEI-3` / `SPI-3`) LMF | 4.6% / 2.7% | **8.5×** / **6.2×** | **11.9×** / **10.4×** |
| Fu–Budyko runoff ($\omega=2.6$, Thornthwaite / Hargreaves) | 51.2 / 25.5 mm/yr | **−36.2%** / **−30.5%** | **−60.9%** / **−57.8%** |
| Fixed-PET precipitation elasticity ($\varepsilon_P$, Th / Hg) | 2.48 / 2.56 (analytical) | **2.33** / **2.39** | **2.06** / **2.09** |

---

## Quick Start (Full End-to-End Reproduction)

```bash
git clone https://github.com/bezaleel90/wadi-mekerra-cmip6-extremes.git
cd wadi-mekerra-cmip6-extremes
pip install -r requirements.txt

# 1. Run full multi-hazard analysis & regenerate the 18-sheet Excel workbook (~4 min)
python src/run_wadimekerra_v4_analysis.py

# 2. Regenerate all 300-DPI publication figures and spatial maps (~25 s)
python src/generate_v4_publication_figures.py
```

---

## Citation

```bibtex
@article{melese2026wadimekerra,
  author  = {Melese, Wallelgn and Ammari, Abdelhadi and Mahdi, Alrashid and Osman, Mousab and Balla, Amina},
  title   = {Projected extreme rainfall and drought in the Wadi Mekerra basin, Algeria, from bias-corrected CMIP6 projections and short-record GEV analysis},
  journal = {Hydrology and Water Resources},
  year    = {2026},
  note    = {Manuscript ID: HWR-26090314}
}
```
