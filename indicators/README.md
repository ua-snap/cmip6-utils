# Indicators

Computes annual climate indicators (mostly via [xclim](https://xclim.readthedocs.io/)) from regridded CMIP6 data (`regridding/`).

Supported indicators and their input variables (`idx_varid_lu` in `luts.py`):
- `pr`: `rx1day`, `rx5day`, `r10mm`, `cdd`, `cwd`
- `tasmax`: `su`, `hd`, `wsdi`
- `tasmin`: `dw`, `cd`, `csdi`
- `tasmax` + `tasmin`: `ftc`

`hd` and `cd` are computed directly with numpy rather than xclim. `wsdi` and `csdi` also read the historical files for their 1985–2014 baseline.

## Components

- `config.py` — paths and constants (`regrid_dir`, the output file name template)
- `luts.py` — lookup tables: input variable(s) for each indicator, expected units and value ranges (used by QC), the 1985–2014 baseline years for `wsdi`/`csdi`, variable frequencies, and indicator and model metadata written to output attributes
- `indicators.py` — computes a set of indicators that share the same input variable(s), for a given model and scenario
- `slurm.py` — writes and submits one Slurm job per model/scenario/indicator, and writes a `qc/qc.csv` to-do list of expected outputs for QC
- `qc.py` / `run_qc.py` — numeric QC driven by `qc/qc.csv` (job completed, output opens, indicator name, units, value range, nodata mask against the inputs), with errors written to `qc/qc_error.txt`
- `visual_qc.ipynb` / `run_visual_qc.py` — visual QC: recomputes a random sample of outputs to check they match, and plots three Arctic regions. `run_visual_qc.py` runs the notebook with papermill as a Slurm job and converts it to HTML.
- `process_indicators.ipynb` — early prototype notebook, not part of the current pipeline
- `shp/` — Natural Earth 110 m coastline shapefile, drawn on the plots in `visual_qc.ipynb`

## Running

A single model/scenario (`--input_dir` is required; this path is `config.regrid_dir`):

```sh
python indicators.py --indicators rx1day --model CESM2 --scenario ssp585 \
    --input_dir /beegfs/CMIP6/arctic-cmip6/regrid --out_dir <out_dir>
```

Outputs are written to `<out_dir>/<model>/<scenario>/<indicator>/<indicator>_<model>_<scenario>_indicator.nc`. All indicators in one `--indicators` call must use the same input variable(s).

At scale (the indicators flow in https://github.com/ua-snap/prefect runs these three steps in this order):

1. `slurm.py --indicators '...' --models '...' --scenarios '...' --working_dir <dir>` writes and submits the jobs. `<working_dir>` must contain a clone of this repo (jobs run `<working_dir>/cmip6-utils/indicators/indicators.py`). Outputs go to `<working_dir>/cmip6_indicators/{netcdf,slurm,qc}`, and `--input_dir` defaults to `config.regrid_dir`.
2. `run_qc.py`, with `--out_dir <working_dir>/cmip6_indicators` (the directory that contains `qc/`, not `netcdf/`) and `--in_dir <input_dir>`.
3. `run_visual_qc.py` (see its docstring for the required arguments).
