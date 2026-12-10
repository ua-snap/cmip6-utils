# Regridding

Regrids mirrored CMIP6 data (`transfers/`) onto the grid of a target grid file (`--target_grid_fp`), using `xesmf`. The output covers the target file's extent: nothing here crops, so crop the target grid to get a regional product (for example 50N-90N, as the Prefect common-grid flow does). The original common grid was NCAR's CESM2 native grid, also shared by a few other chosen models (TaiESM1, NorESM2-MM); see `explore_grids.ipynb` for the selection rationale. The downscaling runs use ERA5 target grids.

Land/sea variables (`landsea_variables` in `config.py`: `mrro`, `mrsos`, `mrsol`, `snd`, `snw` = land; `siconc` = sea) are regridded with source and destination masks, so masking stays consistent downstream. The destination mask comes from the target `sftlf` (`--target_sftlf_fp`), or else the model's own `sftlf` (per-model paths in `model_sftlf_lu` in `config.py`; not all models have one). The source mask comes from the source data's own NaNs where their coverage is plausible, or else the model's `sftlf`, or else the target `sftlf`. With no `sftlf` at all, no masking is applied.

This pipeline is normally run through Slurm jobs launched from [Prefect](https://github.com/ua-snap/prefect) flows (separate repo). `config.py` holds lookup tables copied from `transfers/config.py`, so that no environment variables are needed under Prefect, plus regridding-specific tables. Each `run_*.py` launcher and `slurm.py` prints its submitted job ID to stdout for the flow to parse.

## Components

- `config.py` — lookup tables: models/institutions, variables/table IDs, land/sea variables, per-model `sftlf` paths, batch file name template
- `generate_batch_files.py` — groups mirrored files into batch text files by model, scenario, frequency, variable and grid (at most 200 files / ~50 GB per batch); also handles `dtr` from its own directory layout
- `run_generate_batch_files.py` — submits `generate_batch_files.py` as a Slurm job, writing batches to `<slurm_dir>/first_regrid/batch`
- `slurm.py` — submits the first regridding pass as one Slurm array job, one task per batch file (at most 10 running at once)
- `regrid.py` — regrids the files in one batch file to the target grid (see Outputs)
- `run_regrid_again.py` — builds batches and submits a Slurm array job that re-regrids already-regridded output onto a new target grid (`--stage second|final`, required), with optional per-model land masks from `--sftlf_dir`
- `qc.py` / `qc.ipynb` / `run_qc.py` — QC: `run_qc.py` submits a job that runs `qc.ipynb` (functions in `qc.py`) with papermill and writes `<working_dir>/qc/qc_out.ipynb` and `.html`: a min/max comparison against the source files plus plots of a random sample
- `explore_grids.ipynb`, `explore_regridding.ipynb`, `explore_regridding_nan.ipynb`, `explore_regrid.ipynb` — exploratory notebooks (grid selection, `xesmf` behavior, NaN handling)
- `conda_init.sh` — legacy conda init script, not used by current code

## Cascade regridding (downscaling)

The Prefect `downscale_cmip6` flow uses these scripts for downscaling's cascade regridding. The first pass (`run_generate_batch_files.py`, `slurm.py`, `regrid.py`) goes onto an intermediate grid. `run_regrid_again.py --stage second` and then `--stage final` go onto successively finer target grids, using per-model `sftlf` masks made by `downscaling/regrid_sftlf_to_target.py`.

## Running

Jobs assume miniconda3 at `$HOME/miniconda3` and a conda env built from `environment.yml`. All paths are command-line arguments; see each script's `--help` for the required ones.

1. Build batches: `run_generate_batch_files.py` (`--conda_env_name --generate_batch_files_script --cmip6_directory --slurm_dir --vars --freqs --models --scenarios`). It runs `generate_batch_files.py` as a Slurm job, which reads grid info for every mirrored file and can take a while.
2. Regrid: the Prefect `regrid_cmip6` flow, or `slurm.py` directly (`--regrid_batch_dir --regrid_dir --target_grid_fp --interp_method --regrid_script --slurm_dir --conda_env_name --vars --freqs --models --scenarios`; optional `--target_sftlf_fp --no_clobber --rasdafy --partition`).
3. QC: `run_qc.py` (the Prefect flow runs it after regridding).
4. Copy the regridded data (your `--regrid_dir`) to permanent storage, ideally from a `screen` session (iterate by model if `rsync` errors on the whole tree):
   ```sh
   rsync -av <regrid_dir> /beegfs/CMIP6/arctic-cmip6/
   ```
5. Fix permissions (directories 755, files 644):
   ```sh
   find /beegfs/CMIP6/arctic-cmip6/regrid -type d -exec chmod 755 {} \;
   find /beegfs/CMIP6/arctic-cmip6/regrid -type f -exec chmod 644 {} \;
   ```

## Outputs

`regrid.py` writes one file per year to `<regrid_dir>/<model>/<scenario>/<frequency>/<variable>/`. File names drop the variant and replace the grid label with `regrid`. It also:
- drops years before 1950;
- converts daily data to a `noleap` calendar (360-day calendars gain days, Gregorian loses Feb 29) with time units "days since 1950-01-01";
- adds a WGS84 CRS when the output has a `lon` dimension;
- with `--rasdafy`, applies unit conversions and Rasdaman-specific tweaks;
- skips existing outputs with `--no-clobber`;
- appends inputs that fail to `<batch_dir>/failed_to_regrid.txt` and exits 1.
