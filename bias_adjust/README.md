# Bias Adjustment

Bias-adjusts regridded CMIP6 data against ERA5 using quantile delta mapping (QDM, via `xclim.sdba`). This is one half of the statistical downscaling process (alongside `downscaling/`, which handles ERA5 prep and target grids). Inputs are converted to zarr, an adjustment is trained per model/variable on historical data, applied to the historical run and every scenario, and the adjusted output is then QC'd.

In production these steps are run by the Prefect downscaling flow (see https://github.com/ua-snap/prefect), which calls the `run_*.py` scripts below. They can also be run by hand.

## Method

- **Training** (`train_qm.py`): `QuantileDeltaMapping.train` on the CMIP6 historical run (1965-2014) against ERA5 over the same years, one trained object per model and variable. Settings come from `config.py` and `luts.py`:
  - 100 quantiles (`QDM_NQUANTILES`), grouped by day of year with a centred 31-day window (`QDM_WINDOW`);
  - additive adjustment for `tasmax`, `tasmin`, `hurs` and `hursmin`; multiplicative for `pr`, `dtr`, `sfcWind` and `snw`;
  - jitter under a small threshold for `pr`, `dtr` and `snw`, and frequency adaptation (`adapt_freq_thresh`) for `pr` and `snw`.
- **Adjustment** (`bias_adjust.py`): the trained object is applied to each model/scenario, using the windowed ranking described below.
  - Grid cells with no trained QDM (ERA5 is NaN but the GCM is not) stay NaN.
  - Other NaN produced by QDM is filled with the unadjusted value. This is the snow-specific case where `sim` is 0 and the historical quantiles are not.
  - Values are then clipped (NaN-preserving) to `config.SQUEEZE_LIMITS`: `tasmax` ≤ 333.15 K, `pr` in [0, 1650] mm d⁻¹, `hurs`/`hursmin` in [0, 100] %. `dtr` is clipped at its 2e-7 and 1 − 2e-7 quantiles (from a 10,000-bin histogram). The clip limits and the number of values clipped are stored in the output attributes.

### Windowed ranking patch (`qdm_window_patch.py`)

QDM adjusts a simulated value in two steps. It ranks the value within its group to get a quantile, then applies the adjustment factor trained for that quantile. Training groups each day of year with the ±15 days around it (31 days × 50 years of values). In xclim 0.47.0, however, `QuantileDeltaMapping.adjust` ranks each value against the **same calendar day only**: `main_only=True` is hard-coded in `xclim.sdba._adjustment.qdm_adjust`, and no argument of `adjust()` changes it. Training and adjustment therefore used different populations ([#125](https://github.com/ua-snap/cmip6-utils/issues/125)).

`qdm_window_patch.apply()` fixes this by replacing that one function at runtime with an otherwise identical copy that ranks over the trained object's window (`main_only=False`). Ranking and training therefore always use the same window. The installed xclim is not modified. `bias_adjust.py` applies the patch on every run; there is no option to turn it off.

- **Effect on outputs.** Means and medians barely change. The effect grows toward the tails of the distribution. The largest change is in extreme precipitation: the 1-in-1000-day value rose by about 0.55 mm d⁻¹ on average.
- **Version guard.** The patch refuses to run on any xclim other than 0.47.0 (pinned in `environment.yml`), or if the ranking line it replaces has changed. Upgrading xclim, or moving to xsdba (which offers this as `rank_window=True` from 0.7.0), requires reviewing the patch.
- **Cost.** Windowed ranking needs far more memory per task than exact-day ranking. This is why the adjustment uses small spatial chunks (`ADJUST_CHUNK_SIZE`) and the per-resolution Dask and Slurm settings in `config.py`.
- **Provenance.** Each output records `qdm_rank_window_days` and `qdm_train_window_days`, which are always equal, plus `xclim_version` and the `cmip6_utils_commit` used.

## Components

- `config.py`: file-name templates and every tunable setting: QDM parameters, adjustment chunk size, output layout, Dask cluster sizing, clip limits and Slurm defaults per resolution.
- `luts.py`: CMIP6-to-ERA5 variable names, adjustment kind, jitter and frequency-adaptation thresholds, and year ranges.
- `utils.py`, `slurm.py`: path validation and Slurm script helpers.
- `netcdf_to_zarr.py`, `run_cmip6_netcdf_to_zarr.py`, `run_era5_netcdf_to_zarr.py`: convert CMIP6/ERA5 NetCDF inputs to zarr.
- `train_qm.py`, `run_train_qm.py`: train a QDM per model/variable.
- `bias_adjust.py`, `run_bias_adjust.py`: apply a trained QDM to a model/scenario/variable.
- `qdm_window_patch.py`: the windowed-ranking patch described above.
- `check_adjusted_complete.py`: completeness check of adjusted stores.
  - Cheap mode reads metadata only. It checks that every chunk exists, dims/dtype/time match the input, and the provenance attributes are present with the ranking window equal to the training window.
  - Full mode also checks that the NaN mask equals the expected one (input NaN or untrained cell) and that values are within the clip limits.
  - `--hash` adds a hash of the decoded data, for run-to-run comparisons.
- `summarize_runs.py`: collect the `RUN_SUMMARY` line each `bias_adjust.py` job logs (timings, memory, settings) into one CSV.

Legacy, not part of the current pipeline:
- `squeeze_hurs.py`: clips `hurs`/`hursmin` to [0, 100] in separate `*_squeezed` copies. This is now done inside `bias_adjust.py`, so it is only needed for outputs made by older code.
- `generate_doy_summaries.py`: old day-of-year QC summaries; its imports no longer resolve. Use `downscaling/qc_report/` instead.
- `run_detrend_profiling.sh`: ad hoc comparison of detrending configs, used during method selection.

## Running

1. Convert inputs to zarr: `run_cmip6_netcdf_to_zarr.py`, `run_era5_netcdf_to_zarr.py`.
2. Train on historical data: `run_train_qm.py`.
3. Adjust the historical run and all scenarios: `run_bias_adjust.py`.
   - `--resolution` (`12km` by default; pass `4km` for 4 km runs) selects the Slurm time, CPUs and memory from `config.SLURM_BIAS_ADJUST`. 4 km runs need the `analysis` partition: they do not fit on 128 GB t2small nodes.
   - Each job infers its resolution from the grid and sizes its Dask cluster from `config.DASK_ADJUST`.
   - `--skip_complete` skips outputs that already pass the cheap completeness check.
   - `--dry_run` writes the Slurm scripts without submitting them.
4. Derive `tasmin` from adjusted `tasmax` and `dtr` if needed (`derived/run_cmip6_difference.py`).
5. QC:
   - `check_adjusted_complete.py --mode full` on the output directory;
   - QC PDFs with `downscaling/qc_report/` (see its README);
   - optionally `summarize_runs.py` on the job logs.

Each `run_*.py` script builds and submits Slurm jobs over a suite of models/scenarios/variables. See each script's docstring for a full example invocation.

## Outputs

`{var}_{model}_{scenario}_adjusted.zarr`:
- one variable, dims `(time, y, x)`, float32;
- chunks `(365, 100, 100)`, zstd compression;
- global attributes carry the source attributes plus provenance: QDM settings, clip limits and counts, xclim version, code commit, and input paths.

Each store is written to a `.writing` sibling, renamed into place, and read back before the job reports success. An existing store is replaced only after the new write has succeeded, so a failed job leaves no partial output and keeps any previous output in place.
