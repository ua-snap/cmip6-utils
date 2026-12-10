# CMIP6 Transfers

Mirrors raw [CMIP6](https://www.wcrp-climate.org/wgcm-cmip) model output from LLNL's [ESGF](https://esgf.llnl.gov/) node to SNAP's Arctic Climate Data Node (ACDN) via [Globus](https://www.globus.org/), preserving the ESGF directory structure:

```
<activity>/<institution>/<model>/<scenario>/<variant>/<table_id>/<variable>/<grid type>/<version>/
```

under `/beegfs/CMIP6/arctic-cmip6/CMIP6/` on Chinook (the "UAF Arctic CMIP6" Globus collection). Source data on the LLNL node is under `/css03_data/CMIP6/`, or `/user_pub_work/CMIP6/` for E3SM ScenarioMIP. Requires accounts on both Chinook and Globus.

**Note:** parts of this pipeline (the LLNL ESGF holdings audit) will likely need rework when ESGF-NG (the ESGF next-generation architecture) launches in late 2026.

## Target dataset

The models/scenarios/variables/tables to mirror are configured in `config.py`, based on collaborator input and subject to change. A single production variant per model is transferred (`prod_variant_lu`), on the grid(s) chosen per model (`prod_grid_lu`; some models use two grids). Part of the pipeline audits current ESGF holdings to find the variant with the best coverage across the requested combinations, so the transferred data is a subset of what's requested: not everything requested exists in ESGF. Exceptions to the single-variant rule: `sftlf`/`sftof` fall back to another variant/grid when the production one lacks them, and `config.add_to_manifest` adds a few hardcoded files.

## Components

- `config.py` — requested combinations, the chosen production variants/grids, Globus endpoint IDs and path prefixes, output file name templates, and `CLIENT_ID` (read from the environment)
- `esgf_holdings.py` / `esgf_holdings_e3sm.py` — audit ESGF holdings against `config.py`, writing `llnl_esgf_holdings*.csv` (`esgf_holdings.py --wrf` audits the non-standard subdaily variables used for WRF; there is no WRF option for E3SM)
- `select_variants.ipynb` / `select_grids.ipynb` — explore per-model variant and grid coverage to choose `prod_variant_lu` / `prod_grid_lu` (copied into `config.py` by hand)
- `generate_manifest.py` — build the manifest of files to transfer (`llnl_manifest*.csv`); the non-WRF manifest reads both the standard and E3SM audit CSVs
- `generate_batch_files.py` — split the manifest into `<source> <destination>` batch files in `batch_files/`
- `batch_transfer.py` — submit one Globus transfer task per batch file
- `transfer.py` — older transfer script using the Globus CLI instead of the SDK, for ad hoc subsets (`-v/--varname`, `-f/--table_id`, `-d/--dry-run`)
- `quick_ls.py --node llnl --path <path>` — run `ls` on a path on the ESGF node's Globus collection (not the ACDN)
- `remove_old_versions.py --cmip6_dir /beegfs/CMIP6/arctic-cmip6/CMIP6` — on the mounted ACDN, delete older `vYYYYMMDD` copies of files that exist in several versions, then empty directories (asks for confirmation)
- `holdings_summary.ipynb` / `holdings_summary_wrf.ipynb` — summary tables from the audit results
- `tests/test_mirror.py` + `tests.slurm` — intended to check that every file in `llnl_manifest.csv` (non-WRF) exists on the ACDN and opens with `xarray`. **Currently broken:** it reads a `frequency` column the manifest doesn't have (the manifest has `table_id`), and it never collects the results of its worker pool, so failures would not reach pytest.
- `utils.py` — shared Globus login helpers
- `conda_init.sh` — initializes conda in Slurm jobs, which don't read `.bashrc` (assumes `~/miniconda3`)

The audit and manifest CSVs and `batch_files/` are committed to the repo.

## Running

Run all commands from the `transfers/` directory: the CSVs, `batch_files/` and the tests use paths relative to it.

1. Set `CLIENT_ID` (see Globus setup below).
2. Audit holdings (`tee` keeps a record; the audit prints empty folders and HTTP errors):
   ```sh
   python esgf_holdings.py --node llnl --ncpus 24 | tee esgf_holdings_output.txt
   python esgf_holdings_e3sm.py --node llnl --ncpus 24 | tee esgf_holdings_e3sm_output.txt
   ```
3. If needed, use `select_variants.ipynb` / `select_grids.ipynb` to update `prod_variant_lu` / `prod_grid_lu` in `config.py`.
4. Build the manifest: `python generate_manifest.py --node llnl`
5. Build batch files: `python generate_batch_files.py`
6. Run the transfer: `python batch_transfer.py --node llnl` (submits every `batch_files/*llnl*.txt`, including WRF batch files)

For the WRF subdaily variables, also run `python esgf_holdings.py --node llnl --ncpus 24 --wrf`, `python generate_manifest.py --node llnl --wrf` and `python generate_batch_files.py --wrf`. The WRF manifest covers only MPI-ESM1-2-HR and MIROC6.

Each SDK script (`esgf_holdings*.py`, `batch_transfer.py`, `quick_ls.py`) starts an interactive Globus login every time it runs: open the printed URL and paste the code back. If the ACDN collection needs consent, you'll be asked to log in a second time. These scripts therefore can't run as batch jobs.

## Globus setup

```sh
export CLIENT_ID=a316babe-5447-43b0-a82e-4fc86c91b71a
```

`CLIENT_ID` is needed by all SDK scripts and should be the same for all users. If you hit client errors, create your own app per the [Globus SDK tutorial](https://globus-sdk-python.readthedocs.io/en/stable/tutorial.html) and use its client ID instead.

`transfer.py` uses the Globus CLI instead, so run `globus login` first if you use it; the CLI may ask you to run `globus session consent ...`.
