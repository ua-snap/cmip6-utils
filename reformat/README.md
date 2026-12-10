# Reformat

Reformats downscaled CMIP6 outputs (zarr) for public data release:

1. Transposes dimensions to the order `time, y, x, ensemble`
2. Adds an `ensemble` dimension (`<model>_<variant>_<scenario>`). Model and scenario come from the file name (`<variable>_<model>_<scenario>_...zarr`), and the variant from `prod_variant_lu` in `transfers/config.py`. A model missing from that lookup gets the variant `unknown`, with a warning.
3. Strips dataset attributes down to `contact`, `creation_date`, and `history`

## Components

- `reformat_for_data_release.py` / `.ipynb` — the reformatting step
- `zarr_qc.ipynb` — checks reformatted zarr stores before release; modeled on the [USGS GeoDataPortal Zarr QC tutorial](https://code.usgs.gov/wma/nhgf/geo-data-portal/gdp_data_processing/-/blob/main/workflows/zarr-data-review/tutorial.ipynb). It checks that each store opens and has the files a valid store needs (`.zattrs`, `.zgroup`, `.zmetadata`, a directory per variable/dimension), that `time` decodes to dates, and that the stores combine with `xarray.open_mfdataset`.

## Running

Run from inside `reformat/` (the script imports `transfers/config.py` via the parent directory):

```sh
cd reformat
python reformat_for_data_release.py <input_dir> <output_dir>
```

Every `*.zarr` store under `<input_dir>` (searched recursively) is written to `<output_dir>` under the same name, overwriting any existing store there.

Then run `zarr_qc.ipynb` against `<output_dir>` before release: the directory is set in the notebook's setup cell, so edit it there.
