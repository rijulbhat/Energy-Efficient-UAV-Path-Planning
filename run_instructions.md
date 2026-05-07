# Run Instructions

## Environment Setup

Use Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If running from the original project workspace, the existing `.venv` can also be used.

## Entry Points

Main single-case run:

```bash
cd src
python main.py --case-id urban_wind_small_layout003_dir000_v06_medium
```

Benchmark run over the packaged subset:

```bash
cd src
python benchmark_dataset.py --split test --layout-id layout003 --direction-deg 0 --limit 3
```

## Expected Outputs

The code writes outputs to:

```text
../4_Data_Results/outputs/
```

Expected files include:

- `latest_results.json`
- `dataset_benchmark/summary.json`
- `dataset_benchmark/per_case.csv`
- numeric JSON/CSV benchmark outputs

## Notes

The packaged `config.py` points to `4_Data_Results/input_data/` so the submitted folder runs without copying the dataset elsewhere. Final figures used in the report and presentation are already included in `4_Data_Results/figures/`.
