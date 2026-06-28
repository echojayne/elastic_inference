# Final Performance Assets

This directory stores normalized final CSV payloads for paper-facing and
README-facing comparisons.

- `latest_results/data/four_method/`: final four-method Pareto and point CSVs.
- `latest_results/data/oai_online/`: final OAI online selection and latency CSVs.
- `latency/four_method_bs1_latency_measurements.csv`: raw BS=1 latency
  measurements used to populate the final four-method latency columns.

The retained historical run roots remain under each method's `assets/runs/`
tree and may be symlinks to `${RAN_BENCHMARK_ASSET_ROOT}`.
