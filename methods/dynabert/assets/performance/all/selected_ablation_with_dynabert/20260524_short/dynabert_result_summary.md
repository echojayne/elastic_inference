# DynaBERT Baseline Summary

Run tag: `20260524_short`

Output directory: `${RAN_BENCHMARK_ASSET_ROOT}/baselines/dynabert/artifacts/selected_ablation_with_dynabert/20260524_short`

The plots use the selected-ablation cost grid from `${EXPERIMENT_ROOT}/selected_ablation_clean_plots_20260517` and append DynaBERT baseline points before recomputing Pareto fronts.

| Benchmark | Eval rows | Metric | Full subnet | Best DynaBERT point |
| --- | ---: | --- | --- | --- |
| AdaFortiTran | 20 | mse_db lower is better | -26.6608 at 0.9657 ms, 0.04387 G MACs | -26.6974, `w1_d0.5`, 0.6341 ms, 0.02193 G MACs |
| A-MMSE | 15 | mse_db lower is better | -27.4835 at 0.7298 ms, 0.01135 G MACs | -27.7193, `w0.5_d1`, 0.8121 ms, 0.005673 G MACs |
| iTransformer | 15 | MAE lower is better | 0.205059 at 0.4949 ms, 0.03775 G MACs | 0.205059, `w1_d1`, 0.4949 ms, 0.03775 G MACs |
| WiFo small temporal | 9 | NMSE lower is better | 0.231775 at 2.615 ms, 0.3303 G MACs | 0.231775, `w1_d1`, 2.615 ms, 0.3303 G MACs |
| WiFo small fre | 9 | NMSE lower is better | 0.222599 at 2.615 ms, 0.3303 G MACs | 0.222599, `w1_d1`, 2.615 ms, 0.3303 G MACs |
| WiFo base temporal | 9 | NMSE lower is better | 0.215365 at 3.555 ms, 1.265 G MACs | 0.215365, `w1_d1`, 3.555 ms, 1.265 G MACs |
| WiFo base fre | 9 | NMSE lower is better | 0.213926 at 3.556 ms, 1.265 G MACs | 0.213926, `w1_d1`, 3.556 ms, 1.265 G MACs |

Combined Pareto CSV DynaBERT rows:

| Plot family | DynaBERT eval rows | DynaBERT Pareto rows |
| --- | ---: | ---: |
| AdaFortiTran | 20 | 11 |
| A-MMSE | 15 | 12 |
| iTransformer | 15 | 10 |
| WiFo | 36 | 35 |

