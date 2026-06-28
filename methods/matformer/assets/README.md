# MatFormer Assets

- `runs/all`: retained historical run root.
- `runs/ran_benchmarks/<task>/<backbone>`: adapter-specific retained runs.
- `performance/all`: retained result root.
- `performance/ran_benchmarks/<task>`: adapter-specific performance payloads.
- `logs`: local queue-script logs.

Weights, resolved configs, training history, and detailed logs usually live
inside the retained run directories.
