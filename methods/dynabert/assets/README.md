# DynaBERT Assets

- `runs/all`: retained historical run root.
- `runs/ran_benchmarks/<task>/<backbone>`: adapter-specific retained runs.
- `performance/all`: retained artifact root.
- `performance/ran_benchmarks/<task>`: adapter-specific performance payloads.
- `logs`: local launch-script logs.
- `repositories/upstream`: retained upstream/source repository snapshot.

Weights, resolved configs, training history, and detailed logs usually live
inside the retained run directories.
