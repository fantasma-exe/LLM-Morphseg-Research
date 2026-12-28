# Agent instructions

The project layout, directory roles, and data flow are documented in [`docs/architecture.md`](docs/architecture.md). Read the relevant section when working with code, configuration, or results, and verify it against the current implementation.

The research trajectory, confirmed results, and evidence gaps are summarized in [`docs/research/overview.md`](docs/research/overview.md). Read it when planning experiments or interpreting results.

## Environments and execution

- Regular experiments run on the cluster. The owner edits locally, synchronizes the project, runs shell scripts on the cluster, and pulls results back for local analysis.
- The local exception is `scripts/run/smoke.sh`, an integration test of the pipeline using a small model, a small dataset under `data/smoke/`, and a CPU Trainer. The owner runs it manually; do not run it unless asked.
- `scripts/`, `tools/`, `outputs/`, `cluster_results/`, and `data/` are intentionally excluded from Git. Know their roles, but check what is available in the current environment. Full datasets and model weights are available on the cluster; the local checkout has smoke data but no `model/` directory.
- For a particular run, inspect its shell script, Hydra overrides, and the effective configuration saved under `.hydra/`. Defaults in `src/morphseg/configs/` alone do not describe an experiment.

## Working on changes

- When editing Python code, follow [`CODING_STANDARDS.md`](CODING_STANDARDS.md).
- `README.md` covers setup; `pyproject.toml` declares the `do-train` and `run-test` entry points. Do not start regular training, cluster jobs, or synchronization solely to check documentation.
- Match verification to the task and available environment. Report only checks actually run; do not assume a smoke or cluster run passed.
- Update `docs/architecture.md` when a durable component boundary or data flow changes. Document hypotheses, parameters, and results of individual experiments separately.
