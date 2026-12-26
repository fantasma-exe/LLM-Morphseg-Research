# Coding standards

These standards apply to new or modified Python code in `src/morphseg/` and `analyzers/`; the language rule also applies to project documentation. Keep the code understandable to a reader who has not seen the task discussion.

- Make data flow explicit. Use names that describe the domain concept or transformation, and split a function when that makes its behavior easier to follow.
- Document non-obvious assumptions that affect research results, especially segmentation format, tag semantics, Unicode handling, and metric definitions. Explain why an assumption matters rather than restating the code.
- Write new or edited comments, docstrings, and project documentation in English. Do not translate unrelated existing text solely for consistency.
- Keep experiment choices in Hydra configuration and run scripts where they belong. Avoid hidden hard-coded settings in the pipeline that could change an experiment's meaning.
- Keep changes focused. Follow nearby conventions and avoid abstractions for hypothetical future use or unrelated cleanup.
- Treat `analyzers/` as a collection of task-specific scripts. Make each script's inputs, outputs, and assumptions clear; do not force a shared architecture on unrelated analyses.
