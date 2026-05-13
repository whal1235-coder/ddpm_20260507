Always ask if there exist any unclear things to decide.
Use `uv sync`; run scripts with `PYTHONPATH=src uv run python ...`.
Use `pypdf` when reading PDF files.

You implement the code implementations, scripts and give user commands.

Mistakes to avoid:
- When analyzing Gaussian Quantile preprocessing, distinguish valid observed zeros from missing-value zeros. Do not call it a missing-value transform bug unless mask-aware plain vs transformed values confirm that.
