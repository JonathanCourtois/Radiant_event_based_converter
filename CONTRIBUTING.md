# Contributing

Thanks for your interest in Radiant EVB (event-based camera converter for RGB video)!

## Development setup

```bash
uv sync --locked              # deps + radiant_evb (editable) + dev tools (pytest, ruff, pre-commit)
uv run pre-commit install     # git hooks: ruff check --fix, ruff format, whitespace, large-file guard
```

With pip instead of uv: `pip install -e .[dev]` is not configured — prefer `uv`, or
`pip install -e .` + `pip install pytest ruff pre-commit`.

## Checks before pushing

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
uv run pre-commit run --all-files   # everything the git hooks would do
```

CI (GitHub Actions) runs the same checks on Python 3.12/3.13 × Ubuntu/Windows for every push/PR.

## Commit messages

Conventional commits: `type(scope): summary`, e.g. `fix(camera): ...`, `feat(cli): ...`,
`docs: ...`, `refactor: ...`, `test: ...`, `chore: ...`, `ci: ...`.

## Pull requests

- One logical change per PR, small diffs preferred.
- Lint + tests must pass (CI enforces it).
- Update `README.md` whenever you change the CLI or the public API.
- Do not commit videos or large binaries (`video_sources/`, `video_out/` are git-ignored;
  the pre-commit hook `check-added-large-files` blocks files > 5 MB).

## Code of conduct

See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
