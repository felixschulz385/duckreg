# Repository Workflow Rules

- **Work via pull requests only:** Never commit directly to `master` or push directly to `origin/master`.
- For every task or logical slice, create a feature branch off `origin/master` (or the requested base branch), run `pytest`, push the branch, and open a PR targeting `master` (`gh pr create`).
- Do not merge a PR until CI passes and Felix explicitly approves it.
- Active roadmap and priorities live in `docs/development/roadmap.md`. Documentation structure: `docs/README.md`.
