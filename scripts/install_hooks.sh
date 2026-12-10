#!/usr/bin/env bash
# Install a git pre-commit hook: fast lint + format check (no tests).
set -euo pipefail
root="$(git rev-parse --show-toplevel)"
hook="$root/.git/hooks/pre-commit"
cat > "$hook" <<'HOOK'
#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
uv run ruff check src tests benchmarks scripts
uv run ruff format --check src tests benchmarks scripts
HOOK
chmod +x "$hook"
echo "installed $hook"
