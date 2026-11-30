#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== CodeAgents full rebuild ==="
echo ""

# The installer publishes the signed app bundle atomically. The running app
# adopts the new build when it next opens.
bash "$ROOT_DIR/scripts/install_app.sh"
install_dir="${CODEAGENTS_INSTALL_DIR:-$HOME/.local/bin}"
mkdir -p "$install_dir"
ln -sf "$ROOT_DIR/target/release/ca-services" "$install_dir/ca-services"
