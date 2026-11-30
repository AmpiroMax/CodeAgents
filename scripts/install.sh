#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICES_BIN_NAME="ca-services"
INSTALL_DIR="${CODEAGENTS_INSTALL_DIR:-$HOME/.local/bin}"

cd "$ROOT_DIR"

if [[ ! -d ".venv" ]]; then
  python3 -m venv .venv
fi

.venv/bin/python -m pip install -e .
cargo build --release --locked -p ca-services

mkdir -p "$INSTALL_DIR"
ln -sf "$ROOT_DIR/target/release/$SERVICES_BIN_NAME" "$INSTALL_DIR/$SERVICES_BIN_NAME"

cat <<EOF
Installed $SERVICES_BIN_NAME -> $INSTALL_DIR/$SERVICES_BIN_NAME

If '$SERVICES_BIN_NAME' is not found, add this to your shell config:

  export PATH="$INSTALL_DIR:\$PATH"

macOS: install the desktop launcher (Ollama + API + web chat in one app):

  scripts/install_app.sh

CLI service manager:

  $SERVICES_BIN_NAME start
  $SERVICES_BIN_NAME status

EOF
