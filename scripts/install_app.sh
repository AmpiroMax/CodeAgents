#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(CDPATH= cd -- "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
APP_NAME="CodeAgents"
INSTALL_DIR="${CODEAGENTS_APP_INSTALL_DIR:-/Applications}"
INSTALL_ROOT="${CODEAGENTS_APP_ROOT:-$ROOT_DIR}"
INSTALL_HELPER="$ROOT_DIR/scripts/macos/install_bundle.py"

cd "$ROOT_DIR"
APP_VERSION="$(./set_version --check)"

# The checkout's venv and GUI build output are shared by its installers.
# Keep the descriptor open so the lock outlives the Python helper.
mkdir -p "$ROOT_DIR/build"
exec 9>>"$ROOT_DIR/build/.app-install.lock"
python3 "$INSTALL_HELPER" lock 9

[[ "$INSTALL_DIR" = /* ]] || INSTALL_DIR="$ROOT_DIR/$INSTALL_DIR"
mkdir -p "$INSTALL_DIR"
INSTALL_DIR="$(CDPATH= cd -- "$INSTALL_DIR" && pwd -P)"
APP_BUNDLE="$INSTALL_DIR/$APP_NAME.app"
STAGE_DIR="$(mktemp -d "$INSTALL_DIR/.$APP_NAME.install.XXXXXXXX")"
trap 'rm -rf "$STAGE_DIR" || printf "Не удалось очистить временный каталог: %s\n" "$STAGE_DIR" >&2' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
STAGED_BUNDLE="$STAGE_DIR/$APP_NAME.app"
CONTENTS="$STAGED_BUNDLE/Contents"
RESOURCES="$CONTENTS/Resources"

if [[ ! -d ".venv" ]]; then
  python3 -m venv .venv
fi

.venv/bin/python -m pip install -e . >/dev/null
cargo build --release -p codeagents-terminal --bin ca-services

(
  cd "$ROOT_DIR/gui"
  npm install >/dev/null
  npm run build
)

mkdir -p "$CONTENTS/MacOS" "$RESOURCES/gui"

cp "$ROOT_DIR/target/release/ca-services" "$RESOURCES/ca-services"
cp -R "$ROOT_DIR/gui/dist/." "$RESOURCES/gui/"

swiftc \
  "$ROOT_DIR/scripts/macos/CodeAgentsApp.swift" \
  -o "$CONTENTS/MacOS/$APP_NAME" \
  -framework Cocoa \
  -framework WebKit

ICON_PNG="$STAGE_DIR/icon.png"
ICONSET_DIR="$STAGE_DIR/AppIcon.iconset"
ICNS_PATH="$RESOURCES/AppIcon.icns"

mkdir -p "$ICONSET_DIR"

swift "$ROOT_DIR/scripts/macos/make_icon.swift" "$ICON_PNG"

for spec in \
  "16,icon_16x16.png" \
  "32,icon_16x16@2x.png" \
  "32,icon_32x32.png" \
  "64,icon_32x32@2x.png" \
  "128,icon_128x128.png" \
  "256,icon_128x128@2x.png" \
  "256,icon_256x256.png" \
  "512,icon_256x256@2x.png" \
  "512,icon_512x512.png" \
  "1024,icon_512x512@2x.png"
do
  size="${spec%%,*}"
  name="${spec##*,}"
  sips -z "$size" "$size" "$ICON_PNG" --out "$ICONSET_DIR/$name" >/dev/null
done

iconutil -c icns "$ICONSET_DIR" -o "$ICNS_PATH"

INFO_PLIST="$CONTENTS/Info.plist"
cat > "$INFO_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>$APP_NAME</string>
  <key>CFBundleDisplayName</key>
  <string>$APP_NAME</string>
  <key>CFBundleIdentifier</key>
  <string>local.codeagents.app</string>
  <key>CFBundleVersion</key>
  <string>$APP_VERSION</string>
  <key>CFBundleShortVersionString</key>
  <string>$APP_VERSION</string>
  <key>CFBundleExecutable</key>
  <string>CodeAgents</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <!-- Pre-fill the prompt strings so the user understands why CodeAgents
       wants access. Without these macOS shows a generic "wants to access X"
       dialog and most users deny by reflex. -->
  <key>NSDocumentsFolderUsageDescription</key>
  <string>CodeAgents creates a working folder in Documents/CodeAgents when you send the first message in a new standalone chat.</string>
  <key>NSDownloadsFolderUsageDescription</key>
  <string>CodeAgents opens files from Downloads only when you attach them to a chat.</string>
  <key>NSDesktopFolderUsageDescription</key>
  <string>CodeAgents reads files from the Desktop only when you ask the agent to work there.</string>
  <key>NSAppleEventsUsageDescription</key>
  <string>CodeAgents needs Apple Events to start and stop its local services.</string>
  <key>NSLocalNetworkUsageDescription</key>
  <string>CodeAgents talks to its local API and Ollama on 127.0.0.1.</string>
  <key>NSMicrophoneUsageDescription</key>
  <string>CodeAgents records audio only when you press the microphone button, to send it to your local model.</string>
</dict>
</plist>
EOF
plutil -insert CodeAgentsRoot -string "$INSTALL_ROOT" "$INFO_PLIST"
plutil -lint "$INFO_PLIST" >/dev/null

for executable in "$CONTENTS/MacOS/$APP_NAME" "$RESOURCES/ca-services"; do
  if [[ ! -f "$executable" || ! -s "$executable" || ! -x "$executable" ]]; then
    printf 'Отсутствует или повреждён исполняемый файл: %s\n' "$executable" >&2
    exit 1
  fi
done
for resource in "$RESOURCES/gui/index.html" "$ICNS_PATH"; do
  if [[ ! -f "$resource" || ! -s "$resource" ]]; then
    printf 'Отсутствует или повреждён ресурс: %s\n' "$resource" >&2
    exit 1
  fi
done

# Serialize the signing decision and publication even across different checkouts.
# Keep the lock file in place so waiting installers always lock the same inode.
exec 8>>"$INSTALL_DIR/.$APP_NAME.publish.lock"
python3 "$INSTALL_HELPER" lock 8

signing_error() {
  printf 'CodeAgents signing: %s\n' "$*" >&2
  exit 1
}

installed_requirement=""
requirements=()
if [[ -L "$APP_BUNDLE" || ( -e "$APP_BUNDLE" && ! -d "$APP_BUNDLE" ) ]]; then
  signing_error "Expected an app bundle directory at $APP_BUNDLE"
fi
if [[ -d "$APP_BUNDLE" ]]; then
  signature="$(codesign --display --verbose=4 "$APP_BUNDLE" 2>&1)" ||
    signing_error "Cannot inspect the installed signature: $signature"
  if ! printf '%s\n' "$signature" | grep -qx 'Signature=adhoc'; then
    codesign --verify --deep --strict "$APP_BUNDLE" ||
      signing_error "The installed certificate-signed bundle failed verification."
    requirement_set="$STAGE_DIR/installed.requirements"
    codesign --display --requirements - "$APP_BUNDLE" >"$requirement_set" ||
      signing_error "Cannot read the installed designated requirement."
    installed_requirement="$(sed -n 's/^designated => //p' "$requirement_set")"
    [[ -n "$installed_requirement" && "$installed_requirement" != *$'\n'* ]] ||
      signing_error "Cannot extract a single installed designated requirement."
    if [[ "$installed_requirement" =~ ^identifier[[:space:]]+[^[:space:]]+$ ]]; then
      signing_error "The installed designated requirement is identifier-only."
    fi
    printf 'designated => %s\n' "$installed_requirement" >"$requirement_set"
    requirements=(--requirements "$requirement_set")
  fi
fi

# An explicit identity can be a certificate name or its SHA-1 fingerprint.
# Otherwise prefer Developer ID Application, then Apple Development, then other
# valid code-signing identities. Updates try each until the installed DR matches.
identities=()
if [[ -n "${CODEAGENTS_SIGN_IDENTITY:-}" ]]; then
  [[ "$CODEAGENTS_SIGN_IDENTITY" != "-" ]] ||
    signing_error "CODEAGENTS_SIGN_IDENTITY must name a certificate-backed identity."
  identities=("$CODEAGENTS_SIGN_IDENTITY")
else
  available="$(security find-identity -v -p codesigning)" ||
    signing_error "Cannot enumerate code-signing identities."
  while IFS= read -r identity; do
    identities+=("$identity")
  done < <(printf '%s\n' "$available" | awk '
    $1 ~ /^[0-9]+[)]$/ && length($2) == 40 && $2 ~ /^[[:xdigit:]]+$/ {
      rank = 3
      if ($3 == "\"Developer" && $4 == "ID" && $5 == "Application:") rank = 1
      if ($3 == "\"Apple" && $4 == "Development:") rank = 2
      hashes[rank, ++count[rank]] = $2
    }
    END {
      for (rank = 1; rank <= 3; rank++)
        for (i = 1; i <= count[rank]; i++) print hashes[rank, i]
    }')
fi

if [[ "${#identities[@]}" -eq 0 ]]; then
  [[ -z "$installed_requirement" ]] ||
    signing_error "The installed bundle requires certificate signing. Set CODEAGENTS_SIGN_IDENTITY to a compatible identity."
  printf 'Warning: No valid code-signing identity found. Signing ad hoc. macOS privacy permissions may need to be granted again after updates.\n' >&2
  identities=(-)
fi

xattr -dr com.apple.quarantine "$STAGED_BUNDLE" 2>/dev/null || true
signed=false
for identity in "${identities[@]}"; do
  if codesign --force --sign "$identity" "$RESOURCES/ca-services" &&
     codesign --force --sign "$identity" ${requirements[@]+"${requirements[@]}"} "$STAGED_BUNDLE" &&
     codesign --verify --all-architectures --deep --strict "$STAGED_BUNDLE" &&
     { [[ -z "$installed_requirement" ]] ||
       codesign --verify --all-architectures --strict --test-requirement "$installed_requirement" "$STAGED_BUNDLE"; }; then
    signed=true
    break
  fi
done
[[ "$signed" = true ]] ||
  signing_error "No selected identity produced a valid signature compatible with this installation."

touch "$STAGED_BUNDLE"
python3 "$INSTALL_HELPER" publish "$STAGED_BUNDLE" "$APP_BUNDLE"

cat <<EOF
Установлено: $APP_BUNDLE

Запуск:
  - Spotlight: «CodeAgents»
  - Finder → Программы → CodeAgents
  - Терминал: open -a CodeAgents

Приложение само поднимает Ollama и HTTP API; чат открывается на http://127.0.0.1:8765/ui/.
Новый самостоятельный чат создаёт папку в ~/Documents/CodeAgents при первой отправке.
Чаты проекта используют его папку. Рабочую папку сервиса можно сменить через меню
Services → «Pin workspace folder…».
Закрытие окна останавливает сервисы.
EOF
