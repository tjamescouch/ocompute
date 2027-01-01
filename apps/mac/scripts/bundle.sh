#!/bin/bash
# Assemble an unsigned ocompute.app from a SwiftPM release build.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
MAC="$ROOT/apps/mac"
DIST="${1:-$ROOT/dist}"
if [[ "$DIST" != /* ]]; then
  DIST="$ROOT/$DIST"
fi
CONFIG="${CONFIGURATION:-release}"

cd "$MAC"
swift build -c "$CONFIG" --product ocompute

BIN="$(swift build -c "$CONFIG" --show-bin-path | tail -n 1)/ocompute"
APP="$DIST/ocompute.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/site" "$APP/Contents/Resources/Jobs"

cp "$BIN" "$APP/Contents/MacOS/ocompute"
chmod +x "$APP/Contents/MacOS/ocompute"
cp "$MAC/Resources/Info.plist" "$APP/Contents/Info.plist"
cp -R "$ROOT/src/ocompute" "$APP/Contents/Resources/site/ocompute"
# The Mac app is native. The coordinator does not serve the dashboard pages.
rm -rf "$APP/Contents/Resources/site/ocompute/web"
cp "$MAC/Jobs/"*.ocjob "$APP/Contents/Resources/Jobs/"

# Drop caches so the bundle stays a source tree the system Python can import.
find "$APP/Contents/Resources/site" -name '__pycache__' -type d -prune -exec rm -rf {} +
find "$APP/Contents/Resources/site" -name '*.pyc' -delete

echo "built $APP"
