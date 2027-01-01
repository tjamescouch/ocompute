#!/bin/bash
# Wrap ocompute.app in a compressed disk image.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
DIST="${1:-$ROOT/dist}"
if [[ "$DIST" != /* ]]; then
  DIST="$ROOT/$DIST"
fi
APP="$DIST/ocompute.app"
DMG="$DIST/ocompute.dmg"
STAGE="$DIST/dmg-stage"

test -d "$APP"
rm -rf "$STAGE" "$DMG"
mkdir -p "$STAGE"
cp -R "$APP" "$STAGE/ocompute.app"
ln -s /Applications "$STAGE/Applications"
hdiutil create -volname "ocompute" -srcfolder "$STAGE" -ov -format UDZO "$DMG"
rm -rf "$STAGE"
echo "built $DMG"
