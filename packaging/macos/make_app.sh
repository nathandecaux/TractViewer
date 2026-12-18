#!/usr/bin/env bash
# Make TractViewer.app around the Rust executable.
#   packaging/macos/make_app.sh target/release/tractviewer dist/TractViewer.app 1.2.3
set -euo pipefail
BIN=$1; APP=$2; VERSION=$3
HERE=$(dirname "$(realpath "$0")")
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$APP/Contents/MacOS/TractViewer"
chmod +x "$APP/Contents/MacOS/TractViewer"

# icon: .icns from the 1024 px PNG
ICONSET=$(mktemp -d)/TractViewer.iconset
mkdir -p "$ICONSET"
for s in 16 32 128 256 512; do
  sips -z $s $s "$HERE/../icon.png" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
  sips -z $((2 * s)) $((2 * s)) "$HERE/../icon.png" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/TractViewer.icns"
rm -rf "$(dirname "$ICONSET")"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>TractViewer</string>
  <key>CFBundleIdentifier</key><string>io.github.nathandecaux.tractviewer</string>
  <key>CFBundleName</key><string>TractViewer</string>
  <key>CFBundleDisplayName</key><string>TractViewer</string>
  <key>CFBundleIconFile</key><string>TractViewer</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
</dict>
</plist>
PLIST
echo "$APP"
