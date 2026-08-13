#!/bin/bash
#
# Build Audio2Text.app — a macOS bundle that launches this checkout.
#
# The bundle is a thin wrapper: it holds an icon, an Info.plist and a compiled
# menu bar app that runs desktop/launcher.py out of ./venv. Nothing else is
# copied in, so the app stays under a megabyte and always runs the current code.
# It is tied to this machine — moving the project directory means rebuilding.
#
# The executable has to be a real binary rather than the shell script this used
# to be. macOS will not draw a status item for a process whose image is Apple's
# Python.app while LaunchServices registered Audio2Text.app, so a script that
# hands off to venv/bin/python produced an app with no menu bar icon at all and
# no error to say why. See "The status item the system will not draw" in
# CLAUDE.md.
#
# Usage:
#   ./desktop/build_app.sh              # build into ./dist
#   ./desktop/build_app.sh --install    # also copy into ~/Applications

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$HERE")"
DIST="$PROJECT_DIR/dist"
APP="$DIST/Audio2Text.app"
VENV_PYTHON="$PROJECT_DIR/venv/bin/python"

if [ ! -x "$VENV_PYTHON" ]; then
    echo "No virtualenv at $VENV_PYTHON — run ./setup.sh first." >&2
    exit 1
fi

if ! "$VENV_PYTHON" -c "import webview" 2>/dev/null; then
    echo "Installing pywebview..."
    "$VENV_PYTHON" -m pip install --quiet pywebview
fi

if ! command -v swiftc &> /dev/null; then
    echo "swiftc not found, and the menu bar item cannot be built without it." >&2
    echo "  xcode-select --install" >&2
    echo "Everything works from ./start.sh meanwhile; only the app bundle needs this." >&2
    exit 1
fi

# The executable is a Mach-O binary now, so LaunchServices can read its
# architecture and will not fall back to Rosetta the way it could with a script.
# The pin stays because the venv's wheels are single-architecture, and being
# started under Rosetta kills the first `import pydantic_core` in the child.
HOST_ARCH="$(uname -m)"

if [ "$HOST_ARCH" = "arm64" ]; then
    ARCH_PLIST="    <key>LSArchitecturePriority</key>
    <array><string>arm64</string></array>"
else
    ARCH_PLIST=""
fi

echo "Rendering icon..."
"$VENV_PYTHON" "$HERE/make_icon.py" "$HERE/Audio2Text.icns" > /dev/null

echo "Assembling bundle..."
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

cp "$HERE/Audio2Text.icns" "$APP/Contents/Resources/Audio2Text.icns"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>                  <string>Audio2Text</string>
    <key>CFBundleDisplayName</key>           <string>Audio2Text</string>
    <key>CFBundleIdentifier</key>            <string>com.climbfactory.audio2text</string>
    <key>CFBundleExecutable</key>            <string>Audio2Text</string>
    <key>CFBundleIconFile</key>              <string>Audio2Text</string>
    <key>CFBundlePackageType</key>           <string>APPL</string>
    <key>CFBundleShortVersionString</key>    <string>1.0</string>
    <key>CFBundleVersion</key>               <string>1</string>
    <key>LSMinimumSystemVersion</key>        <string>13.0</string>
    <key>LSApplicationCategoryType</key>     <string>public.app-category.productivity</string>
    <key>NSHighResolutionCapable</key>       <true/>
    <!-- Lives in the menu bar, not the Dock: automatic capture has to keep
         running after the window is closed, which is the whole point of it. -->
    <key>LSUIElement</key>                   <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>Audio2Text ghi lại tiếng của bạn trong cuộc họp để tạo biên bản.</string>
    <key>NSAudioCaptureUsageDescription</key>
    <string>Audio2Text ghi lại tiếng của những người khác trong cuộc họp để tạo biên bản.</string>
    <!-- The bundle wraps a checkout rather than containing one, and the menu bar
         binary has no other way to find it. -->
    <key>A2TProjectDirectory</key>            <string>$PROJECT_DIR</string>
$ARCH_PLIST
</dict>
</plist>
PLIST

echo "Building the menu bar app..."
swiftc -O "$HERE/menubar/a2t-menubar.swift" -o "$APP/Contents/MacOS/Audio2Text"

# Ad-hoc signature. Unsigned bundles get quarantined the first time they run;
# this is enough for a locally built app and needs no developer account.
codesign --force --deep --sign - "$APP" 2>/dev/null || \
    echo "  (codesign unavailable — you may need to right-click > Open once)"

# Refresh the icon cache, otherwise Finder keeps showing the generic icon.
touch "$APP"

echo "Built $APP"

if [ "${1:-}" = "--install" ]; then
    mkdir -p "$HOME/Applications"
    rm -rf "$HOME/Applications/Audio2Text.app"
    cp -R "$APP" "$HOME/Applications/Audio2Text.app"
    echo "Installed to ~/Applications/Audio2Text.app"
fi
