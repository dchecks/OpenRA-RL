#!/bin/sh
set -e

REPO="$(cd "$(dirname "$0")/.." && pwd)"
APP="/Applications/OpenRA-RL.app"
DOTNET="$HOME/.dotnet/dotnet"
ICONSET="$(mktemp -d)/ra.iconset"

echo "Installing $APP for $REPO"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$ICONSET"

cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleName</key>
	<string>OpenRA-RL</string>
	<key>CFBundleIdentifier</key>
	<string>net.openra.rl</string>
	<key>CFBundleExecutable</key>
	<string>launch</string>
	<key>CFBundleIconFile</key>
	<string>ra.icns</string>
	<key>CFBundlePackageType</key>
	<string>APPL</string>
	<key>NSHighResolutionCapable</key>
	<true/>
</dict>
</plist>
EOF

cat > "$APP/Contents/MacOS/launch" <<EOF
#!/bin/sh
cd "$REPO/OpenRA"
"$REPO/.venv/bin/openra-rl" sync-bots --engine-dir "$REPO/OpenRA"
exec "$DOTNET" "$REPO/OpenRA/bin/OpenRA.dll" Engine.EngineDir="$REPO/OpenRA" Engine.LaunchPath="$APP/Contents/MacOS/launch" Game.Mod=ra
EOF
chmod +x "$APP/Contents/MacOS/launch"

SOURCE="$REPO/OpenRA/packaging/artwork/ra_1024x1024.png"
for size in 16 32 128 256 512; do
	sips -z $size $size "$SOURCE" --out "$ICONSET/icon_${size}x${size}.png" > /dev/null
	sips -z $((size * 2)) $((size * 2)) "$SOURCE" --out "$ICONSET/icon_${size}x${size}@2x.png" > /dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/ra.icns"

echo "Installed $APP"
