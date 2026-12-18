#!/usr/bin/env bash
# Build the Android APK (arm64) of TractViewer, without Gradle: NativeActivity + Rust library.
#   crates/android/build_apk.sh OUT.apk [VERSION]
#
# Needs: ANDROID_HOME (SDK with build-tools and a platform), an NDK (ANDROID_NDK_HOME, or
# ANDROID_NDK_LATEST_HOME as on GitHub runners, or the newest in $ANDROID_HOME/ndk), and the
# Rust target aarch64-linux-android.
# Signing: ANDROID_KEYSTORE (+ ANDROID_KEYSTORE_PASSWORD, ANDROID_KEY_ALIAS) when set, otherwise
# the debug key ~/.android/debug.keystore (created if missing; new on each CI run, so installs
# from different CI runs need a reinstall).
set -euo pipefail
OUT=$(realpath -m "${1:?usage: build_apk.sh OUT.apk [VERSION]}")
HERE=$(dirname "$(realpath "$0")")
ROOT=$(realpath "$HERE/../..")
VERSION=${2:-$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/Cargo.toml" | head -1)}
MIN_SDK=24
TARGET=aarch64-linux-android

: "${ANDROID_HOME:=${ANDROID_SDK_ROOT:-}}"
[[ -n "$ANDROID_HOME" && -d "$ANDROID_HOME" ]] || { echo "ANDROID_HOME is not set" >&2; exit 1; }
NDK=${ANDROID_NDK_HOME:-${ANDROID_NDK_LATEST_HOME:-$(ls -d "$ANDROID_HOME"/ndk/* 2>/dev/null | sort -V | tail -1)}}
[[ -d "$NDK" ]] || { echo "Android NDK not found (set ANDROID_NDK_HOME)" >&2; exit 1; }
BT=$(ls -d "$ANDROID_HOME"/build-tools/* | sort -V | tail -1)
PLATFORM=$(ls -d "$ANDROID_HOME"/platforms/android-* | sort -V | tail -1)
# Target 34: on 35+ Android draws the app under the system bars (edge-to-edge), and a
# NativeActivity then has no simple way to know their size.
TARGET_SDK=${TARGET_SDK:-34}
HOST_TAG=$(ls "$NDK/toolchains/llvm/prebuilt" | head -1)
TOOLS="$NDK/toolchains/llvm/prebuilt/$HOST_TAG/bin"
echo "SDK $ANDROID_HOME, NDK $NDK, build-tools $(basename "$BT"), platform $TARGET_SDK, version $VERSION"

# --- Rust library ---------------------------------------------------------------------------
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$TOOLS/${TARGET}${MIN_SDK}-clang"
export CC_aarch64_linux_android="$TOOLS/${TARGET}${MIN_SDK}-clang"
export AR_aarch64_linux_android="$TOOLS/llvm-ar"
# 16 KB pages (Android 15+ devices)
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384"
(cd "$ROOT" && cargo build --release -p tractviewer-android --target "$TARGET")
LIB="$ROOT/target/$TARGET/release/libtractviewer_android.so"

# --- APK ------------------------------------------------------------------------------------
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/res/mipmap" "$WORK/apk/lib/arm64-v8a"
cp "$ROOT/packaging/icon.png" "$WORK/res/mipmap/ic_launcher.png"
"$BT/aapt2" compile --dir "$WORK/res" -o "$WORK/res.zip"
IFS=. read -r MAJ MIN PAT <<< "${VERSION%%-*}"
CODE=$(( MAJ * 10000 + MIN * 100 + PAT ))
"$BT/aapt2" link -o "$WORK/unsigned.apk" -I "$PLATFORM/android.jar" \
  --manifest "$HERE/AndroidManifest.xml" "$WORK/res.zip" \
  --min-sdk-version "$MIN_SDK" --target-sdk-version "$TARGET_SDK" \
  --version-code "$CODE" --version-name "$VERSION"
cp "$LIB" "$WORK/apk/lib/arm64-v8a/"
(cd "$WORK/apk" && zip -q -r "$WORK/unsigned.apk" lib)
"$BT/zipalign" -f 4 "$WORK/unsigned.apk" "$WORK/aligned.apk"

if [[ -n "${ANDROID_KEYSTORE:-}" ]]; then
  KS=$ANDROID_KEYSTORE; PASS=${ANDROID_KEYSTORE_PASSWORD:?}; ALIAS=${ANDROID_KEY_ALIAS:-tractviewer}
else
  # the usual Android debug key, kept between builds so that installs can be updated
  KS="$HOME/.android/debug.keystore"; PASS=android; ALIAS=androiddebugkey
  echo "No ANDROID_KEYSTORE: signing with the debug key $KS" >&2
  if [[ ! -f "$KS" ]]; then
    mkdir -p "$(dirname "$KS")"
    keytool -genkeypair -keystore "$KS" -storepass "$PASS" -keypass "$PASS" -alias "$ALIAS" \
      -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Android Debug,O=Android,C=US" >/dev/null 2>&1
  fi
fi
mkdir -p "$(dirname "$OUT")"
"$BT/apksigner" sign --ks "$KS" --ks-pass "pass:$PASS" --ks-key-alias "$ALIAS" --out "$OUT" "$WORK/aligned.apk"
"$BT/apksigner" verify "$OUT"
echo "$OUT"
