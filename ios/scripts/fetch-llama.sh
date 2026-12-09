#!/usr/bin/env bash
# Downloads llama.cpp's prebuilt Apple XCFramework (module "llama") into ios/Vendor.
# Release assets are named llama-<tag>-xcframework.zip (see .github/workflows/release.yml upstream).
#   LLAMA_TAG=b13119 ./scripts/fetch-llama.sh        # pick a release tag
#   LLAMA_SHA256=<sha> ./scripts/fetch-llama.sh      # check the download
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${LLAMA_TAG:-b13119}"
URL="https://github.com/ggml-org/llama.cpp/releases/download/${TAG}/llama-${TAG}-xcframework.zip"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
echo "Downloading $URL"
curl -fL --retry 3 -o "$TMP/llama.zip" "$URL"
if [[ -n "${LLAMA_SHA256:-}" ]]; then
  echo "${LLAMA_SHA256}  $TMP/llama.zip" | shasum -a 256 -c -
else
  echo "SHA-256: $(shasum -a 256 "$TMP/llama.zip" | cut -d' ' -f1) (set LLAMA_SHA256 to check it)"
fi
unzip -q "$TMP/llama.zip" -d "$TMP/x"
FW="$(find "$TMP/x" -maxdepth 3 -type d -name 'llama.xcframework' | head -1)"
[[ -n "$FW" ]] || { echo "llama.xcframework not found in the zip" >&2; exit 1; }
mkdir -p Vendor
rm -rf Vendor/llama.xcframework
cp -R "$FW" Vendor/llama.xcframework
echo "$TAG" > Vendor/llama.tag
echo "Done: Vendor/llama.xcframework ($TAG). Generate with: BUDDY_WITH_LLAMA=YES ./scripts/bootstrap.sh"
