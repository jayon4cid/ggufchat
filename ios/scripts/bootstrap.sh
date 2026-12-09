#!/usr/bin/env bash
# Generates Buddy.xcodeproj with XcodeGen (brew install xcodegen).
#   ./scripts/bootstrap.sh                     # without on-device models
#   BUDDY_WITH_LLAMA=YES ./scripts/bootstrap.sh  # with llama.cpp (run fetch-llama.sh first)
set -euo pipefail
cd "$(dirname "$0")/.."
command -v xcodegen >/dev/null || { echo "Install XcodeGen first: brew install xcodegen" >&2; exit 1; }
export BUDDY_WITH_LLAMA="${BUDDY_WITH_LLAMA:-NO}"
if [[ "$BUDDY_WITH_LLAMA" == "YES" && ! -d Vendor/llama.xcframework ]]; then
  echo "Vendor/llama.xcframework is missing: run ./scripts/fetch-llama.sh" >&2; exit 1
fi
[[ -f Config/Local.xcconfig ]] || printf '// Your values (not committed)\n// BUDDY_BUNDLE_PREFIX = com.yourname\n// DEVELOPMENT_TEAM = ABCDE12345\n// BUDDY_REPORT_EMAIL = support@example.com\n' > Config/Local.xcconfig
xcodegen generate
echo "Open Buddy.xcodeproj"
