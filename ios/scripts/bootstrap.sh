#!/usr/bin/env bash
# Generates Buddy.xcodeproj with XcodeGen (brew install xcodegen).
set -euo pipefail
cd "$(dirname "$0")/.."
command -v xcodegen >/dev/null || { echo "Install XcodeGen first: brew install xcodegen" >&2; exit 1; }
[[ -f Config/Local.xcconfig ]] || printf '// Your values (not committed)\n// BUDDY_BUNDLE_PREFIX = com.yourname\n// DEVELOPMENT_TEAM = ABCDE12345\n// BUDDY_REPORT_EMAIL = support@example.com\n' > Config/Local.xcconfig
xcodegen generate
echo "Open Buddy.xcodeproj"
