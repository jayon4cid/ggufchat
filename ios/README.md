# Buddy for iOS

An iPhone port of the Buddy Android agent app (`app.buddy.assistant`). It does as much of what the APK does as Apple's App Store rules allow. [PORTING.md](PORTING.md) maps every Android feature to what it became here, and explains why.

## Layout

| Path | What it is |
|---|---|
| `BuddyCore/` | Swift package, platform-independent: providers (Anthropic, OpenAI-style), agent loop, approval policy, smart reviewer, MCP client, Claude Code / Codex stream parsers, schedules, message rules, routines, skills, GGUF reader and limits, backup/restore, Markdown, search. **Builds and tests on Linux and macOS.** |
| `App/Sources/` | The iOS app (SwiftUI): model, engines (services, llama.cpp, SSH), tools, system integration (notifications, Live Activities, background, voice, App Intents), views. |
| `Shared/` | Code for the app and its extensions (App Group, Live Activity attributes, intents). |
| `Widgets/` | Widget extension: Live Activity / Dynamic Island with Stop, Control Center “Talk to Buddy”. |
| `ShareExtension/` | “Share to Buddy” from any app. |
| `project.yml` | XcodeGen spec (the `.xcodeproj` is generated, not committed). |
| `scripts/` | `bootstrap.sh` (generate the project), `fetch-llama.sh` (llama.cpp XCFramework). |

## Build

Requires Xcode 26 (iOS 26 SDK; App Store uploads need it) and XcodeGen. The app runs on iOS 18 and later. It uses AlarmKit and continued background processing on iOS 26 and later, with fallbacks on 18 to 25.

```sh
cd ios
brew install xcodegen
./scripts/fetch-llama.sh                      # optional: on-device models (llama.cpp b13119 by default)
BUDDY_WITH_LLAMA=YES ./scripts/bootstrap.sh   # or just ./scripts/bootstrap.sh without llama.cpp
open Buddy.xcodeproj
```

Put your bundle prefix, team and support email in `Config/Local.xcconfig`. It is created on first bootstrap and is git-ignored:

```
BUDDY_BUNDLE_PREFIX = com.yourname
DEVELOPMENT_TEAM = ABCDE12345
BUDDY_REPORT_EMAIL = support@yourdomain
```

### Capabilities to enable

Turn these on for the App ID in the developer portal; Xcode does it automatically with automatic signing:

- App Groups: `group.<prefix>.buddy`, for the app, widgets and share extension.
- Increased Memory Limit and Extended Virtual Addressing, for on-device models.

### Tests

```sh
cd ios/BuddyCore && swift test     # 53 tests; runs on Linux too
```

## Status: what was checked

- **BuddyCore** builds and passes all 53 tests with Swift 6.2.3 on Linux.
- **App, widget and share extension** were written against Apple's documentation and the exact versions of the dependencies:
  - Citadel 0.12.1, and the swift-nio-ssh fork it pins.
  - llama.cpp `include/llama.h` at b13119.
  - AlarmKit and BackgroundTasks from the iOS 26 docs.

  Every file passes the Swift parser. They have **not been compiled against the iOS SDK**, because this was written without a Mac. Expect a short round of compiler fixes on the first Xcode build. `.github/workflows/ios.yml` runs that build on a macOS runner.
- Not tested on a device: background behavior, notification actions, Live Activities, Shortcuts callbacks, SSH and llama.cpp speed.
