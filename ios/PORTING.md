# Porting Buddy (Android) to iOS

The source was `app.buddy.assistant` (signed APK): the Android code, its bundled guide, the system prompt and the `buddy-run` test fixtures. The aim was to stay as close to the APK as the App Store allows. This file lists each feature, what it became, and the App Review Guideline that forced any change.

## Things iOS does not allow

| Android Buddy | Why it can't ship on iOS |
|---|---|
| AccessibilityService that reads and taps other apps' screens | No public API for this. Guideline **2.5.1** (public APIs only) and the app sandbox. |
| Built-in Linux (proot Alpine) and installing Claude Code, Codex, opencode and other CLIs | Apps may not download or run code that adds or changes features (**2.5.2**). Also no `fork`/`exec` on iOS. |
| Self-update / installer | **2.5.2**, and updates come only through the App Store. |
| Background mode over wireless adb with a virtual display | No adb, no virtual displays, no screen control. |
| Reading notifications (NotificationListener), SMS and call log | No API for this. |
| Local MCP server on 127.0.0.1:8765 for other terminals | An app can't keep a server running in the background (**2.5.4**). |
| Other devices: chats in a browser over Tailscale | Same reason. A long-lived server isn't possible. |
| WRITE_SECURE_SETTINGS, battery-optimization exemptions | No equivalent. |

## What each feature became

| Android Buddy | Buddy for iOS |
|---|---|
| **Agents**: Claude Code, Codex and others in Buddy's Linux | **Native agent loop** in Swift (`AgentRunner`) with the same approval rules and confirm/ask tools. Claude Code and Codex **run on your own computer over SSH** (Citadel). Their stream-json and JSON event streams are parsed into the chat, sessions resume, and permission levels map to `--permission-mode` and `-s`. |
| API keys and servers (Anthropic, OpenAI, OpenRouter, Google, DeepSeek, Mistral, xAI, Groq, Cerebras, Ollama, LM Studio, llama.cpp) | The same list. Anthropic Messages and OpenAI-style Chat Completions with streaming and tools. Keys live in the Keychain, on this device only. |
| On-device GGUF models (Gemma 4 E2B/E4B, Qwen3.5 2B/4B…) | llama.cpp XCFramework on Metal, with the same model catalog (Hugging Face sizes and SHA-256 checked) and the same GGUF limits. Tool calls go through the prompt (`<tool_call>`). Lite mode. Needs the increased-memory-limit entitlement. |
| Using the phone (tap, type, read screens) | **Sanctioned APIs**:<br>• Shortcuts you register (x-callback-url, the result comes back)<br>• Messages and Mail compose sheets (you tap Send)<br>• EventKit<br>• AlarmKit (iOS 26) or notifications<br>• Contacts<br>• CoreLocation (asks each time)<br>• Camera<br>• Apple Music<br>• Clipboard<br>• Share sheet<br>• Open links and apps |
| Background Chromium browser | In-app **WKWebView browser** that agents read, click and type in. You can watch it and sign in. It never types passwords, one-time codes or card fields. |
| The floating bubble and “Using your phone” | **Live Activity / Dynamic Island** with the current step, “Needs you” and **Stop**. |
| Assistant gesture | **App Intents**: Siri “Ask Buddy”, **Action Button**, a **Control Center** button (“Talk to Buddy”), Spotlight. |
| Long tasks while you're elsewhere | **iOS 26 continued processing** (`BGContinuedProcessingTask`), with system progress and Cancel. Before iOS 26, about 30 s of background time. |
| Approval cards (Approve / Deny / Change) | The same cards in the chat. Also **notification actions**: Approve needs the phone unlocked (`.authenticationRequired`), and Change takes typed text. |
| App permissions: Trust / Hard / Smart (reviewer model) | The same, per target, with the same defaults: messaging is Hard, the web is Smart. |
| Chat modes Ask / Routine allowed / Always ask | The same. Payments and remote commands always ask. Rule runs can't pay, delete or run commands. |
| Notification rules | **Message rules** driven by one Shortcuts *Message* automation that calls “Let Buddy handle a message”. Replies wait for you and are sent from Apple's sheet. If a rule is set to *Don't ask*, the reviewer must ALLOW the reply first, then the shortcut sends it. The Android countdown mode becomes *Ask*, because iOS can't send later. |
| Schedules (times and events) | Schedules stored the same way. At their time they post **notifications**, and they run when tapped, when Buddy is open, or on background refresh. For exact times or events (charger, Wi-Fi, arrive or leave home, alarm stopped), you add **Shortcuts automations** with “Run Buddy scheduled task” or “Tell Buddy an event happened”. The same per-day limits and 10-minute gap apply. |
| Scheduled messages (schedule_message) | The same rules: 10 per chat and up to 30 days ahead. |
| Teams and members (delegate) | The same: members run in parallel and are read-only unless allowed. Members' cards go to the leader's chat. |
| Routines | Recorded steps with blanks. Running a routine returns its steps to the agent, so **every step still goes through approvals**. |
| Skills (SKILL.md) | Import and export SKILL.md files, and add them to the prompt. |
| MCP servers | Remote HTTP MCP (2025-06-18, with sessions), imported and exported as `mcpServers` JSON. Servers that run as local commands are skipped. |
| SSH computers (`run_on_computer`) | The same, with an Ed25519 key in the Keychain and host keys trusted on first use. Every command asks. There is also a simple terminal. |
| Remote Control / Codex in the ChatGPT app | Not needed: Claude Code and Codex chats run directly over SSH. |
| Voice | iPhone speech recognition (on-device when available) and voices, or OpenAI transcription and TTS with your key. Voice chat mode, and cards can be read aloud. |
| Files | The workspace is in Documents, so it shows in the Files app. AGENTS.md is seeded on first run. |
| Backups | The same safety rules: no keys or incognito chats are saved, and a restore never loosens this phone's settings (chats reset to Ask, rules that differ are paused). |
| Share to Buddy | Share extension that puts items in a new or recent chat's message box. |

## App Review items handled in the app

- **5.1.2(i)**: a consent sheet before a chat is first sent to each third-party AI service. It names the service and says what data is sent.
- **5.1.1**: each permission has a specific purpose string, and is requested only when a task needs it. Location is asked every time. There is no account, so no account deletion is needed.
- **Privacy manifest** (`PrivacyInfo.xcprivacy`): no tracking and no collected data. Required-reason APIs: UserDefaults CA92.1 and 1C8F.1, disk space E174.1, file timestamps C617.1.
- **1.2 / AI-generated content**: every answer has *Report a problem with this answer*, which opens Mail to `BUDDY_REPORT_EMAIL`.
- **2.5.4**: background modes are used only for their purpose: app refresh for due schedules, and continued processing for runs the person started.
- **Export compliance**: SSH uses standard encryption. `ITSAppUsesNonExemptEncryption` is false. Check this against your own filing.

## Decisions left to Robby

1. **License and name.** The upstream license couldn't be confirmed from the APK. Buddy is published on GitHub and F-Droid, so it is probably free software. Check the license before shipping a port, and either get permission to use the name “Buddy” and its look or rename the app (Guideline **4.1**, and trademark).
2. **Age rating.** Apple's age questionnaire asks about AI chat. Chats go to services you choose and are unfiltered, so expect 13+ or 18+ depending on your answers.
3. **App Review demo.** Reviewers need a working agent. Provide a test API key in the review notes, or say that the on-device model can be downloaded. Explain the Shortcuts automations (message rules and events) in the notes.
4. **Report address.** Set `BUDDY_REPORT_EMAIL`.
5. **Linking to key pages.** “Get a key” links to providers' own sites. Buddy sells nothing, so Guideline 3.1.1 shouldn't apply. Remove the links if review objects.
