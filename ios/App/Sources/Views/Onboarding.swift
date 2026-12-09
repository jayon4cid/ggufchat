import SwiftUI
import BuddyCore

struct OnboardingView: View {
    @Environment(AppModel.self) private var app
    @State private var page = 0
    @State private var adding = false

    var body: some View {
        VStack {
            TabView(selection: $page) {
                card(0, "sparkles", "Buddy does things for you",
                     "Ask in plain words. Buddy uses your iPhone's apps through Shortcuts, its own browser, your calendar, alarms, files and more, and shows you each step.")
                card(1, "hand.raised", "You stay in charge",
                     "Before anything is sent, posted, bought or deleted, Buddy shows you a card and waits. Messages and emails open in Apple's own sheet: you tap Send.")
                card(2, "cpu", "Pick the brain",
                     "Use your own key for Anthropic, OpenAI, OpenRouter, Google and others; a server on your network; a small model on this iPhone; or Claude Code and Codex on your computer.")
                VStack(spacing: 16) {
                    Image(systemName: "key").font(.system(size: 54)).foregroundStyle(.tint)
                    Text("Add your first agent").font(.title.bold())
                    Button("Add a service with a key") { adding = true }.buttonStyle(.borderedProminent)
                    NavigationLink("Or download an on-device model") { LocalModelsView() }
                    Button("Allow notifications for approvals") { Task { _ = await Notifications.shared.requestPermission() } }
                    Button("Start using Buddy") { app.state.settings.onboardingDone = true; app.saveState() }
                        .buttonStyle(.bordered).padding(.top)
                }.padding().tag(3)
            }
            .tabViewStyle(.page(indexDisplayMode: .always))
            .indexViewStyle(.page(backgroundDisplayMode: .always))
            if page < 3 { Button("Next") { withAnimation { page += 1 } }.buttonStyle(.borderedProminent).padding(.bottom) }
        }
        .sheet(isPresented: $adding) { AddConnectionSheet() }
        .embedInNavigation()
    }

    private func card(_ tag: Int, _ icon: String, _ title: String, _ text: String) -> some View {
        VStack(spacing: 16) {
            Image(systemName: icon).font(.system(size: 54)).foregroundStyle(.tint)
            Text(title).font(.title.bold()).multilineTextAlignment(.center)
            Text(text).multilineTextAlignment(.center).foregroundStyle(.secondary)
        }.padding(30).tag(tag)
    }
}

extension View {
    func embedInNavigation() -> some View { NavigationStack { self } }
}

enum Guide {
    static let text = """
    # Buddy on iPhone

    Buddy is an agent: you ask, it works step by step with tools, and you see every step in the chat.

    ## What it can use
    - **Shortcuts** you list in Settings → Tools → Shortcuts. This is how Buddy acts in other apps: iOS doesn't let one app tap another app's screen.
    - **Its own browser** (the Browser tab). Sign in to sites there once; Buddy can then read, click and type. It never types passwords, codes or card numbers: it asks you.
    - **Messages and Mail**: Buddy writes, Apple's sheet opens, and you tap Send.
    - **Calendar, alarms and timers, contacts, location, camera, Apple Music, clipboard, notifications.** iOS asks you once for each.
    - **Files** in Buddy's folder (also in the Files app under On My iPhone → Buddy).
    - **Your computers** over SSH: run commands (each one asks first), or chat with Claude Code or Codex there.
    - **MCP servers** over HTTPS, and **skills** (SKILL.md files).

    ## Approvals
    Each chat has a mode: **Ask** (outward steps wait for you), **Routine allowed** (everyday steps run without a card) or **Always ask**. Per app, **Trust**, **Hard** or **Smart** (a second model checks each step). Payments and computer commands always ask. Approving from a notification needs your iPhone unlocked.

    ## Working in the background
    While a task you started runs, Buddy keeps going when you leave the app (iOS 26 shows its progress; earlier versions allow about 30 seconds). The Live Activity shows the current step and a Stop button. Cards come as notifications.

    ## Schedules and events
    Scheduled tasks notify you at their time and run when you tap or when Buddy is open. For exact timing, or events like charging, Wi-Fi or arriving home, add a Shortcuts automation with “Run Buddy scheduled task” or “Tell Buddy an event happened”.

    ## Message rules
    A Shortcuts Message automation passes each new text to “Let Buddy handle a message”. Replies wait for you unless the rule is set to Don't ask, and a second model checks them first.

    ## Teams
    Turn on a team in a chat's options. The chat's agent gives parts of the task to members who work at the same time and report back.

    ## What Buddy can't do on iPhone
    Tap or read other apps' screens, read your messages or notifications, send messages without you, run a Linux system on the phone, or start on its own at an exact time without Shortcuts. These are iOS rules that protect you.
    """
}
