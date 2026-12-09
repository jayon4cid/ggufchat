import SwiftUI
import UIKit
import UserNotifications
import BuddyCore

@main
struct BuddyApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @Environment(\.scenePhase) private var phase
    @State private var app = AppModel.shared

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(app)
                .preferredColorScheme(app.state.settings.theme == .light ? .light : app.state.settings.theme == .dark ? .dark : nil)
                .tint(app.state.settings.accent.color)
                .onOpenURL { app.handleURL($0) }
        }
        .onChange(of: phase) { _, p in
            app.isActive = p == .active
            if p == .active {
                app.collectSharedItems()
                Automation.shared.runDue()
                Task { try? await UNUserNotificationCenter.current().setBadgeCount(0) }
            }
            if p == .background { app.saveState(); Background.shared.scheduleRefresh() }
        }
    }
}

final class AppDelegate: NSObject, UIApplicationDelegate {
    func application(_ application: UIApplication, didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil) -> Bool {
        MainActor.assumeIsolated {
            Background.shared.register()
            Notifications.shared.setUp()
            LiveActivities.shared.endStale()
        }
        return true
    }
}

extension AccentChoice {
    var color: Color {
        switch self {
        case .blue: return .blue
        case .green: return .green
        case .orange: return .orange
        case .pink: return .pink
        case .purple: return .purple
        case .teal: return .teal
        }
    }
}

struct RootView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        @Bindable var app = app
        Group {
            if !app.state.settings.onboardingDone {
                OnboardingView()
            } else {
                TabView(selection: $app.selectedTab) {
                    Tab("Chats", systemImage: "bubble.left.and.bubble.right", value: 0) { ChatsView() }
                        .badge(app.waitingCardCount)
                    Tab("Files", systemImage: "folder", value: 1) { NavigationStack { FilesView(url: app.store.workspace) } }
                    Tab("Browser", systemImage: "safari", value: 2) { BrowserScreen() }
                    Tab("Settings", systemImage: "gearshape", value: 3) { SettingsView() }
                }
            }
        }
        .sheet(item: $app.consentRequest) { r in ConsentSheet(request: r) }
        .overlay(alignment: .top) {
            if let b = app.banner {
                Text(b).font(.footnote).padding(10).background(.regularMaterial, in: .rect(cornerRadius: 12)).padding()
                    .onTapGesture { app.banner = nil }
                    .task { try? await Task.sleep(nanoseconds: 6_000_000_000); app.banner = nil }
            }
        }
    }
}

/// Guideline 5.1.2(i): before a chat goes to an AI service for the first time, say what is sent and to whom.
struct ConsentSheet: View {
    @Environment(AppModel.self) private var app
    @Environment(\.dismiss) private var dismiss
    let request: ConsentRequest

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    Image(systemName: "hand.raised.fill").font(.largeTitle).foregroundStyle(.tint)
                    Text("Send chats to \(request.serviceName)?").font(.title2.bold())
                    Text("To answer, Buddy sends \(request.serviceName) what you write in chats that use it, the files and photos you attach, and the results of the steps Buddy takes for you (for example a web page it read, your calendar events or contacts it looked up when you asked).")
                    Text("\(request.serviceName) handles this data under its own privacy policy and your account with it. Buddy itself has no server and collects nothing.")
                    Text("You can change this any time in Settings → Agents and models. A server on your own network (Ollama, LM Studio) keeps chats off the internet.").foregroundStyle(.secondary)
                }.padding()
            }
            .safeAreaInset(edge: .bottom) {
                VStack {
                    Button { app.grantConsent(request); dismiss() } label: { Text("Allow and send").frame(maxWidth: .infinity) }
                        .buttonStyle(.borderedProminent).controlSize(.large)
                    Button("Not now", role: .cancel) { dismiss() }
                }.padding()
            }
        }
        .interactiveDismissDisabled()
    }
}
