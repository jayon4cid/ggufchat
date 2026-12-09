import AppIntents
import Foundation
import BuddyCore

// Buddy in Shortcuts, Siri, Spotlight and the Action Button. These replace the Android
// assistant gesture, event triggers and the notification listener.

// MARK: entities

struct ChatEntity: AppEntity {
    static var typeDisplayRepresentation: TypeDisplayRepresentation = "Buddy chat"
    static var defaultQuery = ChatQuery()
    var id: UUID
    var title: String
    var displayRepresentation: DisplayRepresentation { DisplayRepresentation(title: "\(title)") }
}

struct ChatQuery: EntityQuery {
    func entities(for identifiers: [UUID]) async throws -> [ChatEntity] {
        await MainActor.run { AppModel.shared.chats.filter { identifiers.contains($0.id) }.map { ChatEntity(id: $0.id, title: $0.title) } }
    }
    func suggestedEntities() async throws -> [ChatEntity] {
        await MainActor.run { AppModel.shared.chats.filter { !$0.archived && !$0.incognito }.prefix(20).map { ChatEntity(id: $0.id, title: $0.title) } }
    }
}

struct ScheduleEntity: AppEntity {
    static var typeDisplayRepresentation: TypeDisplayRepresentation = "Buddy scheduled task"
    static var defaultQuery = ScheduleQuery()
    var id: UUID
    var title: String
    var displayRepresentation: DisplayRepresentation { DisplayRepresentation(title: "\(title)") }
}

struct ScheduleQuery: EntityQuery {
    @MainActor private func all() -> [ScheduleEntity] {
        AppModel.shared.state.schedules.map { ScheduleEntity(id: $0.id, title: String($0.message.prefix(60))) }
    }
    func entities(for identifiers: [UUID]) async throws -> [ScheduleEntity] { await all().filter { identifiers.contains($0.id) } }
    func suggestedEntities() async throws -> [ScheduleEntity] { await all() }
}

enum BuddyEvent: String, AppEnum {
    case chargerConnected, chargerDisconnected, wifiConnected, wifiDisconnected, bluetoothConnected, arriveHome, leaveHome, alarmStopped
    static var typeDisplayRepresentation: TypeDisplayRepresentation = "Event"
    static var caseDisplayRepresentations: [BuddyEvent: DisplayRepresentation] = [
        .chargerConnected: "Charger connected", .chargerDisconnected: "Charger disconnected",
        .wifiConnected: "Joined Wi-Fi", .wifiDisconnected: "Left Wi-Fi", .bluetoothConnected: "Bluetooth connected",
        .arriveHome: "Arrived home", .leaveHome: "Left home", .alarmStopped: "Alarm stopped",
    ]
    var core: ScheduleEvent { ScheduleEvent(rawValue: rawValue)! }
}

// MARK: ask

/// "Ask Buddy": send a message and get the answer back, for use inside shortcuts.
struct AskBuddyIntent: AppIntent {
    static var title: LocalizedStringResource = "Ask Buddy"
    static var description = IntentDescription("Sends a message to Buddy and returns its answer. Approvals still show as notifications.")
    @Parameter(title: "Message") var message: String
    @Parameter(title: "Chat", description: "Leave empty for a new chat") var chat: ChatEntity?

    static var parameterSummary: some ParameterSummary { Summary("Ask Buddy \(\.$message)") { \.$chat } }

    func perform() async throws -> some IntentResult & ReturnsValue<String> {
        let reply: String = await withCheckedContinuation { cont in
            Task { @MainActor in
                let app = AppModel.shared
                let id = chat?.id ?? app.newChat(title: Chat.title(from: message)).id
                guard let engine = app.chat(id)?.engine else { cont.resume(returning: "Buddy has no agent set up yet. Open Buddy to add one."); return }
                if let ck = app.consentKey(for: engine), !app.state.settings.aiConsent.contains(ck.key) {
                    cont.resume(returning: "Open Buddy once to allow sending chats to \(ck.name)."); return
                }
                app.update(id) { $0.append(.user(text: message, attachments: [])) }
                app.startRun(chatID: id, prompt: message) { cont.resume(returning: $0 ?? "") }
            }
        }
        return .result(value: reply)
    }
}

// MARK: schedules and events

struct RunScheduledTaskIntent: AppIntent {
    static var title: LocalizedStringResource = "Run Buddy scheduled task"
    static var description = IntentDescription("Runs one of Buddy's scheduled tasks now. Use it in a Time of Day automation to run it at an exact time.")
    @Parameter(title: "Task") var task: ScheduleEntity
    func perform() async throws -> some IntentResult & ReturnsValue<String> {
        let r = await MainActor.run { Automation.shared.run(scheduleID: task.id) }
        return .result(value: r)
    }
}

struct BuddyEventIntent: AppIntent {
    static var title: LocalizedStringResource = "Tell Buddy an event happened"
    static var description = IntentDescription("Runs the scheduled tasks that wait for this event. Add it to a Shortcuts automation (Charger, Wi-Fi, Arrive, Alarm…).")
    @Parameter(title: "Event") var event: BuddyEvent
    func perform() async throws -> some IntentResult & ReturnsValue<Int> {
        let n = await MainActor.run { Automation.shared.handle(event: event.core) }
        return .result(value: n)
    }
}

// MARK: message rules

/// Called by one Shortcuts "Message" automation for all rules. Returns the reply to send, or nothing.
/// The shortcut sends a returned reply itself (If Result has any value → Send Message), so a reply only
/// goes out automatically for a rule the person set to "Don't ask", after the reviewer checked it.
struct HandleMessageIntent: AppIntent {
    static var title: LocalizedStringResource = "Let Buddy handle a message"
    static var description = IntentDescription("Checks Buddy's message rules for a message and returns a reply to send, or nothing.")
    @Parameter(title: "Sender") var sender: String
    @Parameter(title: "Message") var text: String

    static var parameterSummary: some ParameterSummary { Summary("Let Buddy handle \(\.$text) from \(\.$sender)") }

    func perform() async throws -> some IntentResult & ReturnsValue<String> {
        let reply = try await RuleRunner.handle(sender: sender, text: text)
        return .result(value: reply ?? "")
    }
}

@MainActor
enum RuleRunner {
    /// Runs the first matching rule. Returns a reply only when it may be sent without asking.
    static func handle(sender: String, text: String) async throws -> String? {
        let app = AppModel.shared
        guard let rule = app.state.rules.first(where: { $0.enabled && !$0.pausedByRestore && $0.matches(sender: sender, text: text) }) else { return nil }
        guard app.state.ruleLimiter.admit(rule: rule, conversation: sender) else { app.saveState(); return nil }
        app.saveState()

        let chatID: UUID
        if let id = rule.chatID, app.chat(id) != nil { chatID = id }
        else { let c = app.newChat(title: "Rule: \(rule.name)"); chatID = c.id; app.state.rules = app.state.rules.map { var r = $0; if r.id == rule.id { r.chatID = c.id }; return r }; app.saveState() }

        let engine: AgentEngine? = rule.connectionID.map { .service(connectionID: $0) } ?? app.chat(chatID)?.engine
        guard let engine else { return nil }
        let built = try await Engines.shared.provider(for: engine, model: rule.model ?? app.chat(chatID)?.model, model: app)
        guard var chat = app.chat(chatID) else { return nil }
        chat.team = nil
        var tools = await ToolKit.registry(for: chat, model: app, lite: built.lite)
        if built.lite { tools = tools.filtered { LiteMode.starterTools.contains($0.spec.name) } }
        // iOS has no countdown that can send later: a countdown rule asks.
        let approval: RuleApproval = { if case .dontAsk = rule.approval { return .dontAsk }; return .ask }()
        let settings = app.state.settings
        let options = AgentRunOptions(model: built.model, system: SystemPrompt.build(lite: built.lite, skills: [], trustedTargets: []),
                                      maxTokens: built.maxTokens, mode: .ask, isRuleRun: true, ruleApproval: approval,
                                      alwaysAskTargets: settings.alwaysAskTargets, idleTimeout: 120)
        let reviewer = Engines.shared.reviewer(model: app)
        let runner = AgentRunner(provider: built.provider, tools: tools, gate: AppGate(), reviewer: reviewer,
                                 trustFor: { settings.trustLevel(for: $0) }, options: options)
        let prompt = rule.prompt(sender: sender, text: text)
        app.update(chatID) { $0.append(.note("Message from \(sender) matched “\(rule.name)”.")) }
        let added = try await runner.run(history: [.user(prompt)], chatID: chatID, userRequest: rule.instruction) { ev in
            await MainActor.run { AppModel.shared.handle(ev, chatID: chatID, tools: tools) }
        }
        let final = (added.last { $0.role == .assistant }?.plainText ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if final.isEmpty || final.hasPrefix("NO_REPLY") { return nil }

        if approval == .dontAsk, let reviewer {
            if case .allow = await reviewer.review(userRequest: rule.instruction, agentNote: "", action: "Reply to \(sender): \(final)") {
                app.update(chatID) { $0.append(.note("Replied to \(sender): \(final)")) }
                return final
            }
        }
        // Otherwise the reply waits for the person, who sends it from Messages.
        let p = PendingReply(ruleID: rule.id, recipient: sender, text: final)
        app.state.pendingReplies.append(p); app.saveState()
        app.update(chatID) { $0.append(.note("Reply to \(sender) waits for you: \(final)")) }
        Notifications.shared.post(title: "Reply to \(sender)?", body: final, chatID: chatID, timeSensitive: true)
        return nil
    }

    /// The person sends a waiting reply from Apple's message sheet.
    static func send(_ p: PendingReply) async {
        let r = await Presenter.shared.composeMessage(to: [p.recipient], body: p.text)
        if r.hasPrefix("SENT") { AppModel.shared.state.pendingReplies.removeAll { $0.id == p.id }; AppModel.shared.saveState() }
    }
}

// MARK: shortcuts shown without setup

struct BuddyShortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(intent: AskBuddyIntent(), phrases: ["Ask \(.applicationName)", "Ask \(.applicationName) something"],
                    shortTitle: "Ask Buddy", systemImageName: "bubble.left.and.text.bubble.right")
        AppShortcut(intent: TalkToBuddyIntent(), phrases: ["Talk to \(.applicationName)", "Hey \(.applicationName)"],
                    shortTitle: "Talk to Buddy", systemImageName: "waveform")
    }
}
