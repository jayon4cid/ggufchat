import Foundation
import SwiftUI
import UIKit
import Observation
import BuddyCore

/// A request to agree to sending data to an AI service (App Review Guideline 5.1.2(i)).
struct ConsentRequest: Identifiable {
    let id = UUID()
    let serviceKey: String
    let serviceName: String
    let chatID: UUID
    let text: String
    let attachments: [Attachment]
}

@MainActor
@Observable
final class AppModel {
    static let shared = AppModel()

    let store = Store()
    var state: StoredState
    var chats: [Chat] = []

    // Runs
    var running: [UUID: Task<Void, Never>] = [:]
    var liveText: [UUID: String] = [:]
    var liveStatus: [UUID: String] = [:]
    var userUpdates: [UUID: [String]] = [:]
    var runStarted: [UUID: Date] = [:]
    @ObservationIgnored var approvalWaiters: [UUID: CheckedContinuation<ApprovalAnswer, Never>] = [:]
    @ObservationIgnored var questionWaiters: [UUID: CheckedContinuation<String?, Never>] = [:]
    @ObservationIgnored var recorders: [UUID: RoutineRecorder] = [:]
    @ObservationIgnored var currentRunID: [UUID: UUID] = [:]
    @ObservationIgnored var toolInputs: [String: JSONValue] = [:]

    // UI state
    var openChatID: UUID?
    var selectedTab = 0
    var consentRequest: ConsentRequest?
    var banner: String?
    var listenRequested = false
    var isActive = true
    var planUsage: (fiveHour: Double?, sevenDay: Double?) = (nil, nil)

    private init() {
        state = store.loadState()
        chats = store.loadChats().filter { !$0.incognito }
        // Incognito chats don't outlive a restart (they were never written anyway).
        sortChats()
        if state.settings.defaultEngine == nil, let first = state.connections.first {
            state.settings.defaultEngine = .service(connectionID: first.id)
        }
        // Workspace guide for agents, as Buddy's AGENTS.md.
        let agents = store.workspace.appendingPathComponent("AGENTS.md")
        if !FileManager.default.fileExists(atPath: agents.path) {
            try? Data("# Workspace\n\nFiles agents make in Buddy live here. Notes for agents go in this file.\n".utf8).write(to: agents)
        }
    }

    // MARK: persistence

    func saveState() { store.save(state) }

    func chat(_ id: UUID) -> Chat? { chats.first { $0.id == id } }

    func update(_ id: UUID, save: Bool = true, _ f: (inout Chat) -> Void) {
        guard let i = chats.firstIndex(where: { $0.id == id }) else { return }
        f(&chats[i])
        if save, !chats[i].incognito { store.save(chats[i]) }
    }

    func sortChats() {
        chats.sort { a, b in
            if a.pinned != b.pinned { return a.pinned }
            return a.updated > b.updated
        }
        let recent = chats.filter { !$0.archived && !$0.incognito }.prefix(12).map { RecentChat(id: $0.id, title: $0.title) }
        if let d = try? JSONEncoder().encode(Array(recent)) { AppGroup.defaults.set(d, forKey: AppGroup.recentChatsKey) }
    }

    // MARK: chats

    @discardableResult
    func newChat(engine: AgentEngine? = nil, model: String? = nil, title: String = "New chat", incognito: Bool = false) -> Chat {
        var c = Chat(title: title, engine: engine ?? state.settings.defaultEngine, model: model)
        if c.model == nil, let e = c.engine { c.model = defaultModel(for: e) }
        c.incognito = incognito
        if state.settings.newChatsRoutineAllowed { c.approvalMode = .routineAllowed }
        chats.insert(c, at: 0)
        if !incognito { store.save(c) }
        sortChats()
        return c
    }

    func deleteChat(_ id: UUID) {
        stop(chatID: id, reason: nil)
        chats.removeAll { $0.id == id }
        store.delete(chat: id)
        state.schedules.removeAll { $0.chatID == id }
        state.scheduledMessages.removeAll { $0.chatID == id }
        state.steps[id] = nil
        saveState()
        Notifications.shared.rescheduleAll()
        sortChats()
    }

    func defaultModel(for engine: AgentEngine) -> String? {
        switch engine {
        case .service(let id):
            if let m = state.settings.defaultModels[id.uuidString] { return m }
            return state.connections.first { $0.id == id }?.defaultModel
        case .onDevice(let id): return state.localModels.first { $0.id == id }?.name
        case .remote: return nil
        }
    }

    func engineTitle(_ e: AgentEngine?) -> String {
        guard let e else { return "No agent set up" }
        switch e {
        case .service(let id): return state.connections.first { $0.id == id }?.name ?? "Missing service"
        case .onDevice(let id): return (state.localModels.first { $0.id == id }?.name ?? "Model") + " · on this iPhone"
        case .remote(let id, let kind): return "\(kind.title) on \(state.computers.first { $0.id == id }?.name ?? "computer")"
        }
    }

    /// Consent is per service; local models and servers on your own network need none.
    func consentKey(for engine: AgentEngine) -> (key: String, name: String)? {
        switch engine {
        case .service(let id):
            guard let c = state.connections.first(where: { $0.id == id }), !c.isPrivate else { return nil }
            return (c.presetID + "|" + c.baseURL, c.name)
        case .onDevice: return nil
        case .remote(let id, let kind):
            return ("remote|\(id)|\(kind.rawValue)", "\(kind.title) on your computer (it sends your messages to \(kind == .claudeCode ? "Anthropic" : "OpenAI"))")
        }
    }

    // MARK: sending

    func send(chatID: UUID, text: String, attachments: [Attachment] = []) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty || !attachments.isEmpty, let chat = chat(chatID) else { return }

        // While it works: the agent gets it at its next step, without stopping.
        if running[chatID] != nil {
            userUpdates[chatID, default: []].append(trimmed)
            update(chatID) { $0.append(.user(text: trimmed, attachments: [])); $0.draft = "" }
            return
        }
        guard let engine = chat.engine else {
            banner = "Set up an agent first: Settings → Agents and models."
            return
        }
        if let ck = consentKey(for: engine), !state.settings.aiConsent.contains(ck.key) {
            consentRequest = ConsentRequest(serviceKey: ck.key, serviceName: ck.name, chatID: chatID, text: trimmed, attachments: attachments)
            return
        }
        update(chatID) {
            if $0.items.isEmpty || $0.title == "New chat" { $0.title = Chat.title(from: trimmed.isEmpty ? (attachments.first?.fileName ?? "Attachment") : trimmed) }
            $0.append(.user(text: trimmed, attachments: attachments))
            $0.draft = ""
            $0.archived = false
        }
        sortChats()
        startRun(chatID: chatID, prompt: trimmed, attachments: attachments)
    }

    func grantConsent(_ r: ConsentRequest) {
        state.settings.aiConsent.insert(r.serviceKey)
        saveState()
        consentRequest = nil
        send(chatID: r.chatID, text: r.text, attachments: r.attachments)
    }

    /// Starts the chat's agent on a message. `ruleRun` is set for message rules.
    func startRun(chatID: UUID, prompt: String, attachments: [Attachment] = [], scheduled: TaskSchedule? = nil,
                  completion: ((String?) -> Void)? = nil) {
        guard running[chatID] == nil, let chat = chat(chatID), let engine = chat.engine else { completion?(nil); return }
        let runID = UUID()
        currentRunID[chatID] = runID
        runStarted[chatID] = Date()
        liveStatus[chatID] = "Thinking"
        LiveActivities.shared.start(chatID: chatID, title: chat.title)
        if isActive { Background.shared.runStarted(title: chat.title) }
        recorders[chatID] = RoutineRecorder()
        let task = Task { [weak self] in
            guard let self else { return }
            var finalText: String?
            do {
                switch engine {
                case .remote(let computerID, let kind):
                    finalText = try await RemoteRunner.run(model: self, chatID: chatID, computerID: computerID, kind: kind, prompt: prompt, attachments: attachments)
                default:
                    finalText = try await self.runAgent(chatID: chatID, engine: engine, prompt: prompt, attachments: attachments, scheduled: scheduled)
                }
            } catch is CancellationError {
                self.update(chatID) { $0.append(.note("Stopped.")) }
            } catch let e as LLMError where e == .cancelled {
                self.update(chatID) { $0.append(.note("Stopped.")) }
            } catch {
                self.update(chatID) { $0.append(.error(error.localizedDescription)) }
            }
            self.finishRun(chatID: chatID, finalText: finalText, scheduled: scheduled)
            completion?(finalText)
        }
        running[chatID] = task
    }

    private func finishRun(chatID: UUID, finalText: String?, scheduled: TaskSchedule?) {
        running[chatID] = nil
        liveText[chatID] = nil
        liveStatus[chatID] = nil
        userUpdates[chatID] = nil
        runStarted[chatID] = nil
        Background.shared.runsFinished()
        LiveActivities.shared.end(chatID: chatID, finalText: finalText)
        let noNews = scheduled?.onlyNotifyOnNews == true && (finalText ?? "").trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("NO_NEWS")
        let lookingAtIt = isActive && openChatID == chatID
        update(chatID) { c in
            if !lookingAtIt { c.unread = true }
        }
        if !lookingAtIt, !noNews, let t = finalText, !t.isEmpty, let c = chat(chatID) {
            Notifications.shared.postReply(chatID: chatID, title: c.title, text: t)
        }
        // Voice chat, or "Read replies aloud": speak the answer where the person is.
        let voice = VoiceController.shared
        if lookingAtIt, !noNews, let t = finalText, !t.isEmpty, voice.voiceChat == chatID || state.settings.voice.readRepliesAloud {
            voice.speak(t)
        }
        sortChats()
    }

    func stop(chatID: UUID, reason: String?) {
        running[chatID]?.cancel()
        for (id, w) in approvalWaiters where cardChat(id) == chatID { approvalWaiters[id] = nil; w.resume(returning: .denied) }
        for (id, w) in questionWaiters where cardChat(id) == chatID { questionWaiters[id] = nil; w.resume(returning: nil) }
        if let r = reason { update(chatID) { $0.append(.note(r)) } }
    }

    func stopAll(reason: String) {
        for id in running.keys { stop(chatID: id, reason: reason) }
    }

    private func cardChat(_ cardID: UUID) -> UUID? {
        for c in chats {
            for it in c.items.reversed() {
                switch it.kind {
                case .approval(let r, _, _) where r.id == cardID: return c.id
                case .question(let q, _) where q.id == cardID: return c.id
                default: continue
                }
            }
        }
        return nil
    }

    // MARK: the agent loop

    private func buildUserMessage(prompt: String, attachments: [Attachment], chatID: UUID) -> LLMMessage {
        var blocks: [LLMBlock] = []
        var notes: [String] = []
        for a in attachments {
            let url = store.attachmentURL(a, chat: chatID)
            if a.isImage, let d = try? Data(contentsOf: url) {
                blocks.append(.image(LLMImage(mediaType: a.mediaType, data: d)))
            } else if let d = try? Data(contentsOf: url), let s = String(data: d, encoding: .utf8) {
                blocks.append(.text("Attached file \(a.fileName):\n```\n\(s.prefix(200_000))\n```"))
            } else {
                // Not text: put it in the workspace so file tools can reach it.
                let dest = store.workspace.appendingPathComponent("incoming/\(a.fileName)")
                try? FileManager.default.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
                try? FileManager.default.removeItem(at: dest)
                try? FileManager.default.copyItem(at: url, to: dest)
                notes.append("The user attached \(a.fileName) (\(a.mediaType), \(a.size) bytes); it's in the workspace at incoming/\(a.fileName).")
            }
        }
        let text = ([prompt] + notes).filter { !$0.isEmpty }.joined(separator: "\n\n")
        blocks.insert(.text(text.isEmpty ? "(see attachment)" : text), at: 0)
        return LLMMessage(role: .user, blocks: blocks)
    }

    private func runAgent(chatID: UUID, engine: AgentEngine, prompt: String, attachments: [Attachment], scheduled: TaskSchedule?) async throws -> String? {
        guard let chat = chat(chatID) else { return nil }
        let built = try await Engines.shared.provider(for: engine, model: chat.model, model: self)
        let lite = chat.lite || built.lite
        var tools = await ToolKit.registry(for: chat, model: self, lite: lite)
        if lite { tools = tools.filtered { LiteMode.starterTools.contains($0.spec.name) } }
        let enabledSkills = lite ? [] : state.skills.filter(\.enabled)
        let trusted = state.settings.trust.filter { $0.value == .trust }.map(\.key).sorted()
        var extra = ""
        if let s = scheduled, s.onlyNotifyOnNews {
            extra = "This message comes from a scheduled task. If there is nothing new since its last run, answer only NO_NEWS."
        }
        if let team = chat.team {
            extra += "\nThis chat has a team (\(team.shape.title)): " + team.members.map { "\($0.name) (\($0.role))" }.joined(separator: ", ") + ". Use delegate to give them work."
        }
        let system = SystemPrompt.build(lite: lite, skills: enabledSkills, trustedTargets: trusted, extra: extra)
        let options = AgentRunOptions(model: built.model, system: system, maxTokens: built.maxTokens, mode: chat.approvalMode,
                                      alwaysAskTargets: state.settings.alwaysAskTargets,
                                      idleTimeout: built.isLocal ? 900 : 180)
        let settings = state.settings
        let allowed = chat.allowedWithoutAsking
        let runner = AgentRunner(
            provider: built.provider, tools: tools, gate: AppGate(), reviewer: Engines.shared.reviewer(model: self),
            trustFor: { target in allowed.contains(target) ? .trust : settings.trustLevel(for: target) },
            options: options,
            drainUserUpdates: { await MainActor.run { let u = AppModel.shared.userUpdates[chatID] ?? []; AppModel.shared.userUpdates[chatID] = []; return u } })

        let userMsg = buildUserMessage(prompt: prompt, attachments: attachments, chatID: chatID)
        var history = chat.history
        history.append(userMsg)
        update(chatID, save: false) { $0.history = history }
        let added = try await runner.run(history: history, chatID: chatID, userRequest: prompt) { [weak self] ev in
            await self?.handle(ev, chatID: chatID, tools: tools)
        }
        update(chatID) { c in
            c.history.append(contentsOf: added)
            c.trimHistory()
        }
        return added.last(where: { $0.role == .assistant })?.plainText
    }

    func handle(_ ev: AgentEvent, chatID: UUID, tools: ToolRegistry) {
        switch ev {
        case .textDelta(let t):
            liveText[chatID, default: ""] += t
            liveStatus[chatID] = "Writing"
        case .thinkingDelta:
            liveStatus[chatID] = "Thinking"
        case .assistantMessage(let m):
            liveText[chatID] = nil
            let t = m.plainText.trimmingCharacters(in: .whitespacesAndNewlines)
            if !t.isEmpty { update(chatID) { $0.append(.assistant(text: t, member: nil)) } }
        case .toolStarted(let id, _, let summary, let input):
            liveStatus[chatID] = summary
            toolInputs[id] = input
            LiveActivities.shared.update(chatID: chatID, step: summary, needsYou: false)
            Background.shared.step(summary)
        case .toolFinished(let id, let name, let output, let isError):
            let summary = liveStatus[chatID] ?? name
            update(chatID) { $0.append(.tool(name: name, summary: summary, output: String(output.prefix(4000)), isError: isError)) }
            if let runID = currentRunID[chatID] { recordStep(chatID: chatID, runID: runID, tool: name, summary: summary, outcome: isError ? "Failed" : "Done") }
            let input = toolInputs.removeValue(forKey: id) ?? .object([:])
            if let t = tools.tool(named: name) {
                recorders[chatID]?.note(tool: name, input: input, risk: t.risk(for: input), succeeded: !isError)
            }
            liveStatus[chatID] = "Thinking"
        case .note(let n):
            update(chatID) { $0.append(.note(n)) }
        case .usage:
            break
        }
    }

    func recordStep(chatID: UUID, runID: UUID, tool: String, summary: String, outcome: String) {
        guard chat(chatID)?.incognito == false else { return }
        var s = state.steps[chatID] ?? []
        s.append(StepRecord(runID: runID, tool: tool, summary: summary, outcome: outcome))
        // The last 3 runs, each run's latest 100 steps.
        var order: [UUID] = []
        for r in s.map(\.runID) where !order.contains(r) { order.append(r) }
        let runs = order.suffix(3)
        s = s.filter { runs.contains($0.runID) }
        for r in runs { let mine = s.filter { $0.runID == r }; if mine.count > 100 { let drop = Set(mine.prefix(mine.count - 100).map(\.id)); s.removeAll { drop.contains($0.id) } } }
        state.steps[chatID] = s
    }

    // MARK: cards

    func presentApproval(_ r: ApprovalRequest) async -> ApprovalAnswer {
        update(r.chatID) { $0.append(.approval(r, state: .waiting, change: nil)) }
        state.settings.seenTargets.insert(r.target)
        liveStatus[r.chatID] = "Waiting for you"
        LiveActivities.shared.update(chatID: r.chatID, step: "Needs your OK: \(r.detail.prefix(80))", needsYou: true)
        if !isActive || openChatID != r.chatID { Notifications.shared.postApproval(r, chatTitle: chat(r.chatID)?.title ?? "Buddy") }
        if VoiceController.shared.shouldReadCards { VoiceController.shared.speak("Buddy asks: \(r.detail). Approve or deny?") }
        if let secs = r.countdown {
            Task { [weak self] in
                try? await Task.sleep(nanoseconds: UInt64(secs) * 1_000_000_000)
                self?.answerApproval(r.id, .approved, auto: true)
            }
        }
        return await withCheckedContinuation { c in approvalWaiters[r.id] = c }
    }

    func answerApproval(_ id: UUID, _ answer: ApprovalAnswer, auto: Bool = false) {
        guard let w = approvalWaiters.removeValue(forKey: id) else { return }
        guard let chatID = cardChat(id) else { w.resume(returning: answer); return }
        update(chatID) { c in
            for i in c.items.indices.reversed() {
                if case .approval(let r, _, _) = c.items[i].kind, r.id == id {
                    switch answer {
                    case .approved: c.items[i].kind = .approval(r, state: .approved, change: auto ? "Approved itself after the countdown" : nil)
                    case .denied: c.items[i].kind = .approval(r, state: .denied, change: nil)
                    case .changes(let t): c.items[i].kind = .approval(r, state: .changed, change: t)
                    }
                    break
                }
            }
        }
        Notifications.shared.removeCard(id)
        LiveActivities.shared.update(chatID: chatID, step: "Working", needsYou: false)
        liveStatus[chatID] = "Thinking"
        w.resume(returning: answer)
    }

    func presentQuestion(_ q: QuestionRequest) async -> String? {
        update(q.chatID) { $0.append(.question(q, answer: nil)) }
        liveStatus[q.chatID] = "Waiting for your answer"
        LiveActivities.shared.update(chatID: q.chatID, step: q.question, needsYou: true)
        if !isActive || openChatID != q.chatID { Notifications.shared.postQuestion(q, chatTitle: chat(q.chatID)?.title ?? "Buddy") }
        if VoiceController.shared.shouldReadCards { VoiceController.shared.speak(q.question + " " + q.options.joined(separator: ", or ")) }
        return await withCheckedContinuation { c in questionWaiters[q.id] = c }
    }

    func answerQuestion(_ id: UUID, _ answer: String?) {
        guard let w = questionWaiters.removeValue(forKey: id) else { return }
        if let chatID = cardChat(id) {
            update(chatID) { c in
                for i in c.items.indices.reversed() {
                    if case .question(let q, _) = c.items[i].kind, q.id == id { c.items[i].kind = .question(q, answer: answer ?? "(no answer)"); break }
                }
            }
            LiveActivities.shared.update(chatID: chatID, step: "Working", needsYou: false)
        }
        Notifications.shared.removeCard(id)
        w.resume(returning: answer)
    }

    /// Cards still waiting for the person, across chats (the "Waiting for you" banner).
    var waitingCardCount: Int { approvalWaiters.count + questionWaiters.count }

    // MARK: system entry points

    func startListeningFromSystem() {
        listenRequested = true
        selectedTab = 0
    }

    func open(chatID: UUID) {
        selectedTab = 0
        openChatID = chatID
        update(chatID) { $0.unread = false }
    }

    func handleURL(_ url: URL) {
        guard url.scheme == "buddy" else { return }
        let comps = URLComponents(url: url, resolvingAgainstBaseURL: false)
        let q = Dictionary((comps?.queryItems ?? []).map { ($0.name, $0.value ?? "") }, uniquingKeysWith: { a, _ in a })
        switch url.host {
        case "chat": if let s = q["id"], let id = UUID(uuidString: s) { open(chatID: id) }
        case "shortcut-done", "shortcut-error", "shortcut-cancel": ShortcutRunner.shared.callback(host: url.host ?? "", query: q)
        case "listen": startListeningFromSystem()
        default: break
        }
    }

    /// Items from the share extension: open the chat with them in the message box.
    func collectSharedItems() {
        let fm = FileManager.default
        let files = (try? fm.contentsOfDirectory(at: AppGroup.inbox, includingPropertiesForKeys: nil)) ?? []
        for f in files where f.pathExtension == "json" {
            guard let d = try? Data(contentsOf: f), let item = try? JSONDecoder().decode(SharedItem.self, from: d) else { continue }
            let chatID = item.chatID.flatMap { id in chat(id)?.id } ?? newChat().id
            var atts: [Attachment] = []
            for name in item.fileNames {
                let src = AppGroup.inbox.appendingPathComponent(name)
                if let data = try? Data(contentsOf: src) {
                    let original = name.components(separatedBy: "__").last ?? name
                    if let a = try? store.saveAttachment(data: data, fileName: original, mediaType: MediaType.of(original), chat: chatID) { atts.append(a) }
                }
                try? fm.removeItem(at: src)
            }
            try? fm.removeItem(at: f)
            update(chatID) { $0.draft = item.text }
            ComposerDrafts.shared.attachments[chatID, default: []] += atts
            open(chatID: chatID)
        }
        let stopAt = AppGroup.defaults.double(forKey: AppGroup.stopRequestedKey)
        if stopAt > 0, Date().timeIntervalSince1970 - stopAt < 120 { stopAll(reason: "Stopped from the Live Activity.") }
        AppGroup.defaults.removeObject(forKey: AppGroup.stopRequestedKey)
    }
}

extension ChatItem {
    func idMatches(_ cardID: UUID) -> Bool {
        switch kind {
        case .approval(let r, _, _): return r.id == cardID
        case .question(let q, _): return q.id == cardID
        default: return false
        }
    }
}

/// The gate the agent loop waits on: cards in the chat, notifications when away.
struct AppGate: ApprovalGate {
    func approve(_ request: ApprovalRequest) async -> ApprovalAnswer { await AppModel.shared.presentApproval(request) }
    func ask(_ question: QuestionRequest) async -> String? { await AppModel.shared.presentQuestion(question) }
}

/// Attachments waiting in a chat's message box.
@MainActor
@Observable
final class ComposerDrafts {
    static let shared = ComposerDrafts()
    var attachments: [UUID: [Attachment]] = [:]
}

enum MediaType {
    static func of(_ name: String) -> String {
        switch (name as NSString).pathExtension.lowercased() {
        case "jpg", "jpeg": return "image/jpeg"
        case "png": return "image/png"
        case "heic": return "image/heic"
        case "gif": return "image/gif"
        case "webp": return "image/webp"
        case "pdf": return "application/pdf"
        case "txt", "md", "csv", "json", "swift", "py", "js", "html", "xml", "yaml", "yml", "log": return "text/plain"
        case "zip": return "application/zip"
        default: return "application/octet-stream"
        }
    }
}
