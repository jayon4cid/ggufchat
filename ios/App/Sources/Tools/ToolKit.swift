import Foundation
import BuddyCore

/// Every tool an agent run gets, by chat and settings.
@MainActor
enum ToolKit {
    static func registry(for chat: Chat, model app: AppModel, lite: Bool) async -> ToolRegistry {
        var reg = ToolRegistry()
        let state = app.state
        let chatID = chat.id

        for t in PhoneTools.all(shortcuts: state.shortcuts) { reg.add(t) }
        for t in CoreTools.workspaceTools(root: app.store.workspace) { reg.add(t) }
        reg.add(CoreTools.webFetch())
        for t in BrowserTools.all() { reg.add(t) }
        for t in scheduleTools(chatID: chatID) { reg.add(t) }
        reg.add(addRule(chatID: chatID))
        for t in routineTools() { reg.add(t) }
        if !state.computers.isEmpty { reg.add(runOnComputer(state.computers)) }
        if !lite {
            for t in await mcpTools(state.mcpServers.filter(\.enabled)) { reg.add(t) }
            if chat.team != nil { reg.add(TeamTools.delegate(runMember: memberRunner(chatID: chatID))) }
        }

        // Switches: the chat's own choice wins over the app-wide one.
        let settings = state.settings
        return reg.filtered { tool in let spec = tool.spec
            if let o = chat.toolOverrides[spec.name] { return o }
            return settings.isToolOn(spec.name)
        }
    }

    // MARK: schedule a message

    static func scheduleTools(chatID: UUID) -> [any AgentTool] {
        let schedule = ClosureTool(
            name: "schedule_message",
            description: "Have this chat get a message later (up to 30 days ahead, 10 per chat). The message runs as a new turn at that time, like the user wrote it. reminder: true only shows the text to the user as a notification without running anything.",
            schema: Schema.object([
                "when": Schema.string("ISO 8601 time with offset, or 'in 20 minutes', 'tomorrow 08:00'"),
                "text": Schema.string("The message"),
                "reminder": Schema.boolean("Just remind the user, don't run"),
            ], required: ["when", "text"]),
            group: "Schedules", risk: .local,
            summary: { i in "Schedule “\(i["text"]?.stringValue ?? "")” for \(i["when"]?.stringValue ?? "")" }) { input, _ in
            guard let d = WhenParser.parse(input["when"]?.stringValue ?? "") else { return .error("Couldn't read that time. Use ISO 8601, 'in 20 minutes' or 'tomorrow 08:00'.") }
            return await MainActor.run {
                let app = AppModel.shared
                let n = app.state.scheduledMessages.filter { $0.chatID == chatID }.count
                switch ScheduledMessage.validate(fireDate: d, existingForChat: n) {
                case .tooMany: return .error("This chat already has 10 scheduled messages. Cancel one first.")
                case .tooFar: return .error("That's more than 30 days ahead. Use a schedule (in the chat's options) for repeating work.")
                case .inThePast: return .error("That time has passed.")
                case nil: break
                }
                let m = ScheduledMessage(chatID: chatID, text: input["text"]?.stringValue ?? "", fireDate: d, isReminder: input["reminder"]?.boolValue ?? false)
                app.state.scheduledMessages.append(m); app.saveState()
                Notifications.shared.rescheduleAll()
                return ToolOutput("Scheduled for \(d.formatted(date: .abbreviated, time: .shortened)) (id \(m.id.uuidString.prefix(8))). Note: iOS runs it when the notification is tapped or Buddy is open; if Buddy is closed the user gets a notification at that time.")
            }
        }
        let list = ClosureTool(name: "list_scheduled_messages", description: "List this chat's scheduled messages.",
                               schema: Schema.object([:]), group: "Schedules", risk: .readOnly) { _, _ in
            await MainActor.run {
                let ms = AppModel.shared.state.scheduledMessages.filter { $0.chatID == chatID }.sorted { $0.fireDate < $1.fireDate }
                if ms.isEmpty { return ToolOutput("None.") }
                return ToolOutput(ms.map { "\($0.id.uuidString.prefix(8)) · \($0.fireDate.formatted(date: .abbreviated, time: .shortened))\($0.isReminder ? " · reminder" : "") · \($0.text)" }.joined(separator: "\n"))
            }
        }
        let cancel = ClosureTool(name: "cancel_scheduled_message", description: "Cancel one of this chat's scheduled messages by id (first 8 characters are enough).",
                                 schema: Schema.object(["id": Schema.string("id")], required: ["id"]), group: "Schedules", risk: .local) { input, _ in
            let id = (input["id"]?.stringValue ?? "").uppercased()
            return await MainActor.run {
                let app = AppModel.shared
                guard !id.isEmpty, let i = app.state.scheduledMessages.firstIndex(where: { $0.chatID == chatID && $0.id.uuidString.hasPrefix(id) }) else { return .error("No such scheduled message.") }
                app.state.scheduledMessages.remove(at: i); app.saveState()
                Notifications.shared.rescheduleAll()
                return ToolOutput("Cancelled.")
            }
        }
        return [schedule, list, cancel]
    }

    // MARK: message rules (the person always approves a new rule)

    static func addRule(chatID: UUID) -> ClosureTool {
        ClosureTool(
            name: "add_message_rule",
            description: "Propose a rule for incoming text messages (e.g. 'when Mom texts, tell me in a notification'). The user approves it; then they add a Shortcuts Message automation once (Buddy shows how). Replies a rule writes are only drafts until the rule is set to send.",
            schema: Schema.object([
                "name": Schema.string("Short name"),
                "from_contains": Schema.string("Part of the sender's name or number; empty for anyone"),
                "words": Schema.array(Schema.string("word"), "Any of these words in the message; empty for any message"),
                "instruction": Schema.string("What to do with a matching message"),
            ], required: ["name", "instruction"]),
            group: "Rules", risk: .readOnly,
            summary: { i in "Propose rule “\(i["name"]?.stringValue ?? "")”" }) { input, ctx in
            guard !ctx.isRuleRun else { return .error("A rule can't add rules.") }
            let rule = MessageRule(name: input["name"]?.stringValue ?? "Rule",
                                   fromContains: input["from_contains"]?.stringValue ?? "",
                                   words: (input["words"]?.arrayValue ?? []).compactMap(\.stringValue),
                                   instruction: input["instruction"]?.stringValue ?? "", approval: .ask, chatID: chatID)
            let detail = "New message rule “\(rule.name)”\nFrom: \(rule.fromContains.isEmpty ? "anyone" : rule.fromContains)\nWords: \(rule.words.isEmpty ? "any" : rule.words.joined(separator: ", "))\nDo: \(rule.instruction)\nReplies: ask me each time"
            let answer = await AppModel.shared.presentApproval(ApprovalRequest(chatID: chatID, title: "Add a message rule?", detail: detail, risk: .outward, target: "Rules", reason: "Rules act on messages from other people."))
            switch answer {
            case .approved:
                await MainActor.run { AppModel.shared.state.rules.append(rule); AppModel.shared.saveState() }
                return ToolOutput("Rule added. Tell the user to finish setup in Settings → Safety → Message rules (one Shortcuts automation for all rules).")
            case .denied: return ToolOutput("DENIED by the user.")
            case .changes(let t): return ToolOutput("CHANGES REQUESTED by the user: \(t)")
            }
        }
    }

    // MARK: routines

    static func routineTools() -> [any AgentTool] {
        let list = ClosureTool(name: "list_routines", description: "List the routines the user saved (recorded steps that can be repeated).",
                               schema: Schema.object([:]), group: "Routines", risk: .readOnly) { _, _ in
            await MainActor.run {
                let rs = AppModel.shared.state.routines
                if rs.isEmpty { return ToolOutput("No routines saved.") }
                return ToolOutput(rs.map { "\($0.name): \($0.steps.count) steps\($0.blanks.isEmpty ? "" : ", blanks: " + $0.blanks.joined(separator: ", "))" }.joined(separator: "\n"))
            }
        }
        // Running a routine gives the agent its steps: each still goes through the approval rules.
        let run = ClosureTool(name: "run_routine",
                              description: "Get a saved routine's steps with the blanks filled in. Then do the steps yourself, in order, with the same tools.",
                              schema: Schema.object(["name": Schema.string("Routine name"),
                                                     "values": Schema.object([:])], required: ["name"]),
                              group: "Routines", risk: .readOnly) { input, _ in
            let name = input["name"]?.stringValue ?? ""
            guard let r = await MainActor.run(body: { AppModel.shared.state.routines.first { $0.name.caseInsensitiveCompare(name) == .orderedSame } }) else {
                return .error("No routine called \(name).")
            }
            var values: [String: String] = [:]
            for (k, v) in input["values"]?.objectValue ?? [:] { values[k] = v.stringValue ?? v.jsonString }
            let missing = r.blanks.filter { values[$0] == nil }
            if !missing.isEmpty { return .error("Fill these blanks in values first: \(missing.joined(separator: ", ")) (ask the user if you don't know them).") }
            let steps = r.steps.enumerated().map { "\($0.offset + 1). \($0.element.tool) \($0.element.filled(values).jsonString)" }
            return ToolOutput("Routine \(r.name). Do these steps in order, checking each result (the screen of a site or app may have changed; adapt if needed):\n" + steps.joined(separator: "\n"))
        }
        return [list, run]
    }

    // MARK: computers

    static func runOnComputer(_ computers: [Computer]) -> ClosureTool {
        let names = computers.map(\.name)
        return ClosureTool(
            name: "run_on_computer",
            description: "Run a shell command on one of the user's computers over SSH (\(names.joined(separator: ", "))). The user approves every command. Output is cut at 200 KB; commands stop after 5 minutes.",
            schema: Schema.object(["computer": Schema.string("Computer name", enumValues: names),
                                   "command": Schema.string("Shell command")], required: ["computer", "command"]),
            group: "Computers", risk: .remoteCommand,
            target: { "Computer: " + ($0["computer"]?.stringValue ?? "") },
            summary: { "On \($0["computer"]?.stringValue ?? ""): \($0["command"]?.stringValue ?? "")" }) { input, _ in
            let n = input["computer"]?.stringValue ?? ""
            guard let c = computers.first(where: { $0.name == n }) else { return .error("No computer called \(n).") }
            let r = try await SSHService.run(input["command"]?.stringValue ?? "", on: c)
            return ToolOutput("exit \(r.exitCode)\n\(r.output)", isError: r.exitCode != 0)
        }
    }

    // MARK: MCP

    static func mcpTools(_ servers: [MCPServerConfig]) async -> [any AgentTool] {
        var out: [any AgentTool] = []
        for s in servers {
            guard let url = URL(string: s.url) else { continue }
            let key = s.hasKey ? Keychain.string(Keychain.mcpKeyAccount(s.id)) : nil
            let client = await MCPClientCache.shared.client(id: s.id, url: url, key: key)
            do {
                let infos = try await client.listTools()
                out += infos.map { MCPAgentTool(server: s.name, info: $0, client: client) }
            } catch {
                await MainActor.run { AppModel.shared.banner = "MCP server \(s.name) didn't answer: \(error.localizedDescription)" }
            }
        }
        return out
    }

    // MARK: team

    static func memberRunner(chatID: UUID) -> TeamTools.RunMember {
        { name, role, task, readOnly in
            let runner = try await makeMemberRunner(chatID: chatID, name: name, role: role, readOnly: readOnly)
            let added = try await runner.run(history: [.user(task)], chatID: chatID, userRequest: task) { ev in
                switch ev {
                case .assistantMessage(let m):
                    let t = m.plainText.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !t.isEmpty { await MainActor.run { AppModel.shared.update(chatID) { $0.append(.assistant(text: t, member: name)) } } }
                case .toolStarted(_, _, let s, _):
                    await MainActor.run { AppModel.shared.liveStatus[chatID] = "\(name): \(s)" }
                default: break
                }
            }
            return added.last(where: { $0.role == .assistant })?.plainText ?? "(no report)"
        }
    }

    /// A member uses its own engine if it has one, else the chat's; it gets no team tool and can't ask the user.
    static func makeMemberRunner(chatID: UUID, name: String, role: String, readOnly: Bool) async throws -> AgentRunner {
        let app = AppModel.shared
        guard var chat = app.chat(chatID) else { throw EngineError.missing("The chat is gone.") }
        let member = chat.team?.members.first { $0.name.caseInsensitiveCompare(name) == .orderedSame }
        guard let engine = member?.engine ?? chat.engine else { throw EngineError.missing("No agent set up.") }
        if case .remote = engine { throw EngineError.missing("Team members can't be computer agents; give the member a service or on-device model.") }
        let built = try await Engines.shared.provider(for: engine, model: member?.model ?? chat.model, model: app)
        chat.team = nil
        var tools = await registry(for: chat, model: app, lite: built.lite)
        if built.lite { tools = tools.filtered { LiteMode.starterTools.contains($0.spec.name) } }
        let extra = "You are \(name), a team member (\(member?.role ?? role)). The leader gave you a task; you don't see the chat and can't ask the user questions. Do the task and end with a short report."
        let system = SystemPrompt.build(lite: built.lite, skills: [], trustedTargets: [], extra: extra)
        let settings = app.state.settings
        let options = AgentRunOptions(model: built.model, system: system, maxTokens: built.maxTokens, mode: chat.approvalMode,
                                      alwaysAskTargets: settings.alwaysAskTargets, readOnlyMember: readOnly, memberName: name,
                                      idleTimeout: built.isLocal ? 900 : 180)
        return AgentRunner(provider: built.provider, tools: tools, gate: AppGate(), reviewer: Engines.shared.reviewer(model: app),
                           trustFor: { settings.trustLevel(for: $0) }, options: options)
    }
}

/// Keeps MCP sessions open between runs.
actor MCPClientCache {
    static let shared = MCPClientCache()
    private var clients: [UUID: (url: URL, client: MCPClient)] = [:]
    func client(id: UUID, url: URL, key: String?) async -> MCPClient {
        if let c = clients[id], c.url == url { return c.client }
        let c = MCPClient(url: url, apiKey: key)
        clients[id] = (url, c)
        return c
    }
    func drop(_ id: UUID) { clients[id] = nil }
}
