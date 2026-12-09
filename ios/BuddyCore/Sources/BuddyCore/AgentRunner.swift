import Foundation

/// What a run tells the UI as it goes.
public enum AgentEvent: Sendable, Equatable {
    case textDelta(String)
    case thinkingDelta(String)
    /// The model finished one message (text and tool calls).
    case assistantMessage(LLMMessage)
    case toolStarted(id: String, name: String, summary: String, input: JSONValue)
    case toolFinished(id: String, name: String, output: String, isError: Bool)
    /// A line for the chat: "Sent without asking (Routine allowed)", "Reviewer: …".
    case note(String)
    case usage(input: Int, output: Int)
}

public struct AgentRunOptions: Sendable {
    public var model: String
    public var system: String
    public var maxTokens: Int
    public var temperature: Double?
    public var mode: ChatApprovalMode
    public var isRuleRun: Bool
    public var ruleApproval: RuleApproval
    public var alwaysAskTargets: Set<String>
    public var readOnlyMember: Bool
    public var memberName: String?
    /// Seconds without any word from the model before the run ends with an error.
    public var idleTimeout: TimeInterval
    /// Same call this many times in a row stops the run (a loop can't use up the plan).
    public var runawayLimit: Int

    public init(model: String, system: String, maxTokens: Int = 8192, temperature: Double? = nil,
                mode: ChatApprovalMode = .ask, isRuleRun: Bool = false, ruleApproval: RuleApproval = .ask,
                alwaysAskTargets: Set<String> = [], readOnlyMember: Bool = false, memberName: String? = nil,
                idleTimeout: TimeInterval = 180, runawayLimit: Int = 6) {
        self.model = model; self.system = system; self.maxTokens = maxTokens; self.temperature = temperature
        self.mode = mode; self.isRuleRun = isRuleRun; self.ruleApproval = ruleApproval
        self.alwaysAskTargets = alwaysAskTargets; self.readOnlyMember = readOnlyMember; self.memberName = memberName
        self.idleTimeout = idleTimeout; self.runawayLimit = runawayLimit
    }
}

public enum AgentRunError: Error, LocalizedError, Equatable {
    case idle(TimeInterval)
    case runaway(String)
    public var errorDescription: String? {
        switch self {
        case .idle(let s): return "The model said nothing for \(Int(s / 60)) minutes, so the run ended."
        case .runaway(let n): return "Stopped: the same action (\(n)) ran six times in a row. Tell the agent to go on if it should."
        }
    }
}

/// The agent loop: ask the model, run the tools it calls (through the approval rules),
/// give it the results, until it answers without tools.
public final class AgentRunner: @unchecked Sendable {
    public let provider: any LLMProvider
    public let tools: ToolRegistry
    public let gate: any ApprovalGate
    public let reviewer: SmartReviewer?
    public let trustFor: @Sendable (String) -> TrustLevel
    public let options: AgentRunOptions
    /// Instructions the person adds while the run works ([BUDDY_USER_UPDATE]).
    public let drainUserUpdates: @Sendable () async -> [String]

    private let lock = NSLock()
    private var lastActivity = Date()
    private var confirmApprovedAt: Date?
    private var lastNote = ""
    private var idleFired = false

    public static let builtinToolNames: Set<String> = ["confirm", "ask"]

    public init(provider: any LLMProvider, tools: ToolRegistry, gate: any ApprovalGate, reviewer: SmartReviewer? = nil,
                trustFor: @escaping @Sendable (String) -> TrustLevel = { _ in .hard }, options: AgentRunOptions,
                drainUserUpdates: @escaping @Sendable () async -> [String] = { [] }) {
        self.provider = provider; self.tools = tools; self.gate = gate; self.reviewer = reviewer
        self.trustFor = trustFor; self.options = options; self.drainUserUpdates = drainUserUpdates
    }

    public static var builtinSpecs: [ToolSpec] {
        [
            ToolSpec(name: "confirm", description: "Show the user the exact message, post, purchase, deletion or other outward or hard-to-undo action and wait for their decision BEFORE doing it. Returns APPROVED, DENIED, or CHANGES REQUESTED with what to adjust.",
                     inputSchema: Schema.object(["action": Schema.string("Exactly what you are about to do, with the full text of any message.")], required: ["action"])),
            ToolSpec(name: "ask", description: "Ask the user to choose or decide something during a task, with 2 to 4 short options. The user can also type their own answer. Not an approval: still confirm before acting.",
                     inputSchema: Schema.object(["question": Schema.string("The question."),
                                                 "options": Schema.array(Schema.string("An option"), "2 to 4 short options")], required: ["question", "options"])),
        ]
    }

    private func touch() { lock.lock(); lastActivity = Date(); lock.unlock() }
    private func idleFor() -> TimeInterval { lock.lock(); defer { lock.unlock() }; return Date().timeIntervalSince(lastActivity) }
    private func takeFreshConfirm() -> Bool {
        lock.lock(); defer { lock.unlock() }
        guard let t = confirmApprovedAt, Date().timeIntervalSince(t) < 300 else { return false }
        confirmApprovedAt = nil   // one approval covers one action
        return true
    }
    private func setConfirmApproved() { lock.lock(); confirmApprovedAt = Date(); lock.unlock() }

    /// Runs until the model answers without tools. Returns the messages this run added.
    public func run(history: [LLMMessage], chatID: UUID, userRequest: String,
                    onEvent: @escaping @Sendable (AgentEvent) async -> Void) async throws -> [LLMMessage] {
        touch()
        let work = Task { try await self.loop(history: history, chatID: chatID, userRequest: userRequest, onEvent: onEvent) }
        let timeout = options.idleTimeout
        let watchdog = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                guard let self else { return }
                if self.idleFor() > timeout {
                    self.lock.withLock { self.idleFired = true }
                    work.cancel()
                    return
                }
            }
        }
        defer { watchdog.cancel() }
        let result: Result<[LLMMessage], Error>
        do {
            result = .success(try await withTaskCancellationHandler { try await work.value } onCancel: { work.cancel() })
        } catch {
            result = .failure(error)
        }
        // A cancelled stream can end quietly: whatever came back, a fired watchdog means the model went silent.
        if lock.withLock({ idleFired }) { throw AgentRunError.idle(timeout) }
        return try result.get()
    }

    private func loop(history: [LLMMessage], chatID: UUID, userRequest: String,
                      onEvent: @escaping @Sendable (AgentEvent) async -> Void) async throws -> [LLMMessage] {
        var messages = history
        var added: [LLMMessage] = []
        var lastCallKey = ""
        var repeats = 0
        let ctx = ToolContext(chatID: chatID, isRuleRun: options.isRuleRun, userRequest: userRequest)
        let specs = Self.builtinSpecs + tools.specs.filter { !Self.builtinToolNames.contains($0.name) }

        while true {
            try Task.checkCancellation()
            let req = LLMRequest(model: options.model, system: options.system, messages: messages, tools: specs,
                                 maxTokens: options.maxTokens, temperature: options.temperature)
            var text = ""
            var blocks: [LLMBlock] = []
            for try await ev in provider.stream(req) {
                touch()
                switch ev {
                case .textDelta(let t): text += t; await onEvent(.textDelta(t))
                case .thinkingDelta(let t): await onEvent(.thinkingDelta(t))
                case .toolCall(let id, let name, let input):
                    if !text.isEmpty { blocks.append(.text(text)); text = "" }
                    blocks.append(.toolUse(id: id, name: name, input: input))
                case .usage(let i, let o): await onEvent(.usage(input: i, output: o))
                case .stop: break
                }
            }
            // Stop (or the idle watchdog) ends a stream without an error: don't take that as an answer.
            try Task.checkCancellation()
            if !text.isEmpty { blocks.append(.text(text)) }
            let assistant = LLMMessage(role: .assistant, blocks: blocks.isEmpty ? [.text("")] : blocks)
            messages.append(assistant); added.append(assistant)
            await onEvent(.assistantMessage(assistant))
            let note = assistant.plainText
            if !note.isEmpty { lastNote = note }

            let calls = assistant.toolUses
            if calls.isEmpty { return added }

            var results: [LLMBlock] = []
            for call in calls {
                try Task.checkCancellation()
                let key = call.name + call.input.jsonString
                repeats = key == lastCallKey ? repeats + 1 : 1
                lastCallKey = key
                if repeats >= options.runawayLimit { throw AgentRunError.runaway(call.name) }

                let out = await perform(call: call, ctx: ctx, onEvent: onEvent)
                touch()
                results.append(.toolResult(toolUseID: call.id, text: out.text, images: out.images, isError: out.isError))
            }
            // Instructions the person added meanwhile ride on the last result.
            let updates = await drainUserUpdates()
            if !updates.isEmpty, case let .toolResult(id, text, images, isError)? = results.last {
                let extra = updates.map { "[BUDDY_USER_UPDATE] \($0)" }.joined(separator: "\n")
                results[results.count - 1] = .toolResult(toolUseID: id, text: text + "\n\n" + extra, images: images, isError: isError)
            }
            let user = LLMMessage(role: .user, blocks: results)
            messages.append(user); added.append(user)
        }
    }

    func perform(call: (id: String, name: String, input: JSONValue), ctx: ToolContext,
                 onEvent: @escaping @Sendable (AgentEvent) async -> Void) async -> ToolOutput {
        switch call.name {
        case "confirm":
            let action = call.input["action"]?.stringValue ?? call.input.jsonString
            await onEvent(.toolStarted(id: call.id, name: "confirm", summary: action, input: call.input))
            let out = await confirm(action: action, ctx: ctx)
            await onEvent(.toolFinished(id: call.id, name: "confirm", output: out.text, isError: out.isError))
            return out
        case "ask":
            let q = call.input["question"]?.stringValue ?? ""
            let opts = (call.input["options"]?.arrayValue ?? []).compactMap(\.stringValue).prefix(4)
            await onEvent(.toolStarted(id: call.id, name: "ask", summary: q, input: call.input))
            if options.isRuleRun || options.memberName != nil {
                let out = ToolOutput.error("You can't ask the user questions here; decide from what you know, or stop and say what you need.")
                await onEvent(.toolFinished(id: call.id, name: "ask", output: out.text, isError: true))
                return out
            }
            let answer = await gate.ask(QuestionRequest(chatID: ctx.chatID, question: q, options: Array(opts)))
            let out = ToolOutput(answer.map { "The user answered: \($0)" } ?? "The user didn't answer.")
            await onEvent(.toolFinished(id: call.id, name: "ask", output: out.text, isError: false))
            return out
        default:
            break
        }

        guard let tool = tools.tool(named: call.name) else {
            let out = ToolOutput.error("There is no tool named \(call.name). Available: \(tools.order.joined(separator: ", ")).")
            await onEvent(.toolFinished(id: call.id, name: call.name, output: out.text, isError: true))
            return out
        }
        let summary = tool.summary(for: call.input)
        await onEvent(.toolStarted(id: call.id, name: call.name, summary: summary, input: call.input))
        let risk = tool.risk(for: call.input)
        let target = tool.target(for: call.input)
        let decision = ApprovalPolicy().decide(
            risk: risk, target: target, trust: trustFor(target), mode: options.mode,
            isRuleRun: options.isRuleRun, ruleApproval: options.ruleApproval,
            freshConfirm: risk >= .outward && risk != .remoteCommand ? peekFreshConfirm() : false,
            alwaysAskTargets: options.alwaysAskTargets, readOnlyMember: options.readOnlyMember)

        var allowed = false
        switch decision {
        case .allow:
            if risk >= .outward { _ = takeFreshConfirm() }
            allowed = true
        case .allowNoted:
            await onEvent(.note("Done without asking (Routine allowed): \(summary)"))
            allowed = true
        case .deny(let reason):
            let out = ToolOutput.error("BLOCKED: \(reason) Don't retry or work around it; ask the user.")
            await onEvent(.toolFinished(id: call.id, name: call.name, output: out.text, isError: true))
            return out
        case .review:
            var verdict = SmartReviewer.Verdict.ask("No reviewer is set up.")
            if let r = reviewer { verdict = await r.review(userRequest: ctx.userRequest, agentNote: lastNote, action: summary) }
            switch verdict {
            case .allow:
                await onEvent(.note("Reviewer allowed: \(summary)"))
                allowed = true
            case .ask(let why):
                allowed = await cardApproves(tool: tool, input: call.input, summary: summary, risk: risk, target: target,
                                             reason: "Reviewer: \(why)", ctx: ctx, callID: call.id, onEvent: onEvent, result: { _ in })
                if !allowed { return lastCardOutput }
            }
        case .ask(let reason):
            allowed = await cardApproves(tool: tool, input: call.input, summary: summary, risk: risk, target: target,
                                         reason: reason, ctx: ctx, callID: call.id, onEvent: onEvent, result: { _ in })
            if !allowed { return lastCardOutput }
        }
        guard allowed else { return .error("Not allowed.") }

        do {
            let out = try await tool.run(call.input, context: ctx)
            await onEvent(.toolFinished(id: call.id, name: call.name, output: out.text, isError: out.isError))
            return out
        } catch is CancellationError {
            return .error("Stopped.")
        } catch {
            let out = ToolOutput.error("\(call.name) failed: \(error.localizedDescription)")
            await onEvent(.toolFinished(id: call.id, name: call.name, output: out.text, isError: true))
            return out
        }
    }

    private var lastCardOutput = ToolOutput.error("DENIED by the user.")

    private func peekFreshConfirm() -> Bool {
        lock.lock(); defer { lock.unlock() }
        guard let t = confirmApprovedAt else { return false }
        return Date().timeIntervalSince(t) < 300
    }

    private func cardApproves(tool: any AgentTool, input: JSONValue, summary: String, risk: ToolRisk, target: String,
                              reason: String, ctx: ToolContext, callID: String,
                              onEvent: @escaping @Sendable (AgentEvent) async -> Void,
                              result: (ToolOutput) -> Void) async -> Bool {
        var countdown: Int?
        if options.isRuleRun, case .countdown(let s) = options.ruleApproval { countdown = s }
        let req = ApprovalRequest(chatID: ctx.chatID, title: tool.spec.name.replacingOccurrences(of: "_", with: " ").capitalized,
                                  detail: summary, risk: risk, target: target, reason: reason,
                                  memberName: options.memberName, countdown: countdown)
        let answer = await gate.approve(req)
        touch()
        switch answer {
        case .approved:
            return true
        case .denied:
            lastCardOutput = .error("DENIED by the user. Don't retry or work around it; ask the user what they want instead.")
        case .changes(let what):
            lastCardOutput = .error("CHANGES REQUESTED by the user: \(what). Make exactly those changes, then try again.")
        }
        await onEvent(.toolFinished(id: callID, name: tool.spec.name, output: lastCardOutput.text, isError: true))
        return false
    }

    private func confirm(action: String, ctx: ToolContext) async -> ToolOutput {
        if options.isRuleRun {
            switch options.ruleApproval {
            case .ask: break
            case .countdown, .dontAsk:
                if let r = reviewer {
                    let v = await r.review(userRequest: ctx.userRequest, agentNote: lastNote, action: action)
                    if v == .allow {
                        if case .dontAsk = options.ruleApproval { setConfirmApproved(); return ToolOutput("APPROVED") }
                    }
                }
            }
        }
        var countdown: Int?
        if options.isRuleRun, case .countdown(let s) = options.ruleApproval { countdown = s }
        let req = ApprovalRequest(chatID: ctx.chatID, title: "Confirm", detail: action, risk: .outward, target: "confirm",
                                  reason: options.memberName.map { "The leader asks for your OK, for \($0)" } ?? "The agent asks for your OK.",
                                  memberName: options.memberName, countdown: countdown)
        switch await gate.approve(req) {
        case .approved: setConfirmApproved(); return ToolOutput("APPROVED")
        case .denied: return ToolOutput("DENIED. Don't do it; ask the user what they want instead.")
        case .changes(let w): return ToolOutput("CHANGES REQUESTED: \(w). Make exactly those changes, then call confirm again with the updated version.")
        }
    }
}
