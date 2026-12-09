import XCTest
@testable import BuddyCore

final class ApprovalPolicyTests: XCTestCase {
    let p = ApprovalPolicy()

    func testReadOnlyAndLocalNeverAsk() {
        for t in TrustLevel.allCases { for m in ChatApprovalMode.allCases {
            XCTAssertEqual(p.decide(risk: .readOnly, target: "x", trust: t, mode: m), .allow)
            XCTAssertEqual(p.decide(risk: .local, target: "x", trust: t, mode: m), .allow)
        } }
    }

    func testOutwardFollowsTrustAndMode() {
        XCTAssertEqual(p.decide(risk: .outward, target: "Messages", trust: .trust, mode: .ask), .allow)
        XCTAssertEqual(p.decide(risk: .outward, target: "Messages", trust: .hard, mode: .ask), .ask(reason: "Messages is set to Hard."))
        XCTAssertEqual(p.decide(risk: .outward, target: "Messages", trust: .hard, mode: .ask, freshConfirm: true), .allow)
        XCTAssertEqual(p.decide(risk: .outward, target: "web: a.com", trust: .smart, mode: .ask), .review)
        XCTAssertEqual(p.decide(risk: .outward, target: "Messages", trust: .hard, mode: .routineAllowed), .allowNoted)
        XCTAssertEqual(p.decide(risk: .outward, target: "Messages", trust: .trust, mode: .alwaysAsk), .ask(reason: "This chat is set to Always ask."))
        XCTAssertEqual(p.decide(risk: .outward, target: "Mail", trust: .trust, mode: .routineAllowed, alwaysAskTargets: ["Mail"]),
                       .ask(reason: "Mail is on your always-ask list."))
    }

    func testMoneyAndCommandsAlwaysAsk() {
        for t in TrustLevel.allCases { for m in ChatApprovalMode.allCases {
            if case .ask = p.decide(risk: .money, target: "x", trust: t, mode: m, freshConfirm: true) {} else { XCTFail("money \(t) \(m)") }
            if case .ask = p.decide(risk: .remoteCommand, target: "x", trust: t, mode: m, freshConfirm: true) {} else { XCTFail("cmd \(t) \(m)") }
        } }
    }

    func testRuleRunsGetLess() {
        if case .deny = p.decide(risk: .money, target: "x", trust: .trust, mode: .routineAllowed, isRuleRun: true) {} else { XCTFail() }
        if case .deny = p.decide(risk: .destructive, target: "x", trust: .trust, mode: .ask, isRuleRun: true) {} else { XCTFail() }
        XCTAssertEqual(p.decide(risk: .outward, target: "Messages", trust: .trust, mode: .ask, isRuleRun: true, ruleApproval: .dontAsk), .review)
        if case .ask = p.decide(risk: .outward, target: "Messages", trust: .trust, mode: .routineAllowed, isRuleRun: true, ruleApproval: .ask) {} else { XCTFail() }
    }

    func testReadOnlyMembersAreRefused() {
        if case .deny = p.decide(risk: .outward, target: "x", trust: .trust, mode: .ask, readOnlyMember: true) {} else { XCTFail() }
        XCTAssertEqual(p.decide(risk: .readOnly, target: "x", trust: .hard, mode: .ask, readOnlyMember: true), .allow)
    }

    func testSensitiveWords() {
        XCTAssertEqual(SensitiveWords.risk(of: "Place order"), .money)
        XCTAssertEqual(SensitiveWords.risk(of: "Send"), .outward)
        XCTAssertEqual(SensitiveWords.risk(of: "Delete account"), .destructive)
        XCTAssertNil(SensitiveWords.risk(of: "Search"))
        XCTAssertNil(SensitiveWords.risk(of: "Sender details"))
    }

    func testReviewerParse() {
        XCTAssertEqual(SmartReviewer.parse("ALLOW"), .allow)
        XCTAssertEqual(SmartReviewer.parse("ASK: wrong recipient"), .ask("wrong recipient"))
        XCTAssertEqual(SmartReviewer.parse("hmm"), .ask("hmm"))
    }
}

final class AgentRunnerTests: XCTestCase {
    func sendTool(_ ran: Counter) -> ClosureTool {
        ClosureTool(name: "send_text", description: "send", schema: Schema.object(["text": Schema.string("t")]), group: "Messages", risk: .outward) { input, _ in
            await ran.inc()
            return ToolOutput("Sent: \(input["text"]?.stringValue ?? "")")
        }
    }

    func testToolCallApprovedThenAnswer() async throws {
        let ran = Counter()
        let provider = ScriptedProvider([
            [.textDelta("Sending."), .toolCall(id: "1", name: "send_text", input: ["text": "hi"]), .stop(reason: "tool_use")],
            [.textDelta("Done: sent hi."), .stop(reason: "end_turn")],
        ])
        let gate = ScriptedGate([.approved])
        let runner = AgentRunner(provider: provider, tools: ToolRegistry([sendTool(ran)]), gate: gate,
                                 trustFor: { _ in .hard }, options: AgentRunOptions(model: "m", system: "s"))
        let log = EventLog()
        let added = try await runner.run(history: [.user("text hi")], chatID: UUID(), userRequest: "text hi") { await log.add($0) }
        let count = await ran.value
        XCTAssertEqual(count, 1)
        XCTAssertEqual(gate.asked.count, 1)
        XCTAssertEqual(gate.asked[0].target, "Messages")
        XCTAssertEqual(added.count, 3)
        XCTAssertEqual(added.last?.plainText, "Done: sent hi.")
        // The model saw the tool result in the second request, and confirm/ask are always offered.
        XCTAssertEqual(provider.requests.count, 2)
        XCTAssertTrue(provider.requests[0].tools.map(\.name).contains("confirm"))
        if case .toolResult(_, let text, _, false)? = provider.requests[1].messages.last?.blocks.first { XCTAssertEqual(text, "Sent: hi") } else { XCTFail() }
    }

    func testDeniedAndChangesRequested() async throws {
        let ran = Counter()
        let provider = ScriptedProvider([
            [.toolCall(id: "1", name: "send_text", input: ["text": "hi"])],
            [.toolCall(id: "2", name: "send_text", input: ["text": "hello"])],
            [.textDelta("OK, I won't.")],
        ])
        let gate = ScriptedGate([.changes("say hello"), .denied])
        let runner = AgentRunner(provider: provider, tools: ToolRegistry([sendTool(ran)]), gate: gate, options: AgentRunOptions(model: "m", system: ""))
        _ = try await runner.run(history: [.user("x")], chatID: UUID(), userRequest: "x") { _ in }
        let count = await ran.value
        XCTAssertEqual(count, 0)
        if case .toolResult(_, let t, _, true)? = provider.requests[1].messages.last?.blocks.first { XCTAssertTrue(t.contains("CHANGES REQUESTED by the user: say hello")) } else { XCTFail() }
        if case .toolResult(_, let t, _, true)? = provider.requests[2].messages.last?.blocks.first { XCTAssertTrue(t.hasPrefix("DENIED")) } else { XCTFail() }
    }

    func testConfirmThenHardActionAsksOnce() async throws {
        let ran = Counter()
        let provider = ScriptedProvider([
            [.toolCall(id: "1", name: "confirm", input: ["action": "Send 'hi' to Sam"])],
            [.toolCall(id: "2", name: "send_text", input: ["text": "hi"])],
            [.toolCall(id: "3", name: "send_text", input: ["text": "again"])],
            [.textDelta("done")],
        ])
        let gate = ScriptedGate([.approved, .denied])
        let runner = AgentRunner(provider: provider, tools: ToolRegistry([sendTool(ran)]), gate: gate, trustFor: { _ in .hard }, options: AgentRunOptions(model: "m", system: ""))
        _ = try await runner.run(history: [.user("x")], chatID: UUID(), userRequest: "x") { _ in }
        // confirm card + the second send's card; the first send rode on the confirm.
        XCTAssertEqual(gate.asked.map(\.title), ["Confirm", "Send Text"])
        let count = await ran.value
        XCTAssertEqual(count, 1)
    }

    func testRoutineAllowedNotesInsteadOfAsking() async throws {
        let ran = Counter()
        let provider = ScriptedProvider([[.toolCall(id: "1", name: "send_text", input: ["text": "hi"])], [.textDelta("ok")]])
        let gate = ScriptedGate()
        let runner = AgentRunner(provider: provider, tools: ToolRegistry([sendTool(ran)]), gate: gate,
                                 options: AgentRunOptions(model: "m", system: "", mode: .routineAllowed))
        let log = EventLog()
        _ = try await runner.run(history: [.user("x")], chatID: UUID(), userRequest: "x") { await log.add($0) }
        XCTAssertTrue(gate.asked.isEmpty)
        let events = await log.events
        XCTAssertTrue(events.contains { if case .note(let n) = $0 { return n.contains("Routine allowed") }; return false })
    }

    func testSmartReviewerAllowsOrAsks() async throws {
        let ran = Counter()
        let reviewerProvider = ScriptedProvider([[.textDelta("ALLOW")], [.textDelta("ASK: recipient differs")]])
        let provider = ScriptedProvider([[.toolCall(id: "1", name: "send_text", input: ["text": "a"])],
                                         [.toolCall(id: "2", name: "send_text", input: ["text": "b"])], [.textDelta("ok")]])
        let gate = ScriptedGate([.approved])
        let runner = AgentRunner(provider: provider, tools: ToolRegistry([sendTool(ran)]), gate: gate,
                                 reviewer: SmartReviewer(provider: reviewerProvider, model: "small"),
                                 trustFor: { _ in .smart }, options: AgentRunOptions(model: "m", system: ""))
        _ = try await runner.run(history: [.user("x")], chatID: UUID(), userRequest: "x") { _ in }
        XCTAssertEqual(gate.asked.count, 1)
        XCTAssertEqual(gate.asked[0].reason, "Reviewer: recipient differs")
        let count = await ran.value
        XCTAssertEqual(count, 2)
    }

    func testRunawayStops() async {
        let tool = ClosureTool(name: "wait", description: "", schema: Schema.object([:]), group: "t", risk: .readOnly) { _, _ in ToolOutput("waited") }
        let provider = ScriptedProvider(Array(repeating: [.toolCall(id: "x", name: "wait", input: ["ms": 1])], count: 10))
        let runner = AgentRunner(provider: provider, tools: ToolRegistry([tool]), gate: ScriptedGate(), options: AgentRunOptions(model: "m", system: ""))
        do { _ = try await runner.run(history: [.user("x")], chatID: UUID(), userRequest: "x") { _ in }; XCTFail() }
        catch { XCTAssertEqual(error as? AgentRunError, .runaway("wait")) }
        XCTAssertEqual(provider.requests.count, 6)
    }

    func testUserUpdatesRideOnToolResult() async throws {
        let tool = ClosureTool(name: "look", description: "", schema: Schema.object([:]), group: "t", risk: .readOnly) { _, _ in ToolOutput("seen") }
        let provider = ScriptedProvider([[.toolCall(id: "1", name: "look", input: [:])], [.textDelta("ok")]])
        let box = Box(["make it 9"])
        let runner = AgentRunner(provider: provider, tools: ToolRegistry([tool]), gate: ScriptedGate(),
                                 options: AgentRunOptions(model: "m", system: ""), drainUserUpdates: { await box.take() })
        _ = try await runner.run(history: [.user("x")], chatID: UUID(), userRequest: "x") { _ in }
        if case .toolResult(_, let t, _, _)? = provider.requests[1].messages.last?.blocks.first {
            XCTAssertTrue(t.hasSuffix("[BUDDY_USER_UPDATE] make it 9"))
        } else { XCTFail() }
    }

    func testIdleTimeout() async {
        let provider = ScriptedProvider([[.textDelta("late")]])
        provider.delay = 6_000_000_000
        let runner = AgentRunner(provider: provider, tools: ToolRegistry(), gate: ScriptedGate(),
                                 options: AgentRunOptions(model: "m", system: "", idleTimeout: 1))
        do { _ = try await runner.run(history: [.user("x")], chatID: UUID(), userRequest: "x") { _ in }; XCTFail() }
        catch { XCTAssertEqual(error as? AgentRunError, .idle(1)) }
    }

    func testUnknownToolAndAsk() async throws {
        let provider = ScriptedProvider([[.toolCall(id: "1", name: "nope", input: [:]), .toolCall(id: "2", name: "ask", input: ["question": "Which?", "options": ["A", "B"]])], [.textDelta("ok")]])
        let gate = ScriptedGate()
        let runner = AgentRunner(provider: provider, tools: ToolRegistry(), gate: gate, options: AgentRunOptions(model: "m", system: ""))
        _ = try await runner.run(history: [.user("x")], chatID: UUID(), userRequest: "x") { _ in }
        let results = provider.requests[1].messages.last!.blocks
        if case .toolResult(_, let t, _, true) = results[0] { XCTAssertTrue(t.contains("no tool named nope")) } else { XCTFail() }
        if case .toolResult(_, let t, _, false) = results[1] { XCTAssertEqual(t, "The user answered: A") } else { XCTFail() }
        XCTAssertEqual(gate.questions.first?.options, ["A", "B"])
    }

    func testDelegateRunsMembersInParallelOrder() async throws {
        let tool = TeamTools.delegate { name, _, task, readOnly in "\(name) did \(task) ro=\(readOnly)" }
        let out = try await tool.run(["members": [["name": "A", "task": "one"], ["name": "B", "task": "two", "works": true]]], context: ToolContext(chatID: UUID()))
        XCTAssertEqual(out.text, "## A\nA did one ro=true\n\n## B\nB did two ro=false")
    }
}

actor Counter { var value = 0; func inc() { value += 1 } }
actor Box { var items: [String]; init(_ i: [String]) { items = i }; func take() -> [String] { defer { items = [] }; return items } }
