import Foundation

/// How much a tool call can affect the world: the approval rules key on this.
public enum ToolRisk: String, Codable, Sendable, CaseIterable, Comparable {
    /// Reads something (battery, calendar, a page, a file in the workspace).
    case readOnly
    /// Changes something on this phone that is easy to undo (an alarm, a file in the workspace).
    case local
    /// Goes out to someone or something: a message, an email, a post, a shared file, a shortcut.
    case outward
    /// Deletes or cancels something the user already has.
    case destructive
    /// Pays, buys, orders.
    case money
    /// A command on one of the user's computers.
    case remoteCommand

    static let order: [ToolRisk] = [.readOnly, .local, .outward, .destructive, .money, .remoteCommand]
    public static func < (a: ToolRisk, b: ToolRisk) -> Bool { order.firstIndex(of: a)! < order.firstIndex(of: b)! }
}

public struct ToolOutput: Sendable, Equatable {
    public var text: String
    public var images: [LLMImage]
    public var isError: Bool
    public init(_ text: String, images: [LLMImage] = [], isError: Bool = false) {
        self.text = text; self.images = images; self.isError = isError
    }
    public static func error(_ text: String) -> ToolOutput { .init(text, isError: true) }
}

/// What a running tool may know about the run it is in.
public struct ToolContext: Sendable {
    public var chatID: UUID
    public var isRuleRun: Bool
    public var userRequest: String
    public init(chatID: UUID, isRuleRun: Bool = false, userRequest: String = "") {
        self.chatID = chatID; self.isRuleRun = isRuleRun; self.userRequest = userRequest
    }
}

/// A phone tool, an MCP tool, a computer command: anything an agent can call.
public protocol AgentTool: Sendable {
    var spec: ToolSpec { get }
    /// The tool group shown in Settings → Tools (switches) and App permissions.
    var group: String { get }
    /// Risk of this particular call (a tool can be read-only for some inputs).
    func risk(for input: JSONValue) -> ToolRisk
    /// Who or what the call acts on, for App permissions: "Messages", "web: example.com"…
    func target(for input: JSONValue) -> String
    /// One line a person reads on an approval card.
    func summary(for input: JSONValue) -> String
    func run(_ input: JSONValue, context: ToolContext) async throws -> ToolOutput
}

extension AgentTool {
    public var name: String { spec.name }
    public func target(for input: JSONValue) -> String { group }
    public func summary(for input: JSONValue) -> String { "\(spec.name) \(input.jsonString.prefix(300))" }
}

/// A tool made from closures (most phone tools are).
public struct ClosureTool: AgentTool {
    public let spec: ToolSpec
    public let group: String
    let riskFn: @Sendable (JSONValue) -> ToolRisk
    let targetFn: (@Sendable (JSONValue) -> String)?
    let summaryFn: (@Sendable (JSONValue) -> String)?
    let body: @Sendable (JSONValue, ToolContext) async throws -> ToolOutput

    public init(name: String, description: String, schema: JSONValue, group: String, risk: ToolRisk,
                target: (@Sendable (JSONValue) -> String)? = nil,
                summary: (@Sendable (JSONValue) -> String)? = nil,
                body: @escaping @Sendable (JSONValue, ToolContext) async throws -> ToolOutput) {
        self.init(name: name, description: description, schema: schema, group: group, riskFn: { _ in risk }, target: target, summary: summary, body: body)
    }

    public init(name: String, description: String, schema: JSONValue, group: String,
                riskFn: @escaping @Sendable (JSONValue) -> ToolRisk,
                target: (@Sendable (JSONValue) -> String)? = nil,
                summary: (@Sendable (JSONValue) -> String)? = nil,
                body: @escaping @Sendable (JSONValue, ToolContext) async throws -> ToolOutput) {
        self.spec = ToolSpec(name: name, description: description, inputSchema: schema)
        self.group = group; self.riskFn = riskFn; self.targetFn = target; self.summaryFn = summary; self.body = body
    }

    public func risk(for input: JSONValue) -> ToolRisk { riskFn(input) }
    public func target(for input: JSONValue) -> String { targetFn?(input) ?? group }
    public func summary(for input: JSONValue) -> String { summaryFn?(input) ?? "\(spec.name) \(input.jsonString.prefix(300))" }
    public func run(_ input: JSONValue, context: ToolContext) async throws -> ToolOutput { try await body(input, context) }
}

public struct ToolRegistry: Sendable {
    public private(set) var tools: [String: any AgentTool] = [:]
    public private(set) var order: [String] = []
    public init(_ tools: [any AgentTool] = []) { for t in tools { add(t) } }

    public mutating func add(_ t: any AgentTool) {
        if tools[t.spec.name] == nil { order.append(t.spec.name) }
        tools[t.spec.name] = t
    }
    public mutating func remove(_ name: String) { tools[name] = nil; order.removeAll { $0 == name } }
    public func tool(named n: String) -> (any AgentTool)? { tools[n] }
    public var specs: [ToolSpec] { order.compactMap { tools[$0]?.spec } }
    public var all: [any AgentTool] { order.compactMap { tools[$0] } }

    /// Keeps only the tools whose names pass `keep` (Settings → Tools switches, Lite mode).
    public func filtered(_ keep: (any AgentTool) -> Bool) -> ToolRegistry {
        ToolRegistry(all.filter(keep))
    }
}

/// Words on buttons and in actions that need the person's OK in Hard mode
/// (Buddy's list, in English; the app adds the person's own "always ask" words).
public enum SensitiveWords {
    public static let send = ["send", "post", "publish", "reply", "share", "submit", "tweet", "comment", "message", "email", "invite", "call"]
    public static let money = ["pay", "buy", "purchase", "order", "checkout", "check out", "subscribe", "donate", "transfer", "place order", "book"]
    public static let destructive = ["delete", "remove", "erase", "cancel", "unsubscribe", "uninstall", "discard", "reset", "close account", "block"]

    /// Classifies a free-text label (a web button, a shortcut name) by the words it contains.
    public static func risk(of label: String) -> ToolRisk? {
        let l = label.lowercased()
        func has(_ words: [String]) -> Bool {
            words.contains { w in
                l == w || l.hasPrefix(w + " ") || l.hasSuffix(" " + w) || l.contains(" " + w + " ")
            }
        }
        if has(money) { return .money }
        if has(destructive) { return .destructive }
        if has(send) { return .outward }
        return nil
    }
}
