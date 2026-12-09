import Foundation

/// A routine: the steps of a run that went well, done again without the agent.
/// Text the steps typed is a blank filled in at each run, so nothing typed is kept.
public struct Routine: Codable, Hashable, Sendable, Identifiable {
    public var id: UUID
    public var name: String
    public var steps: [RoutineStep]
    public var created: Date
    public init(id: UUID = UUID(), name: String, steps: [RoutineStep], created: Date = Date()) {
        self.id = id; self.name = name; self.steps = steps; self.created = created
    }
    public var blanks: [String] { Array(Set(steps.flatMap(\.blanks))).sorted() }
}

public struct RoutineStep: Codable, Hashable, Sendable {
    public var tool: String
    public var input: JSONValue
    /// Input keys whose text is asked for at each run.
    public var blanks: [String]
    public init(tool: String, input: JSONValue, blanks: [String]) { self.tool = tool; self.input = input; self.blanks = blanks }

    static let textKeys: Set<String> = ["text", "body", "message", "subject", "input", "value", "content"]

    /// Records a step, blanking typed text.
    public static func record(tool: String, input: JSONValue) -> RoutineStep {
        guard var o = input.objectValue else { return RoutineStep(tool: tool, input: input, blanks: []) }
        var blanks: [String] = []
        for k in o.keys.sorted() where textKeys.contains(k) {
            o[k] = .string("{{\(k)}}"); blanks.append(k)
        }
        return RoutineStep(tool: tool, input: .object(o), blanks: blanks)
    }

    public func filled(_ values: [String: String]) -> JSONValue {
        guard var o = input.objectValue else { return input }
        for k in blanks { o[k] = .string(values[k] ?? "") }
        return .object(o)
    }
}

/// Collects the steps of a run, for "save that as a routine".
public struct RoutineRecorder: Sendable {
    public private(set) var steps: [RoutineStep] = []
    public init() {}
    /// Read-only steps are left out: a routine repeats what was done, not what was looked at.
    public mutating func note(tool: String, input: JSONValue, risk: ToolRisk, succeeded: Bool) {
        guard succeeded, risk != .readOnly, !AgentRunner.builtinToolNames.contains(tool) else { return }
        steps.append(.record(tool: tool, input: input))
    }
}
