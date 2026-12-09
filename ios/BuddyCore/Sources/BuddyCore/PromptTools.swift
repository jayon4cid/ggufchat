import Foundation

/// Tool calling for models on this phone: the tools go into the prompt and the model
/// answers with <tool_call>{"name": …, "arguments": {…}}</tool_call>, the format Qwen,
/// Gemma and Llama instruct models are trained on or follow well.
public enum PromptToolFormat {
    public static func toolsPrompt(_ tools: [ToolSpec]) -> String {
        guard !tools.isEmpty else { return "" }
        var s = """

        # Tools

        You may call one or more tools. For each call, write exactly:
        <tool_call>
        {"name": "<tool name>", "arguments": {<arguments as JSON>}}
        </tool_call>
        Then stop and wait: the results come back in a message starting with <tool_response>.
        Available tools:
        """
        for t in tools {
            s += "\n- \(t.name): \(t.description)\n  arguments: \(t.inputSchema["properties"]?.jsonString ?? "{}")"
            if let r = t.inputSchema["required"]?.arrayValue, !r.isEmpty { s += " (required: \(r.compactMap(\.stringValue).joined(separator: ", ")))" }
        }
        return s
    }

    /// Splits a model's answer into text and tool calls.
    public static func parse(_ output: String) -> (text: String, calls: [(name: String, input: JSONValue)]) {
        var text = ""
        var calls: [(String, JSONValue)] = []
        var rest = Substring(output)
        while let open = rest.range(of: "<tool_call>") {
            text += rest[..<open.lowerBound]
            let after = rest[open.upperBound...]
            let close = after.range(of: "</tool_call>")
            let body = close.map { after[..<$0.lowerBound] } ?? after
            if let j = JSONValue.parse(String(body).trimmingCharacters(in: .whitespacesAndNewlines)), let n = j["name"]?.stringValue {
                calls.append((n, j["arguments"] ?? j["parameters"] ?? .object([:])))
            }
            rest = close.map { after[$0.upperBound...] } ?? ""
        }
        text += rest
        // Some small models skip the tags and answer with bare JSON.
        if calls.isEmpty {
            let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
            if t.hasPrefix("{"), let j = JSONValue.parse(t), let n = j["name"]?.stringValue, j["arguments"] != nil {
                return ("", [(n, j["arguments"]!)])
            }
        }
        return (text.trimmingCharacters(in: .whitespacesAndNewlines), calls)
    }

    /// The conversation as plain role/content pairs for a chat template.
    public static func flatten(system: String, messages: [LLMMessage], tools: [ToolSpec]) -> [(role: String, content: String)] {
        var out: [(String, String)] = [("system", system + toolsPrompt(tools))]
        for m in messages {
            var parts: [String] = []
            var results: [String] = []
            for b in m.blocks {
                switch b {
                case .text(let t): parts.append(t)
                case .image: parts.append("[a picture the model can't see]")
                case .toolUse(_, let name, let input):
                    parts.append("<tool_call>\n{\"name\": \"\(name)\", \"arguments\": \(input.jsonString)}\n</tool_call>")
                case .toolResult(_, let text, _, let isError):
                    results.append("<tool_response>\n\(isError ? "ERROR: " : "")\(text)\n</tool_response>")
                }
            }
            if !results.isEmpty { out.append(("user", results.joined(separator: "\n"))) }
            if !parts.isEmpty { out.append((m.role.rawValue, parts.joined(separator: "\n"))) }
        }
        return out
    }
}

/// Lite mode: a dozen tools at first, the rest in groups the agent loads when needed.
public enum LiteMode {
    public static let starterTools: Set<String> = ["confirm", "ask", "device_info", "open_url", "set_alarm", "start_timer",
                                                  "calendar_events", "notify", "schedule_message", "web_fetch", "run_shortcut", "clipboard_write"]
}

/// Streams a local model's text while holding back anything that may be the start of a tool call.
public final class ToolCallHoldback: @unchecked Sendable {
    private let lock = NSLock()
    private var holdback = ""
    public private(set) var full = ""
    private var inCall = false
    private static let tag = "<tool_call>"

    public init() {}

    public func take(_ piece: String) -> [String] {
        lock.lock(); defer { lock.unlock() }
        full += piece
        guard !inCall else { return [] }
        holdback += piece
        if let r = holdback.range(of: Self.tag) {
            let before = String(holdback[..<r.lowerBound])
            inCall = true; holdback = ""
            return before.isEmpty ? [] : [before]
        }
        let keep = (0...min(Self.tag.count, holdback.count)).reversed().first { $0 == 0 || Self.tag.hasPrefix(String(holdback.suffix($0))) } ?? 0
        let out = String(holdback.dropLast(keep))
        holdback = String(holdback.suffix(keep))
        return out.isEmpty ? [] : [out]
    }

    public func flush() -> String? {
        lock.lock(); defer { lock.unlock() }
        guard !inCall, !holdback.isEmpty else { return nil }
        defer { holdback = "" }
        return holdback
    }
}
