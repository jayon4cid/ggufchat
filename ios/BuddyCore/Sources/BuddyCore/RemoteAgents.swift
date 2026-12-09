import Foundation

/// An agent that runs on one of the user's computers over SSH: the iOS stand-in for
/// Buddy's Linux. Claude Code and Codex run there under the user's own plan, exactly
/// as Buddy runs them inside its proot Linux on Android.
public enum RemoteAgentKind: String, Codable, Sendable, CaseIterable {
    case claudeCode
    case codex

    public var title: String { self == .claudeCode ? "Claude Code" : "Codex" }
}

/// How much the remote agent may do on the computer without asking.
public enum RemotePermission: String, Codable, Sendable, CaseIterable {
    /// Reads and looks things up; file edits and commands are refused.
    case readOnly
    /// May edit files in its project folder.
    case editFiles
    /// May do anything (Claude Code's bypassPermissions, Codex's danger-full-access).
    case full

    public var title: String {
        switch self {
        case .readOnly: return "Look only"
        case .editFiles: return "Edit files in the project"
        case .full: return "Anything (no checks)"
        }
    }
}

public struct RemoteAgentCommand {
    /// The shell command line to run on the computer.
    public static func build(kind: RemoteAgentKind, prompt: String, directory: String, sessionID: String?,
                             model: String?, permission: RemotePermission, systemPrompt: String?) -> String {
        var args: [String]
        switch kind {
        case .claudeCode:
            args = ["claude", "-p", prompt, "--output-format", "stream-json", "--verbose"]
            switch permission {
            case .readOnly: args += ["--permission-mode", "default"]
            case .editFiles: args += ["--permission-mode", "acceptEdits"]
            case .full: args += ["--permission-mode", "bypassPermissions"]
            }
            if let s = sessionID, !s.isEmpty { args += ["--resume", s] }
            if let m = model, !m.isEmpty { args += ["--model", m] }
            if let sp = systemPrompt, !sp.isEmpty { args += ["--append-system-prompt", sp] }
        case .codex:
            var base = ["codex", "exec"]
            if let m = model, !m.isEmpty { base += ["-m", m] }
            switch permission {
            case .readOnly: base += ["-s", "read-only"]
            case .editFiles: base += ["-s", "workspace-write"]
            case .full: base += ["-s", "danger-full-access"]
            }
            base += ["--json", "--skip-git-repo-check"]
            if let s = sessionID, !s.isEmpty {
                args = base + ["resume", "--", s, prompt]
            } else {
                // codex exec has no system-prompt flag: the instructions lead the first message.
                let p = (systemPrompt?.isEmpty == false) ? systemPrompt! + "\n\n---\n\nUser message from Buddy:\n" + prompt : prompt
                args = base + ["--", p]
            }
        }
        let dir = directory.isEmpty ? "~" : directory
        let cd = dir == "~" ? "cd" : (dir.hasPrefix("~/") ? "cd ~/" + Shell.quote(String(dir.dropFirst(2))) : "cd " + Shell.quote(dir))
        // A login shell, so ~/.local/bin and the like are on PATH; stdin closed so nothing waits for input.
        let inner = "\(cd) && \(Shell.join(args)) </dev/null"
        return "sh -lc " + Shell.quote(inner)
    }
}

/// One thing a remote agent reported.
public enum RemoteAgentEvent: Equatable, Sendable {
    case session(String)
    case text(String)
    case toolUse(name: String, summary: String)
    case toolResult(text: String, isError: Bool)
    case usage(fiveHour: Double?, sevenDay: Double?)
    case finished(isError: Bool, message: String?, costUSD: Double?)
}

/// Claude Code's `--output-format stream-json` lines.
public struct ClaudeCodeStreamParser {
    public init() {}
    public func parse(line: String) -> [RemoteAgentEvent] {
        guard let j = JSONValue.parse(line) else { return [] }
        switch j["type"]?.stringValue {
        case "system":
            if j["subtype"]?.stringValue == "init", let s = j["session_id"]?.stringValue { return [.session(s)] }
            return []
        case "assistant":
            // Messages from a sub-agent carry parent_tool_use_id; they stay inside its step.
            if let p = j["parent_tool_use_id"], !p.isNull { return [] }
            var out: [RemoteAgentEvent] = []
            for b in j["message"]?["content"]?.arrayValue ?? [] {
                switch b["type"]?.stringValue {
                case "text": if let t = b["text"]?.stringValue, !t.isEmpty { out.append(.text(t)) }
                case "tool_use":
                    let name = b["name"]?.stringValue ?? "tool"
                    out.append(.toolUse(name: name, summary: Self.summarize(name: name, input: b["input"] ?? .null)))
                default: break
                }
            }
            return out
        case "user":
            if let p = j["parent_tool_use_id"], !p.isNull { return [] }
            var out: [RemoteAgentEvent] = []
            for b in j["message"]?["content"]?.arrayValue ?? [] where b["type"]?.stringValue == "tool_result" {
                let text: String
                if let s = b["content"]?.stringValue { text = s }
                else { text = (b["content"]?.arrayValue ?? []).compactMap { $0["text"]?.stringValue }.joined(separator: "\n") }
                out.append(.toolResult(text: text, isError: b["is_error"]?.boolValue ?? false))
            }
            return out
        case "rate_limit_event":
            let w = j["rate_limit_info"]?["unifiedWindows"]
            return [.usage(fiveHour: w?["five_hour"]?["utilization"]?.doubleValue, sevenDay: w?["seven_day"]?["utilization"]?.doubleValue)]
        case "result":
            let isError = j["is_error"]?.boolValue ?? (j["subtype"]?.stringValue != "success")
            var out: [RemoteAgentEvent] = []
            if let s = j["session_id"]?.stringValue { out.append(.session(s)) }
            let msg = isError ? (j["result"]?.stringValue ?? (j["errors"]?.arrayValue?.compactMap(\.stringValue).joined(separator: "\n"))) : nil
            out.append(.finished(isError: isError, message: msg, costUSD: j["total_cost_usd"]?.doubleValue))
            return out
        default:
            return []
        }
    }

    static func summarize(name: String, input: JSONValue) -> String {
        for k in ["command", "description", "file_path", "path", "url", "query", "pattern", "prompt"] {
            if let v = input[k]?.stringValue { return "\(name): \(v.prefix(200))" }
        }
        return name
    }
}

/// Codex's `codex exec --json` lines.
public struct CodexStreamParser {
    public init() {}
    public func parse(line: String) -> [RemoteAgentEvent] {
        guard let j = JSONValue.parse(line) else { return [] }
        switch j["type"]?.stringValue {
        case "thread.started":
            return j["thread_id"]?.stringValue.map { [.session($0)] } ?? []
        case "item.started":
            let it = j["item"]
            switch it?["type"]?.stringValue {
            case "command_execution": return [.toolUse(name: "shell", summary: "shell: \(it?["command"]?.stringValue ?? "")")]
            case "mcp_tool_call":
                let n = "\(it?["server"]?.stringValue ?? "mcp")__\(it?["tool"]?.stringValue ?? "tool")"
                return [.toolUse(name: n, summary: n)]
            case "web_search": return [.toolUse(name: "web_search", summary: "web search: \(it?["query"]?.stringValue ?? "")")]
            default: return []
            }
        case "item.completed":
            let it = j["item"]
            switch it?["type"]?.stringValue {
            case "agent_message": return (it?["text"]?.stringValue).map { [.text($0)] } ?? []
            case "command_execution":
                let code = it?["exit_code"]?.intValue ?? 0
                return [.toolResult(text: it?["aggregated_output"]?.stringValue ?? "", isError: code != 0)]
            case "mcp_tool_call":
                if let e = it?["error"], !e.isNull { return [.toolResult(text: e["message"]?.stringValue ?? e.jsonString, isError: true)] }
                let t = (it?["result"]?["content"]?.arrayValue ?? []).compactMap { $0["text"]?.stringValue }.joined(separator: "\n")
                return [.toolResult(text: t, isError: false)]
            case "file_change":
                let paths = (it?["changes"]?.arrayValue ?? []).compactMap { $0["path"]?.stringValue }
                return [.toolUse(name: "edit", summary: "edited \(paths.joined(separator: ", "))")]
            default: return []
            }
        case "turn.completed":
            return [.finished(isError: false, message: nil, costUSD: nil)]
        case "turn.failed":
            return [.finished(isError: true, message: Self.cleanError(j["error"]?["message"]?.stringValue), costUSD: nil)]
        case "error":
            return []   // turn.failed follows with the same message
        default:
            return []
        }
    }

    /// Codex wraps the service's error JSON in a string: show its message.
    static func cleanError(_ s: String?) -> String? {
        guard let s else { return nil }
        if let j = JSONValue.parse(s), let m = j["error"]?["message"]?.stringValue ?? j["message"]?.stringValue { return m }
        return s
    }
}
