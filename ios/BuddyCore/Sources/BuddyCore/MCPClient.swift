import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// A remote MCP server reached over HTTP (Streamable HTTP transport).
/// Only servers at an address work on iOS, as in Buddy: an app can't start one as a command.
public struct MCPServerConfig: Codable, Hashable, Sendable, Identifiable {
    public var id: UUID
    public var name: String
    public var url: String
    /// Keychain reference for the key; the key itself never goes into backups or exports.
    public var hasKey: Bool
    public var enabled: Bool
    public init(id: UUID = UUID(), name: String, url: String, hasKey: Bool = false, enabled: Bool = true) {
        self.id = id; self.name = name; self.url = url; self.hasKey = hasKey; self.enabled = enabled
    }

    /// `{"mcpServers": {...}}` as other MCP clients keep it (without keys).
    public static func exportJSON(_ servers: [MCPServerConfig]) -> String {
        var o: [String: JSONValue] = [:]
        for s in servers { o[s.name] = ["type": "http", "url": .string(s.url)] }
        let e = JSONEncoder(); e.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return String(decoding: (try? e.encode(JSONValue.object(["mcpServers": .object(o)]))) ?? Data(), as: UTF8.self)
    }

    /// Reads `mcpServers` JSON; servers that run as a command are skipped (returned by name).
    public static func importJSON(_ text: String) -> (servers: [MCPServerConfig], skipped: [String]) {
        guard let j = JSONValue.parse(text), let o = (j["mcpServers"] ?? j["servers"] ?? j).objectValue else { return ([], []) }
        var out: [MCPServerConfig] = []; var skipped: [String] = []
        for (name, v) in o.sorted(by: { $0.key < $1.key }) {
            if let u = v["url"]?.stringValue ?? v["serverUrl"]?.stringValue { out.append(MCPServerConfig(name: name, url: u)) }
            else { skipped.append(name) }
        }
        return (out, skipped)
    }
}

public struct MCPToolInfo: Codable, Hashable, Sendable {
    public var name: String
    public var description: String
    public var inputSchema: JSONValue
}

public enum MCPError: Error, LocalizedError {
    case server(String)
    case noResponse
    public var errorDescription: String? {
        switch self {
        case .server(let m): return m
        case .noResponse: return "The MCP server sent no answer."
        }
    }
}

public actor MCPClient {
    public let url: URL
    let apiKey: String?
    let transport: HTTPTransport
    var sessionID: String?
    var nextID = 1
    var initialized = false
    public static let protocolVersion = "2025-06-18"

    public init(url: URL, apiKey: String?, transport: HTTPTransport = URLSessionTransport()) {
        self.url = url; self.apiKey = apiKey; self.transport = transport
    }

    func request(_ method: String, params: JSONValue?, notification: Bool = false) async throws -> JSONValue? {
        var body: [String: JSONValue] = ["jsonrpc": "2.0", "method": .string(method)]
        if let p = params { body["params"] = p }
        let id = nextID
        if !notification { body["id"] = .number(Double(id)); nextID += 1 }
        var r = URLRequest.json(url, body: .object(body), headers: [
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": Self.protocolVersion,
        ], timeout: 600)
        if let k = apiKey, !k.isEmpty { r.setValue("Bearer \(k)", forHTTPHeaderField: "Authorization") }
        if let s = sessionID { r.setValue(s, forHTTPHeaderField: "Mcp-Session-Id") }
        let (data, h) = try await transport.data(for: r)
        if let s = h.value(forHTTPHeaderField: "Mcp-Session-Id") { sessionID = s }
        guard (200..<300).contains(h.statusCode) else {
            throw MCPError.server("HTTP \(h.statusCode): \(serviceErrorMessage(data))")
        }
        if notification { return nil }
        let ctype = h.value(forHTTPHeaderField: "Content-Type") ?? ""
        let messages: [JSONValue]
        if ctype.contains("text/event-stream") {
            var sse = SSEParser(); var found: [JSONValue] = []
            for line in String(decoding: data, as: UTF8.self).split(separator: "\n", omittingEmptySubsequences: false) {
                if let ev = sse.feed(String(line)), let j = JSONValue.parse(ev.data) { found.append(j) }
            }
            if let ev = sse.flush(), let j = JSONValue.parse(ev.data) { found.append(j) }
            messages = found
        } else {
            guard let j = JSONValue.parse(data) else { throw MCPError.noResponse }
            messages = j.arrayValue ?? [j]
        }
        guard let resp = messages.first(where: { $0["id"]?.intValue == id }) else { throw MCPError.noResponse }
        if let e = resp["error"], !e.isNull { throw MCPError.server(e["message"]?.stringValue ?? e.jsonString) }
        return resp["result"]
    }

    public func initialize() async throws {
        guard !initialized else { return }
        _ = try await request("initialize", params: [
            "protocolVersion": .string(Self.protocolVersion),
            "capabilities": .object([:]),
            "clientInfo": ["name": "Buddy for iOS", "version": "1.0"],
        ])
        _ = try await request("notifications/initialized", params: nil, notification: true)
        initialized = true
    }

    public func listTools() async throws -> [MCPToolInfo] {
        try await initialize()
        var out: [MCPToolInfo] = []
        var cursor: String?
        repeat {
            let r = try await request("tools/list", params: cursor.map { ["cursor": .string($0)] } ?? .object([:]))
            for t in r?["tools"]?.arrayValue ?? [] {
                guard let n = t["name"]?.stringValue else { continue }
                out.append(MCPToolInfo(name: n, description: t["description"]?.stringValue ?? "", inputSchema: t["inputSchema"] ?? Schema.object([:])))
            }
            cursor = r?["nextCursor"]?.stringValue
        } while cursor != nil && out.count < 2000
        return out
    }

    public func callTool(_ name: String, arguments: JSONValue) async throws -> ToolOutput {
        try await initialize()
        let r = try await request("tools/call", params: ["name": .string(name), "arguments": arguments.objectValue != nil ? arguments : .object([:])])
        var texts: [String] = []; var images: [LLMImage] = []
        for c in r?["content"]?.arrayValue ?? [] {
            switch c["type"]?.stringValue {
            case "text": texts.append(c["text"]?.stringValue ?? "")
            case "image": if let d = c["data"]?.stringValue { images.append(LLMImage(mediaType: c["mimeType"]?.stringValue ?? "image/png", base64: d)) }
            case "resource": texts.append(c["resource"]?["text"]?.stringValue ?? c.jsonString)
            default: texts.append(c.jsonString)
            }
        }
        if texts.isEmpty, let s = r?["structuredContent"], !s.isNull { texts.append(s.jsonString) }
        return ToolOutput(texts.joined(separator: "\n"), images: images, isError: r?["isError"]?.boolValue ?? false)
    }
}

/// An MCP server's tool as an agent tool. Named `<server>__<tool>`. These act outside the
/// phone, so Buddy's cards don't cover them (as in Buddy): add only servers you trust.
public struct MCPAgentTool: AgentTool {
    public let spec: ToolSpec
    public let group: String
    let client: MCPClient
    let remoteName: String

    public init(server: String, info: MCPToolInfo, client: MCPClient) {
        let safe = server.lowercased().map { $0.isLetter || $0.isNumber ? $0 : "_" }
        self.spec = ToolSpec(name: String(safe) + "__" + info.name, description: "[\(server)] " + info.description, inputSchema: info.inputSchema)
        self.group = "MCP: \(server)"
        self.client = client
        self.remoteName = info.name
    }
    public func risk(for input: JSONValue) -> ToolRisk { .local }
    public func run(_ input: JSONValue, context: ToolContext) async throws -> ToolOutput {
        try await client.callTool(remoteName, arguments: input)
    }
}
