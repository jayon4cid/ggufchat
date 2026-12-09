import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Anthropic's Messages API (and any service with an Anthropic-style address).
public struct AnthropicProvider: LLMProvider {
    public var baseURL: String
    public var apiKey: String?
    public var transport: HTTPTransport
    public var extraHeaders: [String: String]

    public init(baseURL: String = "https://api.anthropic.com", apiKey: String?, transport: HTTPTransport = URLSessionTransport(), extraHeaders: [String: String] = [:]) {
        self.baseURL = baseURL; self.apiKey = apiKey; self.transport = transport; self.extraHeaders = extraHeaders
    }

    public static func body(for req: LLMRequest, stream: Bool) -> JSONValue {
        var o: [String: JSONValue] = [
            "model": .string(req.model),
            "max_tokens": .number(Double(req.maxTokens)),
            "messages": .array(req.messages.map(encode)),
            "stream": .bool(stream),
        ]
        if !req.system.isEmpty { o["system"] = .string(req.system) }
        if let t = req.temperature { o["temperature"] = .number(t) }
        if !req.tools.isEmpty {
            o["tools"] = .array(req.tools.map { ["name": .string($0.name), "description": .string($0.description), "input_schema": $0.inputSchema] })
        }
        return .object(o)
    }

    static func encode(_ m: LLMMessage) -> JSONValue {
        .object(["role": .string(m.role.rawValue), "content": .array(m.blocks.map(encodeBlock))])
    }

    static func imageJSON(_ i: LLMImage) -> JSONValue {
        ["type": "image", "source": ["type": "base64", "media_type": .string(i.mediaType), "data": .string(i.base64)]]
    }

    static func encodeBlock(_ b: LLMBlock) -> JSONValue {
        switch b {
        case .text(let t): return ["type": "text", "text": .string(t.isEmpty ? " " : t)]
        case .image(let i): return imageJSON(i)
        case .toolUse(let id, let name, let input):
            return ["type": "tool_use", "id": .string(id), "name": .string(name), "input": input.objectValue != nil ? input : .object([:])]
        case .toolResult(let id, let text, let images, let isError):
            var content: [JSONValue] = [["type": "text", "text": .string(text.isEmpty ? "(no output)" : text)]]
            content += images.map(imageJSON)
            return ["type": "tool_result", "tool_use_id": .string(id), "content": .array(content), "is_error": .bool(isError)]
        }
    }

    func makeRequest(_ req: LLMRequest, stream: Bool) throws -> URLRequest {
        guard let url = joinURL(baseURL, "v1/messages") else { throw LLMError.badResponse("bad address \(baseURL)") }
        var h = ["anthropic-version": "2023-06-01", "Accept": stream ? "text/event-stream" : "application/json"]
        if let k = apiKey, !k.isEmpty { h["x-api-key"] = k }
        for (k, v) in extraHeaders { h[k] = v }
        return URLRequest.json(url, body: Self.body(for: req, stream: stream), headers: h)
    }

    public func stream(_ req: LLMRequest) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        AsyncThrowingStream { cont in
            let task = Task {
                do {
                    let (_, lines) = try await transport.lines(for: try makeRequest(req, stream: true))
                    var parser = AnthropicStreamParser()
                    var sse = SSEParser()
                    for try await line in lines {
                        try Task.checkCancellation()
                        if let ev = sse.feed(line) { for out in try parser.handle(event: ev.event, data: ev.data) { cont.yield(out) } }
                    }
                    if let ev = sse.flush() { for out in try parser.handle(event: ev.event, data: ev.data) { cont.yield(out) } }
                    for out in parser.finish() { cont.yield(out) }
                    cont.finish()
                } catch { cont.finish(throwing: error) }
            }
            cont.onTermination = { _ in task.cancel() }
        }
    }

    /// GET /v1/models: the service's model ids.
    public func listModels() async throws -> [String] {
        guard let url = joinURL(baseURL, "v1/models?limit=1000") else { return [] }
        var r = URLRequest(url: url, timeoutInterval: 30)
        r.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
        if let k = apiKey, !k.isEmpty { r.setValue(k, forHTTPHeaderField: "x-api-key") }
        let (d, h) = try await transport.data(for: r)
        guard (200..<300).contains(h.statusCode) else { throw LLMError.http(status: h.statusCode, message: serviceErrorMessage(d)) }
        return JSONValue.parse(d)?["data"]?.arrayValue?.compactMap { $0["id"]?.stringValue } ?? []
    }
}

/// Turns Anthropic's stream events into LLMStreamEvents.
public struct AnthropicStreamParser {
    struct PendingTool { var id: String; var name: String; var json: String }
    var tools: [Int: PendingTool] = [:]
    var stopReason = "end_turn"
    var inputTokens = 0
    var outputTokens = 0
    public init() {}

    public mutating func handle(event: String?, data: String) throws -> [LLMStreamEvent] {
        guard let j = JSONValue.parse(data) else { return [] }
        let type = j["type"]?.stringValue ?? event ?? ""
        switch type {
        case "message_start":
            inputTokens = j["message"]?["usage"]?["input_tokens"]?.intValue ?? 0
            return []
        case "content_block_start":
            let idx = j["index"]?.intValue ?? 0
            let cb = j["content_block"]
            if cb?["type"]?.stringValue == "tool_use" {
                tools[idx] = PendingTool(id: cb?["id"]?.stringValue ?? UUID().uuidString, name: cb?["name"]?.stringValue ?? "", json: "")
            } else if cb?["type"]?.stringValue == "text", let t = cb?["text"]?.stringValue, !t.isEmpty {
                return [.textDelta(t)]
            }
            return []
        case "content_block_delta":
            let idx = j["index"]?.intValue ?? 0
            let d = j["delta"]
            switch d?["type"]?.stringValue {
            case "text_delta": return [.textDelta(d?["text"]?.stringValue ?? "")]
            case "thinking_delta": return [.thinkingDelta(d?["thinking"]?.stringValue ?? "")]
            case "input_json_delta": tools[idx]?.json += d?["partial_json"]?.stringValue ?? ""; return []
            default: return []
            }
        case "content_block_stop":
            let idx = j["index"]?.intValue ?? 0
            if let t = tools.removeValue(forKey: idx) {
                let input = t.json.isEmpty ? JSONValue.object([:]) : (JSONValue.parse(t.json) ?? .object([:]))
                return [.toolCall(id: t.id, name: t.name, input: input)]
            }
            return []
        case "message_delta":
            if let r = j["delta"]?["stop_reason"]?.stringValue { stopReason = r }
            if let o = j["usage"]?["output_tokens"]?.intValue { outputTokens = o }
            return []
        case "error":
            throw LLMError.http(status: 0, message: j["error"]?["message"]?.stringValue ?? data)
        default:
            return []
        }
    }

    public mutating func finish() -> [LLMStreamEvent] {
        var out: [LLMStreamEvent] = tools.sorted { $0.key < $1.key }.map { _, t in
            .toolCall(id: t.id, name: t.name, input: JSONValue.parse(t.json) ?? .object([:]))
        }
        tools = [:]
        out.append(.usage(input: inputTokens, output: outputTokens))
        out.append(.stop(reason: stopReason))
        return out
    }
}
