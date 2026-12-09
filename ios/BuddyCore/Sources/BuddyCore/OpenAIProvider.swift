import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// OpenAI's Chat Completions format: OpenAI itself, OpenRouter, Google AI Studio's
/// OpenAI-style address, DeepSeek, Mistral, xAI, Groq, Cerebras, and model servers
/// on your own network (Ollama, LM Studio, llama.cpp's llama-server).
public struct OpenAIChatProvider: LLMProvider {
    public var baseURL: String
    public var apiKey: String?
    public var transport: HTTPTransport
    public var extraHeaders: [String: String]

    public init(baseURL: String, apiKey: String?, transport: HTTPTransport = URLSessionTransport(), extraHeaders: [String: String] = [:]) {
        self.baseURL = baseURL; self.apiKey = apiKey; self.transport = transport; self.extraHeaders = extraHeaders
    }

    /// api.openai.com wants max_completion_tokens; compatible servers still read max_tokens.
    var usesCompletionTokens: Bool { baseURL.contains("api.openai.com") }

    public func body(for req: LLMRequest, stream: Bool) -> JSONValue {
        var msgs: [JSONValue] = []
        if !req.system.isEmpty { msgs.append(["role": "system", "content": .string(req.system)]) }
        for m in req.messages { msgs += Self.encode(m) }
        var o: [String: JSONValue] = ["model": .string(req.model), "messages": .array(msgs), "stream": .bool(stream)]
        o[usesCompletionTokens ? "max_completion_tokens" : "max_tokens"] = .number(Double(req.maxTokens))
        if stream { o["stream_options"] = ["include_usage": true] }
        if let t = req.temperature { o["temperature"] = .number(t) }
        if !req.tools.isEmpty {
            o["tools"] = .array(req.tools.map {
                ["type": "function", "function": ["name": .string($0.name), "description": .string($0.description), "parameters": $0.inputSchema]]
            })
        }
        return .object(o)
    }

    static func imagePart(_ i: LLMImage) -> JSONValue {
        ["type": "image_url", "image_url": ["url": .string("data:\(i.mediaType);base64,\(i.base64)")]]
    }

    /// One LLMMessage can become several chat messages: tool results are their own role,
    /// and pictures from tools follow in a user message (tool messages take text only).
    static func encode(_ m: LLMMessage) -> [JSONValue] {
        switch m.role {
        case .assistant:
            let text = m.plainText
            let calls = m.toolUses.map { u -> JSONValue in
                ["id": .string(u.id), "type": "function", "function": ["name": .string(u.name), "arguments": .string(u.input.jsonString)]]
            }
            var o: [String: JSONValue] = ["role": "assistant", "content": text.isEmpty ? .null : .string(text)]
            if !calls.isEmpty { o["tool_calls"] = .array(calls) }
            return [.object(o)]
        case .user:
            var out: [JSONValue] = []
            var parts: [JSONValue] = []
            var toolImages: [LLMImage] = []
            for b in m.blocks {
                switch b {
                case .text(let t): parts.append(["type": "text", "text": .string(t)])
                case .image(let i): parts.append(imagePart(i))
                case .toolResult(let id, let text, let images, let isError):
                    out.append(["role": "tool", "tool_call_id": .string(id), "content": .string((isError ? "ERROR: " : "") + (text.isEmpty ? "(no output)" : text))])
                    toolImages += images
                case .toolUse: break
                }
            }
            if !toolImages.isEmpty {
                parts.insert(["type": "text", "text": "Pictures returned by the tools above:"], at: 0)
                parts += toolImages.map(imagePart)
            }
            if !parts.isEmpty {
                // Plain text alone goes as a string: some local servers reject content arrays.
                if parts.count == 1, let t = parts[0]["text"]?.stringValue {
                    out.append(["role": "user", "content": .string(t)])
                } else {
                    out.append(["role": "user", "content": .array(parts)])
                }
            }
            return out
        }
    }

    func headers(stream: Bool) -> [String: String] {
        var h = ["Accept": stream ? "text/event-stream" : "application/json"]
        if let k = apiKey, !k.isEmpty { h["Authorization"] = "Bearer \(k)" }
        if baseURL.contains("openrouter.ai") { h["X-Title"] = "Buddy for iOS" }
        for (k, v) in extraHeaders { h[k] = v }
        return h
    }

    public func stream(_ req: LLMRequest) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        AsyncThrowingStream { cont in
            let task = Task {
                do {
                    guard let url = joinURL(baseURL, "chat/completions") else { throw LLMError.badResponse("bad address \(baseURL)") }
                    let r = URLRequest.json(url, body: body(for: req, stream: true), headers: headers(stream: true))
                    let (_, lines) = try await transport.lines(for: r)
                    var parser = OpenAIStreamParser()
                    var sse = SSEParser()
                    for try await line in lines {
                        try Task.checkCancellation()
                        if let ev = sse.feed(line) { for out in try parser.handle(ev.data) { cont.yield(out) } }
                    }
                    if let ev = sse.flush() { for out in try parser.handle(ev.data) { cont.yield(out) } }
                    for out in parser.finish() { cont.yield(out) }
                    cont.finish()
                } catch { cont.finish(throwing: error) }
            }
            cont.onTermination = { _ in task.cancel() }
        }
    }

    /// GET /models: ids and, where the server says, context sizes.
    public func listModels() async throws -> [(id: String, contextLength: Int?)] {
        guard let url = joinURL(baseURL, "models") else { return [] }
        var r = URLRequest(url: url, timeoutInterval: 30)
        for (k, v) in headers(stream: false) { r.setValue(v, forHTTPHeaderField: k) }
        let (d, h) = try await transport.data(for: r)
        guard (200..<300).contains(h.statusCode) else { throw LLMError.http(status: h.statusCode, message: serviceErrorMessage(d)) }
        let items = JSONValue.parse(d)?["data"]?.arrayValue ?? JSONValue.parse(d)?["models"]?.arrayValue ?? []
        return items.compactMap { m in
            guard let id = m["id"]?.stringValue ?? m["name"]?.stringValue else { return nil }
            let ctx = m["context_length"]?.intValue ?? m["meta"]?["n_ctx_train"]?.intValue ?? m["max_context_length"]?.intValue
            return (id, ctx)
        }
    }
}

public struct OpenAIStreamParser {
    struct PendingTool { var id: String; var name: String; var args: String }
    var tools: [Int: PendingTool] = [:]
    var stop = "end_turn"
    var usage: (Int, Int)?
    var inThink = false
    public init() {}

    public mutating func handle(_ data: String) throws -> [LLMStreamEvent] {
        if data == "[DONE]" { return [] }
        guard let j = JSONValue.parse(data) else { return [] }
        if let err = j["error"], !err.isNull {
            throw LLMError.http(status: err["code"]?.intValue ?? 0, message: err["message"]?.stringValue ?? data)
        }
        if let u = j["usage"], !u.isNull {
            usage = (u["prompt_tokens"]?.intValue ?? 0, u["completion_tokens"]?.intValue ?? 0)
        }
        var out: [LLMStreamEvent] = []
        for ch in j["choices"]?.arrayValue ?? [] {
            let d = ch["delta"] ?? ch["message"]
            if let r = d?["reasoning_content"]?.stringValue ?? d?["reasoning"]?.stringValue, !r.isEmpty { out.append(.thinkingDelta(r)) }
            if let t = d?["content"]?.stringValue, !t.isEmpty { out += splitThink(t) }
            for tc in d?["tool_calls"]?.arrayValue ?? [] {
                let idx = tc["index"]?.intValue ?? tools.count
                var p = tools[idx] ?? PendingTool(id: "", name: "", args: "")
                if let id = tc["id"]?.stringValue, !id.isEmpty { p.id = id }
                if let n = tc["function"]?["name"]?.stringValue, !n.isEmpty { p.name += n }
                if let a = tc["function"]?["arguments"]?.stringValue { p.args += a }
                tools[idx] = p
            }
            if let r = ch["finish_reason"]?.stringValue {
                stop = r == "tool_calls" ? "tool_use" : (r == "length" ? "max_tokens" : "end_turn")
            }
        }
        return out
    }

    /// Local reasoning models put <think>…</think> in the content: route it to thinking.
    mutating func splitThink(_ t: String) -> [LLMStreamEvent] {
        var out: [LLMStreamEvent] = []
        var rest = Substring(t)
        while !rest.isEmpty {
            if inThink {
                if let r = rest.range(of: "</think>") {
                    if r.lowerBound > rest.startIndex { out.append(.thinkingDelta(String(rest[..<r.lowerBound]))) }
                    rest = rest[r.upperBound...]; inThink = false
                } else { out.append(.thinkingDelta(String(rest))); rest = "" }
            } else {
                if let r = rest.range(of: "<think>") {
                    if r.lowerBound > rest.startIndex { out.append(.textDelta(String(rest[..<r.lowerBound]))) }
                    rest = rest[r.upperBound...]; inThink = true
                } else { out.append(.textDelta(String(rest))); rest = "" }
            }
        }
        return out
    }

    public mutating func finish() -> [LLMStreamEvent] {
        var out: [LLMStreamEvent] = tools.sorted { $0.key < $1.key }.map { _, t in
            .toolCall(id: t.id.isEmpty ? "call_\(UUID().uuidString.prefix(8))" : t.id, name: t.name,
                      input: t.args.isEmpty ? .object([:]) : (JSONValue.parse(t.args) ?? .object(["_raw": .string(t.args)])))
        }
        if !tools.isEmpty && stop == "end_turn" { stop = "tool_use" }
        tools = [:]
        if let u = usage { out.append(.usage(input: u.0, output: u.1)) }
        out.append(.stop(reason: stop))
        return out
    }
}
