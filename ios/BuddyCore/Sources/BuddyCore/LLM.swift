import Foundation

/// An image sent to or returned from a model.
public struct LLMImage: Codable, Hashable, Sendable {
    public var mediaType: String
    public var base64: String
    public init(mediaType: String, base64: String) { self.mediaType = mediaType; self.base64 = base64 }
    public init(mediaType: String, data: Data) { self.mediaType = mediaType; self.base64 = data.base64EncodedString() }
}

/// One block of a model conversation.
public enum LLMBlock: Codable, Hashable, Sendable {
    case text(String)
    case image(LLMImage)
    case toolUse(id: String, name: String, input: JSONValue)
    case toolResult(toolUseID: String, text: String, images: [LLMImage], isError: Bool)

    public var text: String? { if case .text(let t) = self { return t }; return nil }
}

public enum LLMRole: String, Codable, Hashable, Sendable { case user, assistant }

public struct LLMMessage: Codable, Hashable, Sendable {
    public var role: LLMRole
    public var blocks: [LLMBlock]
    public init(role: LLMRole, blocks: [LLMBlock]) { self.role = role; self.blocks = blocks }
    public static func user(_ text: String) -> LLMMessage { .init(role: .user, blocks: [.text(text)]) }
    public static func assistant(_ text: String) -> LLMMessage { .init(role: .assistant, blocks: [.text(text)]) }

    /// All text blocks joined.
    public var plainText: String { blocks.compactMap(\.text).joined(separator: "\n") }
    public var toolUses: [(id: String, name: String, input: JSONValue)] {
        blocks.compactMap { if case let .toolUse(id, name, input) = $0 { return (id, name, input) }; return nil }
    }
}

/// What a tool looks like to a model.
public struct ToolSpec: Codable, Hashable, Sendable {
    public var name: String
    public var description: String
    public var inputSchema: JSONValue
    public init(name: String, description: String, inputSchema: JSONValue) {
        self.name = name; self.description = description; self.inputSchema = inputSchema
    }
}

public struct LLMRequest: Sendable {
    public var model: String
    public var system: String
    public var messages: [LLMMessage]
    public var tools: [ToolSpec]
    public var maxTokens: Int
    public var temperature: Double?
    public init(model: String, system: String, messages: [LLMMessage], tools: [ToolSpec] = [], maxTokens: Int = 4096, temperature: Double? = nil) {
        self.model = model; self.system = system; self.messages = messages; self.tools = tools
        self.maxTokens = maxTokens; self.temperature = temperature
    }
}

public enum LLMStreamEvent: Sendable, Equatable {
    case textDelta(String)
    case thinkingDelta(String)
    case toolCall(id: String, name: String, input: JSONValue)
    case usage(input: Int, output: Int)
    case stop(reason: String)
}

public enum LLMError: Error, LocalizedError, Equatable {
    case http(status: Int, message: String)
    case badResponse(String)
    case noModel
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .http(let s, let m): return "The service answered \(s): \(m)"
        case .badResponse(let m): return "Unexpected answer from the service: \(m)"
        case .noModel: return "No model is set for this chat."
        case .cancelled: return "Stopped."
        }
    }
}

/// Anything that can answer a conversation, streamed.
public protocol LLMProvider: Sendable {
    func stream(_ request: LLMRequest) -> AsyncThrowingStream<LLMStreamEvent, Error>
}

extension LLMProvider {
    /// Collects a whole answer (used by the smart reviewer and tests).
    public func complete(_ request: LLMRequest) async throws -> (message: LLMMessage, stopReason: String) {
        var text = ""
        var blocks: [LLMBlock] = []
        var stop = "end_turn"
        for try await ev in stream(request) {
            switch ev {
            case .textDelta(let t): text += t
            case .toolCall(let id, let name, let input):
                if !text.isEmpty { blocks.append(.text(text)); text = "" }
                blocks.append(.toolUse(id: id, name: name, input: input))
            case .stop(let r): stop = r
            default: break
            }
        }
        if !text.isEmpty { blocks.append(.text(text)) }
        return (LLMMessage(role: .assistant, blocks: blocks), stop)
    }
}

/// Error-text helper shared by providers: pulls `error.message` out of a JSON error body.
public func serviceErrorMessage(_ data: Data) -> String {
    if let j = JSONValue.parse(data) {
        if let m = j["error"]?["message"]?.stringValue { return m }
        if let m = j["error"]?.stringValue { return m }
        if let m = j["message"]?.stringValue { return m }
        if let m = j["detail"]?.stringValue { return m }
    }
    return String(decoding: data.prefix(500), as: UTF8.self)
}
