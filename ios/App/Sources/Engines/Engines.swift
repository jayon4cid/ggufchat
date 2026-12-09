import Foundation
import BuddyCore

struct BuiltProvider {
    var provider: any LLMProvider
    var model: String
    var maxTokens: Int
    var lite: Bool
    var isLocal: Bool
}

enum EngineError: LocalizedError {
    case missing(String)
    var errorDescription: String? { if case .missing(let m) = self { return m }; return nil }
}

@MainActor
final class Engines {
    static let shared = Engines()

    func key(for c: ServiceConnection) -> String? { Keychain.string(Keychain.serviceKeyAccount(c.id)) }

    func provider(for c: ServiceConnection) -> any LLMProvider {
        switch c.style {
        case .anthropic: return AnthropicProvider(baseURL: c.baseURL, apiKey: key(for: c))
        case .openAI: return OpenAIChatProvider(baseURL: c.baseURL, apiKey: key(for: c))
        }
    }

    func provider(for engine: AgentEngine, model chosen: String?, model app: AppModel) async throws -> BuiltProvider {
        switch engine {
        case .service(let id):
            guard let c = app.state.connections.first(where: { $0.id == id }) else { throw EngineError.missing("This chat's service was removed. Pick another in the model menu.") }
            guard c.enabled else { throw EngineError.missing("\(c.name) is switched off (Settings → Agents and models → \(c.name) → Use this service).") }
            guard let m = chosen ?? c.defaultModel ?? c.models.first?.id else { throw LLMError.noModel }
            return BuiltProvider(provider: provider(for: c), model: m, maxTokens: 8192, lite: false, isLocal: c.isPrivate)
        case .onDevice(let id):
            guard let lm = app.state.localModels.first(where: { $0.id == id }), lm.downloaded else {
                throw EngineError.missing("That model isn't downloaded. Settings → Agents and models → Models on this iPhone.")
            }
            return BuiltProvider(provider: LocalLLMProvider(path: app.store.modelURL(lm).path), model: lm.name, maxTokens: 1024, lite: true, isLocal: true)
        case .remote:
            throw EngineError.missing("Remote agents run through SSH, not here.")
        }
    }

    /// "Small jobs use": the smart reviewer's model.
    func reviewer(model app: AppModel) -> SmartReviewer? {
        let s = app.state.settings
        let conn = s.reviewerConnectionID.flatMap { id in app.state.connections.first { $0.id == id } }
            ?? app.state.connections.first { $0.enabled && $0.style == .anthropic }
            ?? app.state.connections.first { $0.enabled }
        guard let c = conn else { return nil }
        let m = s.reviewerModel ?? (c.style == .anthropic ? (c.models.first { $0.id.contains("haiku") }?.id ?? "claude-haiku-5-5") : (c.defaultModel ?? c.models.first?.id))
        guard let model = m else { return nil }
        return SmartReviewer(provider: provider(for: c), model: model)
    }

    /// Lists a service's models and checks it answers and can call a tool (Buddy's "Checked when you connected").
    func check(_ c: ServiceConnection) async -> (models: [ModelInfo], report: String) {
        var models: [ModelInfo] = []
        var lines: [String] = []
        do {
            switch c.style {
            case .anthropic:
                models = try await AnthropicProvider(baseURL: c.baseURL, apiKey: key(for: c)).listModels().map { ModelInfo(id: $0) }
            case .openAI:
                models = try await OpenAIChatProvider(baseURL: c.baseURL, apiKey: key(for: c)).listModels().map { ModelInfo(id: $0.id, contextLength: $0.contextLength) }
            }
            lines.append("Models: \(models.count) listed.")
        } catch {
            lines.append("Couldn't list models: \(error.localizedDescription)")
        }
        guard let m = c.defaultModel ?? models.first?.id else { return (models, lines.joined(separator: "\n")) }
        let p = provider(for: c)
        do {
            let r = try await p.complete(LLMRequest(model: m, system: "", messages: [.user("Say OK.")], maxTokens: 20))
            lines.append("Answers: yes (\(m): \"\(r.message.plainText.prefix(40))\").")
            let tool = ToolSpec(name: "get_time", description: "Returns the time.", inputSchema: Schema.object([:]))
            let t = try await p.complete(LLMRequest(model: m, system: "Use the tool.", messages: [.user("What time is it? Use get_time.")], tools: [tool], maxTokens: 200))
            lines.append(t.message.toolUses.isEmpty ? "Calls tools: no — this model can't use Buddy's tools." : "Calls tools: yes.")
        } catch {
            lines.append("Test request failed: \(error.localizedDescription)")
        }
        return (models, lines.joined(separator: "\n"))
    }
}

/// A GGUF model on this iPhone, through llama.cpp. Tools go in the prompt (PromptToolFormat).
struct LocalLLMProvider: LLMProvider {
    let path: String

    func stream(_ req: LLMRequest) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        AsyncThrowingStream { cont in
            let task = Task {
                do {
                    let turns = PromptToolFormat.flatten(system: req.system, messages: req.messages, tools: req.tools)
                    let st = ToolCallHoldback()
                    try await LlamaEngine.shared.generate(path: path, turns: turns, maxTokens: req.maxTokens) { piece in
                        for out in st.take(piece) { cont.yield(.textDelta(out)) }
                    }
                    if let rest = st.flush() { cont.yield(.textDelta(rest)) }
                    let full = st.full
                    let parsed = PromptToolFormat.parse(full)
                    for (i, c) in parsed.calls.enumerated() { cont.yield(.toolCall(id: "local_\(i)_\(UUID().uuidString.prefix(6))", name: c.name, input: c.input)) }
                    cont.yield(.stop(reason: parsed.calls.isEmpty ? "end_turn" : "tool_use"))
                    cont.finish()
                } catch { cont.finish(throwing: error) }
            }
            cont.onTermination = { _ in task.cancel() }
        }
    }
}

