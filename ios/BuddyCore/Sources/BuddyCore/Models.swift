import Foundation

/// What runs a chat.
public enum AgentEngine: Codable, Hashable, Sendable {
    /// A service at an address (API key or a server of your own), driven by Buddy's own agent loop.
    case service(connectionID: UUID)
    /// A GGUF model on this iPhone (llama.cpp).
    case onDevice(modelID: UUID)
    /// Claude Code or Codex on one of your computers, over SSH, on your own plan.
    case remote(computerID: UUID, kind: RemoteAgentKind)
}

public struct Attachment: Codable, Hashable, Sendable, Identifiable {
    public var id: UUID
    public var fileName: String
    public var mediaType: String
    public var size: Int
    public init(id: UUID = UUID(), fileName: String, mediaType: String, size: Int) {
        self.id = id; self.fileName = fileName; self.mediaType = mediaType; self.size = size
    }
    public var isImage: Bool { mediaType.hasPrefix("image/") }
    /// What the model itself can read.
    public static let maxBytes = 25 * 1024 * 1024
    public static let maxImageSide = 2048
}

public enum CardState: String, Codable, Sendable { case waiting, approved, denied, changed, expired }

public enum ChatItemKind: Codable, Hashable, Sendable {
    case user(text: String, attachments: [Attachment])
    case assistant(text: String, member: String?)
    case tool(name: String, summary: String, output: String, isError: Bool)
    case note(String)
    case error(String)
    case approval(ApprovalRequest, state: CardState, change: String?)
    case question(QuestionRequest, answer: String?)
}

public struct ChatItem: Codable, Hashable, Sendable, Identifiable {
    public var id: UUID
    public var date: Date
    public var kind: ChatItemKind
    public init(id: UUID = UUID(), date: Date = Date(), kind: ChatItemKind) { self.id = id; self.date = date; self.kind = kind }

    /// The words a search looks at.
    public var searchableText: String {
        switch kind {
        case .user(let t, _): return t
        case .assistant(let t, _): return t
        case .note(let t), .error(let t): return t
        case .tool(let n, let s, _, _): return n + " " + s
        case .approval(let r, _, _): return r.detail
        case .question(let q, let a): return q.question + " " + (a ?? "")
        }
    }
}

public enum TeamShape: String, Codable, Sendable, CaseIterable {
    case leaderWorkers, pipeline, doerChecker, parallelGoals
    public var title: String {
        switch self {
        case .leaderWorkers: return "Leader + workers"
        case .pipeline: return "Pipeline"
        case .doerChecker: return "Doer + checker"
        case .parallelGoals: return "Doers with their own goals"
        }
    }
}

public struct TeamMember: Codable, Hashable, Sendable, Identifiable {
    public var id: UUID
    public var name: String
    public var role: String
    public var engine: AgentEngine?
    public var model: String?
    public var readOnly: Bool
    public var history: [LLMMessage]
    public init(id: UUID = UUID(), name: String, role: String, engine: AgentEngine? = nil, model: String? = nil, readOnly: Bool = true) {
        self.id = id; self.name = name; self.role = role; self.engine = engine; self.model = model; self.readOnly = readOnly; self.history = []
    }
}

public struct TeamConfig: Codable, Hashable, Sendable {
    public var shape: TeamShape
    public var members: [TeamMember]
    public var rules: [String]
    public init(shape: TeamShape, members: [TeamMember], rules: [String] = []) { self.shape = shape; self.members = members; self.rules = rules }
}

public struct Chat: Codable, Hashable, Sendable, Identifiable {
    public var id: UUID
    public var title: String
    public var created: Date
    public var updated: Date
    public var pinned: Bool
    public var archived: Bool
    public var incognito: Bool
    public var unread: Bool
    public var engine: AgentEngine?
    public var model: String?
    public var approvalMode: ChatApprovalMode
    public var lite: Bool
    /// Per-chat tool switches ("this chat only"); missing: same as Settings.
    public var toolOverrides: [String: Bool]
    /// Targets allowed without asking until the task ends.
    public var allowedWithoutAsking: Set<String>
    public var remoteSessionID: String?
    public var remoteDirectory: String?
    public var remotePermission: RemotePermission
    public var team: TeamConfig?
    public var items: [ChatItem]
    /// The conversation as the model sees it.
    public var history: [LLMMessage]
    public var draft: String

    public init(id: UUID = UUID(), title: String = "New chat", engine: AgentEngine? = nil, model: String? = nil) {
        self.id = id; self.title = title; self.created = Date(); self.updated = Date()
        self.pinned = false; self.archived = false; self.incognito = false; self.unread = false
        self.engine = engine; self.model = model; self.approvalMode = .ask; self.lite = false
        self.toolOverrides = [:]; self.allowedWithoutAsking = []
        self.remoteSessionID = nil; self.remoteDirectory = nil; self.remotePermission = .readOnly
        self.team = nil; self.items = []; self.history = []; self.draft = ""
    }

    /// A chat keeps its latest 2,000 messages (tool steps count).
    public static let maxItems = 2000

    public mutating func append(_ kind: ChatItemKind) {
        items.append(ChatItem(kind: kind))
        if items.count > Self.maxItems { items.removeFirst(items.count - Self.maxItems) }
        updated = Date()
    }

    /// A title from the first message, as Buddy does.
    public static func title(from text: String) -> String {
        let one = text.split(whereSeparator: \.isNewline).first.map(String.init) ?? text
        let t = one.trimmingCharacters(in: .whitespaces)
        return t.count > 48 ? String(t.prefix(47)) + "…" : (t.isEmpty ? "New chat" : t)
    }

    /// The model-facing history is cut back when it grows too long (keeps whole turns).
    public mutating func trimHistory(maxMessages: Int = 200) {
        guard history.count > maxMessages else { return }
        var cut = history.count - maxMessages
        // Never start on a tool result: move forward to a plain user message.
        while cut < history.count {
            let m = history[cut]
            if m.role == .user, !m.blocks.contains(where: { if case .toolResult = $0 { return true }; return false }) { break }
            cut += 1
        }
        if cut < history.count { history.removeFirst(cut) }
    }

    /// Text of the chat so far, for switching agents (up to ~60 KB, the end kept).
    public func transcriptForHandOver(limit: Int = 60_000) -> String {
        var lines: [String] = []
        for i in items {
            switch i.kind {
            case .user(let t, _): lines.append("User: \(t)")
            case .assistant(let t, let m): lines.append("\(m ?? "Assistant"): \(t)")
            default: break
            }
        }
        var s = lines.joined(separator: "\n\n")
        if s.count > limit { s = "…" + String(s.suffix(limit)) }
        return s
    }
}

// MARK: services

public enum ServiceStyle: String, Codable, Sendable { case anthropic, openAI }

public enum CostKind: String, Codable, Sendable {
    case payPerUse, free, privateServer, offline
    public var title: String {
        switch self {
        case .payPerUse: return "Pay per use"
        case .free: return "Free"
        case .privateServer: return "Private"
        case .offline: return "Offline"
        }
    }
}

public struct ModelInfo: Codable, Hashable, Sendable, Identifiable {
    public var id: String
    public var contextLength: Int?
    public init(id: String, contextLength: Int? = nil) { self.id = id; self.contextLength = contextLength }
}

public struct ServicePreset: Hashable, Sendable, Identifiable {
    public var id: String
    public var name: String
    public var style: ServiceStyle
    public var baseURL: String
    public var needsKey: Bool
    public var isServer: Bool
    public var keyPage: String?
    public var note: String
    public var suggestedModel: String?
    public var cost: CostKind

    /// Buddy's API keys and Servers tabs. Notes are the services' own descriptions in brief.
    public static let all: [ServicePreset] = [
        .init(id: "anthropic", name: "Anthropic", style: .anthropic, baseURL: "https://api.anthropic.com", needsKey: true, isServer: false,
              keyPage: "https://console.anthropic.com/settings/keys", note: "Claude models, from the company that makes them.", suggestedModel: "claude-sonnet-5-5", cost: .payPerUse),
        .init(id: "openai", name: "OpenAI", style: .openAI, baseURL: "https://api.openai.com/v1", needsKey: true, isServer: false,
              keyPage: "https://platform.openai.com/api-keys", note: "GPT models, from the company that makes them.", suggestedModel: nil, cost: .payPerUse),
        .init(id: "openrouter", name: "OpenRouter", style: .openAI, baseURL: "https://openrouter.ai/api/v1", needsKey: true, isServer: false,
              keyPage: "https://openrouter.ai/keys", note: "Many companies' models behind one key, some free.", suggestedModel: nil, cost: .payPerUse),
        .init(id: "google", name: "Google AI Studio", style: .openAI, baseURL: "https://generativelanguage.googleapis.com/v1beta/openai", needsKey: true, isServer: false,
              keyPage: "https://aistudio.google.com/apikey", note: "Gemini models; has a free tier.", suggestedModel: nil, cost: .payPerUse),
        .init(id: "deepseek", name: "DeepSeek", style: .openAI, baseURL: "https://api.deepseek.com/v1", needsKey: true, isServer: false,
              keyPage: "https://platform.deepseek.com/api_keys", note: "DeepSeek's models.", suggestedModel: "deepseek-chat", cost: .payPerUse),
        .init(id: "mistral", name: "Mistral", style: .openAI, baseURL: "https://api.mistral.ai/v1", needsKey: true, isServer: false,
              keyPage: "https://console.mistral.ai/api-keys", note: "Mistral's models.", suggestedModel: nil, cost: .payPerUse),
        .init(id: "xai", name: "xAI", style: .openAI, baseURL: "https://api.x.ai/v1", needsKey: true, isServer: false,
              keyPage: "https://console.x.ai", note: "Grok models.", suggestedModel: nil, cost: .payPerUse),
        .init(id: "groq", name: "Groq", style: .openAI, baseURL: "https://api.groq.com/openai/v1", needsKey: true, isServer: false,
              keyPage: "https://console.groq.com/keys", note: "Fast open models.", suggestedModel: nil, cost: .payPerUse),
        .init(id: "cerebras", name: "Cerebras", style: .openAI, baseURL: "https://api.cerebras.ai/v1", needsKey: true, isServer: false,
              keyPage: "https://cloud.cerebras.ai", note: "Fast open models.", suggestedModel: nil, cost: .payPerUse),
        .init(id: "ollama", name: "Ollama", style: .openAI, baseURL: "http://192.168.1.10:11434/v1", needsKey: false, isServer: true,
              keyPage: nil, note: "On a computer on your network: put its address in place of 192.168.1.10.", suggestedModel: nil, cost: .privateServer),
        .init(id: "lmstudio", name: "LM Studio", style: .openAI, baseURL: "http://192.168.1.10:1234/v1", needsKey: false, isServer: true,
              keyPage: nil, note: "Turn on \"Serve on Local Network\" in LM Studio.", suggestedModel: nil, cost: .privateServer),
        .init(id: "llamacpp", name: "llama.cpp server", style: .openAI, baseURL: "http://192.168.1.10:8080/v1", needsKey: false, isServer: true,
              keyPage: nil, note: "llama-server started with --host 0.0.0.0.", suggestedModel: nil, cost: .privateServer),
        .init(id: "custom-openai", name: "Another service (OpenAI-style)", style: .openAI, baseURL: "https://", needsKey: true, isServer: false,
              keyPage: nil, note: "Any service that speaks OpenAI's Chat Completions.", suggestedModel: nil, cost: .payPerUse),
        .init(id: "custom-anthropic", name: "Another service (Anthropic-style)", style: .anthropic, baseURL: "https://", needsKey: true, isServer: false,
              keyPage: nil, note: "Any service with an Anthropic Messages address.", suggestedModel: nil, cost: .payPerUse),
    ]

    public static func preset(_ id: String) -> ServicePreset? { all.first { $0.id == id } }
}

public struct ServiceConnection: Codable, Hashable, Sendable, Identifiable {
    public var id: UUID
    public var name: String
    public var presetID: String
    public var style: ServiceStyle
    public var baseURL: String
    /// Whether a key is saved in the Keychain (never stored here).
    public var hasKey: Bool
    public var models: [ModelInfo]
    public var defaultModel: String?
    /// Models shown in pickers (empty: all). Keeps OpenRouter's long list short.
    public var shownModels: Set<String>
    public var enabled: Bool
    public var cost: CostKind
    public var lastCheck: String?

    public init(id: UUID = UUID(), preset: ServicePreset, baseURL: String? = nil, name: String? = nil) {
        self.id = id; self.name = name ?? preset.name; self.presetID = preset.id; self.style = preset.style
        self.baseURL = baseURL ?? preset.baseURL; self.hasKey = false; self.models = []
        self.defaultModel = preset.suggestedModel; self.shownModels = []; self.enabled = true; self.cost = preset.cost
    }

    public var pickerModels: [ModelInfo] { shownModels.isEmpty ? models : models.filter { shownModels.contains($0.id) } }
    public var isPrivate: Bool { cost == .privateServer }
}

// MARK: computers

/// One of the user's computers, reached over SSH (Buddy's "Computers agents can work on").
public struct Computer: Codable, Hashable, Sendable, Identifiable {
    public var id: UUID
    public var name: String
    public var host: String
    public var port: Int
    public var user: String
    /// The host key accepted the first time (OpenSSH format); later connections must match it.
    public var hostKey: String?
    public var defaultDirectory: String
    public var agents: Set<RemoteAgentKind>
    public init(id: UUID = UUID(), name: String, host: String, port: Int = 22, user: String, defaultDirectory: String = "~") {
        self.id = id; self.name = name; self.host = host; self.port = port; self.user = user
        self.hostKey = nil; self.defaultDirectory = defaultDirectory; self.agents = []
    }
}

// MARK: models on this phone

public struct LocalModel: Codable, Hashable, Sendable, Identifiable {
    public var id: UUID
    public var name: String
    public var fileName: String
    public var url: String
    public var sizeBytes: Int64
    public var license: String
    public var notes: String
    public var downloaded: Bool
    public var sha256: String?
    public init(id: UUID = UUID(), name: String, fileName: String, url: String, sizeBytes: Int64, license: String, notes: String = "") {
        self.id = id; self.name = name; self.fileName = fileName; self.url = url; self.sizeBytes = sizeBytes
        self.license = license; self.notes = notes; self.downloaded = false; self.sha256 = nil
    }
}
