import Foundation
import BuddyCore

/// Everything Buddy keeps, as JSON in Application Support. Chats are one file each.
struct StoredState: Codable {
    var settings = AppSettings()
    var connections: [ServiceConnection] = []
    var computers: [Computer] = []
    var localModels: [LocalModel] = []
    var mcpServers: [MCPServerConfig] = []
    var schedules: [TaskSchedule] = []
    var scheduledMessages: [ScheduledMessage] = []
    var rules: [MessageRule] = []
    var ruleLimiter = RuleRateLimiter()
    var pendingReplies: [PendingReply] = []
    var routines: [Routine] = []
    var skills: [Skill] = []
    var shortcuts: [RegisteredShortcut] = []
    var steps: [UUID: [StepRecord]] = [:]
}

/// A shortcut the person lets agents run (iOS gives apps no list of shortcuts).
struct RegisteredShortcut: Codable, Hashable, Identifiable {
    var id = UUID()
    var name: String
    var description: String
    /// Whether it acts outside the phone (sends, posts, buys): then it asks first.
    var outward: Bool
}

/// "View steps": what an agent did in a chat's last runs (kept on the phone only).
struct StepRecord: Codable, Hashable, Identifiable {
    var id = UUID()
    var runID: UUID
    var date = Date()
    var tool: String
    var summary: String
    var outcome: String
}

final class Store {
    let root: URL
    let chatsDir: URL
    let attachmentsDir: URL
    let workspace: URL
    let modelsDir: URL
    private let encoder: JSONEncoder = {
        let e = JSONEncoder(); e.dateEncodingStrategy = .iso8601; return e
    }()
    private let decoder: JSONDecoder = {
        let d = JSONDecoder(); d.dateDecodingStrategy = .iso8601; return d
    }()

    init() {
        let fm = FileManager.default
        root = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Buddy", isDirectory: true)
        chatsDir = root.appendingPathComponent("chats", isDirectory: true)
        attachmentsDir = root.appendingPathComponent("attachments", isDirectory: true)
        modelsDir = root.appendingPathComponent("models", isDirectory: true)
        // The workspace is in Documents, so it shows in the Files app (On My iPhone → Buddy).
        workspace = fm.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("Workspace", isDirectory: true)
        for d in [root, chatsDir, attachmentsDir, modelsDir, workspace] { try? fm.createDirectory(at: d, withIntermediateDirectories: true) }
        // Models are large and can be downloaded again: keep them out of iCloud backups.
        var m = modelsDir
        var rv = URLResourceValues(); rv.isExcludedFromBackup = true
        try? m.setResourceValues(rv)
    }

    var stateURL: URL { root.appendingPathComponent("state.json") }

    func loadState() -> StoredState {
        guard let d = try? Data(contentsOf: stateURL), let s = try? decoder.decode(StoredState.self, from: d) else { return StoredState() }
        return s
    }

    func save(_ s: StoredState) {
        if let d = try? encoder.encode(s) { try? d.write(to: stateURL, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication]) }
    }

    func loadChats() -> [Chat] {
        let files = (try? FileManager.default.contentsOfDirectory(at: chatsDir, includingPropertiesForKeys: nil)) ?? []
        return files.compactMap { u in
            guard u.pathExtension == "json", let d = try? Data(contentsOf: u) else { return nil }
            return try? decoder.decode(Chat.self, from: d)
        }
    }

    func save(_ c: Chat) {
        if let d = try? encoder.encode(c) {
            try? d.write(to: chatsDir.appendingPathComponent("\(c.id.uuidString).json"), options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
        }
    }

    func delete(chat id: UUID) {
        try? FileManager.default.removeItem(at: chatsDir.appendingPathComponent("\(id.uuidString).json"))
        try? FileManager.default.removeItem(at: attachmentsDir.appendingPathComponent(id.uuidString, isDirectory: true))
    }

    // MARK: attachments

    func attachmentURL(_ a: Attachment, chat: UUID) -> URL {
        attachmentsDir.appendingPathComponent(chat.uuidString, isDirectory: true).appendingPathComponent("\(a.id.uuidString)-\(a.fileName)")
    }

    func saveAttachment(data: Data, fileName: String, mediaType: String, chat: UUID) throws -> Attachment {
        let a = Attachment(fileName: fileName, mediaType: mediaType, size: data.count)
        let u = attachmentURL(a, chat: chat)
        try FileManager.default.createDirectory(at: u.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: u, options: .atomic)
        return a
    }

    func modelURL(_ m: LocalModel) -> URL { modelsDir.appendingPathComponent(m.fileName) }
}
