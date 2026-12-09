import Foundation

/// Backup and move: one file with chats, settings, rules, schedules, routines, skills.
/// Sign-ins, API keys and SSH keys are never in it.
public struct BackupArchive: Codable, Sendable {
    public var format = 1
    public var created = Date()
    public var appVersion: String
    public var chats: [Chat]
    public var settings: AppSettings
    public var connections: [ServiceConnection]
    public var computers: [Computer]
    public var mcpServers: [MCPServerConfig]
    public var schedules: [TaskSchedule]
    public var scheduledMessages: [ScheduledMessage]
    public var rules: [MessageRule]
    public var routines: [Routine]
    public var skills: [Skill]

    public init(appVersion: String, chats: [Chat], settings: AppSettings, connections: [ServiceConnection], computers: [Computer],
                mcpServers: [MCPServerConfig], schedules: [TaskSchedule], scheduledMessages: [ScheduledMessage],
                rules: [MessageRule], routines: [Routine], skills: [Skill]) {
        self.appVersion = appVersion
        // Incognito chats never go into a backup.
        self.chats = chats.filter { !$0.incognito }
        self.settings = settings; self.computers = computers
        self.connections = connections.map { var c = $0; c.hasKey = false; return c }
        self.mcpServers = mcpServers.map { var s = $0; s.hasKey = false; return s }
        self.schedules = schedules; self.scheduledMessages = scheduledMessages
        self.rules = rules; self.routines = routines; self.skills = skills
    }

    public func encoded() throws -> Data {
        let e = JSONEncoder()
        e.dateEncodingStrategy = .iso8601
        e.outputFormatting = [.sortedKeys]
        return try e.encode(self)
    }

    public static func decode(_ d: Data) throws -> BackupArchive {
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        return try dec.decode(BackupArchive.self, from: d)
    }
}

/// A backup is a file from outside, so restoring one can't loosen what agents may do.
public enum BackupRestore {
    public struct Current: Sendable {
        public var settings: AppSettings
        public var connections: [ServiceConnection]
        public var computers: [Computer]
        public var mcpServers: [MCPServerConfig]
        public var rules: [MessageRule]
        public init(settings: AppSettings, connections: [ServiceConnection], computers: [Computer], mcpServers: [MCPServerConfig], rules: [MessageRule]) {
            self.settings = settings; self.connections = connections; self.computers = computers; self.mcpServers = mcpServers; self.rules = rules
        }
    }

    public struct Result: Sendable {
        public var chats: [Chat]
        public var settings: AppSettings
        public var schedules: [TaskSchedule]
        public var scheduledMessages: [ScheduledMessage]
        public var rules: [MessageRule]
        public var routines: [Routine]
        public var skills: [Skill]
    }

    public static func merge(_ b: BackupArchive, into cur: Current) -> Result {
        var s = b.settings
        let here = cur.settings
        // Safety settings, services, MCP servers and computers stay as they are on this phone.
        s.reviewerConnectionID = here.reviewerConnectionID
        s.reviewerModel = here.reviewerModel
        s.aiConsent = here.aiConsent
        s.askAboutNewTargets = here.askAboutNewTargets || b.settings.askAboutNewTargets
        s.newChatsRoutineAllowed = here.newChatsRoutineAllowed && b.settings.newChatsRoutineAllowed
        s.defaultEngine = here.defaultEngine
        s.toolSwitches = here.toolSwitches
        // Each target gets the stricter of the two phones' choices: Trust only if this phone trusts it already.
        var trust = here.trust
        for (k, v) in b.settings.trust { trust[k] = TrustLevel.stricter(v, here.trustLevel(for: k)) }
        s.trust = trust
        // Always-ask buttons from both are kept.
        s.alwaysAskTargets = here.alwaysAskTargets.union(b.settings.alwaysAskTargets)
        s.onboardingDone = here.onboardingDone

        // Restored chats start on Ask, and point only at engines that exist here.
        let known = Set(cur.connections.map(\.id))
        let knownComputers = Set(cur.computers.map(\.id))
        let chats = b.chats.map { c -> Chat in
            var c = c
            c.approvalMode = .ask
            c.allowedWithoutAsking = []
            switch c.engine {
            case .service(let id)? where !known.contains(id): c.engine = nil
            case .remote(let id, _)? where !knownComputers.contains(id): c.engine = nil; c.remoteSessionID = nil
            default: break
            }
            return c
        }
        // Rules that differ from this phone's arrive paused.
        let hereRules = Dictionary(cur.rules.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        let rules = b.rules.map { r -> MessageRule in
            var r = r
            if hereRules[r.id] != r { r.pausedByRestore = true }
            if case .dontAsk = r.approval, hereRules[r.id]?.approval != .dontAsk { r.approval = .ask }
            return r
        }
        return Result(chats: chats, settings: s, schedules: b.schedules, scheduledMessages: b.scheduledMessages,
                      rules: rules, routines: b.routines, skills: b.skills)
    }
}
