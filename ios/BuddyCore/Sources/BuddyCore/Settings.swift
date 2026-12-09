import Foundation

public enum ThemeChoice: String, Codable, Sendable, CaseIterable { case system, light, dark }
public enum AccentChoice: String, Codable, Sendable, CaseIterable { case blue, green, orange, pink, purple, teal }

public enum SpeechEngineChoice: String, Codable, Sendable, CaseIterable {
    /// The iPhone's own recognizer (on-device where the language allows).
    case phone
    /// OpenAI's transcription with your OpenAI key.
    case openAI
}

public enum VoiceOutputChoice: String, Codable, Sendable, CaseIterable {
    case phone
    /// OpenAI's text-to-speech voices with your OpenAI key.
    case openAI
}

public struct VoiceSettings: Codable, Hashable, Sendable {
    public var input: SpeechEngineChoice = .phone
    public var output: VoiceOutputChoice = .phone
    public var languages: [String] = []
    public var readRepliesAloud = false
    public var answerCardsByVoice = false
    public var openAIVoice = "alloy"
    public init() {}
}

public struct AppSettings: Codable, Hashable, Sendable {
    public var defaultEngine: AgentEngine?
    public var defaultModels: [String: String] = [:]   // engine key → model
    /// "Small jobs use": the smart reviewer's model.
    public var reviewerConnectionID: UUID?
    public var reviewerModel: String?
    public var voice = VoiceSettings()
    public var theme: ThemeChoice = .system
    public var accent: AccentChoice = .blue
    /// Settings → Tools switches (missing: on).
    public var toolSwitches: [String: Bool] = [:]
    /// App permissions per target.
    public var trust: [String: TrustLevel] = [:]
    public var alwaysAskTargets: Set<String> = []
    public var askAboutNewTargets = true
    /// Targets seen in chats (listed in App permissions).
    public var seenTargets: Set<String> = []
    /// Services the person agreed to send their messages to (App Review Guideline 5.1.2(i)).
    public var aiConsent: Set<String> = []
    public var onboardingDone = false
    public var showToolCalls = true
    public var newChatsRoutineAllowed = false
    public var liveActivities = true
    public var keepIncognitoOutOfSearch = true
    public init() {}

    /// Default trust for a target: communication and money start Hard, as in Buddy.
    public static func defaultTrust(for target: String) -> TrustLevel {
        let hard = ["Messages", "Mail", "Phone", "Shortcuts", "Share", "confirm", "Clipboard"]
        if hard.contains(where: { target.hasPrefix($0) }) { return .hard }
        if target.hasPrefix("web:") { return .smart }
        return .hard
    }

    public func trustLevel(for target: String) -> TrustLevel { trust[target] ?? Self.defaultTrust(for: target) }
    public func isToolOn(_ name: String) -> Bool { toolSwitches[name] ?? true }
}
