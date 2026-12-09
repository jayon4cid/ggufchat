import Foundation

/// The App Group the app, its widgets and its share extension use to hand things over.
enum AppGroup {
    static var identifier: String {
        (Bundle.main.object(forInfoDictionaryKey: "BuddyAppGroup") as? String) ?? "group.com.example.buddy"
    }

    static var container: URL {
        FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: identifier)
            ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
    }

    /// Items shared to Buddy from other apps, waiting for the app to open.
    static var inbox: URL {
        let u = container.appendingPathComponent("Inbox", isDirectory: true)
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }

    static var defaults: UserDefaults { UserDefaults(suiteName: identifier) ?? .standard }

    /// Chat titles the share extension offers (written by the app).
    static let recentChatsKey = "recentChats"
    /// Set by the Stop button on the Live Activity when the app wasn't running it itself.
    static let stopRequestedKey = "stopRequestedAt"
}

/// One shared item, as the share extension leaves it in the inbox.
struct SharedItem: Codable, Identifiable {
    var id = UUID()
    var date = Date()
    /// nil: a new chat.
    var chatID: UUID?
    var text: String
    var fileNames: [String]
}

struct RecentChat: Codable, Identifiable, Hashable {
    var id: UUID
    var title: String
}
