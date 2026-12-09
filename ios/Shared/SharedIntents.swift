import AppIntents
import Foundation

/// Stop from the Live Activity / Dynamic Island. Runs in the app's process.
struct StopTaskIntent: LiveActivityIntent {
    static var title: LocalizedStringResource = "Stop Buddy's task"
    static var description = IntentDescription("Stops the task Buddy is working on.")
    static var isDiscoverable: Bool = false

    @Parameter(title: "Chat")
    var chatID: String

    init() { chatID = "" }
    init(chatID: String) { self.chatID = chatID }

    func perform() async throws -> some IntentResult {
        #if WIDGET_EXTENSION
        AppGroup.defaults.set(Date().timeIntervalSince1970, forKey: AppGroup.stopRequestedKey)
        #else
        await MainActor.run {
            if let id = UUID(uuidString: chatID) { AppModel.shared.stop(chatID: id, reason: "Stopped from the Live Activity.") }
            else { AppModel.shared.stopAll(reason: "Stopped from Siri.") }
        }
        #endif
        return .result()
    }
}

/// Opens Buddy ready to listen: the Control Center button, Action Button and Lock Screen.
struct TalkToBuddyIntent: AppIntent {
    static var title: LocalizedStringResource = "Talk to Buddy"
    static var description = IntentDescription("Opens Buddy and starts listening.")
    static var openAppWhenRun: Bool = true

    func perform() async throws -> some IntentResult {
        #if !WIDGET_EXTENSION
        await MainActor.run { AppModel.shared.startListeningFromSystem() }
        #endif
        return .result()
    }
}
