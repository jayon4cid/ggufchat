import Foundation
#if canImport(ActivityKit)
import ActivityKit

/// The Live Activity: Buddy's "Using your phone" pill, as a Lock Screen and Dynamic Island view.
struct BuddyActivityAttributes: ActivityAttributes {
    struct ContentState: Codable, Hashable {
        /// "Working", "Waiting for you", "Done".
        var status: String
        /// The current step: "Reading example.com", "Asking: Send this message?".
        var step: String
        var needsYou: Bool
        var startedAt: Date
    }
    var chatID: String
    var chatTitle: String
}
#endif
