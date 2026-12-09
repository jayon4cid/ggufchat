import Foundation
import ActivityKit

/// One Live Activity per running chat: Buddy's floating "working" pill, on the Lock Screen and in the Dynamic Island.
@MainActor
final class LiveActivities {
    static let shared = LiveActivities()
    private var activities: [UUID: Activity<BuddyActivityAttributes>] = [:]
    private var started: [UUID: Date] = [:]
    var enabled: Bool { ActivityAuthorizationInfo().areActivitiesEnabled && AppModel.shared.state.settings.liveActivities }

    func start(chatID: UUID, title: String) {
        guard enabled, activities[chatID] == nil else { return }
        let now = Date()
        started[chatID] = now
        let attrs = BuddyActivityAttributes(chatID: chatID.uuidString, chatTitle: title)
        let state = BuddyActivityAttributes.ContentState(status: "Working", step: "Thinking", needsYou: false, startedAt: now)
        do {
            activities[chatID] = try Activity.request(attributes: attrs, content: ActivityContent(state: state, staleDate: nil), pushType: nil)
        } catch {
            // Live Activities off, or too many: the chat still shows progress.
        }
    }

    func update(chatID: UUID, step: String, needsYou: Bool) {
        guard let a = activities[chatID] else { return }
        let state = BuddyActivityAttributes.ContentState(status: needsYou ? "Needs you" : "Working", step: String(step.prefix(120)),
                                                         needsYou: needsYou, startedAt: started[chatID] ?? Date())
        Task { await a.update(ActivityContent(state: state, staleDate: nil)) }
    }

    func end(chatID: UUID, finalText: String?) {
        guard let a = activities.removeValue(forKey: chatID) else { return }
        let state = BuddyActivityAttributes.ContentState(status: "Done", step: String((finalText ?? "Stopped").prefix(120)),
                                                         needsYou: false, startedAt: started.removeValue(forKey: chatID) ?? Date())
        Task { await a.end(ActivityContent(state: state, staleDate: nil), dismissalPolicy: .after(Date().addingTimeInterval(120))) }
    }

    /// Activities left from a run that ended when the app was closed.
    func endStale() {
        for a in Activity<BuddyActivityAttributes>.activities {
            Task { await a.end(nil, dismissalPolicy: .immediate) }
        }
    }
}
