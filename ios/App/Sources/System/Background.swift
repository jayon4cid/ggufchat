import Foundation
import BackgroundTasks
import UIKit
import BuddyCore

/// Work outside the open app, within what iOS allows:
/// - a continued-processing task (iOS 26+) keeps a run the person started going when they leave Buddy,
///   with the system's progress Live Activity and a Cancel button;
/// - app refresh lets iOS wake Buddy now and then to run due schedules (iOS picks the time);
/// - schedules at set times also fire as notifications, and Shortcuts time and event automations
///   can run them exactly (RunScheduledTaskIntent).
@MainActor
final class Background {
    static let shared = Background()
    static var bundleID: String { Bundle.main.bundleIdentifier ?? "buddy" }
    static var refreshID: String { bundleID + ".refresh" }
    static var runID: String { bundleID + ".agentrun" }

    private var continued: AnyObject?   // BGContinuedProcessingTask on iOS 26
    private var steps: Int64 = 0
    private var fallbackTask: UIBackgroundTaskIdentifier = .invalid

    /// Call once, before the app finishes launching.
    func register() {
        BGTaskScheduler.shared.register(forTaskWithIdentifier: Self.refreshID, using: nil) { task in
            Task { @MainActor in self.handleRefresh(task) }
        }
        if #available(iOS 26.0, *) {
            BGTaskScheduler.shared.register(forTaskWithIdentifier: Self.runID, using: nil) { task in
                guard let t = task as? BGContinuedProcessingTask else { task.setTaskCompleted(success: false); return }
                Task { @MainActor in self.adopt(t) }
            }
        }
    }

    func scheduleRefresh() {
        let r = BGAppRefreshTaskRequest(identifier: Self.refreshID)
        r.earliestBeginDate = Date(timeIntervalSinceNow: 15 * 60)
        try? BGTaskScheduler.shared.submit(r)
    }

    private func handleRefresh(_ task: BGTask) {
        scheduleRefresh()
        let work = Task { @MainActor in
            Automation.shared.runDue()
            // Give runs up to ~25 s (iOS allows about 30 s for refresh).
            for _ in 0..<25 where !AppModel.shared.running.isEmpty { try? await Task.sleep(nanoseconds: 1_000_000_000) }
            task.setTaskCompleted(success: true)
        }
        task.expirationHandler = { work.cancel() }
    }

    // MARK: runs that continue in the background

    /// A run started (by the person, so a continued-processing task is allowed).
    func runStarted(title: String) {
        steps = 0
        if #available(iOS 26.0, *) {
            guard continued == nil else { return }
            let r = BGContinuedProcessingTaskRequest(identifier: Self.runID, title: "Buddy is working", subtitle: title)
            r.strategy = .queue
            do { try BGTaskScheduler.shared.submit(r) } catch { beginFallback() }
        } else {
            beginFallback()
        }
    }

    /// Progress: one step per tool call, so the system sees the run isn't stuck.
    func step(_ text: String) {
        steps += 1
        if #available(iOS 26.0, *), let t = continued as? BGContinuedProcessingTask {
            t.progress.totalUnitCount = max(t.progress.totalUnitCount, steps + 5)
            t.progress.completedUnitCount = steps
            t.updateTitle("Buddy is working", subtitle: String(text.prefix(80)))
        }
    }

    func runsFinished() {
        guard AppModel.shared.running.isEmpty else { return }
        if #available(iOS 26.0, *), let t = continued as? BGContinuedProcessingTask {
            t.progress.completedUnitCount = t.progress.totalUnitCount
            t.setTaskCompleted(success: true)
        }
        continued = nil
        if fallbackTask != .invalid { UIApplication.shared.endBackgroundTask(fallbackTask); fallbackTask = .invalid }
    }

    @available(iOS 26.0, *)
    private func adopt(_ t: BGContinuedProcessingTask) {
        if AppModel.shared.running.isEmpty { t.setTaskCompleted(success: true); return }
        continued = t
        t.progress.totalUnitCount = steps + 5
        t.progress.completedUnitCount = steps
        t.expirationHandler = {
            // The person cancelled it in the system UI, or iOS needed the resources.
            Task { @MainActor in
                AppModel.shared.stopAll(reason: "Stopped: iOS ended the background run.")
                self.continued = nil
            }
        }
    }

    /// Before iOS 26: the usual ~30 seconds after leaving the app.
    private func beginFallback() {
        guard fallbackTask == .invalid else { return }
        fallbackTask = UIApplication.shared.beginBackgroundTask(withName: "Buddy run") { [weak self] in
            Task { @MainActor in
                guard let self else { return }
                if !AppModel.shared.running.isEmpty {
                    Notifications.shared.post(title: "Buddy paused", body: "iOS stopped the task when you left Buddy. Open Buddy to go on.")
                }
                UIApplication.shared.endBackgroundTask(self.fallbackTask); self.fallbackTask = .invalid
            }
        }
    }
}

/// Runs schedules, scheduled messages and Shortcuts-triggered events.
@MainActor
final class Automation {
    static let shared = Automation()

    /// Everything due now: scheduled messages, and set-time schedules missed since their last run.
    func runDue(now: Date = Date()) {
        let app = AppModel.shared
        let due = app.state.scheduledMessages.filter { $0.fireDate <= now }
        app.state.scheduledMessages.removeAll { $0.fireDate <= now }
        for m in due {
            if m.isReminder {
                app.update(m.chatID) { $0.append(.note("Reminder: \(m.text)")) }
                if !app.isActive { Notifications.shared.post(title: "Reminder", body: m.text, chatID: m.chatID, timeSensitive: true) }
            } else {
                app.update(m.chatID) { $0.append(.note("Scheduled message: \(m.text)")) }
                app.startRun(chatID: m.chatID, prompt: m.text)
            }
        }
        for i in app.state.schedules.indices {
            let s = app.state.schedules[i]
            guard !s.paused, s.atSetTimes else { continue }
            let since = s.lastRun ?? now.addingTimeInterval(-3600)
            // A run that's due (at most an hour late) and not done yet.
            guard let d = s.nextFireDates(after: since, limit: 1).first, d <= now, now.timeIntervalSince(d) < 3600 else { continue }
            app.state.schedules[i].lastRun = now
            app.update(s.chatID) { $0.append(.note("Scheduled task: \(s.message)")) }
            app.startRun(chatID: s.chatID, prompt: s.message, scheduled: s)
        }
        app.saveState()
        Notifications.shared.rescheduleAll()
    }

    func run(scheduleID: UUID) -> String {
        let app = AppModel.shared
        guard let i = app.state.schedules.firstIndex(where: { $0.id == scheduleID }) else { return "That scheduled task was removed." }
        let s = app.state.schedules[i]
        if s.paused { return "That scheduled task is paused." }
        app.state.schedules[i].lastRun = Date(); app.saveState()
        app.update(s.chatID) { $0.append(.note("Scheduled task: \(s.message)")) }
        app.startRun(chatID: s.chatID, prompt: s.message, scheduled: s)
        return "Started."
    }

    /// An event from a Shortcuts automation (charger, Wi-Fi, arrive home…): every schedule that has it.
    func handle(event: ScheduleEvent) -> Int {
        let app = AppModel.shared
        var started = 0
        for i in app.state.schedules.indices where app.state.schedules[i].events.contains(event) && !app.state.schedules[i].paused {
            guard app.state.schedules[i].admitEventRun() else { continue }
            let s = app.state.schedules[i]
            app.update(s.chatID) { $0.append(.note("\(event.title): \(s.message)")) }
            app.startRun(chatID: s.chatID, prompt: "[Event: \(event.title)] \(s.message)", scheduled: s)
            started += 1
        }
        app.saveState()
        return started
    }
}
