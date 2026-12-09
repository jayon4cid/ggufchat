import Foundation

public struct TimeOfDay: Codable, Hashable, Sendable, Comparable {
    public var hour: Int
    public var minute: Int
    public init(hour: Int, minute: Int) { self.hour = hour; self.minute = minute }
    public static func < (a: TimeOfDay, b: TimeOfDay) -> Bool { (a.hour, a.minute) < (b.hour, b.minute) }
    public var text: String { String(format: "%02d:%02d", hour, minute) }
}

/// Events a task can also run on. iOS gives apps none of these in the background, so each
/// is a Shortcuts personal automation that runs Buddy's "Run scheduled task" action.
public enum ScheduleEvent: String, Codable, Sendable, CaseIterable {
    case chargerConnected, chargerDisconnected, wifiConnected, wifiDisconnected, bluetoothConnected, arriveHome, leaveHome, alarmStopped

    public var title: String {
        switch self {
        case .chargerConnected: return "Charger connected"
        case .chargerDisconnected: return "Charger disconnected"
        case .wifiConnected: return "Joins a Wi-Fi network"
        case .wifiDisconnected: return "Leaves a Wi-Fi network"
        case .bluetoothConnected: return "Bluetooth device connects"
        case .arriveHome: return "Arrive home"
        case .leaveHome: return "Leave home"
        case .alarmStopped: return "Alarm is stopped (morning)"
        }
    }
    /// What to pick in Shortcuts → Automation → New Automation.
    public var shortcutsTrigger: String {
        switch self {
        case .chargerConnected: return "Charger → Is Connected"
        case .chargerDisconnected: return "Charger → Is Disconnected"
        case .wifiConnected: return "Wi-Fi → Joins"
        case .wifiDisconnected: return "Wi-Fi → Leaves"
        case .bluetoothConnected: return "Bluetooth → Connects"
        case .arriveHome: return "Arrive → Home"
        case .leaveHome: return "Leave → Home"
        case .alarmStopped: return "Alarm → Is Stopped"
        }
    }
}

/// A chat's scheduled task: a message Buddy sends into the chat by itself.
public struct TaskSchedule: Codable, Hashable, Sendable, Identifiable {
    public var id: UUID
    public var chatID: UUID
    public var message: String
    /// Calendar weekdays, 1 = Sunday … 7 = Saturday.
    public var weekdays: Set<Int>
    public var times: [TimeOfDay]
    public var atSetTimes: Bool
    public var events: Set<ScheduleEvent>
    public var onlyNotifyOnNews: Bool
    public var paused: Bool
    /// Runs from events a day (1…20); a flapping Wi-Fi can't use up the plan.
    public var maxEventRunsPerDay: Int
    public var eventRunsToday: Int
    public var eventRunsDay: String
    public var lastRun: Date?

    public init(id: UUID = UUID(), chatID: UUID, message: String, weekdays: Set<Int> = Set(1...7),
                times: [TimeOfDay] = [TimeOfDay(hour: 9, minute: 0)], atSetTimes: Bool = true,
                events: Set<ScheduleEvent> = [], onlyNotifyOnNews: Bool = false, paused: Bool = false,
                maxEventRunsPerDay: Int = 5) {
        self.id = id; self.chatID = chatID; self.message = message; self.weekdays = weekdays; self.times = times
        self.atSetTimes = atSetTimes; self.events = events; self.onlyNotifyOnNews = onlyNotifyOnNews
        self.paused = paused; self.maxEventRunsPerDay = maxEventRunsPerDay
        self.eventRunsToday = 0; self.eventRunsDay = ""
    }

    public static let everyDay: Set<Int> = Set(1...7)
    public static let weekdaysOnly: Set<Int> = Set(2...6)

    /// The next times this task runs after `date` (up to `limit`).
    public func nextFireDates(after date: Date, limit: Int = 10, calendar: Calendar = .current) -> [Date] {
        guard atSetTimes, !paused, !times.isEmpty, !weekdays.isEmpty else { return [] }
        var out: [Date] = []
        let start = calendar.startOfDay(for: date)
        for dayOffset in 0..<15 {
            guard let day = calendar.date(byAdding: .day, value: dayOffset, to: start) else { continue }
            guard weekdays.contains(calendar.component(.weekday, from: day)) else { continue }
            for t in times.sorted() {
                guard let d = calendar.date(bySettingHour: t.hour, minute: t.minute, second: 0, of: day), d > date else { continue }
                out.append(d)
                if out.count >= limit { return out }
            }
        }
        return out
    }

    public var daysText: String {
        if weekdays == Self.everyDay { return "Every day" }
        if weekdays == Self.weekdaysOnly { return "Weekdays" }
        let names = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
        return weekdays.sorted().map { names[($0 - 1) % 7] }.joined(separator: ", ")
    }

    /// Counts one run from an event; false when today's limit is used or the last run was under 10 minutes ago.
    public mutating func admitEventRun(now: Date = Date(), calendar: Calendar = .current) -> Bool {
        let f = DateFormatter(); f.calendar = calendar; f.dateFormat = "yyyy-MM-dd"
        let day = f.string(from: now)
        if eventRunsDay != day { eventRunsDay = day; eventRunsToday = 0 }
        if let l = lastRun, now.timeIntervalSince(l) < 600 { return false }
        guard eventRunsToday < maxEventRunsPerDay else { return false }
        eventRunsToday += 1
        lastRun = now
        return true
    }
}

/// A message (or plain reminder) an agent scheduled for itself.
public struct ScheduledMessage: Codable, Hashable, Sendable, Identifiable {
    public var id: UUID
    public var chatID: UUID
    public var text: String
    public var fireDate: Date
    /// A plain reminder notifies the user without running the agent again.
    public var isReminder: Bool
    public init(id: UUID = UUID(), chatID: UUID, text: String, fireDate: Date, isReminder: Bool) {
        self.id = id; self.chatID = chatID; self.text = text; self.fireDate = fireDate; self.isReminder = isReminder
    }

    public static let maxPerChat = 10
    public static let maxDaysAhead = 30

    public enum Rejection: Error, Equatable { case tooMany, tooFar, inThePast }

    public static func validate(fireDate: Date, existingForChat: Int, now: Date = Date()) -> Rejection? {
        if existingForChat >= maxPerChat { return .tooMany }
        if fireDate <= now { return .inThePast }
        if fireDate.timeIntervalSince(now) > Double(maxDaysAhead) * 86_400 { return .tooFar }
        return nil
    }
}

/// Reads "2026-12-10 09:00", "2026-12-10T09:00:00Z", "in 30 minutes", "tomorrow 9:00".
public enum WhenParser {
    public static func parse(_ text: String, now: Date = Date(), calendar: Calendar = .current) -> Date? {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let iso = ISO8601DateFormatter()
        if let d = iso.date(from: text) { return d }
        iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let d = iso.date(from: text) { return d }
        for fmt in ["yyyy-MM-dd HH:mm", "yyyy-MM-dd'T'HH:mm", "yyyy-MM-dd'T'HH:mm:ss", "yyyy-MM-dd HH:mm:ss"] {
            let f = DateFormatter(); f.calendar = calendar; f.timeZone = calendar.timeZone
            f.locale = Locale(identifier: "en_US_POSIX"); f.dateFormat = fmt
            if let d = f.date(from: text) { return d }
        }
        let parts = t.split(separator: " ").map(String.init)
        if parts.count >= 3, parts[0] == "in", let n = Double(parts[1]) {
            let unit = parts[2]
            let secs: Double = unit.hasPrefix("min") ? 60 : unit.hasPrefix("hour") || unit == "h" ? 3600 : unit.hasPrefix("day") ? 86_400 : unit.hasPrefix("sec") ? 1 : unit.hasPrefix("week") ? 604_800 : 0
            if secs > 0 { return now.addingTimeInterval(n * secs) }
        }
        if parts.count == 2, ["today", "tomorrow"].contains(parts[0]) {
            let hm = parts[1].split(separator: ":").compactMap { Int($0) }
            guard let h = hm.first else { return nil }
            let base = parts[0] == "tomorrow" ? calendar.date(byAdding: .day, value: 1, to: now)! : now
            return calendar.date(bySettingHour: h, minute: hm.count > 1 ? hm[1] : 0, second: 0, of: base)
        }
        return nil
    }
}
