import Foundation
import UserNotifications
import BuddyCore

/// Notifications: replies, approval and question cards (answerable from the Lock Screen),
/// and the alerts for schedules and scheduled messages.
@MainActor
final class Notifications: NSObject, UNUserNotificationCenterDelegate {
    static let shared = Notifications()
    let center = UNUserNotificationCenter.current()

    enum Cat {
        static let reply = "reply"
        static let approval = "approval"
        static let scheduled = "scheduled"
        static func question(_ id: UUID) -> String { "question-\(id.uuidString)" }
    }
    enum Act {
        static let approve = "approve", deny = "deny", change = "change", answer = "answer", run = "run"
        static func option(_ i: Int) -> String { "option-\(i)" }
    }

    /// Categories of open questions: their options are their buttons.
    private var questionCategories: [String: UNNotificationCategory] = [:]

    func setUp() {
        center.delegate = self
        registerCategories()
    }

    func requestPermission() async -> Bool {
        (try? await center.requestAuthorization(options: [.alert, .sound, .badge])) ?? false
    }

    private func registerCategories() {
        // Approving needs the phone unlocked: an outward action must not run from a locked phone.
        let approve = UNNotificationAction(identifier: Act.approve, title: "Approve", options: [.authenticationRequired])
        let deny = UNNotificationAction(identifier: Act.deny, title: "Deny", options: [.destructive])
        let change = UNTextInputNotificationAction(identifier: Act.change, title: "Change…", options: [.authenticationRequired],
                                                   textInputButtonTitle: "Send", textInputPlaceholder: "What should change?")
        let approval = UNNotificationCategory(identifier: Cat.approval, actions: [approve, deny, change], intentIdentifiers: [], options: [])
        let reply = UNNotificationCategory(identifier: Cat.reply, actions: [
            UNTextInputNotificationAction(identifier: Act.answer, title: "Reply", options: [], textInputButtonTitle: "Send", textInputPlaceholder: "Message Buddy"),
        ], intentIdentifiers: [], options: [])
        let scheduled = UNNotificationCategory(identifier: Cat.scheduled, actions: [
            UNNotificationAction(identifier: Act.run, title: "Run now", options: [.foreground]),
        ], intentIdentifiers: [], options: [])
        center.setNotificationCategories(Set([approval, reply, scheduled] + questionCategories.values))
    }

    // MARK: posting

    func postReply(chatID: UUID, title: String, text: String) {
        let c = UNMutableNotificationContent()
        c.title = title
        c.body = String(text.prefix(400))
        c.sound = .default
        c.threadIdentifier = chatID.uuidString
        c.categoryIdentifier = Cat.reply
        c.userInfo = ["chat": chatID.uuidString]
        add(id: "reply-\(chatID.uuidString)", c, trigger: nil)
    }

    func postApproval(_ r: ApprovalRequest, chatTitle: String) {
        let c = UNMutableNotificationContent()
        c.title = (r.memberName.map { "\($0) · " } ?? "") + r.title
        c.subtitle = chatTitle
        c.body = String(r.detail.prefix(600))
        c.sound = .default
        c.interruptionLevel = .timeSensitive
        c.threadIdentifier = r.chatID.uuidString
        c.categoryIdentifier = Cat.approval
        c.userInfo = ["chat": r.chatID.uuidString, "card": r.id.uuidString]
        add(id: r.id.uuidString, c, trigger: nil)
    }

    func postQuestion(_ q: QuestionRequest, chatTitle: String) {
        let cat = Cat.question(q.id)
        var actions: [UNNotificationAction] = q.options.prefix(3).enumerated().map {
            UNNotificationAction(identifier: Act.option($0.offset), title: $0.element, options: [])
        }
        actions.append(UNTextInputNotificationAction(identifier: Act.answer, title: "Other…", options: [], textInputButtonTitle: "Send", textInputPlaceholder: "Your answer"))
        questionCategories[cat] = UNNotificationCategory(identifier: cat, actions: actions, intentIdentifiers: [], options: [])
        registerCategories()
        let c = UNMutableNotificationContent()
        c.title = "Buddy asks"
        c.subtitle = chatTitle
        c.body = q.question
        c.sound = .default
        c.interruptionLevel = .timeSensitive
        c.threadIdentifier = q.chatID.uuidString
        c.categoryIdentifier = cat
        c.userInfo = ["chat": q.chatID.uuidString, "card": q.id.uuidString, "options": q.options]
        add(id: q.id.uuidString, c, trigger: nil)
    }

    func removeCard(_ id: UUID) {
        center.removeDeliveredNotifications(withIdentifiers: [id.uuidString])
        center.removePendingNotificationRequests(withIdentifiers: [id.uuidString])
        if questionCategories.removeValue(forKey: Cat.question(id)) != nil { registerCategories() }
    }

    func post(title: String, body: String, chatID: UUID? = nil, timeSensitive: Bool = false) {
        let c = UNMutableNotificationContent()
        c.title = title; c.body = body; c.sound = .default
        if timeSensitive { c.interruptionLevel = .timeSensitive }
        if let chatID { c.userInfo = ["chat": chatID.uuidString]; c.threadIdentifier = chatID.uuidString }
        add(id: UUID().uuidString, c, trigger: nil)
    }

    private func add(id: String, _ c: UNMutableNotificationContent, trigger: UNNotificationTrigger?) {
        center.add(UNNotificationRequest(identifier: id, content: c, trigger: trigger)) { _ in }
    }

    // MARK: schedules

    /// iOS keeps at most 64 pending local notifications per app: the soonest are kept.
    func rescheduleAll() {
        let app = AppModel.shared
        center.getPendingNotificationRequests { reqs in
            let old = reqs.map(\.identifier).filter { $0.hasPrefix("sched-") || $0.hasPrefix("msg-") }
            Task { @MainActor in
                self.center.removePendingNotificationRequests(withIdentifiers: old)
                var items: [(Date, String, UNMutableNotificationContent)] = []
                let now = Date()
                for m in app.state.scheduledMessages where m.fireDate > now {
                    let c = UNMutableNotificationContent()
                    c.title = m.isReminder ? "Reminder" : (app.chat(m.chatID)?.title ?? "Buddy")
                    c.body = m.isReminder ? m.text : "Scheduled: \(m.text)"
                    c.sound = .default
                    c.interruptionLevel = .timeSensitive
                    c.categoryIdentifier = m.isReminder ? Cat.reply : Cat.scheduled
                    c.userInfo = ["chat": m.chatID.uuidString, "message": m.id.uuidString]
                    items.append((m.fireDate, "msg-\(m.id.uuidString)", c))
                }
                for s in app.state.schedules where !s.paused && s.atSetTimes {
                    for d in s.nextFireDates(after: now, limit: 8) {
                        let c = UNMutableNotificationContent()
                        c.title = app.chat(s.chatID)?.title ?? "Scheduled task"
                        c.body = s.message
                        c.sound = s.onlyNotifyOnNews ? nil : .default
                        c.categoryIdentifier = Cat.scheduled
                        c.userInfo = ["chat": s.chatID.uuidString, "schedule": s.id.uuidString, "due": d.timeIntervalSince1970]
                        items.append((d, "sched-\(s.id.uuidString)-\(Int(d.timeIntervalSince1970))", c))
                    }
                }
                for (d, id, c) in items.sorted(by: { $0.0 < $1.0 }).prefix(56) {
                    let comps = Calendar.current.dateComponents([.year, .month, .day, .hour, .minute, .second], from: d)
                    self.add(id: id, c, trigger: UNCalendarNotificationTrigger(dateMatching: comps, repeats: false))
                }
                Background.shared.scheduleRefresh()
            }
        }
    }

    // MARK: delegate

    nonisolated func userNotificationCenter(_ center: UNUserNotificationCenter, willPresent notification: UNNotification) async -> UNNotificationPresentationOptions {
        let info = notification.request.content.userInfo
        let shown = await MainActor.run { () -> Bool in
            // A due schedule while Buddy is open runs right away.
            if info["schedule"] != nil || info["message"] != nil { Automation.shared.runDue(); return false }
            if let s = info["chat"] as? String, AppModel.shared.openChatID == UUID(uuidString: s) { return false }
            return true
        }
        return shown ? [.banner, .list, .sound] : []
    }

    nonisolated func userNotificationCenter(_ center: UNUserNotificationCenter, didReceive response: UNNotificationResponse) async {
        let info = response.notification.request.content.userInfo
        let action = response.actionIdentifier
        let typed = (response as? UNTextInputNotificationResponse)?.userText
        await MainActor.run {
            let app = AppModel.shared
            let chatID = (info["chat"] as? String).flatMap(UUID.init(uuidString:))
            let cardID = (info["card"] as? String).flatMap(UUID.init(uuidString:))
            if let cardID {
                switch action {
                case Act.approve: app.answerApproval(cardID, .approved); return
                case Act.deny: app.answerApproval(cardID, .denied); return
                case Act.change: app.answerApproval(cardID, .changes(typed ?? "")); return
                case Act.answer: app.answerQuestion(cardID, typed); return
                case let a where a.hasPrefix("option-"):
                    let opts = info["options"] as? [String] ?? []
                    if let i = Int(a.dropFirst(7)), i < opts.count { app.answerQuestion(cardID, opts[i]) }
                    return
                default: break
                }
            }
            if action == Act.answer, let chatID, let t = typed, !t.isEmpty { app.send(chatID: chatID, text: t); return }
            if info["schedule"] != nil || info["message"] != nil { Automation.shared.runDue() }
            if let chatID { app.open(chatID: chatID) }
        }
    }
}
