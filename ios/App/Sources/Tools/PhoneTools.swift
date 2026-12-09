import Foundation
import UIKit
import Network
import EventKit
import CoreLocation
import Contacts
import MediaPlayer
import UserNotifications
import SwiftUI
#if canImport(AlarmKit)
import AlarmKit
#endif
import BuddyCore

/// Buddy's phone tools, as iOS allows them: no reading or tapping other apps; instead the
/// iPhone's own frameworks, Apple's sheets that the person sends from, and their Shortcuts.
enum PhoneTools {
    /// `shortcuts`: a snapshot of the shortcuts the person registered (risk is decided off the main thread).
    static func all(shortcuts: [RegisteredShortcut]) -> [any AgentTool] {
        [deviceInfo, clipboardRead, clipboardWrite, openURL, listShortcuts, runShortcut(shortcuts), composeMessage, composeEmail,
         share, setAlarm, startTimer, calendarEvents, addCalendarEvent, location, findContact, takePhoto,
         media, notify]
    }

    static func text(_ s: String) -> ToolOutput { ToolOutput(s) }

    // MARK: information

    static let deviceInfo = ClosureTool(
        name: "device_info", description: "The iPhone's battery, network, free storage, time, thermal state and model.",
        schema: Schema.object([:]), group: "Phone info", risk: .readOnly) { _, _ in
        let (battery, model, name) = await MainActor.run { () -> (String, String, String) in
            let d = UIDevice.current
            d.isBatteryMonitoringEnabled = true
            let lvl = d.batteryLevel < 0 ? "unknown" : "\(Int(d.batteryLevel * 100))%"
            let st: String
            switch d.batteryState {
            case .charging: st = "charging"
            case .full: st = "full"
            case .unplugged: st = "on battery"
            default: st = "unknown"
            }
            return ("\(lvl), \(st)\(ProcessInfo.processInfo.isLowPowerModeEnabled ? ", Low Power Mode on" : "")", d.model, d.systemName + " " + d.systemVersion)
        }
        let net = await NetworkStatus.describe()
        let free = (try? URL(fileURLWithPath: NSHomeDirectory()).resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?.volumeAvailableCapacityForImportantUsage
        let thermal: String
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: thermal = "normal"
        case .fair: thermal = "warm"
        case .serious: thermal = "hot"
        case .critical: thermal = "too hot"
        @unknown default: thermal = "unknown"
        }
        let f = DateFormatter(); f.dateStyle = .full; f.timeStyle = .short
        return text("""
        Battery: \(battery)
        Network: \(net)
        Free storage: \(free.map { ByteCountFormatter.string(fromByteCount: $0, countStyle: .file) } ?? "unknown")
        Time: \(f.string(from: Date())) (\(TimeZone.current.identifier))
        Thermal state: \(thermal)
        Device: \(model), \(name)
        """)
    }

    // MARK: clipboard

    static let clipboardRead = ClosureTool(
        name: "clipboard_read", description: "Read the text on the clipboard. iOS asks the user each time.",
        schema: Schema.object([:]), group: "Clipboard", risk: .readOnly) { _, ctx in
        guard !ctx.isRuleRun else { return .error("A message rule's run can't read the clipboard.") }
        let s = await MainActor.run { UIPasteboard.general.string }
        return s.map { text("Clipboard:\n\($0)") } ?? text("The clipboard has no text (or the user didn't allow pasting).")
    }

    static let clipboardWrite = ClosureTool(
        name: "clipboard_write", description: "Copy text to the clipboard.",
        schema: Schema.object(["text": Schema.string("Text to copy")], required: ["text"]), group: "Clipboard", risk: .local) { input, _ in
        let t = input["text"]?.stringValue ?? ""
        await MainActor.run { UIPasteboard.general.string = t }
        return text("Copied \(t.count) characters.")
    }

    // MARK: other apps

    static let openURL = ClosureTool(
        name: "open_url",
        description: "Open a link in its app (Safari for web pages, or an app's own link such as maps://, music://). tel:, sms:, facetime: and mailto: links start a call or message and need the user's OK.",
        schema: Schema.object(["url": Schema.string("The link")], required: ["url"]), group: "Open links",
        riskFn: { i in
            let scheme = URL(string: i["url"]?.stringValue ?? "")?.scheme?.lowercased() ?? ""
            return ["tel", "telprompt", "sms", "facetime", "facetime-audio", "mailto"].contains(scheme) ? .outward : .local
        },
        target: { i in
            let u = URL(string: i["url"]?.stringValue ?? "")
            if let h = u?.host, ["http", "https"].contains(u?.scheme ?? "") { return "web: \(h)" }
            return "Open: \(u?.scheme ?? "?")"
        },
        summary: { "Open \($0["url"]?.stringValue ?? "")" }) { input, _ in
        guard let s = input["url"]?.stringValue, let u = URL(string: s), u.scheme != nil else { return .error("That isn't a link.") }
        let ok = await UIApplication.shared.open(u)
        return ok ? text("Opened \(s). Buddy can't see that app; ask the user what they see if you need to.") : .error("No app on this iPhone opens \(u.scheme ?? "") links.")
    }

    static let listShortcuts = ClosureTool(
        name: "list_shortcuts", description: "List the shortcuts the user lets Buddy run, with what each does.",
        schema: Schema.object([:]), group: "Shortcuts", risk: .readOnly) { _, _ in
        let list = await MainActor.run { AppModel.shared.state.shortcuts }
        if list.isEmpty { return text("No shortcuts are set up for Buddy yet. The user adds them in Settings → Tools and connections → Shortcuts.") }
        return text(list.map { "- \($0.name): \($0.description)\($0.outward ? " (acts outside the phone)" : "")" }.joined(separator: "\n"))
    }

    static func runShortcut(_ registered: [RegisteredShortcut]) -> ClosureTool { ClosureTool(
        name: "run_shortcut",
        description: "Run one of the user's shortcuts (see list_shortcuts), optionally with text as its input, and get its result. Shortcuts can do things in other apps.",
        schema: Schema.object(["name": Schema.string("The shortcut's exact name"), "input": Schema.string("Text passed to the shortcut (optional)")], required: ["name"]),
        group: "Shortcuts",
        riskFn: { i in
            let n = i["name"]?.stringValue ?? ""
            if let r = SensitiveWords.risk(of: n), r > .outward { return r }
            return (registered.first { $0.name == n }?.outward ?? true) ? .outward : .local
        },
        target: { "Shortcut: \($0["name"]?.stringValue ?? "")" },
        summary: { i in "Run the shortcut “\(i["name"]?.stringValue ?? "")”" + (i["input"]?.stringValue.map { " with: \($0)" } ?? "") }) { input, ctx in
        let name = input["name"]?.stringValue ?? ""
        guard registered.contains(where: { $0.name == name }) else { return .error("“\(name)” isn't one of the shortcuts the user lets Buddy run. Use list_shortcuts.") }
        guard !ctx.isRuleRun else { return .error("A message rule's run can't open Shortcuts.") }
        let r = await ShortcutRunner.shared.run(name: name, input: input["input"]?.stringValue)
        return r.ok ? text("Shortcut finished. Result: \(r.result)") : .error(r.result)
    } }

    static let composeMessage = ClosureTool(
        name: "compose_message",
        description: "Open a text message (iMessage/SMS) with recipients and text filled in. The user reviews it and taps Send themselves; the result says whether they sent it.",
        schema: Schema.object(["to": Schema.array(Schema.string("Phone number or email"), "Recipients"), "text": Schema.string("The message")], required: ["to", "text"]),
        group: "Messages", risk: .local, target: { _ in "Messages" },
        summary: { "Message to \(($0["to"]?.arrayValue ?? []).compactMap(\.stringValue).joined(separator: ", ")): \($0["text"]?.stringValue ?? "")" }) { input, ctx in
        guard !ctx.isRuleRun else { return .error("Use your final answer for the reply.") }
        let to = (input["to"]?.arrayValue ?? []).compactMap(\.stringValue)
        return text(await Presenter.shared.composeMessage(to: to, body: input["text"]?.stringValue ?? ""))
    }

    static let composeEmail = ClosureTool(
        name: "compose_email",
        description: "Open an email with recipients, subject and text filled in. The user reviews it and taps Send themselves.",
        schema: Schema.object(["to": Schema.array(Schema.string("Address"), "Recipients"), "subject": Schema.string("Subject"), "body": Schema.string("The email")], required: ["to", "body"]),
        group: "Mail", risk: .local, target: { _ in "Mail" },
        summary: { "Email to \(($0["to"]?.arrayValue ?? []).compactMap(\.stringValue).joined(separator: ", ")): \($0["subject"]?.stringValue ?? "")" }) { input, ctx in
        guard !ctx.isRuleRun else { return .error("A message rule's run can't open Mail.") }
        let to = (input["to"]?.arrayValue ?? []).compactMap(\.stringValue)
        return text(await Presenter.shared.composeMail(to: to, subject: input["subject"]?.stringValue ?? "", body: input["body"]?.stringValue ?? ""))
    }

    static let share = ClosureTool(
        name: "share",
        description: "Open the share sheet with a text or a file from Buddy's workspace; the user picks the app.",
        schema: Schema.object(["text": Schema.string("Text to share"), "file": Schema.string("A workspace file path to share")]),
        group: "Share", risk: .local, target: { _ in "Share" }) { input, ctx in
        guard !ctx.isRuleRun else { return .error("A message rule's run can't share.") }
        var items: [Any] = []
        if let t = input["text"]?.stringValue, !t.isEmpty { items.append(t) }
        if let f = input["file"]?.stringValue {
            let root = await MainActor.run { AppModel.shared.store.workspace }
            let u = root.appendingPathComponent(f).standardizedFileURL
            guard u.path.hasPrefix(root.standardizedFileURL.path), FileManager.default.fileExists(atPath: u.path) else { return .error("No such file in the workspace.") }
            items.append(u)
        }
        guard !items.isEmpty else { return .error("Give text or a file.") }
        return text(await Presenter.shared.share(items))
    }

    // MARK: clock

    static let setAlarm = ClosureTool(
        name: "set_alarm", description: "Set an alarm at a time (HH:MM, 24-hour; today, or tomorrow if that time has passed) with a label.",
        schema: Schema.object(["time": Schema.string("HH:MM"), "label": Schema.string("What it's for")], required: ["time"]),
        group: "Clock", risk: .local, summary: { "Alarm at \($0["time"]?.stringValue ?? "") \($0["label"]?.stringValue ?? "")" }) { input, _ in
        let parts = (input["time"]?.stringValue ?? "").split(separator: ":").compactMap { Int($0) }
        guard parts.count >= 1, (0..<24).contains(parts[0]) else { return .error("Give the time as HH:MM.") }
        let cal = Calendar.current
        var d = cal.date(bySettingHour: parts[0], minute: parts.count > 1 ? parts[1] : 0, second: 0, of: Date())!
        if d <= Date() { d = cal.date(byAdding: .day, value: 1, to: d)! }
        return await Alarms.schedule(at: d, label: input["label"]?.stringValue ?? "Alarm")
    }

    static let startTimer = ClosureTool(
        name: "start_timer", description: "Start a timer for a number of seconds, with a label.",
        schema: Schema.object(["seconds": Schema.integer("Length in seconds"), "label": Schema.string("What it's for")], required: ["seconds"]),
        group: "Clock", risk: .local, summary: { "Timer for \($0["seconds"]?.intValue ?? 0) s" }) { input, _ in
        guard let s = input["seconds"]?.intValue, s > 0, s <= 86_400 else { return .error("Give 1 to 86,400 seconds.") }
        return await Alarms.schedule(at: Date().addingTimeInterval(TimeInterval(s)), label: input["label"]?.stringValue ?? "Timer")
    }

    // MARK: calendar

    static let calendarEvents = ClosureTool(
        name: "calendar_events", description: "Read the user's calendar between two dates (default: the next 7 days).",
        schema: Schema.object(["from": Schema.string("Start, YYYY-MM-DD (optional)"), "to": Schema.string("End, YYYY-MM-DD (optional)")]),
        group: "Calendar", risk: .readOnly) { input, _ in
        let store = EKEventStore()
        guard (try? await store.requestFullAccessToEvents()) == true else { return .error("The user hasn't allowed Buddy to read the calendar (Settings → Privacy → Calendars).") }
        let f = DateFormatter(); f.dateFormat = "yyyy-MM-dd"
        let from = input["from"]?.stringValue.flatMap { f.date(from: $0) } ?? Calendar.current.startOfDay(for: Date())
        let to = input["to"]?.stringValue.flatMap { f.date(from: $0) }.map { $0.addingTimeInterval(86_399) } ?? from.addingTimeInterval(7 * 86_400)
        let events = store.events(matching: store.predicateForEvents(withStart: from, end: to, calendars: nil)).sorted { $0.startDate < $1.startDate }
        if events.isEmpty { return text("No events.") }
        let out = DateFormatter(); out.dateFormat = "EEE d MMM HH:mm"
        return text(events.prefix(200).map { e in
            "- \(e.isAllDay ? "All day " + f.string(from: e.startDate) : out.string(from: e.startDate) + "–" + out.string(from: e.endDate)): \(e.title ?? "(no title)")\(e.location.map { " @ \($0)" } ?? "")"
        }.joined(separator: "\n"))
    }

    static let addCalendarEvent = ClosureTool(
        name: "add_calendar_event", description: "Open a new calendar event filled in for the user to check and save.",
        schema: Schema.object(["title": Schema.string("Title"), "start": Schema.string("Start, YYYY-MM-DD HH:MM"), "end": Schema.string("End, YYYY-MM-DD HH:MM (optional)"),
                               "location": Schema.string("Where (optional)"), "notes": Schema.string("Notes (optional)")], required: ["title", "start"]),
        group: "Calendar", risk: .local) { input, ctx in
        guard !ctx.isRuleRun else { return .error("A message rule's run can't open the calendar.") }
        let store = EKEventStore()
        _ = try? await store.requestWriteOnlyAccessToEvents()
        guard let start = WhenParser.parse(input["start"]?.stringValue ?? "") else { return .error("Give the start as YYYY-MM-DD HH:MM.") }
        let end = WhenParser.parse(input["end"]?.stringValue ?? "") ?? start.addingTimeInterval(3600)
        return text(await Presenter.shared.newEvent(store: store, title: input["title"]?.stringValue ?? "Event", start: start, end: end,
                                                    notes: input["notes"]?.stringValue, location: input["location"]?.stringValue))
    }

    // MARK: location, contacts, camera, media

    static let location = ClosureTool(
        name: "get_location", description: "Get the iPhone's current location (Buddy asks the user each time).",
        schema: Schema.object([:]), group: "Location", risk: .readOnly) { _, ctx in
        guard !ctx.isRuleRun else { return .error("A message rule's run can't get the location.") }
        let ok = await AppModel.shared.presentApproval(ApprovalRequest(chatID: ctx.chatID, title: "Location", detail: "Share your current location with the agent?",
                                                                      risk: .readOnly, target: "Location", reason: "Buddy asks every time."))
        guard ok == .approved else { return .error("The user didn't share their location.") }
        do {
            let loc = try await LocationFetcher().fetch()
            var place = ""
            if let p = try? await CLGeocoder().reverseGeocodeLocation(loc).first {
                place = [p.name, p.locality, p.administrativeArea, p.country].compactMap { $0 }.joined(separator: ", ")
            }
            return text(String(format: "%.5f, %.5f (±%.0f m)%@", loc.coordinate.latitude, loc.coordinate.longitude, loc.horizontalAccuracy, place.isEmpty ? "" : "\n\(place)"))
        } catch {
            return .error("No location: \(error.localizedDescription)")
        }
    }

    static let findContact = ClosureTool(
        name: "find_contact", description: "Find a contact's phone numbers and email addresses by name.",
        schema: Schema.object(["name": Schema.string("Name to look for")], required: ["name"]), group: "Contacts", risk: .readOnly) { input, ctx in
        guard !ctx.isRuleRun else { return .error("A message rule's run can't read contacts.") }
        let store = CNContactStore()
        guard (try? await store.requestAccess(for: .contacts)) == true else { return .error("The user hasn't allowed Buddy to read contacts.") }
        let keys = [CNContactGivenNameKey, CNContactFamilyNameKey, CNContactPhoneNumbersKey, CNContactEmailAddressesKey, CNContactOrganizationNameKey] as [CNKeyDescriptor]
        let found = (try? store.unifiedContacts(matching: CNContact.predicateForContacts(matchingName: input["name"]?.stringValue ?? ""), keysToFetch: keys)) ?? []
        if found.isEmpty { return text("No contact matches.") }
        return text(found.prefix(10).map { c in
            let n = [c.givenName, c.familyName].filter { !$0.isEmpty }.joined(separator: " ")
            let phones = c.phoneNumbers.map { "\(CNLabeledValue<NSString>.localizedString(forLabel: $0.label ?? "")): \($0.value.stringValue)" }
            let mails = c.emailAddresses.map { $0.value as String }
            return "- \(n.isEmpty ? c.organizationName : n): " + (phones + mails).joined(separator: "; ")
        }.joined(separator: "\n"))
    }

    static let takePhoto = ClosureTool(
        name: "take_photo", description: "Open the camera for the user to take a photo, and look at it.",
        schema: Schema.object([:]), group: "Camera", risk: .readOnly) { _, ctx in
        guard !ctx.isRuleRun else { return .error("A message rule's run can't use the camera.") }
        guard let img = await Presenter.shared.takePhoto(), let d = img.jpegForModel() else { return .error("No photo was taken.") }
        return ToolOutput("The user took this photo.", images: [LLMImage(mediaType: "image/jpeg", data: d)])
    }

    static let media = ClosureTool(
        name: "music", description: "Control Apple Music on this iPhone: what's playing, play, pause, next, previous.",
        schema: Schema.object(["action": Schema.string("What to do", enumValues: ["status", "play", "pause", "next", "previous"])], required: ["action"]),
        group: "Music", risk: .local) { input, _ in
        let a = input["action"]?.stringValue ?? "status"
        let s = await MainActor.run { () -> String in
            let p = MPMusicPlayerController.systemMusicPlayer
            switch a {
            case "play": p.play()
            case "pause": p.pause()
            case "next": p.skipToNextItem()
            case "previous": p.skipToPreviousItem()
            default: break
            }
            let item = p.nowPlayingItem
            let state = p.playbackState == .playing ? "playing" : (p.playbackState == .paused ? "paused" : "stopped")
            return "Apple Music is \(state)" + (item.map { ": \($0.title ?? "?") — \($0.artist ?? "?")" } ?? ".")
        }
        return text(s + " (Buddy can only control Apple Music; other apps' playback isn't open to apps on iOS.)")
    }

    static let notify = ClosureTool(
        name: "notify", description: "Show the user a short notification (progress on a long task, a reminder).",
        schema: Schema.object(["title": Schema.string("Title"), "body": Schema.string("Text")], required: ["body"]),
        group: "Notifications", risk: .local) { input, ctx in
        let c = UNMutableNotificationContent()
        c.title = input["title"]?.stringValue ?? "Buddy"
        c.body = input["body"]?.stringValue ?? ""
        c.userInfo = ["chatID": ctx.chatID.uuidString]
        try await UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: UUID().uuidString, content: c, trigger: nil))
        return text("Shown.")
    }
}

/// The current network, from NWPathMonitor.
enum NetworkStatus {
    static func describe() async -> String {
        await withCheckedContinuation { cont in
            let m = NWPathMonitor()
            let once = OnceFlag()
            m.pathUpdateHandler = { p in
                guard once.fire() else { return }
                var parts: [String] = [p.status == .satisfied ? "online" : "offline"]
                if p.usesInterfaceType(.wifi) { parts.append("Wi-Fi") }
                if p.usesInterfaceType(.cellular) { parts.append("cellular") }
                if p.usesInterfaceType(.wiredEthernet) { parts.append("wired") }
                if p.isExpensive { parts.append("metered") }
                if p.isConstrained { parts.append("Low Data Mode") }
                m.cancel()
                cont.resume(returning: parts.joined(separator: ", "))
            }
            m.start(queue: .global())
        }
    }
}

final class OnceFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var done = false
    func fire() -> Bool { lock.lock(); defer { lock.unlock() }; if done { return false }; done = true; return true }
}

final class LocationFetcher: NSObject, CLLocationManagerDelegate {
    private let manager = CLLocationManager()
    private var cont: CheckedContinuation<CLLocation, Error>?

    @MainActor
    func fetch() async throws -> CLLocation {
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyHundredMeters
        if manager.authorizationStatus == .notDetermined { manager.requestWhenInUseAuthorization() }
        return try await withCheckedThrowingContinuation { c in
            cont = c
            manager.requestLocation()
        }
    }
    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        if let l = locations.last { cont?.resume(returning: l); cont = nil }
    }
    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        cont?.resume(throwing: error); cont = nil
    }
}

/// Alarms and timers: real alarms with AlarmKit on iOS 26 and later; a time-sensitive
/// notification on earlier versions (it doesn't ring through silent mode).
enum Alarms {
    static func schedule(at date: Date, label: String) async -> ToolOutput {
        let f = DateFormatter(); f.dateStyle = .short; f.timeStyle = .short
        #if canImport(AlarmKit)
        if #available(iOS 26.0, *) {
            do {
                let m = AlarmManager.shared
                if m.authorizationState != .authorized {
                    let s = try await m.requestAuthorization()
                    guard s == .authorized else { return .error("The user hasn't allowed Buddy to set alarms.") }
                }
                let alert = AlarmPresentation.Alert(title: LocalizedStringResource(stringLiteral: label),
                                                    stopButton: AlarmButton(text: "Stop", textColor: .white, systemImageName: "stop.circle"))
                let attrs = AlarmAttributes<BuddyAlarmMetadata>(presentation: AlarmPresentation(alert: alert), metadata: nil, tintColor: .accentColor)
                let config = AlarmManager.AlarmConfiguration<BuddyAlarmMetadata>(schedule: .fixed(date), attributes: attrs)
                _ = try await m.schedule(id: UUID(), configuration: config)
                return ToolOutput("Alarm set for \(f.string(from: date)): \(label).")
            } catch {
                return .error("The alarm couldn't be set: \(error.localizedDescription)")
            }
        }
        #endif
        let c = UNMutableNotificationContent()
        c.title = label
        c.body = "Buddy: \(label)"
        c.sound = .defaultCritical
        c.interruptionLevel = .timeSensitive
        let comps = Calendar.current.dateComponents([.year, .month, .day, .hour, .minute, .second], from: date)
        do {
            try await UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: "alarm-\(UUID())", content: c,
                                                                                   trigger: UNCalendarNotificationTrigger(dateMatching: comps, repeats: false)))
            return ToolOutput("Set a notification for \(f.string(from: date)): \(label). (On this iOS version it's a notification, not an alarm: it won't ring in silent mode.)")
        } catch {
            return .error("Couldn't set it: \(error.localizedDescription)")
        }
    }
}

#if canImport(AlarmKit)
@available(iOS 26.0, *)
struct BuddyAlarmMetadata: AlarmMetadata {}
#endif
