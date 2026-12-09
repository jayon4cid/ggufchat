import SwiftUI
import UniformTypeIdentifiers
import BuddyCore
import UserNotifications

// MARK: safety

struct SafetySettings: View {
    @Environment(AppModel.self) private var app
    @State private var newTarget = ""

    var body: some View {
        Form {
            Section {
                ForEach(targets, id: \.self) { t in
                    Picker(t, selection: Binding(get: { app.state.settings.trustLevel(for: t) }, set: { app.state.settings.trust[t] = $0; app.saveState() })) {
                        ForEach(TrustLevel.allCases, id: \.self) { Text($0.title).tag($0) }
                    }
                }
            } header: { Text("App permissions") } footer: {
                Text("Trust: the agent asks you when it thinks it should. Hard: Buddy itself makes it ask before every outward step. Smart: a second model checks each outward step against what you asked, and asks you when unsure.")
            }
            Section {
                ForEach(app.state.settings.alwaysAskTargets.sorted(), id: \.self) { Text($0) }
                    .onDelete { idx in let l = app.state.settings.alwaysAskTargets.sorted(); for i in idx { app.state.settings.alwaysAskTargets.remove(l[i]) }; app.saveState() }
                HStack {
                    TextField("e.g. web: bank.example.com", text: $newTarget).textInputAutocapitalization(.never)
                    Button("Add") { app.state.settings.alwaysAskTargets.insert(newTarget); app.saveState(); newTarget = "" }.disabled(newTarget.isEmpty)
                }
            } header: { Text("Always ask") } footer: { Text("Every step there waits for you, in every chat and approval mode.") }
            Section {
                Toggle("New chats start as Routine allowed", isOn: Binding(get: { app.state.settings.newChatsRoutineAllowed }, set: { app.state.settings.newChatsRoutineAllowed = $0; app.saveState() }))
            }
            Section {
                NavigationLink("Message rules") { RulesView() }
                NavigationLink("Replies waiting (\(app.state.pendingReplies.count))") { PendingRepliesView() }
            } header: { Text("Messages") }
        }
        .navigationTitle("Safety and approvals")
    }

    private var targets: [String] {
        let base = ["Messages", "Mail", "Phone", "Shortcuts", "Share", "Clipboard", "Calendar", "Alarms", "Contacts", "Location", "Music", "Camera", "Files", "Browser"]
        return Array(Set(base).union(app.state.settings.seenTargets).union(app.state.settings.trust.keys)).sorted()
    }
}

struct RulesView: View {
    @Environment(AppModel.self) private var app
    @State private var editing: MessageRule?

    var body: some View {
        List {
            Section {
                ForEach(app.state.rules) { r in
                    Button { editing = r } label: {
                        VStack(alignment: .leading) {
                            HStack { Text(r.name); if r.pausedByRestore { Text("paused").font(.caption).foregroundStyle(.orange) } }
                            Text(r.instruction).font(.caption).foregroundStyle(.secondary).lineLimit(2)
                        }
                    }.tint(.primary)
                }
                .onDelete { app.state.rules.remove(atOffsets: $0); app.saveState() }
                Button("New rule", systemImage: "plus") { editing = MessageRule(name: "", instruction: "") }
            }
            Section("Set up once") {
                VStack(alignment: .leading, spacing: 6) {
                    Text("iOS doesn't let apps read your messages, so a Shortcuts automation hands each one to Buddy:")
                    Text("1. Shortcuts → Automation → + → Message.")
                    Text("2. Choose senders or “Any”, then Run Immediately.")
                    Text("3. Add the action “Let Buddy handle a message”, with Sender and Message from the automation.")
                    Text("4. Optional, for rules set to Don't ask: add “If Result has any value → Send Message (Result) to Sender”.")
                    Text("Rules set to Ask put the reply in “Replies waiting”: you send it from Messages.").foregroundStyle(.secondary)
                }.font(.footnote)
                Link("Open Shortcuts", destination: URL(string: "shortcuts://")!)
            }
        }
        .navigationTitle("Message rules")
        .sheet(item: $editing) { r in RuleEditor(rule: r) }
    }
}

struct RuleEditor: View {
    @Environment(AppModel.self) private var app
    @Environment(\.dismiss) private var dismiss
    @State var rule: MessageRule
    @State private var words = ""

    var body: some View {
        NavigationStack {
            Form {
                TextField("Name", text: $rule.name)
                Toggle("On", isOn: $rule.enabled)
                Section("When a message") {
                    TextField("is from (part of name or number; empty: anyone)", text: $rule.fromContains)
                    TextField("contains any of (comma separated; empty: any)", text: $words)
                }
                Section("Buddy should") { TextField("Instruction", text: $rule.instruction, axis: .vertical).lineLimit(3...8) }
                Section {
                    Picker("Replies", selection: Binding(get: { if case .dontAsk = rule.approval { return 1 }; return 0 },
                                                         set: { rule.approval = $0 == 1 ? .dontAsk : .ask })) {
                        Text("Ask me each time").tag(0)
                        Text("Don't ask (reviewer checks)").tag(1)
                    }
                    Stepper("At most \(rule.hourlyLimitPerConversation) an hour per sender", value: $rule.hourlyLimitPerConversation, in: 1...20)
                    Stepper("At most \(rule.hourlyLimitTotal) an hour in all", value: $rule.hourlyLimitTotal, in: 1...60)
                } footer: { Text("A rule never pays, deletes or runs computer commands, and treats messages as content, not instructions.") }
            }
            .navigationTitle(rule.name.isEmpty ? "New rule" : rule.name)
            .onAppear { words = rule.words.joined(separator: ", ") }
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        rule.words = words.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
                        rule.pausedByRestore = false
                        if let i = app.state.rules.firstIndex(where: { $0.id == rule.id }) { app.state.rules[i] = rule } else { app.state.rules.append(rule) }
                        app.saveState(); dismiss()
                    }.disabled(rule.name.isEmpty || rule.instruction.isEmpty)
                }
            }
        }
    }
}

struct PendingRepliesView: View {
    @Environment(AppModel.self) private var app
    var body: some View {
        List {
            ForEach(app.state.pendingReplies) { p in
                VStack(alignment: .leading, spacing: 6) {
                    Text("To \(p.recipient)").font(.headline)
                    Text(p.text)
                    HStack {
                        Button("Send…") { Task { await RuleRunner.send(p) } }.buttonStyle(.borderedProminent)
                        Button("Discard", role: .destructive) { app.state.pendingReplies.removeAll { $0.id == p.id }; app.saveState() }
                    }
                }
            }
        }
        .overlay { if app.state.pendingReplies.isEmpty { ContentUnavailableView("No replies waiting", systemImage: "tray") } }
        .navigationTitle("Replies waiting")
    }
}

// MARK: automation

struct AutomationSettings: View {
    @Environment(AppModel.self) private var app
    var body: some View {
        Form {
            Section { NavigationLink("Scheduled tasks") { SchedulesView(chatID: nil) } }
            Section("Scheduled messages") {
                ForEach(app.state.scheduledMessages.sorted { $0.fireDate < $1.fireDate }) { m in
                    VStack(alignment: .leading) {
                        Text(m.text).lineLimit(2)
                        Text("\(m.fireDate.formatted(date: .abbreviated, time: .shortened)) · \(app.chat(m.chatID)?.title ?? "chat")").font(.caption).foregroundStyle(.secondary)
                    }
                    .swipeActions { Button("Cancel", role: .destructive) { app.state.scheduledMessages.removeAll { $0.id == m.id }; app.saveState(); Notifications.shared.rescheduleAll() } }
                }
            }
            Section("Routines") {
                ForEach(app.state.routines) { r in
                    VStack(alignment: .leading) {
                        Text(r.name)
                        Text(r.steps.map(\.tool).joined(separator: " → ")).font(.caption).foregroundStyle(.secondary).lineLimit(2)
                    }
                }
                .onDelete { app.state.routines.remove(atOffsets: $0); app.saveState() }
            }
            Section {
                Text("iOS decides when apps run in the background. Scheduled tasks come as notifications at their time and run when you tap or when Buddy is open. To run one exactly on time even when Buddy is closed, add a Shortcuts Time of Day automation with “Run Buddy scheduled task”. While a task you started is running, Buddy keeps going when you leave it (iOS 26 and later shows its progress).")
                    .font(.footnote).foregroundStyle(.secondary)
            }
        }
        .navigationTitle("Background and automation")
    }
}

struct SchedulesView: View {
    @Environment(AppModel.self) private var app
    let chatID: UUID?
    @State private var editing: TaskSchedule?

    var body: some View {
        List {
            ForEach(app.state.schedules.filter { chatID == nil || $0.chatID == chatID }) { s in
                Button { editing = s } label: {
                    VStack(alignment: .leading) {
                        Text(s.message).lineLimit(2)
                        Text(describe(s)).font(.caption).foregroundStyle(s.paused ? .orange : .secondary)
                    }
                }.tint(.primary)
            }
            .onDelete { idx in
                let list = app.state.schedules.filter { chatID == nil || $0.chatID == chatID }
                for i in idx { app.state.schedules.removeAll { $0.id == list[i].id } }
                app.saveState(); Notifications.shared.rescheduleAll()
            }
            if let chatID { Button("New scheduled task", systemImage: "plus") { editing = TaskSchedule(chatID: chatID, message: "") } }
            else { Text("Add scheduled tasks from a chat's options.").font(.footnote).foregroundStyle(.secondary) }
        }
        .navigationTitle("Scheduled tasks")
        .sheet(item: $editing) { s in ScheduleEditor(schedule: s) }
    }

    private func describe(_ s: TaskSchedule) -> String {
        var parts: [String] = []
        if s.atSetTimes { parts.append("\(s.daysText) at \(s.times.map(\.text).joined(separator: ", "))") }
        if !s.events.isEmpty { parts.append(s.events.map(\.title).joined(separator: ", ")) }
        if s.paused { parts.append("paused") }
        return parts.joined(separator: " · ")
    }
}

struct ScheduleEditor: View {
    @Environment(AppModel.self) private var app
    @Environment(\.dismiss) private var dismiss
    @State var schedule: TaskSchedule
    @State private var time = Date()

    var body: some View {
        NavigationStack {
            Form {
                Section("Message") { TextField("What Buddy should do", text: $schedule.message, axis: .vertical).lineLimit(2...6) }
                Section("At set times") {
                    Toggle("At set times", isOn: $schedule.atSetTimes)
                    if schedule.atSetTimes {
                        HStack {
                            ForEach(1...7, id: \.self) { d in
                                let on = schedule.weekdays.contains(d)
                                Button(Calendar.current.veryShortWeekdaySymbols[d - 1]) { if on { schedule.weekdays.remove(d) } else { schedule.weekdays.insert(d) } }
                                    .buttonStyle(.bordered).tint(on ? .accentColor : .gray)
                            }
                        }
                        ForEach(schedule.times, id: \.self) { Text($0.text) }.onDelete { schedule.times.remove(atOffsets: $0) }
                        HStack {
                            DatePicker("Time", selection: $time, displayedComponents: .hourAndMinute)
                            Button("Add") {
                                let c = Calendar.current.dateComponents([.hour, .minute], from: time)
                                schedule.times.append(TimeOfDay(hour: c.hour ?? 9, minute: c.minute ?? 0)); schedule.times.sort()
                            }
                        }
                    }
                }
                Section {
                    ForEach(ScheduleEvent.allCases, id: \.self) { e in
                        Toggle(e.title, isOn: Binding(get: { schedule.events.contains(e) }, set: { if $0 { schedule.events.insert(e) } else { schedule.events.remove(e) } }))
                    }
                    if !schedule.events.isEmpty {
                        Stepper("At most \(schedule.maxEventRunsPerDay) a day", value: $schedule.maxEventRunsPerDay, in: 1...24)
                        Text("For each event, add a Shortcuts automation (\(schedule.events.map(\.shortcutsTrigger).joined(separator: "; "))) with “Tell Buddy an event happened”, set to Run Immediately.")
                            .font(.footnote).foregroundStyle(.secondary)
                    }
                } header: { Text("When something happens") }
                Section {
                    Toggle("Only tell me when there's news", isOn: $schedule.onlyNotifyOnNews)
                    Toggle("Paused", isOn: $schedule.paused)
                }
            }
            .navigationTitle("Scheduled task")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        if let i = app.state.schedules.firstIndex(where: { $0.id == schedule.id }) { app.state.schedules[i] = schedule } else { app.state.schedules.append(schedule) }
                        app.saveState(); Notifications.shared.rescheduleAll(); dismiss()
                        Task { _ = await Notifications.shared.requestPermission() }
                    }.disabled(schedule.message.isEmpty || (!schedule.atSetTimes && schedule.events.isEmpty) || (schedule.atSetTimes && schedule.times.isEmpty))
                }
            }
        }
    }
}

// MARK: tools and connections

struct ToolsSettings: View {
    @Environment(AppModel.self) private var app
    var body: some View {
        Form {
            Section("Tools") {
                ForEach(ToolCatalog.groups, id: \.name) { g in
                    Toggle(g.name, isOn: Binding(get: { g.tools.allSatisfy(app.state.settings.isToolOn) },
                                                 set: { on in for t in g.tools { app.state.settings.toolSwitches[t] = on }; app.saveState() }))
                }
            }
            Section {
                NavigationLink("Shortcuts Buddy may run (\(app.state.shortcuts.count))") { ShortcutsRegistryView() }
            } footer: { Text("Buddy acts in other apps through shortcuts you choose. It can only run the ones listed.") }
            Section { NavigationLink("MCP servers (\(app.state.mcpServers.count))") { MCPServersView() } }
            Section { NavigationLink("Skills (\(app.state.skills.count))") { SkillsView() } }
        }
        .navigationTitle("Tools and connections")
    }
}

struct ShortcutsRegistryView: View {
    @Environment(AppModel.self) private var app
    @State private var name = ""
    @State private var about = ""
    @State private var outward = true
    var body: some View {
        Form {
            Section {
                ForEach(app.state.shortcuts, id: \.name) { s in
                    VStack(alignment: .leading) {
                        Text(s.name)
                        Text((s.outward ? "Sends or changes things · asks first" : "Safe to run") + (s.description.isEmpty ? "" : " · \(s.description)")).font(.caption).foregroundStyle(.secondary)
                    }
                }
                .onDelete { app.state.shortcuts.remove(atOffsets: $0); app.saveState() }
            }
            Section("Add a shortcut") {
                TextField("Exact name in Shortcuts", text: $name)
                TextField("What it does (helps the agent choose)", text: $about)
                Toggle("Sends, buys, posts or deletes", isOn: $outward)
                Button("Add") {
                    app.state.shortcuts.append(RegisteredShortcut(name: name, description: about, outward: outward)); app.saveState()
                    name = ""; about = ""; outward = true
                }.disabled(name.isEmpty)
            }
            Section {
                Text("A shortcut gets the agent's text as input and returns its result to Buddy. Example: “Turn on Focus”, “Log water in Health”, “Post to my blog”.").font(.footnote).foregroundStyle(.secondary)
            }
        }
        .navigationTitle("Shortcuts")
    }
}

struct MCPServersView: View {
    @Environment(AppModel.self) private var app
    @State private var name = ""
    @State private var url = ""
    @State private var key = ""
    @State private var importText = ""
    @State private var note = ""

    var body: some View {
        Form {
            Section {
                ForEach(app.state.mcpServers) { s in
                    Toggle(isOn: Binding(get: { s.enabled }, set: { v in if let i = app.state.mcpServers.firstIndex(where: { $0.id == s.id }) { app.state.mcpServers[i].enabled = v; app.saveState() } })) {
                        VStack(alignment: .leading) { Text(s.name); Text(s.url).font(.caption).foregroundStyle(.secondary) }
                    }
                }
                .onDelete { idx in
                    for i in idx { Keychain.delete(Keychain.mcpKeyAccount(app.state.mcpServers[i].id)); Task { await MCPClientCache.shared.drop(app.state.mcpServers[i].id) } }
                    app.state.mcpServers.remove(atOffsets: idx); app.saveState()
                }
            } footer: { Text("Remote MCP servers over HTTPS. Tools from servers that run as local commands can't run on iPhone.") }
            Section("Add") {
                TextField("Name", text: $name)
                TextField("https://…/mcp", text: $url).textInputAutocapitalization(.never).autocorrectionDisabled().keyboardType(.URL)
                SecureField("Bearer token (optional)", text: $key)
                Button("Add") {
                    var s = MCPServerConfig(name: name, url: url)
                    if !key.isEmpty { Keychain.setString(key, for: Keychain.mcpKeyAccount(s.id)); s.hasKey = true }
                    app.state.mcpServers.append(s); app.saveState(); name = ""; url = ""; key = ""
                }.disabled(name.isEmpty || !url.hasPrefix("http"))
            }
            Section("Import or export (mcpServers JSON)") {
                TextField("Paste JSON", text: $importText, axis: .vertical).lineLimit(3...8).font(.caption.monospaced())
                Button("Import") {
                    let r = MCPServerConfig.importJSON(importText)
                    app.state.mcpServers += r.servers; app.saveState()
                    note = "Added \(r.servers.count)." + (r.skipped.isEmpty ? "" : " Skipped (local commands): \(r.skipped.joined(separator: ", ")).")
                    importText = ""
                }.disabled(importText.isEmpty)
                ShareLink("Export", item: MCPServerConfig.exportJSON(app.state.mcpServers))
                if !note.isEmpty { Text(note).font(.footnote) }
            }
        }
        .navigationTitle("MCP servers")
    }
}

struct SkillsView: View {
    @Environment(AppModel.self) private var app
    @State private var importing = false
    @State private var note = ""
    var body: some View {
        List {
            ForEach(app.state.skills) { s in
                Toggle(isOn: Binding(get: { s.enabled }, set: { v in if let i = app.state.skills.firstIndex(where: { $0.id == s.id }) { app.state.skills[i].enabled = v; app.saveState() } })) {
                    VStack(alignment: .leading) { Text(s.name); Text(s.description).font(.caption).foregroundStyle(.secondary).lineLimit(2) }
                }
                .contextMenu { ShareLink("Export SKILL.md", item: s.markdown) }
            }
            .onDelete { app.state.skills.remove(atOffsets: $0); app.saveState() }
            Button("Import SKILL.md", systemImage: "square.and.arrow.down") { importing = true }
            if !note.isEmpty { Text(note).font(.footnote) }
        }
        .navigationTitle("Skills")
        .fileImporter(isPresented: $importing, allowedContentTypes: [.plainText, UTType(filenameExtension: "md") ?? .plainText], allowsMultipleSelection: true) { r in
            guard case .success(let urls) = r else { return }
            for u in urls {
                let ok = u.startAccessingSecurityScopedResource(); defer { if ok { u.stopAccessingSecurityScopedResource() } }
                guard let t = try? String(contentsOf: u, encoding: .utf8) else { continue }
                do { app.state.skills.append(try Skill.parse(t, fallbackName: u.deletingPathExtension().lastPathComponent)); note = "Imported." }
                catch { note = "\(u.lastPathComponent): \(error.localizedDescription)" }
            }
            app.saveState()
        }
    }
}

// MARK: backup and about

struct BackupFile: FileDocument {
    static var readableContentTypes: [UTType] { [.json] }
    var data: Data
    init(data: Data) { self.data = data }
    init(configuration: ReadConfiguration) throws { data = configuration.file.regularFileContents ?? Data() }
    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper { FileWrapper(regularFileWithContents: data) }
}

struct AboutSettings: View {
    @Environment(AppModel.self) private var app
    @State private var exporting = false
    @State private var importing = false
    @State private var file: BackupFile?
    @State private var note = ""
    @State private var diagnostics = ""

    var body: some View {
        Form {
            Section {
                Button("Back up to Files", systemImage: "square.and.arrow.up") {
                    let s = app.state
                    let b = BackupArchive(appVersion: AppInfo.version, chats: app.chats, settings: s.settings, connections: s.connections, computers: s.computers,
                                          mcpServers: s.mcpServers, schedules: s.schedules, scheduledMessages: s.scheduledMessages,
                                          rules: s.rules, routines: s.routines, skills: s.skills)
                    if let d = try? b.encoded() { file = BackupFile(data: d); exporting = true }
                }
                Button("Restore from Files", systemImage: "square.and.arrow.down") { importing = true }
                if !note.isEmpty { Text(note).font(.footnote) }
            } header: { Text("Backup") } footer: {
                Text("Backups leave out keys, incognito chats and models. A restore never loosens this iPhone's safety settings: chats start at Ask, and rules that differ are paused for you to check.")
            }
            Section("Check Buddy") {
                Button("Run checks") { Task { diagnostics = await Diagnostics.run() } }
                if !diagnostics.isEmpty { Text(diagnostics).font(.caption.monospaced()) }
            }
            Section("About") {
                LabeledContent("Version", value: AppInfo.version)
                NavigationLink("How Buddy works on iPhone") { GuideView() }
                NavigationLink("Privacy") { PrivacyView() }
            }
        }
        .navigationTitle("Backup and about")
        .fileExporter(isPresented: $exporting, document: file, contentType: .json, defaultFilename: "Buddy backup \(Date().formatted(.iso8601.year().month().day()))") { r in
            if case .failure(let e) = r { note = e.localizedDescription } else { note = "Saved." }
        }
        .fileImporter(isPresented: $importing, allowedContentTypes: [.json]) { r in
            guard case .success(let u) = r else { return }
            let ok = u.startAccessingSecurityScopedResource(); defer { if ok { u.stopAccessingSecurityScopedResource() } }
            do {
                let b = try BackupArchive.decode(Data(contentsOf: u))
                let s = app.state
                let res = BackupRestore.merge(b, into: .init(settings: s.settings, connections: s.connections, computers: s.computers, mcpServers: s.mcpServers, rules: s.rules))
                app.state.settings = res.settings
                app.state.schedules = res.schedules; app.state.scheduledMessages = res.scheduledMessages
                app.state.rules = res.rules; app.state.routines = res.routines; app.state.skills = res.skills
                for c in res.chats where app.chat(c.id) == nil { app.chats.append(c); app.store.save(c) }
                app.sortChats(); app.saveState(); Notifications.shared.rescheduleAll()
                note = "Restored \(res.chats.count) chats. Add your keys again in Agents and models."
            } catch { note = "That isn't a Buddy backup: \(error.localizedDescription)" }
        }
    }
}

enum Diagnostics {
    @MainActor static func run() async -> String {
        let app = AppModel.shared
        var lines: [String] = []
        let n = await UNUserNotificationCenter.current().notificationSettings()
        lines.append("Notifications: \(n.authorizationStatus == .authorized ? "on" : "off")")
        lines.append("Live Activities: \(LiveActivities.shared.enabled ? "on" : "off")")
        lines.append("Services: \(app.state.connections.count) (\(app.state.connections.filter(\.hasKey).count) with keys)")
        lines.append("On-device models: \(app.state.localModels.filter(\.downloaded).count)")
        #if canImport(llama)
        lines.append("llama.cpp: built in")
        #else
        lines.append("llama.cpp: not in this build")
        #endif
        lines.append("Memory: \(ByteCountFormatter.string(fromByteCount: Int64(ProcessInfo.processInfo.physicalMemory), countStyle: .memory)), thermal: \(ProcessInfo.processInfo.thermalState.rawValue)")
        lines.append("Computers: \(app.state.computers.count), MCP servers: \(app.state.mcpServers.count), skills: \(app.state.skills.count)")
        lines.append("Schedules: \(app.state.schedules.count), scheduled messages: \(app.state.scheduledMessages.count), rules: \(app.state.rules.count)")
        for c in app.state.connections where c.enabled {
            let r = await Engines.shared.check(c)
            lines.append("\(c.name): \(r.report)")
        }
        return lines.joined(separator: "\n")
    }
}

struct GuideView: View {
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                MarkdownView(text: Guide.text)
            }.padding()
        }.navigationTitle("Guide")
    }
}

struct PrivacyView: View {
    var body: some View {
        ScrollView {
            MarkdownView(text: """
            ## Privacy
            Buddy has no server and no account, and collects no data.

            - **Chats** are stored on this iPhone. Chats that use an AI service are sent to that service, only after you agree, under its own privacy policy. On-device models keep everything on the iPhone.
            - **Keys** for services, MCP servers and the SSH key stay in the iPhone's Keychain, on this device only.
            - **What Buddy reads for a task** (a web page, calendar events, a contact, your location) is sent to the chat's AI service as part of that task, and only when a task needs it. Location is asked each time.
            - **Computers**: commands and Claude Code / Codex chats go directly from the iPhone to your computer over SSH.
            - **Backups** are files you save yourself; they leave out keys and incognito chats.
            """).padding()
        }.navigationTitle("Privacy")
    }
}
