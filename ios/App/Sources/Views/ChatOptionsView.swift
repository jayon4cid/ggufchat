import SwiftUI
import BuddyCore

/// A chat's own settings: agent and model, approvals, Lite mode, tools, team, schedules,
/// the computer folder for Claude Code / Codex, the steps taken, and saving a routine.
struct ChatOptionsView: View {
    @Environment(AppModel.self) private var app
    @Environment(\.dismiss) private var dismiss
    let chatID: UUID
    @State private var routineName = ""

    var body: some View {
        NavigationStack {
            if let chat = app.chat(chatID) {
                Form {
                    Section("Agent") {
                        EnginePicker(engine: Binding(get: { chat.engine }, set: { e in app.update(chatID) { $0.engine = e; $0.remoteSessionID = nil } }),
                                     model: Binding(get: { chat.model }, set: { m in app.update(chatID) { $0.model = m } }))
                    }
                    Section {
                        Picker("Approvals", selection: Binding(get: { chat.approvalMode }, set: { m in app.update(chatID) { $0.approvalMode = m } })) {
                            ForEach(ChatApprovalMode.allCases, id: \.self) { Text($0.title).tag($0) }
                        }
                        if !chat.allowedWithoutAsking.isEmpty {
                            ForEach(chat.allowedWithoutAsking.sorted(), id: \.self) { t in
                                Text(t).swipeActions { Button("Remove", role: .destructive) { app.update(chatID) { $0.allowedWithoutAsking.remove(t) } } }
                            }
                        }
                    } header: { Text("Approvals") } footer: {
                        Text("Ask: Buddy asks before anything outward (send, post, buy, delete). Routine allowed: everyday steps run without a card, and you still see each. Always ask: every step waits for you. Payments and computer commands always ask.")
                    }
                    if case .remote = chat.engine {
                        Section("Computer") {
                            TextField("Project folder", text: Binding(get: { chat.remoteDirectory ?? "" }, set: { d in app.update(chatID) { $0.remoteDirectory = d.isEmpty ? nil : d } }))
                                .textInputAutocapitalization(.never).autocorrectionDisabled()
                            Picker("Agent may", selection: Binding(get: { chat.remotePermission }, set: { p in app.update(chatID) { $0.remotePermission = p } })) {
                                ForEach(RemotePermission.allCases, id: \.self) { Text($0.title).tag($0) }
                            }
                            if chat.remoteSessionID != nil { Button("Start a new session") { app.update(chatID) { $0.remoteSessionID = nil } } }
                        }
                    } else {
                        Section {
                            Toggle("Lite mode", isOn: Binding(get: { chat.lite }, set: { v in app.update(chatID) { $0.lite = v } }))
                        } footer: { Text("A shorter prompt and fewer tools, for small or on-device models.") }
                        Section("Tools in this chat") {
                            ForEach(ToolCatalog.groups, id: \.name) { g in
                                Toggle(g.name, isOn: Binding(
                                    get: { g.tools.allSatisfy { chat.toolOverrides[$0] ?? app.state.settings.isToolOn($0) } },
                                    set: { on in app.update(chatID) { c in for t in g.tools { c.toolOverrides[t] = on } } }))
                            }
                        }
                        Section("Team") { NavigationLink("Team") { TeamEditor(chatID: chatID) } }
                    }
                    Section("Automation") {
                        NavigationLink("Scheduled tasks for this chat") { SchedulesView(chatID: chatID) }
                        let n = app.state.scheduledMessages.filter { $0.chatID == chatID }.count
                        if n > 0 { Text("\(n) scheduled message\(n == 1 ? "" : "s")").foregroundStyle(.secondary) }
                    }
                    Section("Steps") {
                        NavigationLink("Steps Buddy took") { StepsView(chatID: chatID) }
                        HStack {
                            TextField("Save the last run as a routine", text: $routineName)
                            Button("Save") {
                                if let r = app.recorders[chatID], !r.steps.isEmpty {
                                    app.state.routines.append(Routine(name: routineName, steps: r.steps)); app.saveState(); routineName = ""
                                } else { app.banner = "No steps to save yet: run a task first." }
                            }.disabled(routineName.isEmpty)
                        }
                    }
                    Section {
                        Toggle("Incognito", isOn: Binding(get: { chat.incognito }, set: { v in app.update(chatID) { $0.incognito = v } }))
                        Button("Clear the agent's memory of this chat") { app.update(chatID) { $0.history = []; $0.remoteSessionID = nil; $0.append(.note("Memory cleared.")) } }
                        Button("Delete chat", role: .destructive) { app.deleteChat(chatID); dismiss() }
                    }
                }
                .navigationTitle("Chat options")
                .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
            }
        }
    }
}

/// Tool names by group, for switches (the same groups the tools declare).
enum ToolCatalog {
    struct Group { let name: String; let tools: [String] }
    static let groups: [Group] = [
        .init(name: "Browser", tools: ["browser_open", "browser_read", "browser_click", "browser_type", "browser_scroll", "browser_back"]),
        .init(name: "Web pages", tools: ["web_fetch"]),
        .init(name: "Files (Buddy's folder)", tools: ["list_files", "read_file", "write_file", "delete_file"]),
        .init(name: "Shortcuts", tools: ["list_shortcuts", "run_shortcut"]),
        .init(name: "Messages and email (you send)", tools: ["compose_message", "compose_email", "share"]),
        .init(name: "Calendar", tools: ["calendar_events", "add_calendar_event"]),
        .init(name: "Alarms and timers", tools: ["set_alarm", "start_timer"]),
        .init(name: "Contacts", tools: ["find_contact"]),
        .init(name: "Location", tools: ["get_location"]),
        .init(name: "Camera", tools: ["take_photo"]),
        .init(name: "Music", tools: ["music"]),
        .init(name: "Clipboard", tools: ["clipboard_read", "clipboard_write"]),
        .init(name: "Links and apps", tools: ["open_url"]),
        .init(name: "Device and notifications", tools: ["device_info", "notify"]),
        .init(name: "Schedules", tools: ["schedule_message", "list_scheduled_messages", "cancel_scheduled_message"]),
        .init(name: "Message rules", tools: ["add_message_rule"]),
        .init(name: "Routines", tools: ["list_routines", "run_routine"]),
        .init(name: "Computers (SSH)", tools: ["run_on_computer"]),
    ]
}

struct TeamEditor: View {
    @Environment(AppModel.self) private var app
    let chatID: UUID
    @State private var name = ""
    @State private var role = ""

    var body: some View {
        let team = app.chat(chatID)?.team
        Form {
            Section {
                Toggle("Use a team", isOn: Binding(get: { team != nil }, set: { on in app.update(chatID) { $0.team = on ? TeamConfig(shape: .leaderWorkers, members: []) : nil } }))
            } footer: { Text("The chat's agent leads and gives parts of the task to members, who work at the same time. Members can't ask you questions; anything they'd send comes to you as the leader's card.") }
            if let team {
                Picker("Shape", selection: Binding(get: { team.shape }, set: { s in app.update(chatID) { $0.team?.shape = s } })) {
                    ForEach(TeamShape.allCases, id: \.self) { Text($0.title).tag($0) }
                }
                Section("Members") {
                    ForEach(team.members) { m in
                        VStack(alignment: .leading) { Text(m.name); Text(m.role).font(.caption).foregroundStyle(.secondary) }
                    }
                    .onDelete { idx in app.update(chatID) { $0.team?.members.remove(atOffsets: idx) } }
                    TextField("Name", text: $name)
                    TextField("Role, e.g. researcher", text: $role)
                    Button("Add member") {
                        app.update(chatID) { $0.team?.members.append(TeamMember(name: name, role: role)) }
                        name = ""; role = ""
                    }.disabled(name.isEmpty || team.members.count >= 8)
                }
            }
        }.navigationTitle("Team")
    }
}

struct StepsView: View {
    @Environment(AppModel.self) private var app
    let chatID: UUID
    var body: some View {
        let steps = app.state.steps[chatID] ?? []
        List(steps.reversed()) { s in
            VStack(alignment: .leading, spacing: 2) {
                Text(s.summary).font(.callout)
                Text("\(s.tool) · \(s.outcome) · \(s.date.formatted(date: .omitted, time: .standard))").font(.caption).foregroundStyle(.secondary)
            }
        }
        .overlay { if steps.isEmpty { ContentUnavailableView("No steps yet", systemImage: "list.bullet") } }
        .navigationTitle("Steps")
    }
}
