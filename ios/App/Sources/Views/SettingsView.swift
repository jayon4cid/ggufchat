import SwiftUI
import UniformTypeIdentifiers
import BuddyCore

struct SettingsView: View {
    @Environment(AppModel.self) private var app

    var body: some View {
        NavigationStack {
            List {
                Section {
                    NavigationLink { AgentsSettings() } label: { Label("Agents and models", systemImage: "cpu") }
                    NavigationLink { VoiceSettingsView() } label: { Label("Voice", systemImage: "waveform") }
                    NavigationLink { SafetySettings() } label: { Label("Safety and approvals", systemImage: "hand.raised") }
                    NavigationLink { AutomationSettings() } label: { Label("Background and automation", systemImage: "clock.arrow.circlepath") }
                    NavigationLink { ToolsSettings() } label: { Label("Tools and connections", systemImage: "puzzlepiece.extension") }
                    NavigationLink { AppearanceSettings() } label: { Label("Appearance", systemImage: "paintpalette") }
                    NavigationLink { AboutSettings() } label: { Label("Backup and about", systemImage: "info.circle") }
                }
            }
            .navigationTitle("Settings")
        }
    }
}

// MARK: agents

struct AgentsSettings: View {
    @Environment(AppModel.self) private var app
    @State private var adding = false

    var body: some View {
        Form {
            Section {
                EnginePicker(engine: Binding(get: { app.state.settings.defaultEngine }, set: { app.state.settings.defaultEngine = $0; app.saveState() }),
                             model: Binding(get: { app.state.settings.defaultEngine.flatMap(app.defaultModel(for:)) },
                                            set: { m in if let e = app.state.settings.defaultEngine { app.state.settings.defaultModels[e.key] = m; app.saveState() } }))
            } header: { Text("New chats use") }
            Section("Services") {
                ForEach(app.state.connections) { c in
                    NavigationLink { ConnectionDetail(id: c.id) } label: {
                        VStack(alignment: .leading) {
                            Text(c.name)
                            Text(c.lastCheck ?? c.cost.title).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                        }
                    }
                }
                .onDelete { idx in
                    for i in idx { Keychain.delete(Keychain.serviceKeyAccount(app.state.connections[i].id)) }
                    app.state.connections.remove(atOffsets: idx); app.saveState()
                }
                Button("Add a service", systemImage: "plus") { adding = true }
            }
            Section {
                NavigationLink("On-device models") { LocalModelsView() }
            } footer: { Text("Small models that run on this iPhone with llama.cpp: nothing leaves the phone. They are slower and less capable.") }
            Section {
                NavigationLink("Computers (Claude Code, Codex, SSH)") { ComputersView() }
            } footer: { Text("Run Claude Code or Codex on your own Mac or Linux computer and chat with them here, over SSH.") }
            Section {
                Picker("Reviewer service", selection: Binding(get: { app.state.settings.reviewerConnectionID }, set: { app.state.settings.reviewerConnectionID = $0; app.saveState() })) {
                    Text("Automatic").tag(UUID?.none)
                    ForEach(app.state.connections) { Text($0.name).tag(Optional($0.id)) }
                }
                TextField("Reviewer model (empty: a small default)", text: Binding(get: { app.state.settings.reviewerModel ?? "" },
                                                                                 set: { app.state.settings.reviewerModel = $0.isEmpty ? nil : $0; app.saveState() }))
                    .textInputAutocapitalization(.never).autocorrectionDisabled()
            } header: { Text("Small jobs") } footer: { Text("A second, small model checks steps for apps set to Smart, and replies of message rules set to Don't ask.") }
        }
        .navigationTitle("Agents and models")
        .sheet(isPresented: $adding) { AddConnectionSheet() }
    }
}

extension AgentEngine {
    /// The key for per-engine defaults.
    var key: String {
        switch self {
        case .service(let id): return id.uuidString
        case .onDevice(let id): return "local-" + id.uuidString
        case .remote(let id, let k): return "remote-\(id.uuidString)-\(k.rawValue)"
        }
    }
}

struct AddConnectionSheet: View {
    @Environment(AppModel.self) private var app
    @Environment(\.dismiss) private var dismiss
    @State private var preset = ServicePreset.all[0]
    @State private var baseURL = ServicePreset.all[0].baseURL
    @State private var key = ""
    @State private var checking = false
    @State private var report = ""

    var body: some View {
        NavigationStack {
            Form {
                Picker("Service", selection: $preset) { ForEach(ServicePreset.all) { Text($0.name).tag($0) } }
                    .onChange(of: preset) { _, p in baseURL = p.baseURL }
                Section {
                    Text(preset.note).font(.callout).foregroundStyle(.secondary)
                    if let page = preset.keyPage, let u = URL(string: page) { Link("Get a key", destination: u) }
                }
                Section("Address") { TextField("Base URL", text: $baseURL).keyboardType(.URL).textInputAutocapitalization(.never).autocorrectionDisabled() }
                if preset.needsKey || !preset.isServer {
                    Section { SecureField("API key", text: $key) } footer: { Text("Kept in the iPhone's Keychain, only on this device. Never in backups.") }
                }
                if !report.isEmpty { Section("Check") { Text(report).font(.footnote) } }
            }
            .navigationTitle("Add a service")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button(checking ? "Checking…" : "Add") { Task { await add() } }.disabled(checking || (preset.needsKey && key.isEmpty))
                }
            }
        }
    }

    private func add() async {
        checking = true; defer { checking = false }
        var c = ServiceConnection(preset: preset, baseURL: baseURL.trimmingCharacters(in: .whitespaces))
        if !key.isEmpty { Keychain.setString(key, for: Keychain.serviceKeyAccount(c.id)); c.hasKey = true }
        let r = await Engines.shared.check(c)
        c.models = r.models; c.lastCheck = r.report
        if c.defaultModel == nil { c.defaultModel = r.models.first?.id }
        app.state.connections.append(c)
        if app.state.settings.defaultEngine == nil { app.state.settings.defaultEngine = .service(connectionID: c.id) }
        app.saveState()
        report = r.report
        dismiss()
    }
}

struct ConnectionDetail: View {
    @Environment(AppModel.self) private var app
    let id: UUID
    @State private var key = ""
    @State private var checking = false
    @State private var filter = ""

    var body: some View {
        if let i = app.state.connections.firstIndex(where: { $0.id == id }) {
            let c = app.state.connections[i]
            Form {
                Section {
                    TextField("Name", text: Binding(get: { c.name }, set: { app.state.connections[i].name = $0; app.saveState() }))
                    TextField("Base URL", text: Binding(get: { c.baseURL }, set: { app.state.connections[i].baseURL = $0; app.saveState() }))
                        .textInputAutocapitalization(.never).autocorrectionDisabled()
                    Toggle("On", isOn: Binding(get: { c.enabled }, set: { app.state.connections[i].enabled = $0; app.saveState() }))
                }
                Section {
                    SecureField(c.hasKey ? "Key saved (type to replace)" : "API key", text: $key)
                    if !key.isEmpty {
                        Button("Save key") { Keychain.setString(key, for: Keychain.serviceKeyAccount(id)); app.state.connections[i].hasKey = true; app.saveState(); key = "" }
                    }
                    if c.hasKey { Button("Remove key", role: .destructive) { Keychain.delete(Keychain.serviceKeyAccount(id)); app.state.connections[i].hasKey = false; app.saveState() } }
                }
                Section {
                    Button(checking ? "Checking…" : "Check") {
                        Task {
                            checking = true
                            let r = await Engines.shared.check(c)
                            if !r.models.isEmpty { app.state.connections[i].models = r.models }
                            app.state.connections[i].lastCheck = r.report; app.saveState()
                            checking = false
                        }
                    }.disabled(checking)
                    if let r = c.lastCheck { Text(r).font(.footnote).foregroundStyle(.secondary) }
                } footer: { Text("Lists the models, asks one for a short answer, and tests a tool call.") }
                if !c.models.isEmpty {
                    Section {
                        Picker("Default model", selection: Binding(get: { c.defaultModel }, set: { app.state.connections[i].defaultModel = $0; app.saveState() })) {
                            ForEach(c.pickerModels) { Text($0.id).tag(Optional($0.id)) }
                        }
                        TextField("Filter", text: $filter).textInputAutocapitalization(.never)
                        ForEach(c.models.filter { filter.isEmpty || $0.id.localizedCaseInsensitiveContains(filter) }.prefix(200)) { m in
                            Toggle(m.id, isOn: Binding(get: { c.shownModels.contains(m.id) },
                                                       set: { on in if on { app.state.connections[i].shownModels.insert(m.id) } else { app.state.connections[i].shownModels.remove(m.id) }; app.saveState() }))
                                .font(.callout)
                        }
                    } header: { Text("Models") } footer: { Text("Turn on the models to show in pickers. None on: all are shown.") }
                }
            }
            .navigationTitle(c.name)
        }
    }
}

struct LocalModelsView: View {
    @Environment(AppModel.self) private var app
    @State private var dl = ModelDownloader.shared
    @State private var importing = false
    @State private var note = ""

    var body: some View {
        List {
            Section {
                Text("This iPhone has \(ByteCountFormatter.string(fromByteCount: Int64(ProcessInfo.processInfo.physicalMemory), countStyle: .memory)) of memory. Models larger than half of it may not start.")
                    .font(.footnote).foregroundStyle(.secondary)
                #if !canImport(llama)
                Text("This build has no llama.cpp: on-device models can be downloaded but not run.").font(.footnote).foregroundStyle(.orange)
                #endif
            }
            Section("Catalog") {
                ForEach(LocalModelCatalog.entries, id: \.file) { e in
                    let have = app.state.localModels.first { $0.fileName == e.file }
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text(e.name).font(.headline)
                            Spacer()
                            Text(ByteCountFormatter.string(fromByteCount: e.size, countStyle: .file)).font(.caption).foregroundStyle(.secondary)
                        }
                        Text("\(e.notes) · \(e.license)").font(.caption).foregroundStyle(.secondary)
                        if LocalModelCatalog.mayNotStart(sizeBytes: e.size, physicalMemory: ProcessInfo.processInfo.physicalMemory) {
                            Text("Probably too large for this iPhone.").font(.caption).foregroundStyle(.orange)
                        }
                        if let m = have {
                            if let p = dl.progress[m.id] {
                                ProgressView(value: p)
                                Button("Cancel", role: .destructive) { dl.cancel(m.id) }
                            } else if m.downloaded {
                                Label("Downloaded", systemImage: "checkmark.circle").font(.caption).foregroundStyle(.green)
                            } else {
                                Button("Download") { dl.download(m) }
                            }
                            if let s = dl.status[m.id], s != "Ready" { Text(s).font(.caption) }
                        } else {
                            Button("Download") {
                                let m = e.makeModel()
                                app.state.localModels.append(m); app.saveState()
                                dl.download(m)
                            }
                        }
                    }
                    .padding(.vertical, 2)
                }
            }
            Section("On this iPhone") {
                ForEach(app.state.localModels.filter(\.downloaded)) { m in
                    VStack(alignment: .leading) {
                        Text(m.name)
                        Text(ByteCountFormatter.string(fromByteCount: m.sizeBytes, countStyle: .file)).font(.caption).foregroundStyle(.secondary)
                    }
                }
                .onDelete { idx in
                    let list = app.state.localModels.filter(\.downloaded)
                    for i in idx {
                        let m = list[i]
                        try? FileManager.default.removeItem(at: app.store.modelURL(m))
                        app.state.localModels.removeAll { $0.id == m.id }
                    }
                    app.saveState()
                }
                Button("Add a .gguf from Files", systemImage: "square.and.arrow.down") { importing = true }
                if !note.isEmpty { Text(note).font(.footnote) }
            }
        }
        .navigationTitle("On-device models")
        .fileImporter(isPresented: $importing, allowedContentTypes: [UTType(filenameExtension: "gguf") ?? .data]) { r in
            if case .success(let u) = r { Task { note = "Checking…"; note = await dl.importFile(u) } }
        }
    }
}

struct ComputersView: View {
    @Environment(AppModel.self) private var app
    @State private var name = ""
    @State private var host = ""
    @State private var user = ""
    @State private var port = "22"

    var body: some View {
        Form {
            Section {
                Text(SSHKeys.authorizedKeysLine).font(.caption.monospaced()).textSelection(.enabled)
                Button("Copy key line", systemImage: "doc.on.doc") { UIPasteboard.general.string = SSHKeys.authorizedKeysLine }
            } header: { Text("This iPhone's key") } footer: {
                Text("Add this line to ~/.ssh/authorized_keys on the computer. Buddy connects as that user with this key only (no passwords). On a Mac, turn on System Settings → General → Sharing → Remote Login. Tailscale or your home network make the computer reachable.")
            }
            Section("Computers") {
                ForEach(app.state.computers) { c in
                    NavigationLink { ComputerDetail(id: c.id) } label: {
                        VStack(alignment: .leading) {
                            Text(c.name)
                            Text("\(c.user)@\(c.host):\(c.port)").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                }
                .onDelete { app.state.computers.remove(atOffsets: $0); app.saveState() }
            }
            Section("Add a computer") {
                TextField("Name", text: $name)
                TextField("Host (name or address)", text: $host).textInputAutocapitalization(.never).autocorrectionDisabled().keyboardType(.URL)
                TextField("User", text: $user).textInputAutocapitalization(.never).autocorrectionDisabled()
                TextField("Port", text: $port).keyboardType(.numberPad)
                Button("Add") {
                    app.state.computers.append(Computer(name: name.isEmpty ? host : name, host: host, port: Int(port) ?? 22, user: user))
                    app.saveState(); name = ""; host = ""; user = ""; port = "22"
                }.disabled(host.isEmpty || user.isEmpty)
            }
        }
        .navigationTitle("Computers")
    }
}

struct ComputerDetail: View {
    @Environment(AppModel.self) private var app
    let id: UUID
    @State private var report = ""
    @State private var checking = false

    var body: some View {
        if let i = app.state.computers.firstIndex(where: { $0.id == id }) {
            let c = app.state.computers[i]
            Form {
                Section {
                    TextField("Name", text: Binding(get: { c.name }, set: { app.state.computers[i].name = $0; app.saveState() }))
                    TextField("Default folder", text: Binding(get: { c.defaultDirectory }, set: { app.state.computers[i].defaultDirectory = $0; app.saveState() }))
                        .textInputAutocapitalization(.never).autocorrectionDisabled()
                }
                Section {
                    Button(checking ? "Checking…" : "Check connection") {
                        Task {
                            checking = true; defer { checking = false }
                            do {
                                let r = try await SSHService.check(c)
                                if app.state.computers[i].hostKey == nil { app.state.computers[i].hostKey = r.hostKey }
                                app.state.computers[i].agents = r.agents; app.saveState()
                                report = r.report
                            } catch { report = error.localizedDescription }
                        }
                    }.disabled(checking)
                    if !report.isEmpty { Text(report).font(.caption.monospaced()) }
                    if let k = c.hostKey {
                        Text("Host key: \(k.prefix(60))…").font(.caption2).foregroundStyle(.secondary)
                        Button("Forget host key", role: .destructive) { app.state.computers[i].hostKey = nil; app.saveState() }
                    }
                } footer: { Text("The first connection remembers the computer's host key; later ones must match it.") }
                Section("Agents found") {
                    ForEach(RemoteAgentKind.allCases, id: \.self) { k in
                        LabeledContent(k.title, value: c.agents.contains(k) ? "Installed" : "Not found")
                    }
                    Text("Install them on the computer: Claude Code (npm install -g @anthropic-ai/claude-code) and Codex (npm install -g @openai/codex), then sign in there once.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Section { NavigationLink("Terminal") { TerminalView(computer: c) } }
            }
            .navigationTitle(c.name)
        }
    }
}

// MARK: voice

struct VoiceSettingsView: View {
    @Environment(AppModel.self) private var app
    var body: some View {
        let v = app.state.settings.voice
        Form {
            Picker("Listen with", selection: Binding(get: { v.input }, set: { app.state.settings.voice.input = $0; app.saveState() })) {
                Text("iPhone speech recognition").tag(SpeechEngineChoice.phone)
                Text("OpenAI (your key)").tag(SpeechEngineChoice.openAI)
            }
            Picker("Speak with", selection: Binding(get: { v.output }, set: { app.state.settings.voice.output = $0; app.saveState() })) {
                Text("iPhone voices").tag(VoiceOutputChoice.phone)
                Text("OpenAI voices (your key)").tag(VoiceOutputChoice.openAI)
            }
            if v.output == .openAI {
                Picker("OpenAI voice", selection: Binding(get: { v.openAIVoice }, set: { app.state.settings.voice.openAIVoice = $0; app.saveState() })) {
                    ForEach(["alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"], id: \.self) { Text($0.capitalized).tag($0) }
                }
            }
            TextField("Language (e.g. en-US; empty: the iPhone's)", text: Binding(get: { v.languages.first ?? "" }, set: { app.state.settings.voice.languages = $0.isEmpty ? [] : [$0]; app.saveState() }))
                .textInputAutocapitalization(.never).autocorrectionDisabled()
            Toggle("Read replies aloud", isOn: Binding(get: { v.readRepliesAloud }, set: { app.state.settings.voice.readRepliesAloud = $0; app.saveState() }))
            Toggle("Read approval cards in voice chat", isOn: Binding(get: { v.answerCardsByVoice }, set: { app.state.settings.voice.answerCardsByVoice = $0; app.saveState() }))
            Section {
                Text("Talk to Buddy from the Action Button, Control Center or the Lock Screen: add the “Talk to Buddy” control or shortcut. Siri: “Ask Buddy”.").font(.footnote).foregroundStyle(.secondary)
            }
        }
        .navigationTitle("Voice")
    }
}

// MARK: appearance

struct AppearanceSettings: View {
    @Environment(AppModel.self) private var app
    var body: some View {
        Form {
            Picker("Theme", selection: Binding(get: { app.state.settings.theme }, set: { app.state.settings.theme = $0; app.saveState() })) {
                ForEach(ThemeChoice.allCases, id: \.self) { Text($0.rawValue.capitalized).tag($0) }
            }
            Picker("Accent", selection: Binding(get: { app.state.settings.accent }, set: { app.state.settings.accent = $0; app.saveState() })) {
                ForEach(AccentChoice.allCases, id: \.self) { Text($0.rawValue.capitalized).tag($0) }
            }
            Toggle("Show tool steps in chats", isOn: Binding(get: { app.state.settings.showToolCalls }, set: { app.state.settings.showToolCalls = $0; app.saveState() }))
            Toggle("Live Activity while working", isOn: Binding(get: { app.state.settings.liveActivities }, set: { app.state.settings.liveActivities = $0; app.saveState() }))
        }
        .navigationTitle("Appearance")
    }
}
