import SwiftUI
import BuddyCore

struct ChatsView: View {
    @Environment(AppModel.self) private var app
    @State private var query = ""
    @State private var showArchived = false
    @State private var newChat = false
    @State private var renaming: Chat?
    @State private var newTitle = ""

    var body: some View {
        @Bindable var app = app
        NavigationStack(path: Binding(get: { app.openChatID.map { [$0] } ?? [] },
                                      set: { app.openChatID = $0.last })) {
            List {
                if app.waitingCardCount > 0 {
                    Section {
                        Label("\(app.waitingCardCount) waiting for you", systemImage: "hand.raised.fill").foregroundStyle(.orange)
                            .onTapGesture { if let id = firstWaitingChat { app.open(chatID: id) } }
                    }
                }
                if !app.running.isEmpty {
                    Section("Working now") {
                        ForEach(app.chats.filter { app.running[$0.id] != nil }) { c in
                            NavigationLink(value: c.id) {
                                VStack(alignment: .leading) {
                                    Text(c.title).lineLimit(1)
                                    Text(app.liveStatus[c.id] ?? "Working").font(.caption).foregroundStyle(.secondary).lineLimit(1)
                                }
                            }
                            .swipeActions { Button("Stop", role: .destructive) { app.stop(chatID: c.id, reason: "Stopped.") } }
                        }
                    }
                }
                if query.isEmpty {
                    ForEach(visible) { c in row(c) }
                } else {
                    ForEach(ChatSearch.search(query, in: app.chats)) { hit in
                        NavigationLink(value: hit.chatID) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(hit.chatTitle).font(.headline).lineLimit(1)
                                Text(hit.snippet).font(.subheadline).foregroundStyle(.secondary).lineLimit(2)
                            }
                        }
                    }
                }
                if query.isEmpty, app.chats.contains(where: \.archived) {
                    Button(showArchived ? "Hide archived" : "Show archived") { showArchived.toggle() }
                }
            }
            .overlay {
                if app.chats.isEmpty {
                    ContentUnavailableView("No chats yet", systemImage: "bubble.left.and.bubble.right",
                                           description: Text("Ask Buddy to do something on your phone, on the web or on your computer."))
                }
            }
            .searchable(text: $query, prompt: "Search chats")
            .navigationTitle("Chats")
            .navigationDestination(for: UUID.self) { id in ChatView(chatID: id) }
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    Button { newChat = true } label: { Image(systemName: "square.and.pencil") }
                        .accessibilityLabel("New chat")
                }
            }
            .sheet(isPresented: $newChat) { NewChatSheet() }
            .alert("Rename chat", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
                TextField("Title", text: $newTitle)
                Button("Save") { if let r = renaming { app.update(r.id) { $0.title = newTitle } }; renaming = nil }
                Button("Cancel", role: .cancel) { renaming = nil }
            }
        }
    }

    private var visible: [Chat] {
        app.chats.filter { showArchived ? true : !$0.archived }
    }

    private var firstWaitingChat: UUID? {
        app.chats.first { c in c.items.contains { if case .approval(_, .waiting, _) = $0.kind { return true }; if case .question(_, nil) = $0.kind { return true }; return false } }?.id
    }

    @ViewBuilder private func row(_ c: Chat) -> some View {
        NavigationLink(value: c.id) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 4) {
                        if c.pinned { Image(systemName: "pin.fill").font(.caption2).foregroundStyle(.secondary) }
                        if c.incognito { Image(systemName: "eye.slash").font(.caption2).foregroundStyle(.secondary) }
                        Text(c.title).font(.headline).lineLimit(1)
                    }
                    Text(app.engineTitle(c.engine) + (c.model.map { " · \($0)" } ?? "")).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
                Spacer()
                if c.unread { Circle().fill(.tint).frame(width: 9, height: 9) }
            }
        }
        .swipeActions(edge: .trailing) {
            Button("Delete", role: .destructive) { app.deleteChat(c.id) }
            Button(c.archived ? "Unarchive" : "Archive") { app.update(c.id) { $0.archived.toggle() } }.tint(.gray)
        }
        .swipeActions(edge: .leading) {
            Button(c.pinned ? "Unpin" : "Pin") { app.update(c.id) { $0.pinned.toggle() }; app.sortChats() }.tint(.orange)
        }
        .contextMenu {
            Button("Rename", systemImage: "pencil") { newTitle = c.title; renaming = c }
            Button(c.pinned ? "Unpin" : "Pin", systemImage: "pin") { app.update(c.id) { $0.pinned.toggle() }; app.sortChats() }
            Button(c.archived ? "Unarchive" : "Archive", systemImage: "archivebox") { app.update(c.id) { $0.archived.toggle() } }
            Button("Delete", systemImage: "trash", role: .destructive) { app.deleteChat(c.id) }
        }
    }
}

/// A new chat: pick the agent (a service, an on-device model, or Claude Code / Codex on a computer).
struct NewChatSheet: View {
    @Environment(AppModel.self) private var app
    @Environment(\.dismiss) private var dismiss
    @State private var engine: AgentEngine?
    @State private var model: String?
    @State private var incognito = false

    var body: some View {
        NavigationStack {
            Form {
                Section("Agent") { EnginePicker(engine: $engine, model: $model) }
                Section {
                    Toggle("Incognito", isOn: $incognito)
                } footer: { Text("Incognito chats are never saved, searched or backed up. They are gone when Buddy closes.") }
            }
            .navigationTitle("New chat")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Start") {
                        let c = app.newChat(engine: engine, model: model, incognito: incognito)
                        dismiss()
                        app.open(chatID: c.id)
                    }
                }
            }
            .onAppear { engine = app.state.settings.defaultEngine; model = engine.flatMap(app.defaultModel(for:)) }
        }
    }
}

/// Every agent this phone can use, grouped, with a model picker for the chosen one.
struct EnginePicker: View {
    @Environment(AppModel.self) private var app
    @Binding var engine: AgentEngine?
    @Binding var model: String?

    var body: some View {
        Picker("Agent", selection: $engine) {
            ForEach(app.state.connections.filter(\.enabled)) { c in
                Text(c.name).tag(Optional(AgentEngine.service(connectionID: c.id)))
            }
            ForEach(app.state.localModels.filter(\.downloaded)) { m in
                Text("\(m.name) · on this iPhone").tag(Optional(AgentEngine.onDevice(modelID: m.id)))
            }
            ForEach(app.state.computers) { pc in
                ForEach(Array(pc.agents).sorted { $0.rawValue < $1.rawValue }, id: \.self) { k in
                    Text("\(k.title) on \(pc.name)").tag(Optional(AgentEngine.remote(computerID: pc.id, kind: k)))
                }
            }
        }
        .onChange(of: engine) { _, e in model = e.flatMap(app.defaultModel(for:)) }
        if case .service(let id) = engine, let c = app.state.connections.first(where: { $0.id == id }) {
            let list = c.shownModels.isEmpty ? c.models.map(\.id) : c.models.map(\.id).filter(c.shownModels.contains)
            if list.isEmpty {
                TextField("Model", text: Binding(get: { model ?? "" }, set: { model = $0.isEmpty ? nil : $0 }))
                    .textInputAutocapitalization(.never).autocorrectionDisabled()
            } else {
                Picker("Model", selection: $model) { ForEach(list, id: \.self) { Text($0).tag(Optional($0)) } }
            }
        }
        if case .remote = engine {
            TextField("Model (empty: the CLI's default)", text: Binding(get: { model ?? "" }, set: { model = $0.isEmpty ? nil : $0 }))
                .textInputAutocapitalization(.never).autocorrectionDisabled()
        }
        if app.state.connections.isEmpty && app.state.localModels.isEmpty && app.state.computers.isEmpty {
            Text("Add an agent first in Settings → Agents and models.").foregroundStyle(.secondary)
        }
    }
}
