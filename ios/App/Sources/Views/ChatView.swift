import SwiftUI
import Combine
import PhotosUI
import UniformTypeIdentifiers
import BuddyCore

struct ChatView: View {
    @Environment(AppModel.self) private var app
    let chatID: UUID
    @State private var options = false
    @State private var photos: [PhotosPickerItem] = []
    @State private var pickPhotos = false
    @State private var pickFiles = false
    @State private var voice = VoiceController.shared
    @FocusState private var typing: Bool

    private var chat: Chat? { app.chat(chatID) }
    private var isRunning: Bool { app.running[chatID] != nil }

    var body: some View {
        if let chat {
            VStack(spacing: 0) {
                messages(chat)
                Divider()
                composer(chat)
            }
            .navigationTitle(chat.title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .principal) {
                    VStack(spacing: 0) {
                        Text(chat.title).font(.headline).lineLimit(1)
                        Text(app.engineTitle(chat.engine) + (chat.model.map { " · \($0)" } ?? "")).font(.caption2).foregroundStyle(.secondary).lineLimit(1)
                    }
                }
                ToolbarItem(placement: .primaryAction) {
                    Menu {
                        Picker("Approvals", selection: Binding(get: { chat.approvalMode }, set: { m in app.update(chatID) { $0.approvalMode = m } })) {
                            ForEach(ChatApprovalMode.allCases, id: \.self) { Text($0.title).tag($0) }
                        }
                        Button("Chat options", systemImage: "slider.horizontal.3") { options = true }
                    } label: {
                        Label(chat.approvalMode.title, systemImage: chat.approvalMode == .alwaysAsk ? "lock.shield" : chat.approvalMode == .routineAllowed ? "checkmark.shield" : "shield")
                            .labelStyle(.titleAndIcon).font(.caption)
                    }
                }
            }
            .sheet(isPresented: $options) { ChatOptionsView(chatID: chatID) }
            .onAppear {
                app.openChatID = chatID
                app.update(chatID, save: false) { $0.unread = false }
                if app.listenRequested { app.listenRequested = false; listen() }
            }
            .onDisappear {
                if app.openChatID == chatID { app.openChatID = nil }
                if chat.incognito, !isRunning, app.chat(chatID) != nil, !app.chats.isEmpty, voice.voiceChat == nil {
                    // An incognito chat is gone once left.
                    app.deleteChat(chatID)
                }
            }
            .photosPicker(isPresented: $pickPhotos, selection: $photos, maxSelectionCount: 6, matching: .images)
            .onChange(of: photos) { _, items in Task { await addPhotos(items) } }
            .fileImporter(isPresented: $pickFiles, allowedContentTypes: [.item], allowsMultipleSelection: true) { r in
                if case .success(let urls) = r { for u in urls { addFile(u) } }
            }
        } else {
            ContentUnavailableView("Chat not found", systemImage: "bubble.left")
        }
    }

    // MARK: messages

    @ViewBuilder private func messages(_ chat: Chat) -> some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 10) {
                    ForEach(chat.items) { item in ItemView(item: item, chatID: chatID).id(item.id) }
                    if isRunning {
                        if let t = app.liveText[chatID], !t.isEmpty {
                            MarkdownView(text: t).frame(maxWidth: .infinity, alignment: .leading)
                        }
                        HStack(spacing: 8) {
                            ProgressView()
                            Text(app.liveStatus[chatID] ?? "Thinking").font(.footnote).foregroundStyle(.secondary).lineLimit(2)
                            Spacer()
                        }.id("live")
                    }
                }
                .padding()
            }
            .scrollDismissesKeyboard(.interactively)
            .defaultScrollAnchor(.bottom)
            .onChange(of: chat.items.count) { _, _ in withAnimation { proxy.scrollTo(chat.items.last?.id, anchor: .bottom) } }
            .onChange(of: app.liveStatus[chatID]) { _, _ in proxy.scrollTo("live", anchor: .bottom) }
        }
    }

    // MARK: composer

    @ViewBuilder private func composer(_ chat: Chat) -> some View {
        let atts = ComposerDrafts.shared.attachments[chatID] ?? []
        VStack(spacing: 6) {
            if !atts.isEmpty {
                ScrollView(.horizontal) {
                    HStack {
                        ForEach(atts) { a in
                            HStack(spacing: 4) {
                                Image(systemName: a.isImage ? "photo" : "doc")
                                Text(a.fileName).lineLimit(1).frame(maxWidth: 140)
                                Button { ComposerDrafts.shared.attachments[chatID]?.removeAll { $0.id == a.id } } label: { Image(systemName: "xmark.circle.fill") }
                                    .accessibilityLabel("Remove \(a.fileName)")
                            }
                            .font(.caption).padding(6).background(.quaternary, in: .capsule)
                        }
                    }.padding(.horizontal)
                }
            }
            if voice.isListening {
                HStack {
                    Image(systemName: "waveform").symbolEffect(.variableColor.iterative)
                    Text(voice.transcript.isEmpty ? "Listening…" : voice.transcript).lineLimit(3)
                    Spacer()
                    Button("Done") { voice.stopListening() }
                }.padding(.horizontal).font(.callout)
            }
            if let e = voice.error { Text(e).font(.caption).foregroundStyle(.red).padding(.horizontal) }
            HStack(alignment: .bottom, spacing: 8) {
                Menu {
                    Button("Photos", systemImage: "photo.on.rectangle") { pickPhotos = true }
                    Button("Files", systemImage: "doc") { pickFiles = true }
                    Button("Camera", systemImage: "camera") { Task { await takePhoto() } }
                } label: { Image(systemName: "paperclip").font(.title3) }
                .accessibilityLabel("Attach")
                TextField(isRunning ? "Add to the task…" : "Message", text: Binding(get: { chat.draft }, set: { t in app.update(chatID, save: false) { $0.draft = t } }), axis: .vertical)
                    .lineLimit(1...6)
                    .focused($typing)
                    .padding(8)
                    .background(.quaternary.opacity(0.6), in: .rect(cornerRadius: 18))
                if chat.draft.isEmpty && atts.isEmpty && !isRunning {
                    Button { voice.isListening ? voice.stopListening() : listen() } label: {
                        Image(systemName: voice.isListening ? "stop.circle.fill" : "mic.fill").font(.title2)
                    }
                    .accessibilityLabel(voice.isListening ? "Stop listening" : "Talk")
                    .contextMenu {
                        Button(voice.voiceChat == chatID ? "End voice chat" : "Voice chat", systemImage: "waveform") {
                            if voice.voiceChat == chatID { voice.voiceChat = nil; voice.stopSpeaking() } else { voice.voiceChat = chatID; listen() }
                        }
                    }
                } else if isRunning && chat.draft.isEmpty {
                    Button { app.stop(chatID: chatID, reason: "Stopped.") } label: { Image(systemName: "stop.circle.fill").font(.title2) }
                        .tint(.red).accessibilityLabel("Stop")
                } else {
                    Button { send() } label: { Image(systemName: "arrow.up.circle.fill").font(.title2) }
                        .accessibilityLabel("Send")
                }
            }
            .padding(.horizontal).padding(.bottom, 8)
        }
        .padding(.top, 6)
    }

    private func send() {
        guard let chat else { return }
        let atts = ComposerDrafts.shared.attachments[chatID] ?? []
        app.send(chatID: chatID, text: chat.draft, attachments: atts)
        app.update(chatID) { $0.draft = "" }
        ComposerDrafts.shared.attachments[chatID] = []
    }

    private func listen() {
        Task { await voice.startListening { text in app.send(chatID: chatID, text: text) } }
    }

    private func addPhotos(_ items: [PhotosPickerItem]) async {
        for item in items {
            guard let d = try? await item.loadTransferable(type: Data.self), let img = UIImage(data: d), let jpg = img.jpegForModel() else { continue }
            if let a = try? app.store.saveAttachment(data: jpg, fileName: "photo-\(Int(Date().timeIntervalSince1970)).jpg", mediaType: "image/jpeg", chat: chatID) {
                ComposerDrafts.shared.attachments[chatID, default: []].append(a)
            }
        }
        photos = []
    }

    private func addFile(_ u: URL) {
        let ok = u.startAccessingSecurityScopedResource()
        defer { if ok { u.stopAccessingSecurityScopedResource() } }
        guard let d = try? Data(contentsOf: u) else { return }
        guard d.count <= Attachment.maxBytes else { app.banner = "\(u.lastPathComponent) is over 25 MB."; return }
        let type = MediaType.of(u.lastPathComponent)
        var data = d
        if type.hasPrefix("image/"), let img = UIImage(data: d), let j = img.jpegForModel() { data = j }
        if let a = try? app.store.saveAttachment(data: data, fileName: u.lastPathComponent, mediaType: type.hasPrefix("image/") ? "image/jpeg" : type, chat: chatID) {
            ComposerDrafts.shared.attachments[chatID, default: []].append(a)
        }
    }

    private func takePhoto() async {
        guard let img = await Presenter.shared.takePhoto(), let j = img.jpegForModel() else { return }
        if let a = try? app.store.saveAttachment(data: j, fileName: "camera-\(Int(Date().timeIntervalSince1970)).jpg", mediaType: "image/jpeg", chat: chatID) {
            ComposerDrafts.shared.attachments[chatID, default: []].append(a)
        }
    }
}

/// One item in a chat.
struct ItemView: View {
    @Environment(AppModel.self) private var app
    let item: ChatItem
    let chatID: UUID

    var body: some View {
        switch item.kind {
        case .user(let text, let atts):
            HStack {
                Spacer(minLength: 40)
                VStack(alignment: .trailing, spacing: 4) {
                    ForEach(atts) { a in AttachmentChip(attachment: a, chatID: chatID) }
                    if !text.isEmpty {
                        Text(text).textSelection(.enabled).padding(10)
                            .background(Color.accentColor.opacity(0.18), in: .rect(cornerRadius: 16))
                    }
                }
            }
        case .assistant(let text, let member):
            VStack(alignment: .leading, spacing: 4) {
                if let member { Label(member, systemImage: "person.crop.circle").font(.caption.bold()).foregroundStyle(.secondary) }
                MarkdownView(text: text)
            }
            .contextMenu {
                Button("Copy", systemImage: "doc.on.doc") { UIPasteboard.general.string = text }
                Button("Read aloud", systemImage: "speaker.wave.2") { VoiceController.shared.speak(text) }
                ShareLink(item: text)
                Button("Report a problem with this answer", systemImage: "exclamationmark.bubble") { ReportSheet.report(text: text) }
            }
        case .tool(let name, let summary, let output, let isError):
            if app.state.settings.showToolCalls || isError {
            DisclosureGroup {
                Text(output).font(.caption.monospaced()).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
            } label: {
                Label(summary, systemImage: isError ? "exclamationmark.triangle" : ToolIcons.symbol(for: name))
                    .font(.footnote).foregroundStyle(isError ? .orange : .secondary).lineLimit(2)
            }
            }
        case .note(let t):
            Text(t).font(.footnote).foregroundStyle(.secondary).frame(maxWidth: .infinity, alignment: .center).multilineTextAlignment(.center)
        case .error(let t):
            Label(t, systemImage: "xmark.octagon").font(.footnote).foregroundStyle(.red)
        case .approval(let r, let state, let change):
            ApprovalCard(request: r, state: state, change: change)
        case .question(let q, let answer):
            QuestionCard(question: q, answer: answer)
        }
    }
}

struct AttachmentChip: View {
    @Environment(AppModel.self) private var app
    let attachment: Attachment
    let chatID: UUID
    var body: some View {
        let url = app.store.attachmentURL(attachment, chat: chatID)
        if attachment.isImage, let img = UIImage(contentsOfFile: url.path) {
            Image(uiImage: img).resizable().scaledToFit().frame(maxWidth: 220, maxHeight: 220).clipShape(.rect(cornerRadius: 12))
        } else {
            ShareLink(item: url) { Label(attachment.fileName, systemImage: "doc").font(.caption) }
        }
    }
}

struct ApprovalCard: View {
    @Environment(AppModel.self) private var app
    let request: ApprovalRequest
    let state: CardState
    let change: String?
    @State private var changing = false
    @State private var changeText = ""
    @State private var now = Date()

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Image(systemName: request.risk >= .money ? "exclamationmark.shield.fill" : "hand.raised.fill").foregroundStyle(.orange)
                Text((request.memberName.map { "\($0): " } ?? "") + request.title).font(.headline)
            }
            Text(request.detail).textSelection(.enabled)
            if !request.reason.isEmpty { Text(request.reason).font(.caption).foregroundStyle(.secondary) }
            switch state {
            case .waiting:
                if let secs = request.countdown {
                    let left = max(0, secs - Int(now.timeIntervalSince(request.createdAt)))
                    Text("Approves itself in \(left) s").font(.caption).foregroundStyle(.orange)
                        .onReceive(Timer.publish(every: 1, on: .main, in: .common).autoconnect()) { now = $0 }
                }
                if changing {
                    TextField("What should change?", text: $changeText, axis: .vertical).textFieldStyle(.roundedBorder)
                    HStack {
                        Button("Send") { app.answerApproval(request.id, .changes(changeText)) }.buttonStyle(.borderedProminent)
                        Button("Back") { changing = false }
                    }
                } else {
                    HStack {
                        Button("Approve") { app.answerApproval(request.id, .approved) }.buttonStyle(.borderedProminent)
                        Button("Deny", role: .destructive) { app.answerApproval(request.id, .denied) }.buttonStyle(.bordered)
                        Button("Change…") { changing = true }.buttonStyle(.bordered)
                    }
                }
            case .approved: Label("Approved", systemImage: "checkmark.circle").foregroundStyle(.green).font(.footnote)
            case .denied: Label("Denied", systemImage: "xmark.circle").foregroundStyle(.red).font(.footnote)
            case .changed: Label("Change asked: \(change ?? "")", systemImage: "pencil.circle").font(.footnote)
            case .expired: Label("No longer waiting", systemImage: "clock").foregroundStyle(.secondary).font(.footnote)
            }
        }
        .padding(12)
        .background(.orange.opacity(state == .waiting ? 0.12 : 0.05), in: .rect(cornerRadius: 14))
    }
}

struct QuestionCard: View {
    @Environment(AppModel.self) private var app
    let question: QuestionRequest
    let answer: String?
    @State private var own = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label(question.question, systemImage: "questionmark.bubble").font(.headline)
            if let answer {
                Text("You answered: \(answer)").font(.footnote).foregroundStyle(.secondary)
            } else {
                ForEach(question.options, id: \.self) { o in
                    Button(o) { app.answerQuestion(question.id, o) }.buttonStyle(.bordered)
                }
                HStack {
                    TextField("Your own answer", text: $own).textFieldStyle(.roundedBorder)
                    Button("Send") { app.answerQuestion(question.id, own) }.disabled(own.isEmpty)
                }
            }
        }
        .padding(12)
        .background(.blue.opacity(answer == nil ? 0.1 : 0.04), in: .rect(cornerRadius: 14))
    }
}

enum ToolIcons {
    static func symbol(for tool: String) -> String {
        switch tool {
        case let t where t.hasPrefix("browser"): return "safari"
        case "web_fetch": return "globe"
        case let t where t.contains("file"): return "doc"
        case "run_shortcut", "list_shortcuts": return "square.2.layers.3d"
        case "compose_message": return "message"
        case "compose_email": return "envelope"
        case let t where t.contains("calendar"): return "calendar"
        case "set_alarm", "start_timer": return "alarm"
        case "get_location": return "location"
        case "find_contact": return "person.crop.circle"
        case "run_on_computer": return "terminal"
        case "delegate": return "person.3"
        case "music": return "music.note"
        case let t where t.contains("__"): return "puzzlepiece.extension"
        default: return "gearshape"
        }
    }
}

/// Guideline 1.2 / AI-generated content: a way to report an objectionable answer.
enum ReportSheet {
    @MainActor static func report(text: String) {
        let body = "What was wrong with this answer?\n\n---\n\(text.prefix(2000))"
        Task { _ = await Presenter.shared.composeMail(to: [AppInfo.reportEmail], subject: "Buddy answer report", body: body) }
    }
}

enum AppInfo {
    static var version: String { (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "1.0" }
    /// Set BuddyReportEmail in Info.plist to the publisher's support address.
    static var reportEmail: String { (Bundle.main.infoDictionary?["BuddyReportEmail"] as? String) ?? "" }
}
