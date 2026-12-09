import UIKit
import SwiftUI
import UniformTypeIdentifiers
import UserNotifications

/// "Share to Buddy": puts text, links, photos and files into a new or recent chat's message box.
/// A share extension can't open its app, so Buddy picks the items up when it's next opened
/// (a notification offers to open it now).
final class ShareViewController: UIViewController {
    override func viewDidLoad() {
        super.viewDidLoad()
        let recent = (AppGroup.defaults.data(forKey: AppGroup.recentChatsKey)).flatMap { try? JSONDecoder().decode([RecentChat].self, from: $0) } ?? []
        let host = UIHostingController(rootView: ShareView(recent: recent, done: { [weak self] chat, text in
            Task { await self?.save(chatID: chat, note: text) }
        }, cancel: { [weak self] in
            self?.extensionContext?.cancelRequest(withError: NSError(domain: "Buddy", code: 0))
        }))
        addChild(host)
        host.view.frame = view.bounds
        host.view.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        view.addSubview(host.view)
        host.didMove(toParent: self)
    }

    private func save(chatID: UUID?, note: String) async {
        var texts: [String] = note.isEmpty ? [] : [note]
        var files: [String] = []
        let items = (extensionContext?.inputItems as? [NSExtensionItem]) ?? []
        let inbox = AppGroup.inbox
        try? FileManager.default.createDirectory(at: inbox, withIntermediateDirectories: true)
        for item in items {
            for p in item.attachments ?? [] {
                if p.hasItemConformingToTypeIdentifier(UTType.url.identifier), !p.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
                    if let u = try? await p.loadItem(forTypeIdentifier: UTType.url.identifier) as? URL { texts.append(u.absoluteString) }
                } else if p.hasItemConformingToTypeIdentifier(UTType.plainText.identifier) {
                    if let s = try? await p.loadItem(forTypeIdentifier: UTType.plainText.identifier) as? String { texts.append(s) }
                } else if let type = p.registeredTypeIdentifiers.first {
                    let name = p.suggestedName ?? "file"
                    let ext = UTType(type)?.preferredFilenameExtension.map { "." + $0 } ?? ""
                    let stored = "\(UUID().uuidString)__\(name.hasSuffix(ext) ? name : name + ext)"
                    let dest = inbox.appendingPathComponent(stored)
                    let ok: Bool = await withCheckedContinuation { c in
                        _ = p.loadFileRepresentation(forTypeIdentifier: type) { url, _ in
                            guard let url else { c.resume(returning: false); return }
                            c.resume(returning: (try? FileManager.default.copyItem(at: url, to: dest)) != nil)
                        }
                    }
                    if ok { files.append(stored) }
                }
            }
        }
        let shared = SharedItem(chatID: chatID, text: texts.joined(separator: "\n"), fileNames: files)
        if let d = try? JSONEncoder().encode(shared) { try? d.write(to: inbox.appendingPathComponent("\(UUID().uuidString).json")) }
        let c = UNMutableNotificationContent()
        c.title = "Ready in Buddy"
        c.body = "Open Buddy to finish your message."
        c.userInfo = chatID.map { ["chat": $0.uuidString] } ?? [:]
        try? await UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: "share-\(UUID().uuidString)", content: c, trigger: nil))
        extensionContext?.completeRequest(returningItems: nil)
    }
}

struct ShareView: View {
    let recent: [RecentChat]
    let done: (UUID?, String) -> Void
    let cancel: () -> Void
    @State private var chat: UUID?
    @State private var note = ""
    @State private var saving = false

    var body: some View {
        NavigationStack {
            Form {
                Section("Add a note (optional)") { TextField("What should Buddy do with it?", text: $note, axis: .vertical).lineLimit(2...5) }
                Section("Chat") {
                    Picker("Chat", selection: $chat) {
                        Text("New chat").tag(UUID?.none)
                        ForEach(recent) { Text($0.title).tag(Optional($0.id)) }
                    }.pickerStyle(.inline).labelsHidden()
                }
            }
            .navigationTitle("Share to Buddy")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel", action: cancel) }
                ToolbarItem(placement: .confirmationAction) { Button(saving ? "…" : "Add") { saving = true; done(chat, note) }.disabled(saving) }
            }
        }
    }
}
