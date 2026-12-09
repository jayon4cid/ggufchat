import SwiftUI
import QuickLook
import BuddyCore

/// Buddy's folder (Documents/Workspace): what agents read and write. Also visible in the Files app.
struct FilesView: View {
    let url: URL
    @State private var items: [URL] = []
    @State private var preview: URL?

    var body: some View {
        List {
            ForEach(items, id: \.self) { u in
                let isDir = (try? u.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
                Group {
                    if isDir {
                        NavigationLink { FilesView(url: u) } label: { Label(u.lastPathComponent, systemImage: "folder") }
                    } else {
                        Button { preview = u } label: {
                            HStack {
                                Label(u.lastPathComponent, systemImage: "doc")
                                Spacer()
                                Text(ByteCountFormatter.string(fromByteCount: Int64((try? u.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0), countStyle: .file))
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                        }.tint(.primary)
                    }
                }
                .swipeActions { Button("Delete", role: .destructive) { try? FileManager.default.removeItem(at: u); load() } }
                .contextMenu { ShareLink(item: u) }
            }
        }
        .overlay { if items.isEmpty { ContentUnavailableView("Empty", systemImage: "folder", description: Text("Files Buddy writes appear here and in the Files app (On My iPhone → Buddy).")) } }
        .navigationTitle(url.lastPathComponent)
        .quickLookPreview($preview)
        .refreshable { load() }
        .onAppear(perform: load)
    }

    private func load() {
        items = ((try? FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: [.isDirectoryKey, .fileSizeKey], options: [.skipsHiddenFiles])) ?? [])
            .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
    }
}

/// Buddy's browser, full screen: watch what an agent does, sign in to sites, or browse yourself.
struct BrowserScreen: View {
    @State private var b = BrowserController.shared
    @State private var address = ""

    var body: some View {
        NavigationStack {
            BrowserSurface()
                .ignoresSafeArea(edges: .bottom)
                .safeAreaInset(edge: .top) {
                    HStack {
                        Button { b.webView.goBack() } label: { Image(systemName: "chevron.backward") }.disabled(!b.webView.canGoBack)
                        TextField("Address", text: $address)
                            .textFieldStyle(.roundedBorder).keyboardType(.URL).textInputAutocapitalization(.never).autocorrectionDisabled()
                            .onSubmit {
                                var s = address.trimmingCharacters(in: .whitespaces)
                                if !s.contains("://") { s = s.contains(".") && !s.contains(" ") ? "https://" + s : "https://duckduckgo.com/?q=" + (s.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? s) }
                                if let u = URL(string: s) { Task { await b.open(u) } }
                            }
                        if b.isLoading { ProgressView() } else { Button { b.webView.reload() } label: { Image(systemName: "arrow.clockwise") } }
                    }
                    .padding(8).background(.bar)
                }
                .onChange(of: b.url) { _, u in address = u?.absoluteString ?? "" }
                .toolbar(.hidden, for: .navigationBar)
        }
    }
}

/// A plain shell on one of your computers (no full-screen programs: there's no terminal emulator).
struct TerminalView: View {
    let computer: Computer
    @State private var session: TerminalSession?
    @State private var line = ""

    var body: some View {
        VStack(spacing: 0) {
            ScrollViewReader { p in
                ScrollView {
                    Text(session?.output ?? "Connecting…").font(.system(.footnote, design: .monospaced)).textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading).padding(8).id("end")
                }
                .background(Color.black).foregroundStyle(.green)
                .onChange(of: session?.output) { _, _ in p.scrollTo("end", anchor: .bottom) }
            }
            HStack {
                Button("^C") { session?.sendControl("c") }.buttonStyle(.bordered)
                TextField("command", text: $line).textInputAutocapitalization(.never).autocorrectionDisabled().font(.body.monospaced())
                    .onSubmit { session?.send(line + "\n"); line = "" }
                Button("Tab") { session?.send(line + "\t"); line = "" }.buttonStyle(.bordered)
            }.padding(8)
        }
        .navigationTitle(computer.name)
        .navigationBarTitleDisplayMode(.inline)
        .onAppear { let s = TerminalSession(computer: computer); session = s; s.start() }
        .onDisappear { session?.close() }
    }
}
