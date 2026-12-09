import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Tools that work the same everywhere: Buddy's workspace files and fetching a page.
public enum CoreTools {
    /// Files in Buddy's workspace (Files app → On My iPhone → Buddy). Paths can't leave it.
    public static func workspaceTools(root: URL) -> [any AgentTool] {
        @Sendable func resolve(_ p: String?) throws -> URL {
            let rel = (p ?? "").trimmingCharacters(in: .whitespaces)
            let u = rel.isEmpty || rel == "/" || rel == "." ? root : root.appendingPathComponent(rel.hasPrefix("/") ? String(rel.dropFirst()) : rel)
            let std = u.standardizedFileURL.path
            guard std == root.standardizedFileURL.path || std.hasPrefix(root.standardizedFileURL.path + "/") else {
                throw NSError(domain: "Buddy", code: 1, userInfo: [NSLocalizedDescriptionKey: "That path is outside Buddy's workspace."])
            }
            return u
        }
        let fm = FileManager.default
        return [
            ClosureTool(name: "list_files", description: "List files and folders in Buddy's workspace (a folder path relative to the workspace; empty for the top).",
                        schema: Schema.object(["path": Schema.string("Folder, relative to the workspace")]), group: "Files", risk: .readOnly) { input, _ in
                let u = try resolve(input["path"]?.stringValue)
                let items = try fm.contentsOfDirectory(at: u, includingPropertiesForKeys: [.isDirectoryKey, .fileSizeKey], options: [.skipsHiddenFiles])
                if items.isEmpty { return ToolOutput("(empty)") }
                let lines = items.sorted { $0.lastPathComponent < $1.lastPathComponent }.map { f -> String in
                    let v = try? f.resourceValues(forKeys: [.isDirectoryKey, .fileSizeKey])
                    return v?.isDirectory == true ? f.lastPathComponent + "/" : "\(f.lastPathComponent) (\(v?.fileSize ?? 0) bytes)"
                }
                return ToolOutput(lines.joined(separator: "\n"))
            },
            ClosureTool(name: "read_file", description: "Read a text file from Buddy's workspace (up to 100,000 characters).",
                        schema: Schema.object(["path": Schema.string("File path, relative to the workspace")], required: ["path"]), group: "Files", risk: .readOnly) { input, _ in
                let u = try resolve(input["path"]?.stringValue)
                let d = try Data(contentsOf: u)
                let s = String(decoding: d.prefix(400_000), as: UTF8.self)
                return ToolOutput(s.count > 100_000 ? String(s.prefix(100_000)) + "\n[cut: the file is longer]" : s)
            },
            ClosureTool(name: "write_file", description: "Create or replace a text file in Buddy's workspace.",
                        schema: Schema.object(["path": Schema.string("File path, relative to the workspace"), "content": Schema.string("The whole file")], required: ["path", "content"]),
                        group: "Files", risk: .local, summary: { "Write \($0["path"]?.stringValue ?? "")" }) { input, _ in
                let u = try resolve(input["path"]?.stringValue)
                try fm.createDirectory(at: u.deletingLastPathComponent(), withIntermediateDirectories: true)
                try Data((input["content"]?.stringValue ?? "").utf8).write(to: u, options: .atomic)
                return ToolOutput("Saved \(input["path"]?.stringValue ?? "").")
            },
            ClosureTool(name: "delete_file", description: "Delete a file or folder in Buddy's workspace.",
                        schema: Schema.object(["path": Schema.string("Path, relative to the workspace")], required: ["path"]),
                        group: "Files", risk: .destructive, target: { _ in "Files" }, summary: { "Delete \($0["path"]?.stringValue ?? "") from the workspace" }) { input, _ in
                let u = try resolve(input["path"]?.stringValue)
                guard u.standardizedFileURL.path != root.standardizedFileURL.path else { return .error("The workspace itself can't be deleted.") }
                try fm.removeItem(at: u)
                return ToolOutput("Deleted.")
            },
        ]
    }

    /// Fetches a web page as text (no JavaScript; for pages that need it, use the browser tools).
    public static func webFetch(transport: HTTPTransport = URLSessionTransport()) -> any AgentTool {
        ClosureTool(name: "web_fetch", description: "Fetch a web page or JSON by its https address and return its text (up to 14,000 characters). Doesn't run the page's JavaScript.",
                    schema: Schema.object(["url": Schema.string("https address")], required: ["url"]), group: "Web",
                    risk: .readOnly, target: { "web: " + (URL(string: $0["url"]?.stringValue ?? "")?.host ?? "?") }) { input, _ in
            guard let s = input["url"]?.stringValue, let u = URL(string: s), ["https", "http"].contains(u.scheme ?? "") else { return .error("Give an http(s) address.") }
            var r = URLRequest(url: u, timeoutInterval: 30)
            r.setValue("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) Buddy", forHTTPHeaderField: "User-Agent")
            let (d, h) = try await transport.data(for: r)
            let ctype = h.value(forHTTPHeaderField: "Content-Type") ?? ""
            var text = String(decoding: d.prefix(3_000_000), as: UTF8.self)
            if ctype.contains("html") || text.lowercased().contains("<html") { text = HTMLText.extract(text) }
            let limit = 14_000
            let cut = text.count > limit
            return ToolOutput("HTTP \(h.statusCode) \(u.absoluteString)\n\n" + (cut ? String(text.prefix(limit)) + "\n[cut at \(limit) characters of \(text.count)]" : text))
        }
    }
}

/// HTML to readable text, without a parser: drops scripts and styles, keeps line breaks and links.
public enum HTMLText {
    public static func extract(_ html: String) -> String {
        var s = html
        for tag in ["script", "style", "noscript", "svg", "head"] {
            s = s.replacingOccurrences(of: "<\(tag)[^>]*>[\\s\\S]*?</\(tag)>", with: " ", options: [.regularExpression, .caseInsensitive])
        }
        s = s.replacingOccurrences(of: "<a [^>]*href=\"([^\"]+)\"[^>]*>([\\s\\S]*?)</a>", with: "$2 ($1)", options: [.regularExpression, .caseInsensitive])
        s = s.replacingOccurrences(of: "<(br|/p|/div|/li|/h[1-6]|/tr|/section|/article)[^>]*>", with: "\n", options: [.regularExpression, .caseInsensitive])
        s = s.replacingOccurrences(of: "<li[^>]*>", with: "\n• ", options: [.regularExpression, .caseInsensitive])
        s = s.replacingOccurrences(of: "<[^>]+>", with: " ", options: .regularExpression)
        let entities = ["&nbsp;": " ", "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": "\"", "&#39;": "'", "&apos;": "'", "&mdash;": "—", "&ndash;": "–", "&hellip;": "…"]
        for (k, v) in entities { s = s.replacingOccurrences(of: k, with: v) }
        s = s.replacingOccurrences(of: "[ \\t]+", with: " ", options: .regularExpression)
        s = s.replacingOccurrences(of: " *\\n[ \\n]*", with: "\n", options: .regularExpression)
        return s.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
