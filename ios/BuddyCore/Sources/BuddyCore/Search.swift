import Foundation

/// The magnifier on the Chats screen: titles and what was said, archived chats too,
/// incognito chats left out. Nothing leaves the phone for it.
public struct ChatSearchHit: Hashable, Sendable, Identifiable {
    public var id: String { "\(chatID)-\(itemID?.uuidString ?? "title")" }
    public var chatID: UUID
    public var chatTitle: String
    public var itemID: UUID?
    public var snippet: String
    public var date: Date
}

public enum ChatSearch {
    public static func search(_ query: String, in chats: [Chat], limit: Int = 200) -> [ChatSearchHit] {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard q.count >= 2 else { return [] }
        var hits: [ChatSearchHit] = []
        for c in chats where !c.incognito {
            if c.title.localizedCaseInsensitiveContains(q) {
                hits.append(ChatSearchHit(chatID: c.id, chatTitle: c.title, itemID: nil, snippet: c.title, date: c.updated))
            }
            // The newest message that has the words.
            if let it = c.items.last(where: { $0.searchableText.localizedCaseInsensitiveContains(q) }) {
                hits.append(ChatSearchHit(chatID: c.id, chatTitle: c.title, itemID: it.id, snippet: snippet(it.searchableText, q), date: it.date))
            }
        }
        return Array(hits.sorted { $0.date > $1.date }.prefix(limit))
    }

    public static func snippet(_ text: String, _ q: String, radius: Int = 60) -> String {
        guard let r = text.range(of: q, options: [.caseInsensitive, .diacriticInsensitive]) else { return String(text.prefix(radius * 2)) }
        let start = text.index(r.lowerBound, offsetBy: -radius, limitedBy: text.startIndex) ?? text.startIndex
        let end = text.index(r.upperBound, offsetBy: radius, limitedBy: text.endIndex) ?? text.endIndex
        var s = String(text[start..<end]).replacingOccurrences(of: "\n", with: " ")
        if start > text.startIndex { s = "…" + s }
        if end < text.endIndex { s += "…" }
        return s
    }
}
