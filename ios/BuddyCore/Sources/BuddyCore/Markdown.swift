import Foundation

/// Block-level Markdown for replies (inline styling is left to the UI).
public enum MarkdownBlock: Hashable, Sendable {
    case heading(level: Int, text: String)
    case paragraph(String)
    case bulletList([String])
    case numberedList(start: Int, items: [String])
    case code(language: String, text: String)
    case quote(String)
    case table(header: [String], rows: [[String]])
    case rule
}

public enum MarkdownParser {
    public static func parse(_ text: String) -> [MarkdownBlock] {
        let lines = text.replacingOccurrences(of: "\r\n", with: "\n").components(separatedBy: "\n")
        var out: [MarkdownBlock] = []
        var i = 0
        var para: [String] = []
        func flushPara() { if !para.isEmpty { out.append(.paragraph(para.joined(separator: "\n"))); para = [] } }

        while i < lines.count {
            let line = lines[i]
            let t = line.trimmingCharacters(in: .whitespaces)
            if t.hasPrefix("```") || t.hasPrefix("~~~") {
                flushPara()
                let fence = String(t.prefix(3))
                let lang = String(t.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                var code: [String] = []
                i += 1
                while i < lines.count, !lines[i].trimmingCharacters(in: .whitespaces).hasPrefix(fence) { code.append(lines[i]); i += 1 }
                out.append(.code(language: lang, text: code.joined(separator: "\n")))
                i += 1; continue
            }
            if t.isEmpty { flushPara(); i += 1; continue }
            if let h = heading(t) { flushPara(); out.append(h); i += 1; continue }
            if t == "---" || t == "***" || t == "___" { flushPara(); out.append(.rule); i += 1; continue }
            if t.hasPrefix(">") {
                flushPara()
                var q: [String] = []
                while i < lines.count, lines[i].trimmingCharacters(in: .whitespaces).hasPrefix(">") {
                    q.append(String(lines[i].trimmingCharacters(in: .whitespaces).dropFirst()).trimmingCharacters(in: .whitespaces)); i += 1
                }
                out.append(.quote(q.joined(separator: "\n"))); continue
            }
            if t.hasPrefix("|"), i + 1 < lines.count, isTableSeparator(lines[i + 1]) {
                flushPara()
                let header = cells(t)
                var rows: [[String]] = []
                i += 2
                while i < lines.count, lines[i].trimmingCharacters(in: .whitespaces).hasPrefix("|") {
                    var r = cells(lines[i])
                    if r.count < header.count { r += Array(repeating: "", count: header.count - r.count) }
                    rows.append(Array(r.prefix(header.count))); i += 1
                }
                out.append(.table(header: header, rows: rows)); continue
            }
            if bullet(t) != nil {
                flushPara()
                var items: [String] = []
                while i < lines.count {
                    let l = lines[i].trimmingCharacters(in: .whitespaces)
                    if let b = bullet(l) { items.append(b) }
                    else if !l.isEmpty, lines[i].hasPrefix("  "), !items.isEmpty { items[items.count - 1] += "\n" + l }
                    else { break }
                    i += 1
                }
                out.append(.bulletList(items)); continue
            }
            if let (n, _) = numbered(t) {
                flushPara()
                var items: [String] = []
                while i < lines.count {
                    let l = lines[i].trimmingCharacters(in: .whitespaces)
                    if let (_, s) = numbered(l) { items.append(s) }
                    else if !l.isEmpty, lines[i].hasPrefix("  "), !items.isEmpty { items[items.count - 1] += "\n" + l }
                    else { break }
                    i += 1
                }
                out.append(.numberedList(start: n, items: items)); continue
            }
            para.append(line)
            i += 1
        }
        flushPara()
        return out
    }

    static func heading(_ t: String) -> MarkdownBlock? {
        let hashes = t.prefix { $0 == "#" }.count
        guard (1...6).contains(hashes), t.count > hashes, t[t.index(t.startIndex, offsetBy: hashes)] == " " else { return nil }
        return .heading(level: hashes, text: String(t.dropFirst(hashes + 1)).trimmingCharacters(in: .whitespaces))
    }
    static func bullet(_ t: String) -> String? {
        for p in ["- ", "* ", "+ ", "• "] where t.hasPrefix(p) { return String(t.dropFirst(p.count)) }
        return nil
    }
    static func numbered(_ t: String) -> (Int, String)? {
        let digits = t.prefix { $0.isNumber }
        guard !digits.isEmpty, digits.count < 4, let n = Int(digits) else { return nil }
        let rest = t.dropFirst(digits.count)
        guard rest.hasPrefix(". ") || rest.hasPrefix(") ") else { return nil }
        return (n, String(rest.dropFirst(2)))
    }
    static func isTableSeparator(_ l: String) -> Bool {
        let t = l.trimmingCharacters(in: .whitespaces)
        guard t.contains("-"), t.contains("|") || t.hasPrefix("-") else { return false }
        return t.allSatisfy { "|-: ".contains($0) }
    }
    static func cells(_ l: String) -> [String] {
        var t = l.trimmingCharacters(in: .whitespaces)
        if t.hasPrefix("|") { t.removeFirst() }
        if t.hasSuffix("|") { t.removeLast() }
        return t.components(separatedBy: "|").map { $0.trimmingCharacters(in: .whitespaces) }
    }

    /// A table as tab-separated text (long-press copies a table).
    public static func tableText(header: [String], rows: [[String]]) -> String {
        ([header] + rows).map { $0.joined(separator: "\t") }.joined(separator: "\n")
    }
}
