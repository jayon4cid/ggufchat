import Foundation

/// A skill in the SKILL.md format Claude, ChatGPT and Codex use: YAML front matter
/// (name, description) and Markdown instructions. Instructions only: nothing runs.
public struct Skill: Codable, Hashable, Sendable, Identifiable {
    public var id: UUID
    public var name: String
    public var description: String
    public var body: String
    public var enabled: Bool
    public init(id: UUID = UUID(), name: String, description: String, body: String, enabled: Bool = true) {
        self.id = id; self.name = name; self.description = description; self.body = body; self.enabled = enabled
    }

    public enum ParseError: Error, Equatable { case noName }

    public static func parse(_ text: String, fallbackName: String? = nil) throws -> Skill {
        var name = fallbackName ?? ""
        var desc = ""
        var body = text
        let lines = text.replacingOccurrences(of: "\r\n", with: "\n").components(separatedBy: "\n")
        if lines.first?.trimmingCharacters(in: .whitespaces) == "---",
           let end = lines.dropFirst().firstIndex(where: { $0.trimmingCharacters(in: .whitespaces) == "---" }) {
            var key: String?
            for l in lines[1..<end] {
                if let c = l.firstIndex(of: ":"), !l.hasPrefix(" "), !l.hasPrefix("\t") {
                    let k = l[..<c].trimmingCharacters(in: .whitespaces)
                    var v = l[l.index(after: c)...].trimmingCharacters(in: .whitespaces)
                    if v.count >= 2, (v.hasPrefix("\"") && v.hasSuffix("\"")) || (v.hasPrefix("'") && v.hasSuffix("'")) { v = String(v.dropFirst().dropLast()) }
                    key = k
                    if k == "name" { name = v } else if k == "description", v != ">" && v != "|" { desc = v }
                } else if key == "description" {
                    desc += (desc.isEmpty ? "" : " ") + l.trimmingCharacters(in: .whitespaces)
                }
            }
            body = lines[(end + 1)...].joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard !name.isEmpty else { throw ParseError.noName }
        return Skill(name: name, description: desc, body: body)
    }

    public var markdown: String {
        "---\nname: \(name)\ndescription: \(description.replacingOccurrences(of: "\n", with: " "))\n---\n\n\(body)\n"
    }
}
