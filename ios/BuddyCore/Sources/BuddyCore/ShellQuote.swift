import Foundation

public enum Shell {
    /// POSIX single-quoting: safe for any text, newlines included.
    public static func quote(_ s: String) -> String {
        if !s.isEmpty, s.allSatisfy({ $0.isLetter || $0.isNumber || "-_./=:@,+%".contains($0) }), s.allSatisfy(\.isASCII) { return s }
        return "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }
    public static func join(_ args: [String]) -> String { args.map(quote).joined(separator: " ") }
}
