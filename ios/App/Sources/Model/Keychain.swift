import Foundation
import Security

/// API keys, MCP keys and the SSH key live here only: never in files, backups or Linux.
enum Keychain {
    static let service = "Buddy"

    static func set(_ value: Data, for account: String) {
        let q: [String: Any] = [kSecClass as String: kSecClassGenericPassword,
                                kSecAttrService as String: service, kSecAttrAccount as String: account]
        SecItemDelete(q as CFDictionary)
        var add = q
        add[kSecValueData as String] = value
        add[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        SecItemAdd(add as CFDictionary, nil)
    }

    static func get(_ account: String) -> Data? {
        let q: [String: Any] = [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service,
                                kSecAttrAccount as String: account, kSecReturnData as String: true,
                                kSecMatchLimit as String: kSecMatchLimitOne]
        var out: AnyObject?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess else { return nil }
        return out as? Data
    }

    static func delete(_ account: String) {
        let q: [String: Any] = [kSecClass as String: kSecClassGenericPassword,
                                kSecAttrService as String: service, kSecAttrAccount as String: account]
        SecItemDelete(q as CFDictionary)
    }

    static func setString(_ s: String, for account: String) { set(Data(s.utf8), for: account) }
    static func string(_ account: String) -> String? { get(account).map { String(decoding: $0, as: UTF8.self) } }

    static func serviceKeyAccount(_ id: UUID) -> String { "service-key-\(id.uuidString)" }
    static func mcpKeyAccount(_ id: UUID) -> String { "mcp-key-\(id.uuidString)" }
    static let sshKeyAccount = "ssh-ed25519"
}
