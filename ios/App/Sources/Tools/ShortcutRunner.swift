import Foundation
import UIKit

/// Runs one of the person's shortcuts through Shortcuts' x-callback-url and waits for it
/// to come back with its result. Apple documents this URL scheme for apps to use.
@MainActor
final class ShortcutRunner {
    static let shared = ShortcutRunner()
    private var waiter: CheckedContinuation<(ok: Bool, result: String), Never>?

    func run(name: String, input: String?) async -> (ok: Bool, result: String) {
        if let w = waiter { waiter = nil; w.resume(returning: (false, "Another shortcut was started.")) }
        var c = URLComponents()
        c.scheme = "shortcuts"
        c.host = "x-callback-url"
        c.path = "/run-shortcut"
        var items = [URLQueryItem(name: "name", value: name),
                     URLQueryItem(name: "x-success", value: "buddy://shortcut-done"),
                     URLQueryItem(name: "x-error", value: "buddy://shortcut-error"),
                     URLQueryItem(name: "x-cancel", value: "buddy://shortcut-cancel")]
        if let i = input { items += [URLQueryItem(name: "input", value: "text"), URLQueryItem(name: "text", value: i)] }
        c.queryItems = items
        guard let url = c.url else { return (false, "Bad shortcut name.") }
        let opened = await UIApplication.shared.open(url)
        guard opened else { return (false, "Shortcuts didn't open.") }
        return await withCheckedContinuation { cont in
            waiter = cont
            Task { [weak self] in
                try? await Task.sleep(nanoseconds: 180 * 1_000_000_000)
                self?.finish(ok: false, result: "The shortcut didn't come back within 3 minutes.")
            }
        }
    }

    func callback(host: String, query: [String: String]) {
        switch host {
        case "shortcut-done": finish(ok: true, result: query["result"] ?? "The shortcut finished.")
        case "shortcut-error": finish(ok: false, result: "The shortcut failed: \(query["errorMessage"] ?? "no reason given").")
        default: finish(ok: false, result: "The shortcut was cancelled.")
        }
    }

    private func finish(ok: Bool, result: String) {
        guard let w = waiter else { return }
        waiter = nil
        w.resume(returning: (ok, result))
    }
}
