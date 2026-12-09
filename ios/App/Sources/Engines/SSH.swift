import Foundation
import CryptoKit
import Citadel
import NIOCore
import NIOSSH
import BuddyCore

enum SSHError: LocalizedError {
    case hostKeyChanged(String)
    case failed(String)
    var errorDescription: String? {
        switch self {
        case .hostKeyChanged(let n): return "\(n)'s host key is not the one Buddy accepted before. If you reinstalled it, remove the computer and add it again; otherwise someone may be in between."
        case .failed(let m): return m
        }
    }
}

/// Buddy's SSH key (Ed25519), made on the phone and kept in the Keychain only.
enum SSHKeys {
    static func privateKey() -> Curve25519.Signing.PrivateKey {
        if let d = Keychain.get(Keychain.sshKeyAccount), let k = try? Curve25519.Signing.PrivateKey(rawRepresentation: d) { return k }
        let k = Curve25519.Signing.PrivateKey()
        Keychain.set(k.rawRepresentation, for: Keychain.sshKeyAccount)
        return k
    }

    /// The line to add to the computer's ~/.ssh/authorized_keys.
    static var authorizedKeysLine: String {
        String(openSSHPublicKey: NIOSSHPrivateKey(ed25519Key: privateKey()).publicKey) + " buddy-iphone"
    }
}

/// Accepts the host key the first time (shown to the person), then only that key.
final class TOFUValidator: NIOSSHClientServerAuthenticationDelegate, @unchecked Sendable {
    let expected: String?
    private(set) var seen: String?
    let name: String
    init(expected: String?, name: String) { self.expected = expected; self.name = name }

    func validateHostKey(hostKey: NIOSSHPublicKey, validationCompletePromise: EventLoopPromise<Void>) {
        let s = String(openSSHPublicKey: hostKey)
        seen = s
        if let e = expected, e != s { validationCompletePromise.fail(SSHError.hostKeyChanged(name)) }
        else { validationCompletePromise.succeed(()) }
    }
}

enum SSHService {
    static func connect(_ c: Computer) async throws -> (SSHClient, TOFUValidator) {
        let v = TOFUValidator(expected: c.hostKey, name: c.name)
        do {
            let client = try await SSHClient.connect(host: c.host, port: c.port,
                                                     authenticationMethod: .ed25519(username: c.user, privateKey: SSHKeys.privateKey()),
                                                     hostKeyValidator: .custom(v), reconnect: .never,
                                                     connectTimeout: .seconds(15))
            return (client, v)
        } catch let e as SSHError { throw e }
        catch { throw SSHError.failed("Couldn't reach \(c.name) (\(c.user)@\(c.host):\(c.port)): \(error.localizedDescription)") }
    }

    /// "Check and add": connects, runs a harmless command, returns the host key to keep and what's installed.
    static func check(_ c: Computer) async throws -> (hostKey: String?, report: String, agents: Set<RemoteAgentKind>) {
        let (client, v) = try await connect(c)
        defer { Task { try? await client.close() } }
        let out = try await client.executeCommand("sh -lc 'uname -sn; command -v claude; command -v codex; true'", mergeStreams: true)
        let text = String(buffer: out)
        var agents: Set<RemoteAgentKind> = []
        if text.contains("/claude") { agents.insert(.claudeCode) }
        if text.contains("/codex") { agents.insert(.codex) }
        return (v.seen, text.trimmingCharacters(in: .whitespacesAndNewlines), agents)
    }

    /// One command, its output merged, at most 200,000 bytes and 5 minutes.
    static func run(_ command: String, on c: Computer) async throws -> (output: String, exitCode: Int) {
        let (client, _) = try await connect(c)
        defer { Task { try? await client.close() } }
        return try await withThrowingTaskGroup(of: (String, Int).self) { g in
            g.addTask {
                do {
                    let b = try await client.executeCommand("sh -lc " + Shell.quote(command), maxResponseSize: 200_000, mergeStreams: true)
                    return (String(buffer: b), 0)
                } catch let f as SSHClient.CommandFailed {
                    return ("", f.exitCode)
                }
            }
            g.addTask {
                try await Task.sleep(nanoseconds: 300 * 1_000_000_000)
                throw SSHError.failed("The command ran over 5 minutes and was stopped.")
            }
            let r = try await g.next()!
            g.cancelAll()
            return r
        }
    }

    /// Streams a command's stdout as lines.
    static func streamLines(_ command: String, on c: Computer) async throws -> (SSHClient, AsyncThrowingStream<String, Error>) {
        let (client, _) = try await connect(c)
        let raw = try await client.executeCommandStream(command)
        let lines = AsyncThrowingStream<String, Error> { cont in
            let t = Task {
                var pending = ""
                var errText = ""
                do {
                    for try await chunk in raw {
                        switch chunk {
                        case .stdout(let b):
                            pending += String(buffer: b)
                            while let nl = pending.firstIndex(of: "\n") {
                                cont.yield(String(pending[..<nl]))
                                pending = String(pending[pending.index(after: nl)...])
                            }
                        case .stderr(let b):
                            errText += String(buffer: b)
                        }
                    }
                    if !pending.isEmpty { cont.yield(pending) }
                    cont.finish()
                } catch {
                    if !pending.isEmpty { cont.yield(pending) }
                    let tail = errText.suffix(800).trimmingCharacters(in: .whitespacesAndNewlines)
                    cont.finish(throwing: tail.isEmpty ? error : SSHError.failed(tail))
                }
            }
            cont.onTermination = { _ in t.cancel(); Task { try? await client.close() } }
        }
        return (client, lines)
    }
}

/// Claude Code or Codex on the person's computer, streamed into the chat.
@MainActor
enum RemoteRunner {
    static func run(model app: AppModel, chatID: UUID, computerID: UUID, kind: RemoteAgentKind, prompt: String, attachments: [Attachment]) async throws -> String? {
        guard let c = app.state.computers.first(where: { $0.id == computerID }) else { throw SSHError.failed("That computer was removed.") }
        guard let chat = app.chat(chatID) else { return nil }
        var text = prompt
        if !attachments.isEmpty {
            text += "\n\n(The user attached \(attachments.map(\.fileName).joined(separator: ", ")) on their iPhone; Buddy can't send files to the computer yet, so ask them to describe or paste what you need.)"
        }
        let sys = "You are running on the user's computer for Buddy, an assistant app on their iPhone. Your replies are read on a phone: keep them short. Ask before anything outward-facing or destructive."
        let cmd = RemoteAgentCommand.build(kind: kind, prompt: text, directory: chat.remoteDirectory ?? c.defaultDirectory,
                                           sessionID: chat.remoteSessionID, model: chat.model, permission: chat.remotePermission,
                                           systemPrompt: chat.remoteSessionID == nil ? sys : nil)
        app.liveStatus[chatID] = "Starting \(kind.title) on \(c.name)"
        let (_, lines) = try await SSHService.streamLines(cmd, on: c)
        let claude = ClaudeCodeStreamParser()
        let codex = CodexStreamParser()
        var last: String?
        var failed: String?
        for try await line in lines {
            try Task.checkCancellation()
            let events = kind == .claudeCode ? claude.parse(line: line) : codex.parse(line: line)
            for e in events {
                switch e {
                case .session(let s): app.update(chatID) { $0.remoteSessionID = s }
                case .text(let t):
                    last = t
                    app.update(chatID) { $0.append(.assistant(text: t, member: nil)) }
                case .toolUse(let name, let summary):
                    app.liveStatus[chatID] = summary
                    LiveActivities.shared.update(chatID: chatID, step: summary, needsYou: false)
                    app.update(chatID) { $0.append(.tool(name: name, summary: summary, output: "", isError: false)) }
                case .toolResult(let t, let isError):
                    app.update(chatID) { c in
                        if let i = c.items.lastIndex(where: { if case .tool = $0.kind { return true }; return false }),
                           case .tool(let n, let s, _, _) = c.items[i].kind {
                            c.items[i].kind = .tool(name: n, summary: s, output: String(t.prefix(4000)), isError: isError)
                        }
                    }
                case .usage(let five, let week):
                    app.planUsage = (five, week)
                case .finished(let isError, let message, _):
                    if isError { failed = message ?? "\(kind.title) stopped with an error." }
                }
            }
        }
        if let f = failed { throw SSHError.failed(f) }
        return last
    }
}

/// A terminal on one of your computers: a shell with a pseudo-terminal. Output is shown as
/// text with escape sequences removed (full-screen programs don't draw properly).
@MainActor
@Observable
final class TerminalSession {
    let computer: Computer
    var output = ""
    var connected = false
    var error: String?
    @ObservationIgnored private var input: AsyncStream<String>.Continuation?
    @ObservationIgnored private var task: Task<Void, Never>?

    init(computer: Computer) { self.computer = computer }

    func start() {
        guard task == nil else { return }
        let (stream, cont) = AsyncStream<String>.makeStream()
        input = cont
        let c = computer
        task = Task { [weak self] in
            do {
                let (client, _) = try await SSHService.connect(c)
                self?.connected = true
                let req = SSHChannelRequestEvent.PseudoTerminalRequest(wantReply: true, term: "dumb", terminalCharacterWidth: 80, terminalRowHeight: 40,
                                                                       terminalPixelWidth: 0, terminalPixelHeight: 0, terminalModes: SSHTerminalModes([:]))
                try await client.withPTY(req) { inbound, outbound in
                    let writer = Task {
                        for await s in stream { try? await outbound.write(ByteBuffer(string: s)) }
                    }
                    defer { writer.cancel() }
                    for try await chunk in inbound {
                        switch chunk {
                        case .stdout(let b), .stderr(let b):
                            let s = ANSI.strip(String(buffer: b))
                            await MainActor.run { self?.append(s) }
                        }
                    }
                }
                try? await client.close()
            } catch {
                self?.error = error.localizedDescription
            }
            self?.connected = false
        }
    }

    func append(_ s: String) {
        output += s
        if output.count > 200_000 { output = String(output.suffix(150_000)) }
    }

    func send(_ line: String) { input?.yield(line) }
    func sendControl(_ c: Character) {
        guard let a = c.asciiValue else { return }
        input?.yield(String(UnicodeScalar(a & 0x1f)))
    }
    func close() { input?.finish(); task?.cancel(); task = nil }
}

enum ANSI {
    static func strip(_ s: String) -> String {
        var t = s.replacingOccurrences(of: "\u{1B}\\[[0-?]*[ -/]*[@-~]", with: "", options: .regularExpression)
        t = t.replacingOccurrences(of: "\u{1B}\\][^\u{07}\u{1B}]*(\u{07}|\u{1B}\\\\)", with: "", options: .regularExpression)
        t = t.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "")
        return t
    }
}
