import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
@testable import BuddyCore

/// Answers requests from a script; records what was sent.
final class FakeTransport: HTTPTransport, @unchecked Sendable {
    struct Reply { var status = 200; var headers: [String: String] = [:]; var body: String }
    var replies: [Reply]
    var sent: [URLRequest] = []
    let lock = NSLock()
    init(_ replies: [Reply]) { self.replies = replies }

    func next(_ r: URLRequest) -> Reply {
        lock.lock(); defer { lock.unlock() }
        sent.append(r)
        return replies.isEmpty ? Reply(status: 500, body: "{\"error\":{\"message\":\"no more replies\"}}") : replies.removeFirst()
    }
    func data(for request: URLRequest) async throws -> (Data, HTTPURLResponse) {
        let rep = next(request)
        return (Data(rep.body.utf8), HTTPURLResponse(url: request.url!, statusCode: rep.status, httpVersion: nil, headerFields: rep.headers)!)
    }
    func lines(for request: URLRequest) async throws -> (HTTPURLResponse, AsyncThrowingStream<String, Error>) {
        let rep = next(request)
        let h = HTTPURLResponse(url: request.url!, statusCode: rep.status, httpVersion: nil, headerFields: rep.headers)!
        if rep.status >= 300 { throw LLMError.http(status: rep.status, message: serviceErrorMessage(Data(rep.body.utf8))) }
        return (h, AsyncThrowingStream { c in
            for l in rep.body.components(separatedBy: "\n") { c.yield(l) }
            c.finish()
        })
    }
    func body(_ i: Int) -> JSONValue? { lock.lock(); defer { lock.unlock() }; return sent[i].httpBody.flatMap { JSONValue.parse($0) } }
}

/// A provider that plays back scripted turns.
final class ScriptedProvider: LLMProvider, @unchecked Sendable {
    var turns: [[LLMStreamEvent]]
    var requests: [LLMRequest] = []
    let lock = NSLock()
    var delay: UInt64 = 0
    init(_ turns: [[LLMStreamEvent]]) { self.turns = turns }
    func stream(_ request: LLMRequest) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        lock.lock()
        requests.append(request)
        let t = turns.isEmpty ? [.textDelta("(done)"), .stop(reason: "end_turn")] : turns.removeFirst()
        let d = delay
        lock.unlock()
        return AsyncThrowingStream { c in
            Task {
                if d > 0 { try? await Task.sleep(nanoseconds: d) }
                for e in t { c.yield(e) }
                c.finish()
            }
        }
    }
}

/// Answers cards from a script and records them.
final class ScriptedGate: ApprovalGate, @unchecked Sendable {
    var answers: [ApprovalAnswer]
    var asked: [ApprovalRequest] = []
    var questions: [QuestionRequest] = []
    let lock = NSLock()
    init(_ answers: [ApprovalAnswer] = []) { self.answers = answers }
    func approve(_ request: ApprovalRequest) async -> ApprovalAnswer {
        lock.withLock {
            asked.append(request)
            return answers.isEmpty ? .denied : answers.removeFirst()
        }
    }
    func ask(_ question: QuestionRequest) async -> String? {
        lock.withLock {
            questions.append(question)
            return question.options.first
        }
    }
}

/// Collects AgentEvents.
actor EventLog {
    var events: [AgentEvent] = []
    func add(_ e: AgentEvent) { events.append(e) }
}

func sseAnthropic(_ events: [(String, String)]) -> String {
    events.map { "event: \($0.0)\ndata: \($0.1)\n" }.joined(separator: "\n")
}
