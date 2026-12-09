import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// The network seam: real requests go through URLSession, tests use a fake.
public protocol HTTPTransport: Sendable {
    func data(for request: URLRequest) async throws -> (Data, HTTPURLResponse)
    /// The response body as text lines, as they arrive (for server-sent events).
    func lines(for request: URLRequest) async throws -> (HTTPURLResponse, AsyncThrowingStream<String, Error>)
}

public struct URLSessionTransport: HTTPTransport {
    public let session: URLSession
    public init(session: URLSession = .shared) { self.session = session }

    public func data(for request: URLRequest) async throws -> (Data, HTTPURLResponse) {
        let (d, r) = try await session.data(for: request)
        guard let h = r as? HTTPURLResponse else { throw LLMError.badResponse("not HTTP") }
        return (d, h)
    }

    public func lines(for request: URLRequest) async throws -> (HTTPURLResponse, AsyncThrowingStream<String, Error>) {
        #if canImport(Darwin)
        let (bytes, r) = try await session.bytes(for: request)
        guard let h = r as? HTTPURLResponse else { throw LLMError.badResponse("not HTTP") }
        if !(200..<300).contains(h.statusCode) {
            var body = Data()
            for try await b in bytes { body.append(b); if body.count > 65_536 { break } }
            throw LLMError.http(status: h.statusCode, message: serviceErrorMessage(body))
        }
        let stream = AsyncThrowingStream<String, Error> { cont in
            let t = Task {
                do {
                    // bytes.lines drops empty lines, which SSE uses as event ends; SSEParser
                    // copes with that because every `data:` line is complete JSON here.
                    for try await line in bytes.lines { cont.yield(line) }
                    cont.finish()
                } catch { cont.finish(throwing: error) }
            }
            cont.onTermination = { _ in t.cancel() }
        }
        return (h, stream)
        #else
        // Linux Foundation has no streaming bytes API: read the whole body, then split.
        let (d, h) = try await data(for: request)
        if !(200..<300).contains(h.statusCode) {
            throw LLMError.http(status: h.statusCode, message: serviceErrorMessage(d))
        }
        let text = String(decoding: d, as: UTF8.self)
        return (h, AsyncThrowingStream { cont in
            for l in text.split(separator: "\n", omittingEmptySubsequences: false) { cont.yield(String(l)) }
            cont.finish()
        })
        #endif
    }
}

/// Server-sent events from a stream of lines. Yields (event name, data) pairs.
public struct SSEParser {
    private var event: String?
    private var dataLines: [String] = []
    public init() {}

    /// Feed one line; returns a finished event when the line completes one.
    public mutating func feed(_ rawLine: String) -> (event: String?, data: String)? {
        let line = rawLine.hasSuffix("\r") ? String(rawLine.dropLast()) : rawLine
        if line.isEmpty { return flush() }
        if line.hasPrefix(":") { return nil }
        let (field, value): (Substring, Substring)
        if let i = line.firstIndex(of: ":") {
            field = line[..<i]
            var v = line[line.index(after: i)...]
            if v.first == " " { v = v.dropFirst() }
            value = v
        } else { field = Substring(line); value = "" }
        switch field {
        case "event":
            // A new event name while data is pending means the blank line was lost.
            let pending = dataLines.isEmpty ? nil : flush()
            event = String(value)
            return pending
        case "data":
            dataLines.append(String(value))
            // Without blank lines (see URLSessionTransport) a complete JSON data line is an event.
            if let joined = dataLines.first, dataLines.count == 1, Self.looksComplete(joined) { return flush() }
            return nil
        default:
            return nil
        }
    }

    public mutating func flush() -> (event: String?, data: String)? {
        defer { event = nil; dataLines = [] }
        guard !dataLines.isEmpty else { return nil }
        return (event, dataLines.joined(separator: "\n"))
    }

    static func looksComplete(_ s: String) -> Bool {
        if s == "[DONE]" { return true }
        guard let f = s.first, let l = s.last else { return false }
        return (f == "{" && l == "}" && JSONValue.parse(s) != nil) || (f == "[" && l == "]" && JSONValue.parse(s) != nil)
    }
}

extension URLRequest {
    static func json(_ url: URL, body: JSONValue, headers: [String: String] = [:], timeout: TimeInterval = 600) -> URLRequest {
        var r = URLRequest(url: url, timeoutInterval: timeout)
        r.httpMethod = "POST"
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        for (k, v) in headers { r.setValue(v, forHTTPHeaderField: k) }
        r.httpBody = body.jsonData
        return r
    }
}

/// Joins a base URL and a path without doubling or dropping slashes.
public func joinURL(_ base: String, _ path: String) -> URL? {
    var b = base.trimmingCharacters(in: .whitespacesAndNewlines)
    while b.hasSuffix("/") { b.removeLast() }
    var p = path
    while p.hasPrefix("/") { p.removeFirst() }
    return URL(string: b + "/" + p)
}
