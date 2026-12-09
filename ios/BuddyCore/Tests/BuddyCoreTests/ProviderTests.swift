import XCTest
@testable import BuddyCore

final class ProviderTests: XCTestCase {
    func testJSONValueKeepsIntegers() {
        let v: JSONValue = ["n": 3, "f": 1.5, "s": "x", "a": [true, nil]]
        XCTAssertEqual(v.jsonString, "{\"a\":[true,null],\"f\":1.5,\"n\":3,\"s\":\"x\"}")
        XCTAssertEqual(JSONValue.parse(v.jsonString), v)
    }

    func testSSEWithAndWithoutBlankLines() {
        var p = SSEParser()
        XCTAssertNil(p.feed("event: ping"))
        let a = p.feed("data: {\"a\":1}")
        XCTAssertEqual(a?.event, "ping"); XCTAssertEqual(a?.data, "{\"a\":1}")
        XCTAssertNil(p.feed(""))
        // Multi-line data waits for the blank line.
        XCTAssertNil(p.feed("data: {\"b\":"))
        XCTAssertNil(p.feed("data: 2}"))
        XCTAssertEqual(p.feed("")?.data, "{\"b\":\n2}")
        XCTAssertEqual(p.feed("data: [DONE]")?.data, "[DONE]")
    }

    func testAnthropicStreamTextAndTool() async throws {
        let body = sseAnthropic([
            ("message_start", #"{"type":"message_start","message":{"usage":{"input_tokens":12}}}"#),
            ("content_block_start", #"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#),
            ("content_block_delta", #"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Checking"}}"#),
            ("content_block_stop", #"{"type":"content_block_stop","index":0}"#),
            ("content_block_start", #"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"device_info","input":{}}}"#),
            ("content_block_delta", #"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"what\":"}}"#),
            ("content_block_delta", #"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"battery\"}"}}"#),
            ("content_block_stop", #"{"type":"content_block_stop","index":1}"#),
            ("message_delta", #"{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":20}}"#),
            ("message_stop", #"{"type":"message_stop"}"#),
        ])
        let t = FakeTransport([.init(body: body)])
        let p = AnthropicProvider(apiKey: "k", transport: t)
        var events: [LLMStreamEvent] = []
        for try await e in p.stream(LLMRequest(model: "m", system: "sys", messages: [.user("hi")], tools: [ToolSpec(name: "device_info", description: "d", inputSchema: Schema.object([:]))])) { events.append(e) }
        XCTAssertEqual(events, [.textDelta("Checking"), .toolCall(id: "toolu_1", name: "device_info", input: ["what": "battery"]),
                                .usage(input: 12, output: 20), .stop(reason: "tool_use")])
        XCTAssertEqual(t.sent[0].url?.absoluteString, "https://api.anthropic.com/v1/messages")
        XCTAssertEqual(t.sent[0].value(forHTTPHeaderField: "x-api-key"), "k")
        XCTAssertEqual(t.body(0)?["system"], "sys")
        XCTAssertEqual(t.body(0)?["tools"]?[0]?["input_schema"]?["type"], "object")
    }

    func testAnthropicEncodesToolResults() {
        let m = LLMMessage(role: .user, blocks: [.toolResult(toolUseID: "t1", text: "ok", images: [LLMImage(mediaType: "image/png", base64: "AAA")], isError: false)])
        let j = AnthropicProvider.encode(m)
        XCTAssertEqual(j["content"]?[0]?["type"], "tool_result")
        XCTAssertEqual(j["content"]?[0]?["tool_use_id"], "t1")
        XCTAssertEqual(j["content"]?[0]?["content"]?[1]?["source"]?["media_type"], "image/png")
    }

    func testAnthropicHTTPErrorSurfacesMessage() async {
        let t = FakeTransport([.init(status: 401, body: #"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#)])
        let p = AnthropicProvider(apiKey: "bad", transport: t)
        do {
            for try await _ in p.stream(LLMRequest(model: "m", system: "", messages: [.user("hi")])) {}
            XCTFail("should throw")
        } catch {
            XCTAssertEqual(error as? LLMError, .http(status: 401, message: "invalid x-api-key"))
        }
    }

    func testOpenAIStreamAccumulatesToolCallsAndThink() async throws {
        let chunks = [
            #"{"choices":[{"delta":{"content":"<think>plan"}}]}"#,
            #"{"choices":[{"delta":{"content":"ning</think>Sure. "}}]}"#,
            #"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","function":{"name":"set_alarm","arguments":"{\"ti"}}]}}]}"#,
            #"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"me\":\"07:00\"}"}}]}}]}"#,
            #"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
            #"{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":7}}"#,
            "[DONE]",
        ].map { "data: \($0)\n" }.joined(separator: "\n")
        let t = FakeTransport([.init(body: chunks)])
        let p = OpenAIChatProvider(baseURL: "https://api.openai.com/v1", apiKey: "k", transport: t)
        var events: [LLMStreamEvent] = []
        for try await e in p.stream(LLMRequest(model: "gpt", system: "s", messages: [.user("wake me")])) { events.append(e) }
        XCTAssertEqual(events, [.thinkingDelta("plan"), .thinkingDelta("ning"), .textDelta("Sure. "),
                                .toolCall(id: "call_a", name: "set_alarm", input: ["time": "07:00"]),
                                .usage(input: 5, output: 7), .stop(reason: "tool_use")])
        XCTAssertEqual(t.sent[0].url?.absoluteString, "https://api.openai.com/v1/chat/completions")
        XCTAssertNotNil(t.body(0)?["max_completion_tokens"])
        XCTAssertEqual(t.body(0)?["messages"]?[0]?["role"], "system")
    }

    func testOpenAIEncodesToolTurns() {
        let a = OpenAIChatProvider.encode(LLMMessage(role: .assistant, blocks: [.text("Let me look."), .toolUse(id: "c1", name: "web_fetch", input: ["url": "https://x"])]))
        XCTAssertEqual(a[0]["tool_calls"]?[0]?["function"]?["arguments"], "{\"url\":\"https://x\"}")
        let u = OpenAIChatProvider.encode(LLMMessage(role: .user, blocks: [.toolResult(toolUseID: "c1", text: "page", images: [LLMImage(mediaType: "image/jpeg", base64: "B")], isError: false)]))
        XCTAssertEqual(u.count, 2)
        XCTAssertEqual(u[0]["role"], "tool")
        XCTAssertEqual(u[1]["content"]?[1]?["image_url"]?["url"], "data:image/jpeg;base64,B")
        // A compatible server gets max_tokens.
        let p = OpenAIChatProvider(baseURL: "http://192.168.1.10:11434/v1", apiKey: nil)
        XCTAssertNotNil(p.body(for: LLMRequest(model: "m", system: "", messages: [.user("x")]), stream: true)["max_tokens"])
    }

    func testListModels() async throws {
        let t = FakeTransport([.init(body: #"{"data":[{"id":"a","context_length":8192},{"id":"b"}]}"#),
                               .init(body: #"{"data":[{"id":"claude-x"}]}"#)])
        let o = try await OpenAIChatProvider(baseURL: "https://openrouter.ai/api/v1", apiKey: "k", transport: t).listModels()
        XCTAssertEqual(o.map(\.id), ["a", "b"]); XCTAssertEqual(o[0].contextLength, 8192)
        XCTAssertEqual(t.sent[0].value(forHTTPHeaderField: "Authorization"), "Bearer k")
        let a = try await AnthropicProvider(apiKey: "k", transport: t).listModels()
        XCTAssertEqual(a, ["claude-x"])
    }

    func testJoinURL() {
        XCTAssertEqual(joinURL("https://a/v1/", "/models")?.absoluteString, "https://a/v1/models")
        XCTAssertEqual(joinURL("https://a", "v1/messages")?.absoluteString, "https://a/v1/messages")
    }
}
