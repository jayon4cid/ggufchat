import Foundation
import os
import BuddyCore
#if canImport(llama)
import llama
#endif

enum LlamaError: LocalizedError {
    case notBuilt, load(String), decode(Int32), tooHot, template
    var errorDescription: String? {
        switch self {
        case .notBuilt: return "This build of Buddy has no on-device engine (llama.xcframework wasn't added; see ios/README.md)."
        case .load(let m): return m
        case .decode(let c): return "The model stopped with an error (\(c))."
        case .tooHot: return "The iPhone is too hot, so Buddy stopped the model. Try again when it has cooled down."
        case .template: return "This model's chat format couldn't be read."
        }
    }
}

/// One model loaded at a time; it stops after 10 minutes without use, or when the phone gets too hot.
actor LlamaEngine {
    static let shared = LlamaEngine()

    #if canImport(llama)
    private var model: OpaquePointer?
    private var ctx: OpaquePointer?
    private var loadedPath: String?
    private var cachedTokens: [llama_token] = []
    private var nCtx: Int32 = 4096
    #endif
    private var idleTask: Task<Void, Never>?
    private var backendReady = false

    func unload() {
        #if canImport(llama)
        if let c = ctx { llama_free(c) }
        if let m = model { llama_model_free(m) }
        ctx = nil; model = nil; loadedPath = nil; cachedTokens = []
        #endif
    }

    private func scheduleIdleUnload() {
        idleTask?.cancel()
        idleTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 600 * 1_000_000_000)
            guard !Task.isCancelled else { return }
            await self?.unload()
        }
    }

    func generate(path: String, turns: [(role: String, content: String)], maxTokens: Int,
                  onPiece: @Sendable (String) -> Void) async throws {
        #if canImport(llama)
        if ProcessInfo.processInfo.thermalState == .critical { unload(); throw LlamaError.tooHot }
        try load(path)
        guard let model, let ctx else { throw LlamaError.load("The model didn't load.") }
        let vocab = llama_model_get_vocab(model)
        let prompt = try render(turns: turns, model: model)
        var tokens = tokenize(prompt, vocab: vocab, addSpecial: true)
        // Keep the room for the answer: drop the oldest turns' tokens from the front if needed.
        let room = Int(nCtx) - maxTokens - 8
        if tokens.count > room { tokens = Array(tokens.suffix(max(64, room))) }

        // Reuse the part of the KV cache the new prompt shares with the last one.
        var common = 0
        while common < min(tokens.count - 1, cachedTokens.count), tokens[common] == cachedTokens[common] { common += 1 }
        let mem = llama_get_memory(ctx)
        if common == 0 { llama_memory_clear(mem, true) } else { _ = llama_memory_seq_rm(mem, 0, llama_pos(common), -1) }
        cachedTokens = Array(tokens.prefix(common))

        var pending = Array(tokens[common...])
        let batchSize = 256
        while !pending.isEmpty {
            try Task.checkCancellation()
            let chunk = Array(pending.prefix(batchSize))
            pending.removeFirst(chunk.count)
            try decode(chunk, ctx: ctx)
            cachedTokens += chunk
        }

        let sparams = llama_sampler_chain_default_params()
        guard let smpl = llama_sampler_chain_init(sparams) else { throw LlamaError.load("No sampler") }
        defer { llama_sampler_free(smpl) }
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40))
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9, 1))
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.6))
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(UInt32.random(in: 1...UInt32.max)))

        var bytes: [UInt8] = []
        var produced = 0
        while produced < maxTokens {
            try Task.checkCancellation()
            if ProcessInfo.processInfo.thermalState == .critical { unload(); throw LlamaError.tooHot }
            let tok = llama_sampler_sample(smpl, ctx, -1)
            if llama_vocab_is_eog(vocab, tok) { break }
            bytes += piece(tok, vocab: vocab)
            // Emit whole UTF-8 characters only.
            if let s = String(bytes: bytes, encoding: .utf8) { onPiece(s); bytes = [] }
            try decode([tok], ctx: ctx)
            cachedTokens.append(tok)
            produced += 1
            if cachedTokens.count >= Int(nCtx) - 1 { break }
        }
        if !bytes.isEmpty { onPiece(String(decoding: bytes, as: UTF8.self)) }
        scheduleIdleUnload()
        #else
        throw LlamaError.notBuilt
        #endif
    }

    #if canImport(llama)
    private func load(_ path: String) throws {
        if loadedPath == path, model != nil, ctx != nil { return }
        unload()
        // ggufchat's gate: quantization, size and memory, checked before any weights load.
        let md = try GGUFReader.read(path: path)
        let size = (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? NSNumber)?.int64Value ?? 0
        try GGUFPolicy.check(metadata: md, fileBytes: size)
        let avail = Int64(os_proc_available_memory())
        let plan = try GGUFPolicy.planMemory(md, fileBytes: size, wantContext: 4096, availableBytes: avail > 0 ? avail : nil)
        if !backendReady { llama_backend_init(); backendReady = true }
        var mp = llama_model_default_params()
        #if targetEnvironment(simulator)
        mp.n_gpu_layers = 0
        #else
        mp.n_gpu_layers = 99   // Metal
        #endif
        guard let m = llama_model_load_from_file(path, mp) else { throw LlamaError.load("The model file couldn't be loaded.") }
        var cp = llama_context_default_params()
        cp.n_ctx = UInt32(plan.context)
        cp.n_batch = 256
        let threads = Int32(max(1, min(6, ProcessInfo.processInfo.activeProcessorCount - 2)))
        cp.n_threads = threads
        cp.n_threads_batch = threads
        // A quantized V cache needs Flash Attention (on Auto by default); if the context
        // can't be made that way, fall back to the default f16 cache.
        var made: OpaquePointer?
        if plan.kv == .q8_0 {
            var q = cp; q.type_k = GGML_TYPE_Q8_0; q.type_v = GGML_TYPE_Q8_0
            made = llama_init_from_model(m, q)
        }
        if made == nil { made = llama_init_from_model(m, cp) }
        guard let c = made else { llama_model_free(m); throw LlamaError.load("Not enough memory for this model's context.") }
        model = m; ctx = c; loadedPath = path; nCtx = Int32(plan.context); cachedTokens = []
    }

    private func decode(_ toks: [llama_token], ctx: OpaquePointer) throws {
        var t = toks
        let rc = t.withUnsafeMutableBufferPointer { buf in
            llama_decode(ctx, llama_batch_get_one(buf.baseAddress, Int32(buf.count)))
        }
        if rc != 0 { throw LlamaError.decode(rc) }
    }

    private func tokenize(_ text: String, vocab: OpaquePointer?, addSpecial: Bool) -> [llama_token] {
        let utf8 = Array(text.utf8CString)
        let n = Int32(utf8.count) + 16
        var out = [llama_token](repeating: 0, count: Int(n))
        var got = llama_tokenize(vocab, text, Int32(text.utf8.count), &out, n, addSpecial, true)
        if got < 0 {
            out = [llama_token](repeating: 0, count: Int(-got))
            got = llama_tokenize(vocab, text, Int32(text.utf8.count), &out, -got, addSpecial, true)
        }
        return Array(out.prefix(Int(max(0, got))))
    }

    private func piece(_ tok: llama_token, vocab: OpaquePointer?) -> [UInt8] {
        var buf = [CChar](repeating: 0, count: 64)
        var n = llama_token_to_piece(vocab, tok, &buf, Int32(buf.count), 0, false)
        if n < 0 {
            buf = [CChar](repeating: 0, count: Int(-n))
            n = llama_token_to_piece(vocab, tok, &buf, Int32(buf.count), 0, false)
        }
        return buf.prefix(Int(max(0, n))).map { UInt8(bitPattern: $0) }
    }

    /// The model's own chat template (from the GGUF), as llama.cpp applies it.
    private func render(turns: [(role: String, content: String)], model: OpaquePointer) throws -> String {
        let tmpl = llama_model_chat_template(model, nil)
        let cstrs: [(UnsafeMutablePointer<CChar>, UnsafeMutablePointer<CChar>)] = turns.map { (strdup($0.role)!, strdup($0.content)!) }
        defer { for (a, b) in cstrs { free(a); free(b) } }
        var msgs = cstrs.map { llama_chat_message(role: UnsafePointer($0.0), content: UnsafePointer($0.1)) }
        let total = turns.reduce(0) { $0 + $1.content.utf8.count } * 2 + 4096
        var buf = [CChar](repeating: 0, count: total)
        var n = llama_chat_apply_template(tmpl, &msgs, msgs.count, true, &buf, Int32(buf.count))
        if n > buf.count {
            buf = [CChar](repeating: 0, count: Int(n) + 1)
            n = llama_chat_apply_template(tmpl, &msgs, msgs.count, true, &buf, Int32(buf.count))
        }
        if n < 0 {
            // Unknown template: ChatML, which most small instruct models understand.
            return turns.map { "<|im_start|>\($0.role)\n\($0.content)<|im_end|>\n" }.joined() + "<|im_start|>assistant\n"
        }
        return String(decoding: buf.prefix(Int(n)).map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }
    #endif
}
