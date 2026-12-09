import Foundation

/// Reads a GGUF file's metadata (header key/values) without loading any weights:
/// the iOS port of ggufchat's quantization gate and memory planner.
public struct GGUFMetadata: Sendable {
    public var version: UInt32
    public var tensorCount: UInt64
    public var values: [String: GGUFValue]

    public func string(_ k: String) -> String? { if case .string(let s)? = values[k] { return s }; return nil }
    public func int(_ k: String) -> Int? {
        switch values[k] {
        case .int(let i)?: return Int(exactly: i)
        case .uint(let u)?: return Int(exactly: u)
        case .float(let f)?: return Int(f)
        case .intArray(let a)?: return a.max().map { Int($0) }   // per-layer arrays: the largest
        default: return nil
        }
    }
    public var architecture: String { string("general.architecture") ?? "" }
    public var fileType: Int? { int("general.file_type") }
    public var chatTemplate: String? { string("tokenizer.chat_template") }
    public var name: String? { string("general.name") }
    public var contextLength: Int? { int(architecture + ".context_length") }
}

public enum GGUFValue: Sendable, Equatable {
    case uint(UInt64), int(Int64), float(Double), bool(Bool), string(String)
    case intArray([Int64])
    case otherArray(count: UInt64)
}

public enum GGUFError: Error, LocalizedError, Equatable {
    case notGGUF, unsupportedVersion(UInt32), truncated, badType(UInt32)
    case tooLarge(sizeGB: Double, limitGB: Double)
    case quantNotAllowed(Int)
    case q8TooLarge(sizeGB: Double, limitGB: Double)
    case notEnoughMemory(needGB: Double, availableGB: Double)

    public var errorDescription: String? {
        switch self {
        case .notGGUF: return "This isn't a GGUF model file."
        case .unsupportedVersion(let v): return "GGUF version \(v) isn't supported."
        case .truncated: return "The model file is cut short (the download may be incomplete)."
        case .badType(let t): return "The model file has an unknown value type (\(t))."
        case .tooLarge(let s, let l): return String(format: "The model file is %.2f GB; the limit is %.1f GB.", s, l)
        case .quantNotAllowed(let f): return "Quantization type \(f) isn't supported: use Q4_K_M (recommended), another 4- or 5-bit quant, IQ4_XS/IQ4_NL, or Q8_0 for small models."
        case .q8TooLarge(let s, let l): return String(format: "Q8_0 is only allowed up to %.1f GB (this file is %.2f GB): use the Q4_K_M version of this model.", l, s)
        case .notEnoughMemory(let n, let a): return String(format: "Not enough free memory: this model needs about %.1f GB but only %.1f GB is available to Buddy. Close other apps or pick a smaller model.", n, a)
        }
    }
}

public enum GGUFReader {
    /// Arrays longer than this are counted, not kept (tokenizer vocabularies).
    static let keepArrayMax: UInt64 = 4096

    public static func read(path: String) throws -> GGUFMetadata {
        guard let fh = FileHandle(forReadingAtPath: path) else { throw GGUFError.notGGUF }
        defer { try? fh.close() }
        var r = BufferedReader(handle: fh)
        guard try r.bytes(4) == Data("GGUF".utf8) else { throw GGUFError.notGGUF }
        let version = try r.u32()
        guard version == 2 || version == 3 else { throw GGUFError.unsupportedVersion(version) }
        let tensors = try r.u64()
        let kvCount = try r.u64()
        var values: [String: GGUFValue] = [:]
        for _ in 0..<kvCount {
            let key = try r.string()
            let type = try r.u32()
            values[key] = try readValue(type: type, reader: &r)
        }
        return GGUFMetadata(version: version, tensorCount: tensors, values: values)
    }

    static func readValue(type: UInt32, reader r: inout BufferedReader) throws -> GGUFValue {
        switch type {
        case 0: return .uint(UInt64(try r.bytes(1)[0]))
        case 1: return .int(Int64(Int8(bitPattern: try r.bytes(1)[0])))
        case 2: return .uint(UInt64(try r.u16()))
        case 3: return .int(Int64(Int16(bitPattern: try r.u16())))
        case 4: return .uint(UInt64(try r.u32()))
        case 5: return .int(Int64(Int32(bitPattern: try r.u32())))
        case 6: return .float(Double(Float(bitPattern: try r.u32())))
        case 7: return .bool(try r.bytes(1)[0] != 0)
        case 8: return .string(try r.string())
        case 9:
            let et = try r.u32()
            let n = try r.u64()
            let intTypes: Set<UInt32> = [0, 1, 2, 3, 4, 5, 10, 11]
            if intTypes.contains(et), n <= keepArrayMax {
                var a: [Int64] = []
                a.reserveCapacity(Int(n))
                for _ in 0..<n {
                    switch try readValue(type: et, reader: &r) {
                    case .uint(let u): a.append(Int64(clamping: u))
                    case .int(let i): a.append(i)
                    default: break
                    }
                }
                return .intArray(a)
            }
            try skipArray(type: et, count: n, reader: &r)
            return .otherArray(count: n)
        case 10: return .uint(try r.u64())
        case 11: return .int(Int64(bitPattern: try r.u64()))
        case 12: return .float(Double(bitPattern: try r.u64()))
        default: throw GGUFError.badType(type)
        }
    }

    static func skipArray(type: UInt32, count: UInt64, reader r: inout BufferedReader) throws {
        let fixed: [UInt32: UInt64] = [0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8]
        if let size = fixed[type] { try r.skip(size * count); return }
        if type == 8 { for _ in 0..<count { try r.skip(try r.u64()) }; return }
        if type == 9 { for _ in 0..<count { let et = try r.u32(); try skipArray(type: et, count: try r.u64(), reader: &r) }; return }
        throw GGUFError.badType(type)
    }
}

/// Sequential little-endian reader over a file, in 1 MB chunks.
struct BufferedReader {
    let handle: FileHandle
    var buffer = Data()
    var pos = 0
    init(handle: FileHandle) { self.handle = handle }

    mutating func fill(_ n: Int) throws {
        while buffer.count - pos < n {
            let chunk = handle.readData(ofLength: max(1 << 20, n))
            if chunk.isEmpty { throw GGUFError.truncated }
            buffer = buffer.subdata(in: pos..<buffer.count) + chunk
            pos = 0
        }
    }
    mutating func bytes(_ n: Int) throws -> Data {
        try fill(n)
        let d = buffer.subdata(in: pos..<(pos + n)); pos += n
        return d
    }
    mutating func skip(_ n: UInt64) throws {
        var left = n
        let have = UInt64(buffer.count - pos)
        if left <= have { pos += Int(left); return }
        left -= have
        buffer = Data(); pos = 0
        let cur = handle.offsetInFile
        handle.seek(toFileOffset: cur + left)
        if handle.offsetInFile != cur + left { throw GGUFError.truncated }
    }
    mutating func u16() throws -> UInt16 { let d = try bytes(2); return UInt16(d[d.startIndex]) | UInt16(d[d.startIndex + 1]) << 8 }
    mutating func u32() throws -> UInt32 { let d = try bytes(4); return d.reversed().reduce(0) { $0 << 8 | UInt32($1) } }
    mutating func u64() throws -> UInt64 { let d = try bytes(8); return d.reversed().reduce(0) { $0 << 8 | UInt64($1) } }
    mutating func string() throws -> String {
        let n = try u64()
        guard n < 64 << 20 else { throw GGUFError.truncated }
        return String(decoding: try bytes(Int(n)), as: UTF8.self)
    }
}

/// ggufchat's rules: which quantizations load, how large, and what fits in memory.
public enum GGUFPolicy {
    /// llama.cpp file types (general.file_type): 4-bit up to Q5_K_M, the 4-bit importance quants, and Q8_0 for small models only.
    public static let allowedFileTypes: [Int: String] = [2: "Q4_0", 3: "Q4_1", 14: "Q4_K_S", 15: "Q4_K_M",
                                                       8: "Q5_0", 9: "Q5_1", 16: "Q5_K_S", 17: "Q5_K_M",
                                                       25: "IQ4_NL", 30: "IQ4_XS", 7: "Q8_0"]
    public static let maxGB = 5.0
    public static let q8MaxGB = 4.5
    /// Share of the memory iOS lets Buddy use, and a reserve for compute buffers and the app.
    public static let ramShare = 0.85
    public static let reserveGB = 0.5
    static let gib = 1024.0 * 1024.0 * 1024.0

    /// Checks a file before any weights load. Returns the quantization's name.
    @discardableResult
    public static func check(metadata md: GGUFMetadata, fileBytes: Int64) throws -> String {
        let gb = Double(fileBytes) / gib
        if gb > maxGB { throw GGUFError.tooLarge(sizeGB: gb, limitGB: maxGB) }
        guard let ft = md.fileType else { return "unknown quant" }   // absent in some older exports: allowed
        guard let name = allowedFileTypes[ft] else { throw GGUFError.quantNotAllowed(ft) }
        if ft == 7, gb > q8MaxGB { throw GGUFError.q8TooLarge(sizeGB: gb, limitGB: q8MaxGB) }
        return name
    }

    public enum KVType: String, Sendable { case f16, q8_0 }

    /// KV-cache bytes per context token, from the model metadata.
    public static func kvBytesPerToken(_ md: GGUFMetadata, kv: KVType) -> Int {
        let a = md.architecture
        let layers = md.int(a + ".block_count") ?? 0
        let heads = max(1, md.int(a + ".attention.head_count") ?? 1)
        let kvHeads = md.int(a + ".attention.head_count_kv") ?? heads
        let emb = md.int(a + ".embedding_length") ?? 0
        let kLen = md.int(a + ".attention.key_length") ?? emb / heads
        let vLen = md.int(a + ".attention.value_length") ?? kLen
        let perElem = kv == .f16 ? 2.0 : 34.0 / 32.0
        return Int(Double(layers * kvHeads * (kLen + vLen)) * perElem)
    }

    /// Picks a context size and KV type that fit, preferring f16 down to 2048 tokens, then 8-bit KV, then smaller.
    public static func planMemory(_ md: GGUFMetadata, fileBytes: Int64, wantContext: Int = 4096,
                                  availableBytes: Int64?) throws -> (context: Int, kv: KVType, reduced: Bool) {
        let train = md.contextLength ?? wantContext
        let want = min(wantContext, max(512, train))
        guard let avail = availableBytes else { return (want, .f16, false) }
        let budget = Double(avail) * ramShare - Double(fileBytes) - reserveGB * gib
        var cands: [(Int, KVType)] = []
        for kv in [KVType.f16, .q8_0] {
            let floor = kv == .f16 ? 2048 : 1024
            var c = want
            while true {
                cands.append((c, kv))
                if c <= floor { break }
                c = max(floor, c / 2)
            }
        }
        for (c, kv) in cands where Double(c * kvBytesPerToken(md, kv: kv)) <= budget {
            return (c, kv, !(c == want && kv == .f16))
        }
        let need = Double(fileBytes) + reserveGB * gib + Double(1024 * kvBytesPerToken(md, kv: .q8_0))
        throw GGUFError.notEnoughMemory(needGB: need / ramShare / gib, availableGB: Double(avail) / gib)
    }
}

/// The models offered under Add a connection → This phone. Sizes and SHA-256 are
/// Hugging Face's own (checked December 2026); each download is checked against them.
public enum LocalModelCatalog {
    public struct Entry: Hashable, Sendable {
        public var name: String, repo: String, file: String, size: Int64, sha256: String, license: String, notes: String
        public var url: String { "https://huggingface.co/\(repo)/resolve/main/\(file)" }
        public func makeModel() -> LocalModel {
            var m = LocalModel(name: name, fileName: file, url: url, sizeBytes: size, license: license, notes: notes)
            m.sha256 = sha256
            return m
        }
    }

    public static let entries: [Entry] = [
        .init(name: "Gemma 4 E2B", repo: "unsloth/gemma-4-E2B-it-GGUF", file: "gemma-4-E2B-it-Q4_K_M.gguf", size: 3_106_738_272,
              sha256: "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8", license: "Apache-2.0", notes: "Good default for phone tasks."),
        .init(name: "Gemma 4 E4B", repo: "unsloth/gemma-4-E4B-it-GGUF", file: "gemma-4-E4B-it-Q4_K_M.gguf", size: 4_977_171_584,
              sha256: "85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87", license: "Apache-2.0", notes: "Needs an iPhone with 8 GB or more."),
        .init(name: "Qwen3.5 2B", repo: "unsloth/Qwen3.5-2B-GGUF", file: "Qwen3.5-2B-Q4_K_M.gguf", size: 1_280_835_840,
              sha256: "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223", license: "Apache-2.0", notes: "Quick; simple requests."),
        .init(name: "Qwen3.5 4B", repo: "unsloth/Qwen3.5-4B-GGUF", file: "Qwen3.5-4B-Q4_K_M.gguf", size: 2_740_937_888,
              sha256: "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4", license: "Apache-2.0", notes: "Better at tool use."),
        .init(name: "Qwen2.5 0.5B Instruct", repo: "Qwen/Qwen2.5-0.5B-Instruct-GGUF", file: "qwen2.5-0.5b-instruct-q4_k_m.gguf", size: 491_400_032,
              sha256: "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db", license: "Apache-2.0", notes: "Fastest usable chat model (ggufchat's pick)."),
        .init(name: "Qwen2.5 1.5B Instruct", repo: "Qwen/Qwen2.5-1.5B-Instruct-GGUF", file: "qwen2.5-1.5b-instruct-q4_k_m.gguf", size: 1_117_320_736,
              sha256: "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e", license: "Apache-2.0", notes: "Good quality/speed balance."),
        .init(name: "Qwen3 1.7B", repo: "unsloth/Qwen3-1.7B-GGUF", file: "Qwen3-1.7B-Q4_K_M.gguf", size: 1_107_409_472,
              sha256: "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897", license: "Apache-2.0", notes: "Thinking off by default."),
        .init(name: "Gemma 3 1B", repo: "ggml-org/gemma-3-1b-it-GGUF", file: "gemma-3-1b-it-Q4_K_M.gguf", size: 806_058_240,
              sha256: "8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135", license: "Gemma Terms of Use", notes: ""),
        .init(name: "Llama 3.2 3B Instruct", repo: "bartowski/Llama-3.2-3B-Instruct-GGUF", file: "Llama-3.2-3B-Instruct-Q4_K_M.gguf", size: 2_019_377_696,
              sha256: "6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff", license: "Llama 3.2 Community License", notes: "Best quality that fits comfortably."),
    ]

    /// Buddy marks a model whose download is more than half of the phone's memory: it may not start.
    public static func mayNotStart(sizeBytes: Int64, physicalMemory: UInt64) -> Bool {
        Double(sizeBytes) > Double(physicalMemory) / 2
    }
}
