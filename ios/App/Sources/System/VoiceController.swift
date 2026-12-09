import Foundation
import AVFoundation
import Speech
import BuddyCore

/// Voice: talk to Buddy and hear answers. The iPhone's own speech by default; OpenAI's with your key if chosen.
/// Voice chat mode: after an answer is read, Buddy listens again, and cards can be answered aloud.
@MainActor
@Observable
final class VoiceController: NSObject, AVSpeechSynthesizerDelegate, AVAudioPlayerDelegate {
    static let shared = VoiceController()

    var isListening = false
    var isSpeaking = false
    var transcript = ""
    var error: String?
    /// The chat in voice chat mode, if any.
    var voiceChat: UUID?

    @ObservationIgnored private let synth = AVSpeechSynthesizer()
    @ObservationIgnored private let engine = AVAudioEngine()
    @ObservationIgnored private var request: SFSpeechAudioBufferRecognitionRequest?
    @ObservationIgnored private var task: SFSpeechRecognitionTask?
    @ObservationIgnored private var recorder: AVAudioRecorder?
    @ObservationIgnored private var player: AVAudioPlayer?
    @ObservationIgnored private var silenceTimer: Task<Void, Never>?
    @ObservationIgnored private var onFinal: ((String) -> Void)?

    override init() {
        super.init()
        synth.delegate = self
    }

    private var settings: VoiceSettings { AppModel.shared.state.settings.voice }
    var shouldReadCards: Bool { voiceChat != nil && settings.answerCardsByVoice }

    private var openAIConnection: ServiceConnection? {
        AppModel.shared.state.connections.first { $0.presetID == "openai" && $0.hasKey }
    }

    // MARK: listening

    func startListening(onFinal: @escaping (String) -> Void) async {
        stopSpeaking()
        guard !isListening else { return }
        error = nil
        guard await AVAudioApplication.requestRecordPermission() else { error = "Buddy needs the microphone: Settings → Buddy → Microphone."; return }
        self.onFinal = onFinal
        transcript = ""
        do {
            let s = AVAudioSession.sharedInstance()
            try s.setCategory(.playAndRecord, mode: .measurement, options: [.duckOthers, .defaultToSpeaker, .allowBluetooth])
            try s.setActive(true, options: .notifyOthersOnDeactivation)
            if settings.input == .openAI, openAIConnection != nil { try startRecordingForOpenAI() }
            else { try await startPhoneRecognizer() }
            isListening = true
        } catch {
            self.error = error.localizedDescription
            cleanUpAudio()
        }
    }

    func stopListening(send: Bool = true) {
        guard isListening else { return }
        isListening = false
        silenceTimer?.cancel()
        if let rec = recorder {
            rec.stop(); recorder = nil
            let url = rec.url
            if send { Task { await transcribeWithOpenAI(url) } }
            cleanUpAudio()
            return
        }
        engine.stop(); engine.inputNode.removeTap(onBus: 0)
        request?.endAudio()
        task?.cancel(); task = nil; request = nil
        cleanUpAudio()
        let t = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        if send, !t.isEmpty { onFinal?(t) }
        onFinal = nil
    }

    private func startPhoneRecognizer() async throws {
        let status = await withCheckedContinuation { c in SFSpeechRecognizer.requestAuthorization { c.resume(returning: $0) } }
        guard status == .authorized else { throw EngineError.missing("Buddy needs Speech Recognition: Settings → Buddy.") }
        let locale = settings.languages.first.map(Locale.init(identifier:)) ?? Locale.current
        guard let rec = SFSpeechRecognizer(locale: locale), rec.isAvailable else { throw EngineError.missing("Speech recognition isn't available for \(locale.identifier) right now.") }
        let req = SFSpeechAudioBufferRecognitionRequest()
        req.shouldReportPartialResults = true
        if rec.supportsOnDeviceRecognition { req.requiresOnDeviceRecognition = true }
        request = req
        let input = engine.inputNode
        input.installTap(onBus: 0, bufferSize: 1024, format: input.outputFormat(forBus: 0)) { buf, _ in req.append(buf) }
        engine.prepare()
        try engine.start()
        task = rec.recognitionTask(with: req) { [weak self] result, err in
            let text = result?.bestTranscription.formattedString
            let final = result?.isFinal ?? false
            Task { @MainActor in
                guard let self, self.isListening else { return }
                if let text { self.transcript = text; self.armSilence() }
                if final || err != nil { self.stopListening() }
            }
        }
        armSilence(first: true)
    }

    /// Ends listening after a pause: 1.6 s after words, 8 s if nothing is said.
    private func armSilence(first: Bool = false) {
        silenceTimer?.cancel()
        let wait: UInt64 = first ? 8_000_000_000 : 1_600_000_000
        silenceTimer = Task { [weak self] in
            try? await Task.sleep(nanoseconds: wait)
            guard !Task.isCancelled else { return }
            self?.stopListening()
        }
    }

    private func startRecordingForOpenAI() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("buddy-voice.m4a")
        let rec = try AVAudioRecorder(url: url, settings: [AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 16000, AVNumberOfChannelsKey: 1])
        rec.isMeteringEnabled = true
        rec.record()
        recorder = rec
        // Silence by level: stop after 1.6 s under -45 dB once something was said, or after 60 s.
        silenceTimer = Task { [weak self] in
            var spoke = false, quiet = 0.0, total = 0.0
            while !Task.isCancelled, total < 60 {
                try? await Task.sleep(nanoseconds: 100_000_000); total += 0.1
                guard let self, let r = self.recorder else { return }
                r.updateMeters()
                if r.averagePower(forChannel: 0) > -45 { spoke = true; quiet = 0 } else { quiet += 0.1 }
                if (spoke && quiet > 1.6) || (!spoke && total > 8) { break }
            }
            self?.stopListening()
        }
    }

    private func transcribeWithOpenAI(_ file: URL) async {
        defer { onFinal = nil }
        guard let c = openAIConnection, let key = Engines.shared.key(for: c), let audio = try? Data(contentsOf: file) else { return }
        var req = URLRequest(url: joinURL(c.baseURL, "audio/transcriptions")!)
        req.httpMethod = "POST"
        let boundary = "buddy-\(UUID().uuidString)"
        req.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        var body = Data()
        func field(_ name: String, _ value: String) {
            body.append(Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"\(name)\"\r\n\r\n\(value)\r\n".utf8))
        }
        field("model", "gpt-4o-mini-transcribe")
        if let lang = settings.languages.first?.prefix(2) { field("language", String(lang)) }
        body.append(Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"voice.m4a\"\r\nContent-Type: audio/m4a\r\n\r\n".utf8))
        body.append(audio)
        body.append(Data("\r\n--\(boundary)--\r\n".utf8))
        req.httpBody = body
        do {
            let (d, r) = try await URLSession.shared.data(for: req)
            guard (r as? HTTPURLResponse)?.statusCode == 200, let t = JSONValue.parse(d)?["text"]?.stringValue else {
                error = serviceErrorMessage(d); return
            }
            transcript = t
            let s = t.trimmingCharacters(in: .whitespacesAndNewlines)
            if !s.isEmpty { onFinal?(s) }
        } catch { self.error = error.localizedDescription }
        try? FileManager.default.removeItem(at: file)
    }

    private func cleanUpAudio() {
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    // MARK: speaking

    func speak(_ text: String) {
        let clean = Self.speakable(text)
        guard !clean.isEmpty else { return }
        stopSpeaking()
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
        try? AVAudioSession.sharedInstance().setActive(true)
        isSpeaking = true
        if settings.output == .openAI, let c = openAIConnection {
            Task { await speakWithOpenAI(clean, connection: c) }
        } else {
            let u = AVSpeechUtterance(string: clean)
            if let l = settings.languages.first { u.voice = AVSpeechSynthesisVoice(language: l) }
            synth.speak(u)
        }
    }

    func stopSpeaking() {
        synth.stopSpeaking(at: .immediate)
        player?.stop(); player = nil
        isSpeaking = false
    }

    private func speakWithOpenAI(_ text: String, connection c: ServiceConnection) async {
        guard let key = Engines.shared.key(for: c) else { return }
        let body: JSONValue = ["model": "gpt-4o-mini-tts", "voice": .string(settings.openAIVoice), "input": .string(String(text.prefix(4000))), "response_format": "mp3"]
        var req = URLRequest(url: joinURL(c.baseURL, "audio/speech")!)
        req.httpMethod = "POST"
        req.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = Data(body.jsonString.utf8)
        do {
            let (d, r) = try await URLSession.shared.data(for: req)
            guard (r as? HTTPURLResponse)?.statusCode == 200 else { error = serviceErrorMessage(d); isSpeaking = false; return }
            let p = try AVAudioPlayer(data: d)
            p.delegate = self
            player = p
            p.play()
        } catch { self.error = error.localizedDescription; isSpeaking = false }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        Task { @MainActor in self.finishedSpeaking() }
    }
    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        Task { @MainActor in self.finishedSpeaking() }
    }

    private func finishedSpeaking() {
        isSpeaking = false
        // Voice chat: listen for the next thing to say.
        if let chatID = voiceChat, AppModel.shared.isActive {
            Task { await startListening { AppModel.shared.send(chatID: chatID, text: $0) } }
        }
    }

    /// Markdown to something worth hearing: no code blocks, links or symbols.
    static func speakable(_ s: String) -> String {
        var t = s.replacingOccurrences(of: "```[\\s\\S]*?```", with: " (code shown in the chat) ", options: .regularExpression)
        t = t.replacingOccurrences(of: "\\[([^\\]]+)\\]\\([^)]+\\)", with: "$1", options: .regularExpression)
        t = t.replacingOccurrences(of: "[*_#`>|]", with: "", options: .regularExpression)
        return t.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
