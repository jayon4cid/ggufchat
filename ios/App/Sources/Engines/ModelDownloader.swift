import Foundation
import CryptoKit
import BuddyCore

/// Downloads on-device models from Hugging Face, checks the SHA-256 and the GGUF rules before use.
@MainActor
@Observable
final class ModelDownloader: NSObject, URLSessionDownloadDelegate {
    static let shared = ModelDownloader()
    var progress: [UUID: Double] = [:]
    var status: [UUID: String] = [:]
    @ObservationIgnored private var tasks: [Int: UUID] = [:]
    @ObservationIgnored private lazy var session = URLSession(configuration: .default, delegate: self, delegateQueue: nil)

    func download(_ m: LocalModel) {
        guard progress[m.id] == nil, let url = URL(string: m.url) else { return }
        let free = (try? URL.documentsDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]).volumeAvailableCapacityForImportantUsage) ?? 0
        if free > 0, free < m.sizeBytes + 500_000_000 { status[m.id] = "Not enough free space (needs \(ByteCountFormatter.string(fromByteCount: m.sizeBytes, countStyle: .file)) plus room to spare)."; return }
        let t = session.downloadTask(with: url)
        tasks[t.taskIdentifier] = m.id
        progress[m.id] = 0
        status[m.id] = "Downloading"
        t.resume()
    }

    func cancel(_ id: UUID) {
        session.getAllTasks { all in
            Task { @MainActor in
                for t in all where self.tasks[t.taskIdentifier] == id { t.cancel() }
                self.progress[id] = nil; self.status[id] = "Cancelled"
            }
        }
    }

    nonisolated func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData _: Int64, totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        let id = downloadTask.taskIdentifier
        Task { @MainActor in
            guard let m = self.tasks[id] else { return }
            if totalBytesExpectedToWrite > 0 { self.progress[m] = Double(totalBytesWritten) / Double(totalBytesExpectedToWrite) }
        }
    }

    nonisolated func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        // The file is deleted when this returns: move it first.
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".gguf")
        try? FileManager.default.moveItem(at: location, to: tmp)
        let id = downloadTask.taskIdentifier
        Task { @MainActor in await self.finish(taskID: id, file: tmp) }
    }

    nonisolated func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let error else { return }
        let id = task.taskIdentifier
        Task { @MainActor in
            guard let m = self.tasks.removeValue(forKey: id) else { return }
            self.progress[m] = nil
            self.status[m] = (error as NSError).code == NSURLErrorCancelled ? "Cancelled" : "Download failed: \(error.localizedDescription)"
        }
    }

    private func finish(taskID: Int, file: URL) async {
        guard let id = tasks.removeValue(forKey: taskID), let m = AppModel.shared.state.localModels.first(where: { $0.id == id }) else { return }
        status[id] = "Checking"
        let expected = m.sha256
        let result: String? = await Task.detached(priority: .utility) { () -> String? in
            if let expected, Self.sha256(of: file) != expected.lowercased() { return "The file's checksum doesn't match: not used." }
            do {
                let md = try GGUFReader.read(path: file.path)
                let size = Int64((try? FileManager.default.attributesOfItem(atPath: file.path)[.size] as? NSNumber)?.int64Value ?? 0)
                _ = try GGUFPolicy.check(metadata: md, fileBytes: size)
                return nil
            } catch { return error.localizedDescription }
        }.value
        progress[id] = nil
        if let result {
            try? FileManager.default.removeItem(at: file)
            status[id] = result
            return
        }
        let dest = AppModel.shared.store.modelURL(m)
        try? FileManager.default.removeItem(at: dest)
        do {
            try FileManager.default.moveItem(at: file, to: dest)
            var u = dest; var rv = URLResourceValues(); rv.isExcludedFromBackup = true; try? u.setResourceValues(rv)
            if let i = AppModel.shared.state.localModels.firstIndex(where: { $0.id == id }) {
                AppModel.shared.state.localModels[i].downloaded = true
                AppModel.shared.saveState()
            }
            status[id] = "Ready"
        } catch { status[id] = error.localizedDescription }
    }

    nonisolated static func sha256(of url: URL) -> String {
        guard let h = try? FileHandle(forReadingFrom: url) else { return "" }
        defer { try? h.close() }
        var hasher = SHA256()
        while let chunk = try? h.read(upToCount: 8 << 20), !chunk.isEmpty { hasher.update(data: chunk) }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// A .gguf the person picked in Files: copied in after the same checks.
    func importFile(_ url: URL) async -> String {
        let ok = url.startAccessingSecurityScopedResource()
        defer { if ok { url.stopAccessingSecurityScopedResource() } }
        let name = url.lastPathComponent
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".gguf")
        do { try FileManager.default.copyItem(at: url, to: tmp) } catch { return error.localizedDescription }
        let size = Int64((try? FileManager.default.attributesOfItem(atPath: tmp.path)[.size] as? NSNumber)?.int64Value ?? 0)
        let check: String? = await Task.detached { () -> String? in
            do { _ = try GGUFPolicy.check(metadata: try GGUFReader.read(path: tmp.path), fileBytes: size); return nil } catch { return error.localizedDescription }
        }.value
        if let check { try? FileManager.default.removeItem(at: tmp); return check }
        var m = LocalModel(name: (name as NSString).deletingPathExtension, fileName: name, url: "", sizeBytes: size, license: "Check the model's license")
        let dest = AppModel.shared.store.modelURL(m)
        try? FileManager.default.removeItem(at: dest)
        do { try FileManager.default.moveItem(at: tmp, to: dest) } catch { return error.localizedDescription }
        m.downloaded = true
        AppModel.shared.state.localModels.append(m); AppModel.shared.saveState()
        return "Added \(m.name)."
    }
}
