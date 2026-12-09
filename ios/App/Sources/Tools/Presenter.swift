import UIKit
import MessageUI
import EventKit
import EventKitUI

/// Presents Apple's own sheets from inside a running tool and waits for the person.
@MainActor
final class Presenter: NSObject {
    static let shared = Presenter()
    private var finish: ((String) -> Void)?
    private var imageFinish: ((UIImage?) -> Void)?

    var top: UIViewController? {
        let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
        let window = scenes.flatMap(\.windows).first { $0.isKeyWindow } ?? scenes.first?.windows.first
        var vc = window?.rootViewController
        while let p = vc?.presentedViewController { vc = p }
        return vc
    }

    var canPresent: Bool { UIApplication.shared.applicationState == .active && top != nil }

    func present(_ vc: UIViewController) async -> String {
        guard canPresent, let top else { return "Buddy isn't open on screen, so it couldn't show this. It will work when the user opens Buddy." }
        return await withCheckedContinuation { cont in
            finish = { cont.resume(returning: $0) }
            top.present(vc, animated: true)
        }
    }

    private func done(_ s: String, _ vc: UIViewController) {
        vc.dismiss(animated: true)
        let f = finish; finish = nil
        f?(s)
    }

    func composeMessage(to: [String], body: String) async -> String {
        guard MFMessageComposeViewController.canSendText() else { return "This iPhone can't send text messages." }
        let vc = MFMessageComposeViewController()
        vc.recipients = to
        vc.body = body
        vc.messageComposeDelegate = self
        return await present(vc)
    }

    func composeMail(to: [String], subject: String, body: String) async -> String {
        guard MFMailComposeViewController.canSendMail() else { return "Mail isn't set up on this iPhone. Offer to share the text instead." }
        let vc = MFMailComposeViewController()
        vc.setToRecipients(to); vc.setSubject(subject); vc.setMessageBody(body, isHTML: false)
        vc.mailComposeDelegate = self
        return await present(vc)
    }

    func share(_ items: [Any]) async -> String {
        guard canPresent, let top else { return "Buddy isn't open on screen." }
        let vc = UIActivityViewController(activityItems: items, applicationActivities: nil)
        vc.popoverPresentationController?.sourceView = top.view
        return await withCheckedContinuation { cont in
            vc.completionWithItemsHandler = { type, completed, _, _ in
                cont.resume(returning: completed ? "Shared with \(type?.rawValue ?? "an app")." : "The user closed the share sheet.")
            }
            top.present(vc, animated: true)
        }
    }

    func newEvent(store: EKEventStore, title: String, start: Date, end: Date, notes: String?, location: String?) async -> String {
        let ev = EKEvent(eventStore: store)
        ev.title = title; ev.startDate = start; ev.endDate = end; ev.notes = notes; ev.location = location
        ev.calendar = store.defaultCalendarForNewEvents
        let vc = EKEventEditViewController()
        vc.eventStore = store
        vc.event = ev
        vc.editViewDelegate = self
        return await present(vc)
    }

    func takePhoto() async -> UIImage? {
        guard canPresent, let top, UIImagePickerController.isSourceTypeAvailable(.camera) else { return nil }
        let vc = UIImagePickerController()
        vc.sourceType = .camera
        vc.delegate = self
        return await withCheckedContinuation { cont in
            imageFinish = { cont.resume(returning: $0) }
            top.present(vc, animated: true)
        }
    }
}

extension Presenter: MFMessageComposeViewControllerDelegate, MFMailComposeViewControllerDelegate, EKEventEditViewDelegate,
                     UIImagePickerControllerDelegate, UINavigationControllerDelegate {
    nonisolated func messageComposeViewController(_ controller: MFMessageComposeViewController, didFinishWith result: MessageComposeResult) {
        MainActor.assumeIsolated {
            switch result {
            case .sent: done("SENT by the user from the Messages sheet.", controller)
            case .cancelled: done("The user closed the message without sending it.", controller)
            default: done("The message failed to send.", controller)
            }
        }
    }
    nonisolated func mailComposeController(_ controller: MFMailComposeViewController, didFinishWith result: MFMailComposeResult, error: Error?) {
        let msg = error?.localizedDescription
        MainActor.assumeIsolated {
            switch result {
            case .sent: done("SENT by the user from the Mail sheet.", controller)
            case .saved: done("The user saved the email as a draft.", controller)
            case .cancelled: done("The user closed the email without sending it.", controller)
            default: done("The email failed: \(msg ?? "unknown").", controller)
            }
        }
    }
    nonisolated func eventEditViewController(_ controller: EKEventEditViewController, didCompleteWith action: EKEventEditViewAction) {
        MainActor.assumeIsolated {
            done(action == .saved ? "The user saved the event." : "The user closed the event without saving it.", controller)
        }
    }
    nonisolated func imagePickerController(_ picker: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
        let img = info[.originalImage] as? UIImage
        MainActor.assumeIsolated {
            picker.dismiss(animated: true)
            let f = imageFinish; imageFinish = nil; f?(img)
        }
    }
    nonisolated func imagePickerControllerDidCancel(_ picker: UIImagePickerController) {
        MainActor.assumeIsolated {
            picker.dismiss(animated: true)
            let f = imageFinish; imageFinish = nil; f?(nil)
        }
    }
}

extension UIImage {
    /// JPEG scaled so its long side is at most 2048 px (Buddy's limit for pictures).
    func jpegForModel(maxSide: CGFloat = 2048, quality: CGFloat = 0.8) -> Data? {
        let s = max(size.width, size.height)
        guard s > maxSide else { return jpegData(compressionQuality: quality) }
        let scale = maxSide / s
        let newSize = CGSize(width: size.width * scale, height: size.height * scale)
        let r = UIGraphicsImageRenderer(size: newSize)
        return r.image { _ in draw(in: CGRect(origin: .zero, size: newSize)) }.jpegData(compressionQuality: quality)
    }
}
