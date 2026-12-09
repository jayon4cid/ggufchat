import Foundation
import WebKit
import SwiftUI
import BuddyCore

/// Labels of the elements from the last page read, for deciding a click's risk off the main thread.
final class BrowserElementCache: @unchecked Sendable {
    static let shared = BrowserElementCache()
    private let lock = NSLock()
    private var labels: [Int: String] = [:]
    private var host = ""
    func set(_ l: [Int: String], host: String) { lock.lock(); labels = l; self.host = host; lock.unlock() }
    func label(_ id: Int) -> String { lock.lock(); defer { lock.unlock() }; return labels[id] ?? "" }
    var currentHost: String { lock.lock(); defer { lock.unlock() }; return host }
}

/// Buddy's browser: a web view the agent reads and acts in, which the person can watch and use.
@MainActor
@Observable
final class BrowserController: NSObject, WKNavigationDelegate {
    static let shared = BrowserController()
    let webView: WKWebView
    var url: URL?
    var title = ""
    var isLoading = false
    var activeChat: UUID?
    var lastAction = ""
    @ObservationIgnored private var loadWaiters: [CheckedContinuation<Void, Never>] = []

    override init() {
        let cfg = WKWebViewConfiguration()
        cfg.websiteDataStore = .default()   // sign-ins the person makes stay
        cfg.defaultWebpagePreferences.allowsContentJavaScript = true
        webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 390, height: 844), configuration: cfg)
        super.init()
        webView.navigationDelegate = self
        webView.allowsBackForwardNavigationGestures = true
        webView.customUserAgent = nil
    }

    // MARK: navigation

    func open(_ u: URL) async {
        isLoading = true
        webView.load(URLRequest(url: u))
        await waitForLoad(timeout: 20)
    }

    func waitForLoad(timeout: Double) async {
        await withTaskGroup(of: Void.self) { g in
            g.addTask { @MainActor in await withCheckedContinuation { self.loadWaiters.append($0) } }
            g.addTask { try? await Task.sleep(nanoseconds: UInt64(timeout * 1e9)) }
            await g.next()
            g.cancelAll()
            self.releaseWaiters()
        }
    }

    private func releaseWaiters() { let w = loadWaiters; loadWaiters = []; w.forEach { $0.resume() } }

    nonisolated func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        MainActor.assumeIsolated {
            isLoading = false; url = webView.url; title = webView.title ?? ""
            releaseWaiters()
        }
    }
    nonisolated func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        MainActor.assumeIsolated { isLoading = false; releaseWaiters() }
    }
    nonisolated func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        MainActor.assumeIsolated { isLoading = false; releaseWaiters() }
    }

    func wipeData() async {
        let types = WKWebsiteDataStore.allWebsiteDataTypes()
        await WKWebsiteDataStore.default().removeData(ofTypes: types, modifiedSince: .distantPast)
    }

    // MARK: page access

    static let reader = """
    (function(){
      const max = 14000, maxEls = 350;
      let n = 0; const els = [];
      const sel = 'a[href],button,input,select,textarea,[role=button],[role=link],[role=checkbox],[role=tab],[role=menuitem],[onclick],[contenteditable=true],summary';
      document.querySelectorAll('[data-buddy-id]').forEach(e => e.removeAttribute('data-buddy-id'));
      for (const e of document.querySelectorAll(sel)) {
        const r = e.getBoundingClientRect(); const st = getComputedStyle(e);
        if (r.width < 2 || r.height < 2 || st.visibility === 'hidden' || st.display === 'none') continue;
        if (els.length >= maxEls) break;
        const id = ++n; e.setAttribute('data-buddy-id', id);
        const t = (e.getAttribute('aria-label') || e.innerText || e.value || e.placeholder || e.title || e.getAttribute('alt') || '').trim().replace(/\\s+/g,' ').slice(0,120);
        const type = (e.type || '').toLowerCase(); const ac = (e.getAttribute('autocomplete') || '').toLowerCase();
        const secret = type === 'password' || ac.startsWith('cc-') || ac === 'one-time-code' || /card.?number|cvv|cvc|security.?code/i.test(e.name + ' ' + e.id);
        els.push({id, tag: e.tagName.toLowerCase(), type, label: t, secret, href: e.href ? String(e.href).slice(0,200) : '', disabled: !!e.disabled, inView: r.top < innerHeight && r.bottom > 0});
      }
      let text = (document.body ? document.body.innerText : '').replace(/\\n{3,}/g,'\\n\\n');
      const cut = text.length > max; text = text.slice(0, max);
      return JSON.stringify({title: document.title, url: location.href, text, cut, total: (document.body ? document.body.innerText.length : 0), els,
                             scroll: Math.round(scrollY), height: document.documentElement.scrollHeight, view: innerHeight,
                             leaveWarning: !!window.onbeforeunload});
    })()
    """

    struct Page: Decodable {
        struct El: Decodable { let id: Int; let tag: String; let type: String; let label: String; let secret: Bool; let href: String; let disabled: Bool; let inView: Bool }
        let title: String; let url: String; let text: String; let cut: Bool; let total: Int; let els: [El]
        let scroll: Int; let height: Int; let view: Int; let leaveWarning: Bool
    }

    func read() async throws -> Page {
        let r = try await webView.evaluateJavaScript(Self.reader)
        guard let s = r as? String, let p = try? JSONDecoder().decode(Page.self, from: Data(s.utf8)) else { throw EngineError.missing("The page couldn't be read.") }
        BrowserElementCache.shared.set(Dictionary(p.els.map { ($0.id, $0.label + " " + $0.type) }, uniquingKeysWith: { a, _ in a }),
                                       host: URL(string: p.url)?.host ?? "")
        return p
    }

    func describe(_ p: Page) -> String {
        var s = "\(p.title)\n\(p.url)\nScrolled \(p.scroll) of \(p.height) px (screen \(p.view) px)\n\n\(p.text)"
        if p.cut { s += "\n[page text cut at 14,000 of \(p.total) characters; scroll and read again for more]" }
        s += "\n\nElements (id: kind \"label\"):\n"
        s += p.els.map { e in
            "[\(e.id)] \(e.tag)\(e.type.isEmpty ? "" : "/" + e.type) \"\(e.label)\"\(e.secret ? " {secret: the user types this}" : "")\(e.disabled ? " {disabled}" : "")\(e.inView ? "" : " (off screen)")"
        }.joined(separator: "\n")
        return s
    }

    func signature() async -> String {
        (try? await webView.evaluateJavaScript("location.href + '|' + document.body.innerText.length + '|' + scrollY") as? String) ?? ""
    }

    func js(_ code: String) async throws -> String {
        let r = try await webView.evaluateJavaScript(code)
        return (r as? String) ?? String(describing: r)
    }
}

/// The browser as tools.
enum BrowserTools {
    static func all() -> [any AgentTool] { [open, read, click, type, scroll, back] }

    static func after(_ before: String, _ what: String) async -> ToolOutput {
        try? await Task.sleep(nanoseconds: 700_000_000)
        let b = BrowserController.shared
        await b.waitForLoad(timeout: 3)
        let now = await b.signature()
        let page = (try? await b.read()).map { b.describe($0) } ?? ""
        return ToolOutput((now == before ? "NOTHING CHANGED after \(what).\n\n" : "Done: \(what).\n\n") + page)
    }

    static let open = ClosureTool(
        name: "browser_open", description: "Open a web page in Buddy's browser and read it. The user can watch and take over.",
        schema: Schema.object(["url": Schema.string("https address")], required: ["url"]), group: "Browser", risk: .readOnly,
        target: { "web: " + (URL(string: $0["url"]?.stringValue ?? "")?.host ?? "?") }) { input, ctx in
        guard var s = input["url"]?.stringValue else { return .error("Give an address.") }
        if !s.contains("://") { s = "https://" + s }
        guard let u = URL(string: s), ["http", "https"].contains(u.scheme ?? "") else { return .error("Only web pages open here.") }
        let b = await BrowserController.shared
        await MainActor.run { b.activeChat = ctx.chatID; b.lastAction = "Opening \(u.host ?? "")" }
        await b.open(u)
        let p = try await b.read()
        return ToolOutput(await b.describe(p))
    }

    static let read = ClosureTool(
        name: "browser_read", description: "Read the page that's open in Buddy's browser: its text and the elements you can click or type in, with ids.",
        schema: Schema.object([:]), group: "Browser", risk: .readOnly) { _, _ in
        let b = await BrowserController.shared
        let p = try await b.read()
        return ToolOutput(await b.describe(p))
    }

    static let click = ClosureTool(
        name: "browser_click", description: "Click an element by its id from the last read. Buttons like Send, Post, Buy, Pay or Delete need the user's OK.",
        schema: Schema.object(["id": Schema.integer("Element id")], required: ["id"]), group: "Browser",
        riskFn: { i in SensitiveWords.risk(of: BrowserElementCache.shared.label(i["id"]?.intValue ?? -1)) ?? .local },
        target: { _ in "web: " + BrowserElementCache.shared.currentHost },
        summary: { i in "Click “\(BrowserElementCache.shared.label(i["id"]?.intValue ?? -1).trimmingCharacters(in: .whitespaces))” on \(BrowserElementCache.shared.currentHost)" }) { input, _ in
        guard let id = input["id"]?.intValue else { return .error("Give an id.") }
        let b = await BrowserController.shared
        let before = await b.signature()
        let r = try await b.js("""
        (function(){ const e = document.querySelector('[data-buddy-id="\(id)"]'); if (!e) return 'missing';
          if (e.disabled) return 'disabled'; e.scrollIntoView({block:'center'}); e.click(); return 'ok'; })()
        """)
        if r == "missing" { return .error("No element \(id): read the page again (ids change after each read).") }
        if r == "disabled" { return .error("Element \(id) is disabled: something else must be done first.") }
        return await after(before, "clicked \(id)")
    }

    static let type = ClosureTool(
        name: "browser_type", description: "Type text into a field by its id. Set submit to press Enter afterwards (that needs the user's OK, since it can send a form). Never for passwords, codes or card details.",
        schema: Schema.object(["id": Schema.integer("Field id"), "text": Schema.string("Text"), "submit": Schema.boolean("Press Enter after")], required: ["id", "text"]),
        group: "Browser",
        riskFn: { i in (i["submit"]?.boolValue ?? false) ? .outward : .local },
        target: { _ in "web: " + BrowserElementCache.shared.currentHost },
        summary: { i in "Type “\(i["text"]?.stringValue ?? "")” into “\(BrowserElementCache.shared.label(i["id"]?.intValue ?? -1))”\((i["submit"]?.boolValue ?? false) ? " and press Enter" : "")" }) { input, _ in
        guard let id = input["id"]?.intValue else { return .error("Give an id.") }
        let text = input["text"]?.stringValue ?? ""
        let submit = input["submit"]?.boolValue ?? false
        let b = await BrowserController.shared
        let before = await b.signature()
        let lit = JSONValue.string(text).jsonString
        let r = try await b.js("""
        (function(){ const e = document.querySelector('[data-buddy-id="\(id)"]'); if (!e) return 'missing';
          const type = (e.type||'').toLowerCase(), ac = (e.getAttribute('autocomplete')||'').toLowerCase();
          if (type === 'password' || ac.startsWith('cc-') || ac === 'one-time-code' || /card.?number|cvv|cvc|security.?code/i.test(e.name+' '+e.id)) return 'secret';
          e.focus();
          if (e.isContentEditable) { e.textContent = \(lit); }
          else { const proto = e.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
                 const setter = Object.getOwnPropertyDescriptor(proto, 'value').set; setter.call(e, \(lit)); }
          e.dispatchEvent(new Event('input', {bubbles:true})); e.dispatchEvent(new Event('change', {bubbles:true}));
          if (\(submit ? "true" : "false")) {
            e.dispatchEvent(new KeyboardEvent('keydown', {key:'Enter', code:'Enter', keyCode:13, bubbles:true}));
            if (e.form) { if (e.form.requestSubmit) e.form.requestSubmit(); else e.form.submit(); }
          }
          return 'ok'; })()
        """)
        switch r {
        case "missing": return .error("No element \(id): read the page again.")
        case "secret": return .error("BLOCKED: that's a password, code or card field. Ask the user to type it (ask, then wait).")
        default: return await after(before, "typed into \(id)")
        }
    }

    static let scroll = ClosureTool(
        name: "browser_scroll", description: "Scroll the page down or up by about a screen.",
        schema: Schema.object(["direction": Schema.string("down or up", enumValues: ["down", "up"])], required: ["direction"]), group: "Browser", risk: .readOnly) { input, _ in
        let b = await BrowserController.shared
        let before = await b.signature()
        _ = try await b.js("window.scrollBy(0, \((input["direction"]?.stringValue == "up") ? "-" : "")Math.round(innerHeight*0.85)); 'ok'")
        return await after(before, "scrolled")
    }

    static let back = ClosureTool(
        name: "browser_back", description: "Go back to the previous page.", schema: Schema.object([:]), group: "Browser", risk: .readOnly) { _, _ in
        let b = await BrowserController.shared
        let before = await b.signature()
        let warn = (try? await b.read())?.leaveWarning ?? false
        if warn { return .error("This page warns that leaving loses what's typed. Ask the user before going back.") }
        await MainActor.run { _ = b.webView.goBack() }
        return await after(before, "went back")
    }
}

/// The live page, shown in a chat while an agent uses it, and full screen for the person.
struct BrowserSurface: UIViewRepresentable {
    func makeUIView(context: Context) -> WKWebView { BrowserController.shared.webView }
    func updateUIView(_ v: WKWebView, context: Context) {}
}
