// gigaamx.app: тонкая оболочка. Запускает встроенный Python-сервер и показывает его страницу в WKWebView.
// Сборка: scripts/build_app.sh (swiftc, один файл, без SwiftPM).

import AppKit
import UniformTypeIdentifiers
import WebKit

// MARK: - Журнал

/// Пишет в ~/Library/Logs/gigaamx/server.log. Тот же файл получает stderr сервера.
final class ServerLog: @unchecked Sendable {
    let url: URL
    private let lock = NSLock()
    private var handle: FileHandle?

    init() {
        let dir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/gigaamx", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        url = dir.appendingPathComponent("server.log")
        let previous = dir.appendingPathComponent("server.log.1")
        if FileManager.default.fileExists(atPath: url.path) {
            try? FileManager.default.removeItem(at: previous)
            try? FileManager.default.moveItem(at: url, to: previous)
        }
        let fd = open(url.path, O_WRONLY | O_CREAT | O_TRUNC | O_APPEND, 0o644)
        if fd >= 0 { handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true) }
    }

    /// Дескриптор для stderr дочернего процесса.
    var fileHandle: FileHandle? { handle }

    func write(_ message: String) {
        lock.lock()
        defer { lock.unlock() }
        let stamp = ISO8601DateFormatter().string(from: Date())
        handle?.write(Data("[launcher \(stamp)] \(message)\n".utf8))
    }
}

/// Режет поток stdout на строки; вызывается из фонового потока.
final class LineSplitter: @unchecked Sendable {
    private let lock = NSLock()
    private var buffer = Data()

    func feed(_ data: Data) -> [String] {
        lock.lock()
        defer { lock.unlock() }
        buffer.append(data)
        var lines: [String] = []
        while let index = buffer.firstIndex(of: 0x0A) {
            let lineData = buffer.subdata(in: buffer.startIndex..<index)
            buffer.removeSubrange(buffer.startIndex...index)
            lines.append(String(decoding: lineData, as: UTF8.self))
        }
        return lines
    }
}

// MARK: - WKWebView с приёмом файлов из Finder

final class DropWebView: WKWebView {
    var onFileDrop: (([String]) -> Void)?

    private func fileURLs(_ info: any NSDraggingInfo) -> [URL] {
        let objects = info.draggingPasteboard.readObjects(
            forClasses: [NSURL.self],
            options: [.urlReadingFileURLsOnly: true]
        )
        return (objects as? [URL]) ?? []
    }

    override func performDragOperation(_ sender: any NSDraggingInfo) -> Bool {
        let urls = fileURLs(sender)
        if !urls.isEmpty {
            onFileDrop?(urls.map(\.path))
            return true
        }
        return super.performDragOperation(sender)
    }
}

// MARK: - Приложение

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandler {
    private let log = ServerLog()
    private var window: NSWindow!
    private var webView: DropWebView!
    private var process: Process?
    private var serverPID: pid_t = 0
    private var serverURL: URL?
    private var pageLoaded = false
    private var terminating = false
    private var pendingPaths: [String] = []
    private var startupTimeout: DispatchWorkItem?

    // MARK: Запуск

    func applicationDidFinishLaunching(_ notification: Notification) {
        buildMenus()
        buildWindow()
        showStartingPage()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        startServer()
    }

    private func buildWindow() {
        let config = WKWebViewConfiguration()
        config.mediaTypesRequiringUserActionForPlayback = []
        let script = WKUserScript(
            source: "window.gigaamxNative = true;",
            injectionTime: .atDocumentStart,
            forMainFrameOnly: false
        )
        config.userContentController.addUserScript(script)
        config.userContentController.add(self, name: "gigaamx")

        webView = DropWebView(frame: .zero, configuration: config)
        webView.navigationDelegate = self
        webView.uiDelegate = self
        webView.onFileDrop = { [weak self] paths in
            self?.openPaths(paths)
            self?.webView.evaluateJavaScript("window.gigaamxDragEnd && window.gigaamxDragEnd()", completionHandler: nil)
        }
        if ProcessInfo.processInfo.environment["GIGAAMX_DEBUG"] == "1" {
            webView.isInspectable = true
        }

        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1200, height: 780),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "gigaamx"
        window.minSize = NSSize(width: 900, height: 600)
        window.isReleasedWhenClosed = false
        window.contentView = webView
        if !window.setFrameUsingName("gigaamxMainWindow") {
            window.center()
        }
        window.setFrameAutosaveName("gigaamxMainWindow")
    }

    private func buildMenus() {
        let main = NSMenu()
        NSApp.mainMenu = main

        func addSubmenu(_ title: String) -> NSMenu {
            let item = NSMenuItem()
            main.addItem(item)
            let menu = NSMenu(title: title)
            item.submenu = menu
            return menu
        }

        let appMenu = addSubmenu("gigaamx")
        appMenu.addItem(withTitle: "О программе gigaamx", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Скрыть gigaamx", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        let hideOthers = appMenu.addItem(withTitle: "Скрыть остальные", action: #selector(NSApplication.hideOtherApplications(_:)), keyEquivalent: "h")
        hideOthers.keyEquivalentModifierMask = [.command, .option]
        appMenu.addItem(withTitle: "Показать все", action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Выйти из gigaamx", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")

        let edit = addSubmenu("Правка")
        edit.addItem(withTitle: "Отменить", action: Selector(("undo:")), keyEquivalent: "z")
        let redo = edit.addItem(withTitle: "Повторить", action: Selector(("redo:")), keyEquivalent: "z")
        redo.keyEquivalentModifierMask = [.command, .shift]
        edit.addItem(.separator())
        edit.addItem(withTitle: "Вырезать", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Копировать", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Вставить", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Выбрать всё", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")

        let view = addSubmenu("Вид")
        let reload = view.addItem(withTitle: "Обновить", action: #selector(reloadPage(_:)), keyEquivalent: "r")
        reload.target = self

        let windowMenu = addSubmenu("Окно")
        windowMenu.addItem(withTitle: "Свернуть", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windowMenu.addItem(withTitle: "Масштаб", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        NSApp.windowsMenu = windowMenu
    }

    @objc private func reloadPage(_ sender: Any?) {
        if let url = serverURL, webView.url?.host == url.host {
            webView.reload()
        }
    }

    // MARK: Сервер

    private func startServer() {
        let env = ProcessInfo.processInfo.environment
        let resources = Bundle.main.resourcePath ?? "."
        let python = env["GIGAAMX_PYTHON"] ?? resources + "/python/bin/python3.12"
        log.write("запуск сервера: \(python)")

        guard FileManager.default.isExecutableFile(atPath: python) else {
            log.write("не найден интерпретатор: \(python)")
            showError("Не найден встроенный Python: \(python)")
            return
        }

        var environment = env
        let path = environment["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin"
        environment["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + path
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PYTHONNOUSERSITE"] = "1"
        environment["PYTHONUNBUFFERED"] = "1"
        if environment["LANG"] == nil { environment["LANG"] = "en_US.UTF-8" }
        for key in ["PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"] { environment.removeValue(forKey: key) }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: python)
        proc.arguments = ["-m", "gigaamx.server", "--parent-pid", String(getpid()), "--no-open"]
        proc.environment = environment
        proc.currentDirectoryURL = FileManager.default.homeDirectoryForCurrentUser
        proc.standardInput = FileHandle.nullDevice

        let stdout = Pipe()
        proc.standardOutput = stdout
        proc.standardError = log.fileHandle ?? FileHandle.nullDevice

        let splitter = LineSplitter()
        stdout.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            if data.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            let lines = splitter.feed(data)
            guard !lines.isEmpty else { return }
            DispatchQueue.main.async {
                for line in lines { self?.handleStdout(line) }
            }
        }

        proc.terminationHandler = { [weak self] finished in
            let status = finished.terminationStatus
            let reason = finished.terminationReason
            DispatchQueue.main.async { self?.serverExited(status: status, reason: reason) }
        }

        do {
            try proc.run()
        } catch {
            log.write("не удалось запустить процесс: \(error.localizedDescription)")
            showError("Не удалось запустить сервер: \(error.localizedDescription)")
            return
        }
        process = proc
        serverPID = proc.processIdentifier
        log.write("сервер запущен, pid \(serverPID)")

        let timeout = DispatchWorkItem { [weak self] in
            MainActor.assumeIsolated { self?.startupTimedOut() }
        }
        startupTimeout = timeout
        DispatchQueue.main.asyncAfter(deadline: .now() + 180, execute: timeout)
    }

    private func handleStdout(_ line: String) {
        let prefix = "GIGAAMX_URL="
        guard line.hasPrefix(prefix), serverURL == nil else { return }
        let value = String(line.dropFirst(prefix.count)).trimmingCharacters(in: .whitespaces)
        guard let url = URL(string: value) else { return }
        log.write("GIGAAMX_URL=\(value)")
        startupTimeout?.cancel()
        serverURL = url
        webView.load(URLRequest(url: url))
    }

    private func serverExited(status: Int32, reason: Process.TerminationReason) {
        log.write("сервер завершился: код \(status), причина \(reason == .exit ? "exit" : "signal")")
        process = nil
        guard !terminating else { return }
        startupTimeout?.cancel()
        let message = serverURL == nil
            ? "Сервер завершился, не успев запуститься (код \(status))."
            : "Сервер перестал отвечать (код \(status))."
        showError(message)
    }

    private func startupTimedOut() {
        guard serverURL == nil, !terminating else { return }
        log.write("сервер не ответил за 180 с")
        killServerGroup(graceful: false)
        showError("Сервер не запустился за 180 секунд.")
    }

    /// Гасит группу процессов сервера (python + ffmpeg).
    private func killServerGroup(graceful: Bool) {
        let pid = serverPID
        guard pid > 0 else { return }
        if graceful {
            kill(-pid, SIGTERM)
            kill(pid, SIGTERM)
            let deadline = Date().addingTimeInterval(2)
            while Date() < deadline {
                if kill(-pid, 0) != 0 && kill(pid, 0) != 0 { break }
                usleep(50_000)
            }
        }
        kill(-pid, SIGKILL)
        kill(pid, SIGKILL)
    }

    func applicationWillTerminate(_ notification: Notification) {
        terminating = true
        log.write("выход, останавливаем сервер")
        killServerGroup(graceful: true)
    }

    // MARK: Страницы

    private func showStartingPage() {
        let html = """
        <!doctype html><html lang="ru"><head><meta charset="utf-8">
        <meta name="color-scheme" content="light dark">
        <style>
        html,body{height:100%;margin:0}
        body{display:flex;align-items:center;justify-content:center;
          font:15px -apple-system,BlinkMacSystemFont,sans-serif;
          background:#fff;color:#1d1d1f}
        @media (prefers-color-scheme:dark){body{background:#1e1e1e;color:#f5f5f7}}
        </style></head><body>Запускаем gigaamx…</body></html>
        """
        webView.loadHTMLString(html, baseURL: nil)
    }

    private func showError(_ message: String) {
        let path = log.url.path
        let html = """
        <!doctype html><html lang="ru"><head><meta charset="utf-8">
        <meta name="color-scheme" content="light dark">
        <style>
        html,body{height:100%;margin:0}
        body{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;
          font:15px -apple-system,BlinkMacSystemFont,sans-serif;text-align:center;padding:0 40px;
          background:#fff;color:#1d1d1f}
        p{margin:0}.path{font:12px ui-monospace,Menlo,monospace;opacity:.6;word-break:break-all}
        button{margin-top:10px;font:inherit;padding:6px 16px;border-radius:8px;border:1px solid #8884;
          background:#8881;color:inherit;cursor:pointer}
        @media (prefers-color-scheme:dark){body{background:#1e1e1e;color:#f5f5f7}}
        </style></head><body>
        <p><b>gigaamx не запустился</b></p>
        <p>\(Self.escape(message))</p>
        <p class="path">\(Self.escape(path))</p>
        <button onclick="window.webkit.messageHandlers.gigaamx.postMessage({type:'showLog'})">Открыть журнал</button>
        </body></html>
        """
        webView.loadHTMLString(html, baseURL: nil)
    }

    private static func escape(_ text: String) -> String {
        text.replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
    }

    // MARK: Файлы

    private func openPaths(_ paths: [String]) {
        pendingPaths.append(contentsOf: paths)
        flushPending()
    }

    private func flushPending() {
        guard pageLoaded, !pendingPaths.isEmpty else { return }
        let paths = pendingPaths
        pendingPaths = []
        guard let data = try? JSONSerialization.data(withJSONObject: paths),
              let json = String(data: data, encoding: .utf8) else { return }
        webView.evaluateJavaScript("window.gigaamxOpenPaths && window.gigaamxOpenPaths(\(json))", completionHandler: nil)
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        let paths = urls.filter(\.isFileURL).map(\.path)
        guard !paths.isEmpty else { return }
        openPaths(paths)
        showWindow()
    }

    private func pickFiles() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [.audio, .movie, .audiovisualContent]
        panel.beginSheetModal(for: window) { [weak self] response in
            guard response == .OK else { return }
            let paths = panel.urls.map(\.path)
            MainActor.assumeIsolated { self?.openPaths(paths) }
        }
    }

    // MARK: Окно

    private func showWindow() {
        // application(_:open:) может прийти раньше applicationDidFinishLaunching
        guard window != nil else { return }
        if window.isMiniaturized { window.deminiaturize(nil) }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showWindow()
        return true
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    // MARK: JS -> Swift

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? [String: Any], let type = body["type"] as? String else { return }
        switch type {
        case "pick": pickFiles()
        case "showLog": NSWorkspace.shared.open(log.url)
        default: log.write("неизвестное сообщение из страницы: \(type)")
        }
    }

    // MARK: Навигация

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping @MainActor (WKNavigationActionPolicy) -> Void
    ) {
        guard let url = navigationAction.request.url else { return decisionHandler(.cancel) }
        let scheme = url.scheme?.lowercased() ?? ""
        switch scheme {
        case "about", "blob", "data":
            decisionHandler(.allow)
        case "http", "https":
            if url.host == "127.0.0.1" {
                decisionHandler(.allow)
            } else {
                NSWorkspace.shared.open(url)
                decisionHandler(.cancel)
            }
        case "mailto", "tel":
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
        default:
            decisionHandler(.cancel)
        }
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        if webView.url?.host == "127.0.0.1" {
            pageLoaded = true
            flushPending()
        }
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: any Error) {
        log.write("ошибка навигации: \(error.localizedDescription)")
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: any Error) {
        if (error as NSError).code == NSURLErrorCancelled { return }
        log.write("ошибка загрузки: \(error.localizedDescription)")
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        log.write("процесс веб-контента завершился, перезагружаем")
        if serverURL != nil { webView.reload() }
    }

    func webView(
        _ webView: WKWebView,
        createWebViewWith configuration: WKWebViewConfiguration,
        for navigationAction: WKNavigationAction,
        windowFeatures: WKWindowFeatures
    ) -> WKWebView? {
        if let url = navigationAction.request.url, ["http", "https"].contains(url.scheme?.lowercased() ?? "") {
            NSWorkspace.shared.open(url)
        }
        return nil
    }
}

// MARK: - Точка входа

MainActor.assumeIsolated {
    let application = NSApplication.shared
    let delegate = AppDelegate()
    application.delegate = delegate
    application.setActivationPolicy(.regular)
    application.run()
}
