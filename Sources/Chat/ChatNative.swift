// ToshLLM - run LLMs locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

import SwiftUI
import AppKit
import PDFKit
import Vision
import UniformTypeIdentifiers
import AVFoundation

@MainActor
final class LiveStream: ObservableObject {
    @Published var visibleText = ""
    @Published var displayedReasoning = ""
    @Published var reasoningTail = ""
    @Published var hasReasoning = false
    @Published var reasoningExpanded = false
    @Published var speed: Double?
    /// Prompt-processing progress 0…1 before the first token; nil otherwise.
    @Published var prefillProgress: Double?
    /// What the server's agent says it is doing, such as reading a page, until the answer starts.
    @Published var agentStatus: String?
    private(set) var startedAt = Date()
    private(set) var statusSince = Date()

    private var latestReasoning = ""
    private var lastReasoningPublish = Date.distantPast
    private let reasoningPublishInterval: TimeInterval = 0.5
    private var lastTailPublish = Date.distantPast
    private let tailPublishInterval: TimeInterval = 0.3

    func reset() {
        visibleText = ""
        displayedReasoning = ""
        reasoningTail = ""
        hasReasoning = false
        reasoningExpanded = false
        latestReasoning = ""
        lastReasoningPublish = .distantPast
        lastTailPublish = .distantPast
        speed = nil
        prefillProgress = nil
        agentStatus = nil
        startedAt = Date()
        statusSince = startedAt
    }

    func setStatus(_ text: String) {
        guard text != agentStatus else { return }
        agentStatus = text
        statusSince = Date()
    }

    var snapshot: StreamSnapshot {
        StreamSnapshot(visible: visibleText, reasoning: displayedReasoning, reasoningTail: reasoningTail)
    }

    func setPrefillProgress(_ p: Double?) {
        if prefillProgress != p { prefillProgress = p }
    }

    func update(reasoning: String, visible: String, speed: Double?, now: Date = Date()) {
        latestReasoning = reasoning
        if hasReasoning != !reasoning.isEmpty { hasReasoning = !reasoning.isEmpty }
        if reasoningExpanded,
           now.timeIntervalSince(lastReasoningPublish) >= reasoningPublishInterval,
           displayedReasoning != reasoning {
            displayedReasoning = reasoning
            lastReasoningPublish = now
        }
        // One-line live tail so collapsed "Thinking…" visibly progresses (cheap).
        if !reasoningExpanded, visible.isEmpty, !reasoning.isEmpty,
           now.timeIntervalSince(lastTailPublish) >= tailPublishInterval {
            let tail = Self.tailSnippet(reasoning)
            if reasoningTail != tail { reasoningTail = tail }
            lastTailPublish = now
        }
        if visibleText != visible { visibleText = visible }
        if let speed { self.speed = speed }
    }

    /// Tail of the reasoning as one flowing line, capped to recent chars at a
    /// word boundary, so the peek scrolls continuously instead of jumping lines.
    private static func tailSnippet(_ s: String, limit: Int = 200) -> String {
        // Only the recent tail can appear: flattening a multi-thousand-char
        // reasoning block every tick is work the limit throws away anyway.
        // utf8.count, not count: this asks roughly how big the string is, and
        // `count` walks grapheme clusters over the whole (still growing) block
        // every time the tail is republished.
        let window = s.utf8.count > 4000 ? String(s.suffix(4000)) : s
        let flat = window.split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
            .joined(separator: "  ")
        if flat.count <= limit { return flat }
        var cut = String(flat.suffix(limit))
        if let space = cut.firstIndex(of: " ") { cut = String(cut[cut.index(after: space)...]) }
        return "… " + cut
    }

    func setReasoningExpanded(_ expanded: Bool, now: Date = Date()) {
        reasoningExpanded = expanded
        displayedReasoning = expanded ? latestReasoning : ""
        lastReasoningPublish = expanded ? now : .distantPast
    }
}

final class StreamBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var reasoning = ""
    private var visible = ""
    private var speed: Double?
    private var progress: Double?
    private var dirty = false
    private var done = false
    // Kept by the network side, so a main thread busy laying out the answer never reads as a hung engine.
    private var liveness = StreamLiveness()

    func write(reasoning: String, visible: String, speed: Double?) {
        lock.lock()
        self.reasoning = reasoning
        self.visible = visible
        if let speed { self.speed = speed }
        dirty = true
        liveness.note(text: !reasoning.isEmpty || !visible.isEmpty)
        lock.unlock()
    }

    func writeProgress(_ p: Double?) {
        lock.lock()
        progress = p
        dirty = true
        liveness.note(text: !reasoning.isEmpty || !visible.isEmpty)
        lock.unlock()
    }

    /// Something that shows the engine at work without changing the text, like the agent's keep-alives.
    func note(now: Date = Date()) {
        lock.lock(); liveness.note(text: false, now: now); lock.unlock()
    }

    func finish() {
        lock.lock(); done = true; dirty = true; lock.unlock()
    }

    /// An ended stream never stalls, whatever is still pending on the main thread.
    func stalled(now: Date = Date()) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return !done && liveness.stalled(now: now)
    }

    func stallReport(now: Date = Date()) -> String {
        lock.lock(); defer { lock.unlock() }
        return liveness.report(now: now)
    }

    /// The latest snapshot if it changed since the last take (or the stream
    /// ended); nil when there is nothing new to render.
    func take() -> (reasoning: String, visible: String, speed: Double?, progress: Double?, done: Bool)? {
        lock.lock(); defer { lock.unlock() }
        guard dirty else { return nil }
        dirty = false
        return (reasoning, visible, speed, progress, done)
    }
}

private struct AgentRunContext {
    let port: Int
    let temperature: Double
    let maxTokens: Int
    let system: String
    var thinking: Bool
    let sampling: ChatSamplingSettings
    let modalities: ModelModalities?
    var remainingTurns: Int
    var tools: [BuiltinToolInfo]
    var workingDirectory: String?
    var mathGuard = MathTurnGuard()
    /// Sent after the history on the next round only; never saved.
    var instruction: String? = nil
    /// A last round without tools that may only state validated results.
    var finalizing = false
    /// The answer was already sent back once for stating values no tool returned.
    var regrounded = false
    /// The user asked for a computed result: the answer has to rest on a math tool.
    var mathRequired = false
}

/// One debounced write of the chat history.
///
/// A `DispatchWorkItem` cannot be flushed once cancelled: `perform()` is a no-op
/// on a cancelled item, and the quit path used to cancel before performing, so
/// the last exchange was silently dropped. `run()` here is idempotent instead:
/// the queued copy and the quit-path flush can both call it, and a write
/// superseded by a newer `save()` is cancelled without disarming the newer one.
private final class ChatSaveJob: @unchecked Sendable {
    private enum State { case pending, running, done, cancelled }

    private let lock = NSLock()
    private var state: State = .pending
    private let body: () -> Void

    init(body: @escaping () -> Void) {
        self.body = body
    }

    func cancel() {
        lock.lock()
        if case .pending = state { state = .cancelled }
        lock.unlock()
    }

    func run() {
        lock.lock()
        guard case .pending = state else {
            lock.unlock()
            return
        }
        state = .running
        lock.unlock()

        body()

        lock.lock()
        state = .done
        lock.unlock()
    }
}

@MainActor
final class ChatStore: ObservableObject {
    /// Room for the medium reasoning budget and an answer after it.
    nonisolated static let defaultMaxTokens = 8_192

    /// Minimum visible-answer reserve preserved when clamping a reasoning budget inside `maxTokens`.
    nonisolated static let reasoningAnswerReserve = 768

    /// Empty-response recovery prompt sent on a single no-tools, no-thinking finalization pass.
    nonisolated static let emptyResponseFinalizationNote =
        "Provide the final answer directly based on the conversation and any prior tool results, without further internal reasoning or tool calls."

    nonisolated static func reasoningBudget(for effort: String) -> Int? {
        switch effort {
        case "minimal": 128
        case "low": 512
        case "medium": 2_048
        case "high": 8_192
        default: nil
        }
    }

    /// How long to wait between UI publishes, from the length of the answer so far.
    ///
    /// The producer decides when to hand a snapshot over and the consumer decides
    /// how long to wait before redrawing with it; both used to carry their own
    /// copy of these thresholds in different units, so tuning one silently left
    /// the other behind and the two ends of the pipe disagreed.
    nonisolated static func publishInterval(characters: Int) -> TimeInterval {
        characters > 12_000 ? 0.6 : characters > 6_000 ? 0.35 : characters > 2_500 ? 0.18 : 0.08
    }

    /// Window the live tokens-per-second reading is measured over.
    nonisolated static let speedWindowSeconds: TimeInterval = 3

    /// Caps a finite reasoning budget so `maxTokens` keeps room for a visible answer.
    nonisolated static func clampedReasoningBudget(
        for effort: String,
        maxTokens: Int,
        reserve: Int = reasoningAnswerReserve
    ) -> Int? {
        guard let budget = reasoningBudget(for: effort) else { return nil }
        guard maxTokens > 0 else { return budget }
        let effectiveReserve = maxTokens > reserve ? reserve : max(1, maxTokens / 2)
        return min(budget, max(0, maxTokens - effectiveReserve))
    }

    /// Returns true when an empty visible response warrants one no-tools, no-thinking finalization retry.
    nonisolated static func shouldAutoFinalizeEmptyResponse(
        wasServerAgentTurn: Bool = false,
        wasCancelled: Bool,
        didReportError: Bool,
        shouldDeliverQueued: Bool,
        hasVisibleAnswer: Bool,
        hasToolCalls: Bool,
        hasClosing: Bool,
        alreadyFinalizing: Bool,
        hadReasoning: Bool,
        inAgentLoop: Bool,
        finishReason: String?
    ) -> Bool {
        guard !wasServerAgentTurn else { return false }
        guard !wasCancelled, !didReportError, !shouldDeliverQueued else { return false }
        guard !hasVisibleAnswer, !hasToolCalls, !hasClosing, !alreadyFinalizing else { return false }
        return hadReasoning || inAgentLoop || finishReason == "stop" || finishReason == "length"
    }

    private static var configuredAgentTurnLimit: Int {
        max(1, UserDefaults.standard.object(forKey: SettingsKeys.chatAgenticMaxTurns) as? Int ?? 10)
    }

    @Published var conversations: [Conversation] = [] {
        didSet { stopReadingIfGone() }
    }
    @Published var projects: [ChatProject] = []
    @Published var currentID: UUID? {
        didSet { stopReadingIfGone() }
    }
    @Published var generating = false {
        didSet { keepAwake = KeepAwake.update(keepAwake, active: generating, reason: "Writing an answer") }
    }
    private var keepAwake: KeepAwake?
    @Published var mapLoading: Set<UUID> = []
    @Published var mapFailed: Set<UUID> = []
    /// Conversation currently streaming, so its live bubble only shows there.
    @Published var generatingConvID: UUID?
    @Published var compacting = false
    @Published var lastError: String?
    @Published var pendingToolPermission: PendingToolPermission?
    @Published var pendingAgentContinuation: PendingAgentContinuation?
    /// How the last user message was read.
    private(set) var lastMathIntent: MathIntent?
    /// Whether the last turn ran in the engine's agent rather than in this chat's own loop.
    private(set) var lastTurnUsedServerAgent = false
    @Published var queuedMessage: QueuedChatMessage?
    let live = LiveStream()
    static let streamingSession: URLSession = {
        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest  = 600   // idle between bytes (covers a slow first token)
        cfg.timeoutIntervalForResource = 3600
        cfg.waitsForConnectivity = true
        NetworkManager.applyProxy(to: cfg)
        return URLSession(configuration: cfg)
    }()
    /// Context consumed by the current conversation's last exchange; drives the
    /// usage bar. Stored per chat, so switching conversations follows the value.
    var contextUsed: Int? { current?.contextUsed }

    func setContextUsed(_ value: Int?, for id: UUID) {
        guard let i = conversations.firstIndex(where: { $0.id == id }) else { return }
        conversations[i].contextUsed = value
        conversations[i].contextUsedAt = value == nil ? nil : conversations[i].messages.count
    }

    /// The context the conversation takes: the server's count of its last exchange while no message came after it,
    /// else an estimate from its text, attachments and images, said to be one.
    var contextReading: (tokens: Int, estimated: Bool)? {
        guard let i = currentIndex else { return nil }
        return Self.contextReading(conversations[i], toolTokens: toolTokens)
    }

    nonisolated static func contextReading(_ c: Conversation, toolTokens: Int) -> (tokens: Int, estimated: Bool) {
        if let used = current(c) { return (used, false) }
        // a count from before the newest messages still holds everything they follow: only those are estimated, so
        // the meter does not drop to the text estimate while a turn is being answered
        if let used = c.contextUsed, used > 0, let at = c.contextUsedAt, at < c.messages.count {
            return (used + c.messages[at...].reduce(0) { $0 + $1.estimatedTokens }, true)
        }
        return (contextEstimate(c) + toolTokens, true)
    }

    /// The server's count while no message came after it; a count of nothing is no count, as a conversation never
    /// takes no tokens.
    nonisolated private static func current(_ c: Conversation) -> Int? {
        guard let used = c.contextUsed, used > 0, c.contextUsedAt == c.messages.count else { return nil }
        return used
    }

    /// What the next request sends, as the app can estimate it: the summary and what it kept, and the messages
    /// after it that are not archived.
    nonisolated static func contextEstimate(_ c: Conversation) -> Int {
        let skipped = ChatMemoryService.archivedIndices(c.archived)
        let start = min(c.summarizedCount ?? 0, c.messages.count)
        let messages = c.messages.indices.filter { $0 >= start && !skipped.contains($0) }
            .reduce(0) { $0 + c.messages[$1].estimatedTokens }
        let summary = ((c.summary ?? "").count + (c.kept ?? []).reduce(0) { $0 + $1.count }) / 4
        return messages + summary
    }

    /// The fill that decides when to summarize: the server's count while it is current, else the estimate, so a turn
    /// that reported nothing, such as an agent's answer by rules, never reads as an empty context.
    nonisolated static func contextForDecisions(_ c: Conversation, toolTokens: Int = 0) -> Int {
        current(c) ?? contextEstimate(c) + toolTokens
    }

    /// Tokens as the context meter shows them: tenths under ten thousand, so a small conversation is not "0k".
    nonisolated static func kiloTokens(_ tokens: Int) -> String {
        tokens < 10_000 ? String(format: "%.1fk", Double(tokens) / 1000) : "\(tokens / 1000)k"
    }

    /// Set when the engine refuses the server agent, until the engine starts again.
    static var serverAgentMissing = false
    /// The message holding the calls of the server agent's current pass, per conversation.
    private var agentPassMessage: [UUID: (pass: Int, messageID: UUID)] = [:]

    /// The model an answer came from, shown beside it: the router's choice, or the file the engine loaded.
    static func replyModel() -> String? {
        ServerSettings.activeRouterModel() ?? ServerManager.shared.active.loadedModelName
    }

    /// A progress event of the server agent: the calls it ran show as cards, ahead of the answer.
    func agentEvent(_ event: [String: Any], conversation id: UUID) {
        switch event["type"] as? String {
        case "intent":
            lastMathIntent = (event["intent"] as? String).flatMap(MathIntent.init(rawValue:))
        case "progress":
            if let label = event["label"] as? String, !label.isEmpty { live.setStatus(String(label.prefix(120))) }
        case "pass":
            if event["state"] as? String == "start", let n = event["n"] as? Int {
                live.setStatus(Localizer().t("El modelo está pensando (pasada %@)", "The model is thinking (pass %@)", String(n)))
            }
        case "tool_call":
            guard let call = event["call"] as? [String: Any],
                  let i = conversations.firstIndex(where: { $0.id == id }),
                  let placeholder = conversations[i].messages.indices.last,
                  conversations[i].messages[placeholder].role == "assistant" else { return }
            let pass = event["pass"] as? Int ?? 0
            let arguments: String = {
                if let text = call["arguments"] as? String { return text }
                guard let value = call["arguments"], JSONSerialization.isValidJSONObject(value),
                      let data = try? JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .withoutEscapingSlashes])
                else { return "{}" }
                return String(decoding: data, as: UTF8.self)
            }()
            let result = call["result"] as? String ?? ""
            let serverID = call["id"] as? String ?? UUID().uuidString
            let now = Date()
            // an agent that only reports the call's status still shows its successful calls as such
            let accepted = call["state"] as? String == "accepted" || call["status"] as? String == "accepted"
            let completed = accepted || (call["state"] as? String).map { $0 == "completed" } ?? (call["status"] as? String == "ok")
            let summary = (call["summary"] as? String).map { String($0.prefix(400)) }
            var toolCall = ChatToolCall(serverID: serverID, name: call["tool"] as? String ?? "", arguments: arguments,
                                        result: result, state: completed ? .completed : .failed,
                                        startedAt: now, finishedAt: now, summary: summary?.isEmpty == false ? summary : nil)
            toolCall.accepted = accepted ? true : nil
            let reply = ChatMessage(role: "tool", content: ToolResultLimit.apply(result), toolCallID: serverID)
            if let current = agentPassMessage[id], current.pass == pass,
               let j = conversations[i].messages.firstIndex(where: { $0.id == current.messageID }) {
                conversations[i].messages[j].toolCalls = (conversations[i].messages[j].toolCalls ?? []) + [toolCall]
                conversations[i].messages.insert(reply, at: placeholder)
            } else {
                var round = ChatMessage(role: "assistant", content: "")
                round.toolCalls = [toolCall]
                round.model = Self.replyModel()
                agentPassMessage[id] = (pass, round.id)
                conversations[i].messages.insert(contentsOf: [round, reply], at: placeholder)
            }
            conversations[i].updated = now
        default:
            break
        }
    }

    private var task: Task<Void, Never>?
    /// Generation of the stream currently owning the store. A run that is stopped
    /// (or that stalls) can still unwind seconds later; this stops its late
    /// `finish()` from cancelling the task and watchdog of the run that replaced it.
    private var runSeq = 0
    private var watchdog: Task<Void, Never>?
    /// Where the running reply is streamed from, so Stop can cancel it on the engine too.
    private var activeStream: (port: Int, identity: String)?
    /// Estimated tokens of the tool definitions the last request sent, which the context holds before any reply.
    @Published private(set) var toolTokens = 0
    private var slotConvID: UUID?
    private var agentContext: AgentRunContext?

    var agentFlowActive: Bool {
        generating || pendingToolPermission != nil || pendingAgentContinuation != nil || agentContext != nil
    }

    /// Set for a store without a window, such as a test's, so it never reads or rewrites the
    /// user's conversations, nor their saved KV.
    private let storageDirectory: URL?
    nonisolated let headless: Bool
    /// Set when a store file exists but could not be read *and* could not be preserved. Saves stay
    /// off so the file on disk remains the only copy of that history.
    private var saveBlocked = false
    /// True while the history is being read off the main thread. A save would write an empty
    /// list over the file that is still being decoded, so it waits for the read to land.
    private var loading = false

    private var fileURL: URL {
        let dir = storageDirectory ?? AppSupport.directory
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("conversations.json")
    }

    /// Projects live in their own file so conversations.json keeps its schema
    /// and older builds simply show the flat list.
    private var projectsURL: URL {
        fileURL.deletingLastPathComponent().appendingPathComponent("projects.json")
    }

    /// Backup files — written just before the primary, so they hold the
    /// previous (known-good) snapshot.  Load falls back to these when the
    /// primary is missing or corrupted.
    private var backupURL: URL {
        fileURL.deletingLastPathComponent().appendingPathComponent("conversations.json.backup")
    }

    private var backupProjectsURL: URL {
        fileURL.deletingLastPathComponent().appendingPathComponent("projects.json.backup")
    }

    init(storageDirectory: URL? = nil) {
        self.storageDirectory = storageDirectory
        headless = storageDirectory != nil
        if headless {
            load()
        } else {
            Self.live = self
            // Reading and decoding the whole history is the slow part of a launch. It runs off
            // the main thread; saves stay off until it lands, so an empty list cannot overwrite
            // the file it has not read yet.
            loading = true
            let primary = fileURL, backup = backupURL
            let projects = projectsURL, projectsBackup = backupProjectsURL
            Task.detached(priority: .userInitiated) { [weak self] in
                let read = Self.readAll(primary: primary, backup: backup,
                                        projects: projects, projectsBackup: projectsBackup)
                await self?.applyAll(read)
            }
        }
        // A fresh engine has empty KV slots: forget which conversation slot 0
        // held, so the next turn restores the active one's persisted cache.
        engineObserver = NotificationCenter.default.addObserver(
            forName: .engineDidStart, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor in self?.slotConvID = nil }
            }
    }

    /// Block-based observers stay registered with the center until the token is
    /// passed to `removeObserver`, and nothing else holds this store alive, so
    /// without this the registration would outlive it. `live` is weak, so it
    /// clears itself and needs no work here.
    deinit {
        if let engineObserver { NotificationCenter.default.removeObserver(engineObserver) }
    }

    var currentIndex: Int? { conversations.firstIndex { $0.id == currentID } }
    var current: Conversation? { currentIndex.map { conversations[$0] } }

    /// A reply read aloud stops once it leaves the chat on screen, since its button goes with it.
    private func stopReadingIfGone() {
        guard let id = MessageSpeech.shared.speakingMessageID,
              current?.messages.contains(where: { $0.id == id }) != true else { return }
        MessageSpeech.shared.stop()
    }

    func newConversation(in projectID: UUID? = nil) {
        // Reuse an existing empty conversation in the same scope instead of
        // piling up blanks when the button is clicked repeatedly.
        if let empty = conversations.first(where: { $0.messages.isEmpty && $0.projectID == projectID }) {
            currentID = empty.id
            lastError = nil
            return
        }
        let c = Conversation(title: "", projectID: projectID)
        conversations.insert(c, at: 0)
        currentID = c.id
        lastError = nil
    }

    func delete(_ c: Conversation) {
        if generating && c.id == currentID { stop() }
        if pendingToolPermission?.conversationID == c.id {
            pendingToolPermission = nil
            agentContext = nil
            task?.cancel()
        }
        if pendingAgentContinuation?.conversationID == c.id {
            pendingAgentContinuation = nil
            agentContext = nil
        }
        if queuedMessage?.conversationID == c.id { queuedMessage = nil }
        conversations.removeAll { $0.id == c.id }
        if currentID == c.id { currentID = conversations.first?.id }
        if conversations.isEmpty { newConversation() }
        // Drop its persisted KV slot file too, and forget it if it was loaded.
        try? FileManager.default.removeItem(
            at: ServerSettings.primarySlotCacheDir.appendingPathComponent(Self.slotFile(c.id)))
        if slotConvID == c.id { slotConvID = nil }
        save()
    }

    /// The live store, so the settings window (which has no access to the chat
    /// window's instance) can reach it.
    private(set) static weak var live: ChatStore?
    /// Registration held so `deinit` can hand it back to the center.
    private var engineObserver: NSObjectProtocol?

    /// Erases the stored conversations without a store: the settings window can
    /// outlive the chat window, and then nothing holds them in memory.
    static func eraseStoredConversations() {
        try? FileManager.default.removeItem(at: AppSupport.directory.appendingPathComponent("conversations.json"))
        let slots = ServerSettings.primarySlotCacheDir
        guard let files = try? FileManager.default.contentsOfDirectory(at: slots,
                                                                      includingPropertiesForKeys: nil)
        else { return }
        for f in files where f.pathExtension == "bin"
            && UUID(uuidString: f.deletingPathExtension().lastPathComponent) != nil {
            try? FileManager.default.removeItem(at: f)
        }
    }

    /// Drops every conversation (projects and their prompts stay). Their
    /// persisted KV slots go with them, or they would outlive their chat.
    func deleteAll() {
        if generating { stop() }
        pendingToolPermission = nil
        pendingAgentContinuation = nil
        agentContext = nil
        queuedMessage = nil
        task?.cancel()
        for c in conversations {
            try? FileManager.default.removeItem(
                at: ServerSettings.primarySlotCacheDir.appendingPathComponent(Self.slotFile(c.id)))
        }
        conversations.removeAll()
        slotConvID = nil
        currentID = nil
        newConversation()
        save()
    }

    func rename(_ c: Conversation, to title: String) {
        guard let i = conversations.firstIndex(where: { $0.id == c.id }) else { return }
        conversations[i].title = title.trimmingCharacters(in: .whitespaces)
        save()
    }

    func togglePin(_ c: Conversation) {
        guard let i = conversations.firstIndex(where: { $0.id == c.id }) else { return }
        conversations[i].pinned = !(conversations[i].pinned ?? false)
        save()
    }

    func displayTitle(_ c: Conversation) -> String {
        if !c.title.isEmpty { return c.title }
        if let first = c.messages.first(where: { $0.role == "user" }) {
            let smart = Self.smartTitle(from: first.content)
            if !smart.isEmpty { return smart }
            if let name = first.attachments?.first?.name { return name }
        }
        return "…"
    }

    /// Sidebar title derived from a message: first meaningful line, markdown
    /// markers stripped, cut at a word boundary instead of mid-word.
    nonisolated static func smartTitle(from text: String, limit: Int = 48) -> String {
        let line = text.split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .first { !$0.isEmpty } ?? ""
        var clean = line.drop { "#>-*• \t".contains($0) }
            .replacingOccurrences(of: "`", with: "")
        clean = clean.trimmingCharacters(in: .whitespaces)
        guard clean.count > limit else { return clean }
        let cut = String(clean.prefix(limit))
        let word = cut.lastIndex(of: " ").map { String(cut[..<$0]) } ?? cut
        return (word.count >= limit / 2 ? word : cut) + "…"
    }

    // MARK: projects

    func project(id: UUID?) -> ChatProject? {
        guard let id else { return nil }
        return projects.first { $0.id == id }
    }

    @discardableResult
    func newProject(name: String) -> ChatProject {
        let p = ChatProject(name: name.trimmingCharacters(in: .whitespaces))
        projects.insert(p, at: 0)
        save()
        return p
    }

    func renameProject(_ p: ChatProject, to name: String) {
        guard let i = projects.firstIndex(where: { $0.id == p.id }) else { return }
        projects[i].name = name.trimmingCharacters(in: .whitespaces)
        save()
    }

    func togglePinProject(_ p: ChatProject) {
        guard let i = projects.firstIndex(where: { $0.id == p.id }) else { return }
        projects[i].pinned = !(projects[i].pinned ?? false)
        save()
    }

    func setProjectCollapsed(_ p: ChatProject, _ collapsed: Bool) {
        guard let i = projects.firstIndex(where: { $0.id == p.id }) else { return }
        projects[i].collapsed = collapsed
        save()
    }

    func setProjectPrompt(_ p: ChatProject, _ prompt: String) {
        guard let i = projects.firstIndex(where: { $0.id == p.id }) else { return }
        projects[i].systemPrompt = prompt
        save()
    }

    /// Removes the folder; its conversations survive as ungrouped.
    func deleteProject(_ p: ChatProject) {
        for i in conversations.indices where conversations[i].projectID == p.id {
            conversations[i].projectID = nil
        }
        projects.removeAll { $0.id == p.id }
        save()
    }

    func move(_ c: Conversation, toProject projectID: UUID?) {
        guard let i = conversations.firstIndex(where: { $0.id == c.id }) else { return }
        conversations[i].projectID = projectID
        save()
    }

    func setConversationPrompt(_ c: Conversation, _ prompt: String) {
        guard let i = conversations.firstIndex(where: { $0.id == c.id }) else { return }
        conversations[i].systemPrompt = prompt.isEmpty ? nil : prompt
        save()
    }

    func setConversationWorkingDirectory(_ c: Conversation, _ path: String?) {
        guard let i = conversations.firstIndex(where: { $0.id == c.id }) else { return }
        conversations[i].workingDirectory = (path?.isEmpty ?? true) ? nil : path
        save()
    }

    /// Folder picker for a project, so the menu entry is one line at each call site.
    func pickProjectWorkingDirectory(_ p: ChatProject) {
        if let path = FileImport.chooseDirectory()?.path {
            setProjectWorkingDirectory(p, path)
        }
    }

    func setProjectWorkingDirectory(_ p: ChatProject, _ path: String?) {
        guard let i = projects.firstIndex(where: { $0.id == p.id }) else { return }
        projects[i].workingDirectory = (path?.isEmpty ?? true) ? nil : path
        save()
    }

    /// System prompt actually sent: the chat's own, else its project's, else
    /// the global one. First non-empty wins.
    func effectiveSystemPrompt(global: String) -> String {
        guard let c = current else { return global }
        return Self.resolvePrompt(chat: c.systemPrompt,
                                  project: project(id: c.projectID)?.systemPrompt,
                                  global: global)
    }

    /// Working directory sent with tool calls: the chat's own, else its project's.
    func effectiveWorkingDirectory(for id: UUID?) -> String? {
        guard let c = conversations.first(where: { $0.id == (id ?? current?.id) }) else { return nil }
        return Self.meaningful(c.workingDirectory) ?? Self.meaningful(project(id: c.projectID)?.workingDirectory)
    }

    nonisolated static func resolvePrompt(chat: String?, project: String?, global: String) -> String {
        meaningful(chat) ?? meaningful(project) ?? global
    }

    private nonisolated static func meaningful(_ s: String?) -> String? {
        guard let s, !s.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        return s
    }

    // MARK: sending

    func send(text: String, attachments: [ChatAttachment] = [], images: [String] = [],
              port: Int, temperature: Double,
              maxTokens: Int, system: String, thinking: Bool,
              sampling: ChatSamplingSettings = ChatSamplingSettings(),
              modalities: ModelModalities? = nil) {
        guard !generating, let i = currentIndex else { return }
        lastError = nil
        pendingAgentContinuation = nil
        queuedMessage = nil
        agentContext = nil
        conversations[i].messages.append(ChatMessage(role: "user", content: text,
                                                     attachments: attachments.isEmpty ? nil : attachments,
                                                     imageURIs: images.isEmpty ? nil : images))
        if conversations[i].title.isEmpty {
            let smart = Self.smartTitle(from: text)
            conversations[i].title = smart.isEmpty ? (attachments.first?.name ?? "…") : smart
        }
        stream(into: i, port: port, temperature: temperature, maxTokens: maxTokens,
               system: system, thinking: thinking, sampling: sampling, modalities: modalities)
    }

    func regenerate(port: Int, temperature: Double, maxTokens: Int, system: String, thinking: Bool,
                    sampling: ChatSamplingSettings = ChatSamplingSettings(),
                    modalities: ModelModalities? = nil) {
        // A turn is more than the stream: while a tool waits for permission, or an
        // agent is between rounds, `generating` is false but the turn is not over.
        // Starting another one here would strand the context the agent is holding.
        guard !agentFlowActive, let i = currentIndex,
              conversations[i].messages.last?.role == "assistant" else { return }
        let path = Array(conversations[i].messages.dropLast())
        beginAlternativeBranch(conversationIndex: i, messages: path)
        lastError = nil
        stream(into: i, port: port, temperature: temperature, maxTokens: maxTokens,
               system: system, thinking: thinking, sampling: sampling, modalities: modalities)
    }

    func continueResponse(port: Int, temperature: Double, maxTokens: Int,
                          system: String, thinking: Bool,
                          sampling: ChatSamplingSettings = ChatSamplingSettings(),
                          modalities: ModelModalities? = nil) {
        // Same as regenerate: a tool awaiting permission is a live turn even
        // though nothing is streaming.
        guard !agentFlowActive, let i = currentIndex,
              conversations[i].messages.last?.role == "assistant" else { return }
        lastError = nil
        stream(into: i, port: port, temperature: temperature, maxTokens: maxTokens,
               system: system, thinking: thinking,
               sampling: sampling, modalities: modalities,
               continuationInstruction: "Continue exactly where the previous response stopped. Do not repeat any text.")
    }

    private func stream(into i: Int, port: Int, temperature: Double, maxTokens: Int,
                        system: String, thinking: Bool,
                        sampling: ChatSamplingSettings = ChatSamplingSettings(),
                        modalities: ModelModalities? = nil,
                        continuationInstruction: String? = nil,
                        agentRun: AgentRunContext? = nil,
                        agentDeclined: Bool = false) {
        generating = true
        generatingConvID = conversations[i].id
        runSeq += 1
        let myRun = runSeq
        live.reset()
        // The user can switch or delete conversations mid-stream; the result
        // must land in the one this request started from, found by id.
        let convID = conversations[i].id
        agentPassMessage[convID] = nil
        let toolCwd = effectiveWorkingDirectory(for: convID)
        activeStream = (port, ChatStreamIdentity.value(conversationID: convID,
                                                       model: ServerSettings.activeRouterModel()))
        let systemWithCwd = ScientificToolsService.system(toolCwd.map {
            (system.isEmpty ? "" : system + "\n\n")
            + "File tools work inside \($0). Use paths relative to it, and never call them for text that only exists in this conversation."
        } ?? system)
        let toolsEnabled = UserDefaults.standard.bool(forKey: SettingsKeys.agentToolsEnabled)
            || SymPyToolsService.isEnabled || ScientificToolsService.isEnabled
            || !EngineExtensions.chatToolPrefixes().isEmpty
        let javaScriptEnabled = UserDefaults.standard.bool(forKey: SettingsKeys.jsSandboxEnabled)
        let memoryToolsEnabled = ChatMemoryService.isEnabled
        let agentTurnLimit = Self.configuredAgentTurnLimit
        let enabledToolNames = conversations[i].enabledToolNames

        // in a turn that already used math tools the answer shows only once it is checked
        let holdText = agentRun?.mathRequired == true || agentRun != nil && !MathLedger.calls(
            conversations[i].messages, from: MathLedger.turnStart(conversations[i].messages)).isEmpty
        let userTexts = conversations[i].messages.filter { $0.role == "user" }.map(\.wireContent)
        let request = agentRun == nil ? userTexts.last : nil
        let agentHistory = Self.agentHistory(system: systemWithCwd, summary: conversations[i].summary,
                                             messages: conversations[i].messages, from: conversations[i].summarizedCount ?? 0,
                                             modalities: modalities, kept: conversations[i].kept)
        // an agent that takes the chat's tools also gets the rounds after the chat runs the calls it handed back
        let clientToolsAgent = EngineExtensions.active().contains(where: \.agentTakesClientTools)
        let agentAllowed = (agentRun == nil || clientToolsAgent && agentRun?.instruction == nil && agentRun?.finalizing != true)
            && continuationInstruction == nil && !Self.serverAgentMissing && !agentDeclined
        var history = Self.requestHistory(system: systemWithCwd,
                                          summary: conversations[i].summary,
                                          messages: conversations[i].messages,
                                          from: conversations[i].summarizedCount ?? 0,
                                          archived: conversations[i].archived,
                                          modalities: modalities, kept: conversations[i].kept,
                                          trimBefore: Self.trimStart(conversations[i], limit: Self.contextLimitSetting(),
                                                                     toolTokens: toolTokens))
        if let note = continuationInstruction ?? agentRun?.instruction ?? (holdText ? MathGrounding.standingNote : nil) {
            history.append(["role": "user", "content": note])
        }

        // Reasoning off can come from the toggle or a typed /no_think; a typed
        // switch overrides the toggle for this turn.
        var reasoningOff = !thinking || sampling.reasoningEffort == "off"
        if let last = history.lastIndex(where: { ($0["role"] as? String) == "user" }) {
            let typed = Self.messageText(history[last]["content"])
            if typed.contains("/no_think") { reasoningOff = true }
            else if typed.contains("/think") { reasoningOff = false }
        }

        conversations[i].messages.append(ChatMessage(role: "assistant", content: ""))

        let buffer = StreamBuffer()
        startWatchdog(buffer)
        let pump = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                guard let snap = buffer.take() else {
                    try? await Task.sleep(for: .milliseconds(40))
                    continue
                }
                if snap.done { break }   // finish() publishes the final transcript
                self?.live.update(reasoning: snap.reasoning, visible: snap.visible, speed: snap.speed)
                let prefilling = snap.reasoning.isEmpty && snap.visible.isEmpty
                self?.live.setPrefillProgress(prefilling ? snap.progress : nil)
                let n = snap.visible.count
                let ms = n > 12000 ? 600 : n > 6000 ? 350 : n > 2500 ? 180 : 80
                try? await Task.sleep(for: .milliseconds(ms))
            }
        }

        task = Task.detached(priority: .userInitiated) { [weak self, buffer, pump] in
            var nTokens = 0
            let tSent = Date()
            var tFirst: Date?
            // Token arrival times within the last few seconds; drives the live
            // t/s as an instantaneous reading instead of a cumulative average.
            var stamps: [Date] = []
            var accumulator = ChatStreamAccumulator()
            var availableTools = agentRun?.tools ?? []
            var hold = holdText
            var dropLeadingSpace = false
            // text of an agent pass that may still end in tool calls: shown live, replaced by the answer
            var drafted = false
            var gate = false
            var agentTurn = false
            var retryWithoutAgent = false
            // what the agent's last pass held, which is what the context meter shows; usage sums every pass
            var agentPassTokens: Int?
            var agentMeta: [String: Any]?
            // tokens a request that did not fit the context needed, as the engine counted them
            var contextNeeded: Int?
            var lastFlush = Date.distantPast
            var cancelled = false
            var reportedError = false
            var bytesReceived = 0

            func composed() -> String {
                guard !accumulator.reasoning.isEmpty else { return accumulator.visible }
                return "<think>" + accumulator.reasoning
                    + (accumulator.visible.isEmpty ? "" : "</think>" + accumulator.visible)
            }

            func flush() {
                let now = Date()
                let interval = Self.publishInterval(characters: accumulator.visibleCount)
                guard now.timeIntervalSince(lastFlush) > interval else { return }
                lastFlush = now
                if let cut = stamps.firstIndex(where: { now.timeIntervalSince($0) < Self.speedWindowSeconds }) {
                    stamps.removeFirst(cut)
                } else {
                    stamps.removeAll()
                }
                var speed: Double?
                if let first = stamps.first, stamps.count > 4 {
                    let dt = now.timeIntervalSince(first)
                    if dt > 0.3 { speed = Double(stamps.count - 1) / dt }
                }
                buffer.write(reasoning: accumulator.reasoning,
                             visible: hold ? "" : accumulator.visible, speed: speed)
            }

            func drain(_ bytes: URLSession.AsyncBytes) async throws -> Bool {
                var splitter = ByteLineSplitter()
                // AsyncBytes yields one byte at a time, so they are gathered into
                // a block before splitting: one allocation per chunk instead of
                // one per byte, which is the difference between this being free
                // and this being the most expensive thing in the stream.
                var block: [UInt8] = []
                block.reserveCapacity(16 * 1024)

                func consume(_ lines: [ByteLineSplitter.Line]) async throws -> Bool {
                    for line in lines {
                        // line.bytes, not text.utf8.count: a CRLF pair is two bytes
                        // on the wire and one character in the decoded text, and this
                        // counter is what the transfer rate is computed from.
                        bytesReceived += line.bytes
                        if Task.isCancelled { throw CancellationError() }
                        let text = line.text
                        // between the passes the agent sends keep-alives, which show it is working
                        if agentTurn, text.hasPrefix(":") {
                            buffer.note()
                            continue
                        }
                        if agentTurn, text.hasPrefix("data: "), text.contains("\"tosh\""),
                           let object = try? JSONSerialization.jsonObject(with: Data(text.dropFirst(6).utf8)) as? [String: Any],
                           let tosh = object["tosh"] as? [String: Any] {
                            guard let event = tosh["event"] as? [String: Any] else {
                                agentMeta = tosh
                                // a turn that ends with no answer after a draft keeps none of it
                                if drafted {
                                    accumulator.visible = ""
                                    drafted = false
                                    flush()
                                }
                                if let event = try accumulator.consume(text), event.completed { return true }
                                continue
                            }
                            if event["type"] as? String == "pass", event["state"] as? String == "end" {
                                agentPassTokens = ((event["prompt_tokens"] as? Int) ?? 0) + ((event["completion_tokens"] as? Int) ?? 0)
                            }
                            // a pass whose answer needs no check streams; its text goes if the pass ends in tool calls
                            if event["type"] as? String == "pass", event["state"] as? String == "start" {
                                hold = event["live"] as? Bool != true
                            } else if event["type"] as? String == "retract" {
                                accumulator.visible = ""
                                drafted = false
                                dropLeadingSpace = true
                                lastFlush = .distantPast
                                flush()
                            } else if event["type"] as? String == "draft", let text = event["content"] as? String, !text.isEmpty {
                                drafted = true
                                accumulator.visible += text
                                flush()
                            }
                            let owner = self
                            await MainActor.run { owner?.agentEvent(event, conversation: convID) }
                            continue
                        }
                        if drafted, text.hasPrefix("data: "), text.contains("\"content\":\""), !text.contains("\"content\":\"\"") {
                            accumulator.visible = ""
                            drafted = false
                        }
                        guard let event = try accumulator.consume(text) else { continue }
                        // the engine separates the answer from retracted text for clients that keep it
                        if dropLeadingSpace, !accumulator.visible.isEmpty {
                            accumulator.visible = String(accumulator.visible.drop(while: \.isWhitespace))
                            dropLeadingSpace = accumulator.visible.isEmpty
                        }
                        if let progress = event.progress { buffer.writeProgress(progress) }
                        // tool call arguments stream without text, and a long one outlasts the text limit
                        if event.receivedToolCall { buffer.note() }
                        if event.receivedContent {
                            let now = Date()
                            if tFirst == nil { tFirst = now }
                            nTokens += 1
                            stamps.append(now)
                            flush()
                        }
                        // No per-event heartbeat here: upstream moved it to the
                        // buffer pump, which ticks whether or not a token arrives.
                        if event.completed { return true }
                    }
                    return false
                }

                for try await byte in bytes {
                    if Task.isCancelled { throw CancellationError() }
                    block.append(byte)
                    guard block.count >= 16 * 1024 else { continue }
                    if try await consume(splitter.push(block)) { return true }
                    block.removeAll(keepingCapacity: true)
                }
                if try await consume(splitter.push(block)) { return true }
                return try await consume(splitter.flush())
            }

            do {
                // Restore this conversation's persisted KV (if any) so the slot
                // holds the unchanged history and only the new turn is prefilled.
                await self?.prepareSlot(convID: convID, port: port)

                if availableTools.isEmpty {
                    if toolsEnabled {
                        availableTools = try await ChatToolsService.listEnabled(port: port)
                        // without a folder these write wherever the engine happens to run,
                        // and the model invents paths for text that is not a file at all
                        if toolCwd == nil {
                            availableTools.removeAll { $0.usesCwd && $0.writesData }
                        }
                    }
                    if javaScriptEnabled { availableTools.append(JavaScriptSandboxService.tool) }
                    if memoryToolsEnabled { availableTools.append(contentsOf: ChatMemoryService.tools) }
                    if ChatMapTool.isEnabled { availableTools.append(ChatMapTool.tool) }
                    if ChatMapTool.isEnabled && ChatRoadRoute.isEnabled { availableTools.append(ChatRoadRoute.tool) }
                    availableTools += await ToshMCPService.shared.discoverTools()
                    if ToolSupport.isBlocked(ToolSupport.currentModelIdentity) { availableTools = [] }
                    if let enabledToolNames {
                        let selected = Set(enabledToolNames)
                        availableTools.removeAll { !selected.contains($0.name) }
                    }
                }
                // only math tools: the server agent runs the turn. A math tool the user still approves call by
                // call keeps it in this loop, since the server cannot ask. MCP servers shared with the engine
                // are only reached through that agent, like the servers a build bundles with its own agent.
                let toolsAllowed = !ToolSupport.isBlocked(ToolSupport.currentModelIdentity)
                let active = EngineExtensions.active()
                let engineShared = toolsAllowed
                    && (MCPServerStore.load().contains(where: \.sharedWithEngine) || active.contains { !($0.manifest.servers ?? [:]).isEmpty })
                // an extension that brings its own agent gets every turn first; it may hand back those that are not its own
                let extensionAgent = toolsAllowed && active.contains(where: \.hasAgent)
                agentTurn = agentAllowed
                    && (extensionAgent || (availableTools.isEmpty ? engineShared : !Self.hasOwnTools(availableTools)))
                if agentTurn { hold = true }

                guard let url = URL(string: "http://127.0.0.1:\(port)/v1/chat/completions") else { return }
                var req = URLRequest(url: url)
                req.httpMethod = "POST"
                req.setValue("application/json", forHTTPHeaderField: "Content-Type")
                req.setValue(agentTurn ? "on" : "off", forHTTPHeaderField: "X-Tosh-Agent")
                req.timeoutInterval = 600
                if let key = ServerSettings.activeAPIKey() {
                    req.setValue("Bearer " + key, forHTTPHeaderField: "Authorization")
                }
                let activeModel = ServerSettings.activeRouterModel()
                let streamIdentity = ChatStreamIdentity.value(conversationID: convID, model: activeModel)
                req.setValue(streamIdentity, forHTTPHeaderField: "X-Conversation-Id")
                var body: [String: Any] = [
                    "messages": history,
                    "stream": true,
                    "temperature": temperature,
                    "top_p": sampling.topP,
                    "min_p": sampling.minP,
                    "top_k": sampling.topK,
                    "repeat_penalty": sampling.repeatPenalty,
                    "repeat_last_n": max(0, sampling.repeatLastN),
                    "dynatemp_range": sampling.dynatempRange,
                    "dynatemp_exponent": sampling.dynatempExponent,
                    "xtc_probability": sampling.xtcProbability,
                    "xtc_threshold": sampling.xtcThreshold,
                    "typ_p": sampling.typicalP,
                    "presence_penalty": sampling.presencePenalty,
                    "frequency_penalty": sampling.frequencyPenalty,
                    "dry_multiplier": sampling.dryMultiplier,
                    "dry_base": sampling.dryBase,
                    "dry_allowed_length": sampling.dryAllowedLength,
                    // settings saved before the engine rejected negatives still hold -1
                    "dry_penalty_last_n": max(0, sampling.dryPenaltyLastN),
                    "backend_sampling": sampling.backendSampling,
                    "seed": sampling.seed,
                    "max_tokens": maxTokens,
                    // Reuse the server-side KV cache for the unchanged history
                    // prefix so each turn only processes the new tokens.
                    "cache_prompt": true,
                    // Ask for a final usage chunk to drive the context meter.
                    "stream_options": ["include_usage": true],
                    // Stream prompt-processing progress (in `prompt_progress`).
                    "return_progress": true,
                    "timings_per_token": true,
                ]
                let samplerOrder = sampling.samplers.split(separator: ";")
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
                if !samplerOrder.isEmpty { body["samplers"] = samplerOrder }
                if let activeModel { body["model"] = activeModel }
                // a request for a computed result may not be answered before a math tool is called
                // what the agent cannot run itself: its extension's servers and the math ones are on its side
                let clientTools = availableTools.filter { tool in
                    !MathTranscriptionService.isMathTool(tool.name)
                        && !EngineExtensions.chatToolPrefixes(active).contains { tool.name.hasPrefix($0) }
                }
                if agentTurn {
                    body["messages"] = clientToolsAgent ? history : agentHistory
                    // the agent writes its progress in the app's language; its answer follows the user's
                    var tosh: [String: Any] = ["max_rounds": agentTurnLimit, "locale": Localizer().language]
                    if !clientToolsAgent && Self.hasOwnTools(availableTools) { tosh["client_tools"] = true }
                    body["tosh"] = tosh
                } else if let request, availableTools.contains(where: { MathTranscriptionService.isMathTool($0.name) }) {
                    let (intent, asked) = await MathIntent.decide(request, context: Array(userTexts.dropLast()), port: port)
                    AppLog.chat.notice("math intent \(intent.rawValue, privacy: .public)\(asked ? " (model)" : "", privacy: .public)")
                    let owner = self
                    await MainActor.run { owner?.lastMathIntent = intent }
                    gate = intent.requiresTools
                    hold = hold || gate
                } else if request != nil {
                    let owner = self
                    await MainActor.run { owner?.lastMathIntent = nil }
                }
                if agentTurn && clientToolsAgent {
                    let definitions = clientTools.compactMap(\.openAIDefinition)
                    if !definitions.isEmpty {
                        body["tools"] = definitions
                        body["tool_choice"] = "auto"
                    }
                } else if agentTurn || agentRun?.finalizing == true {
                    // no tools: the agent's are on the server, and a last round only states what was validated
                } else if gate || agentRun?.mathGuard.next == .mathOnly {
                    // after a refused math call: correct it or ask, never answer from memory
                    body["tools"] = availableTools.filter { MathTranscriptionService.isMathTool($0.name) }
                        .compactMap(\.openAIDefinition) + [MathTranscriptionService.clarifyTool]
                    body["tool_choice"] = "required"
                } else if !availableTools.isEmpty {
                    body["tools"] = availableTools.compactMap(\.openAIDefinition)
                    body["tool_choice"] = "auto"
                }
                let schemas = (body["tools"] as? [[String: Any]])
                    .flatMap { try? JSONSerialization.data(withJSONObject: $0) }?.count ?? 0
                // about four characters per token in a JSON schema
                let toolOwner = self
                await MainActor.run { toolOwner?.toolTokens = schemas / 4 }
                if reasoningOff {
                    body["chat_template_kwargs"] = ["enable_thinking": false]
                    // For templates that ignore enable_thinking (Qwen3.6 still
                    // prefills <think>): 0 forces the reasoning block to close now.
                    body["thinking_budget_tokens"] = 0
                } else {
                    var kwargs: [String: Any] = ["enable_thinking": true]
                    // "default" leaves the value out so the template picks its own.
                    if sampling.reasoningEffort != "default" {
                        kwargs["reasoning_effort"] = sampling.reasoningEffort
                    }
                    body["chat_template_kwargs"] = kwargs
                    if let budget = Self.clampedReasoningBudget(for: sampling.reasoningEffort, maxTokens: maxTokens) {
                        body["thinking_budget_tokens"] = budget
                    }
                    body["reasoning_control"] = true
                }
                // Pin to slot 0 so the saved/restored KV always matches the chat.
                if self?.slotPersistEnabled == true { body["id_slot"] = 0 }
                if let data = sampling.customJSON.data(using: .utf8),
                   let custom = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                    body.merge(custom) { _, customValue in customValue }
                }
                req.httpBody = try JSONSerialization.data(withJSONObject: body)

                let (bytes, response) = try await ChatStore.streamingSession.bytes(for: req)
                let status = (response as? HTTPURLResponse)?.statusCode ?? 0
                guard status == 200 else {
                    // The error body explains the cause (e.g. context overflow);
                    // surface it instead of a generic "bad server response".
                    var raw = ""
                    for try await line in bytes.streamLines {
                        raw += line
                        if raw.count > 4000 { break }
                    }
                    // an engine started without the agent: this turn and the next ones run in the app
                    retryWithoutAgent = agentTurn && status == 400 && raw.contains("runs no Tosh agent")
                    throw StreamError(message: Self.describeServerError(status: status, body: raw),
                                      gpu: Self.isGPUFailure(Self.errorObject(raw)),
                                      contextTokens: Self.contextTokens(Self.errorObject(raw)))
                }

                var completed = false
                var resumeError: Error?
                do {
                    completed = try await drain(bytes)
                } catch {
                    if error is CancellationError || (error as? StreamError)?.fromServer == true { throw error }
                    resumeError = error
                }

                var attempts = 0
                while !completed, attempts < 3, !Task.isCancelled {
                    attempts += 1
                    let before = bytesReceived
                    do {
                        guard let url = ChatStreamIdentity.resumeURL(
                            port: port, identity: streamIdentity, from: bytesReceived)
                        else { throw StreamError(message: "Invalid stream identity") }
                        var resumeRequest = URLRequest(url: url)
                        resumeRequest.timeoutInterval = 30
                        if let key = ServerSettings.activeAPIKey() {
                            resumeRequest.setValue("Bearer " + key,
                                                   forHTTPHeaderField: "Authorization")
                        }
                        let (resumeBytes, resumeResponse) = try await ChatStore.streamingSession.bytes(for: resumeRequest)
                        let resumeStatus = (resumeResponse as? HTTPURLResponse)?.statusCode ?? 0
                        guard resumeStatus == 200 else {
                            throw StreamError(message: "Stream resume failed (HTTP \(resumeStatus))")
                        }
                        completed = try await drain(resumeBytes)
                        if !completed, bytesReceived == before {
                            throw StreamError(message: "Stream resume returned no new data")
                        }
                    } catch {
                        if error is CancellationError { throw error }
                        resumeError = error
                    }
                }
                if !completed {
                    if let server = resumeError as? StreamError, server.fromServer { throw server }
                    throw StreamError(message: (resumeError ?? StreamError(message: "The response stream ended before completion"))
                                        .localizedDescription, cut: true)
                }
            } catch {
                // a stop cancels the task, and URLSession may report that as its own error or a cut stream.
                // Stop sends a DELETE to the engine, which tears the URL stream down: that is a
                // cancellation, not an engine error, so it must not raise the "engine interrupted" banner.
                if error is CancellationError || Task.isCancelled || (error as? URLError)?.code == .cancelled {
                    cancelled = true
                } else if retryWithoutAgent {
                    AppLog.chat.notice("the engine runs no agent; the chat runs the math tools itself")
                } else {
                    reportedError = true
                    AppLog.chat.error("stream failed: \(error.localizedDescription)")
                    let store = self
                    let raw = error.localizedDescription
                    let stream = error as? StreamError
                    // the engine kills the turn when the model writes the call in the wrong
                    // shape, and it does it on every tool, so the model stops getting them
                    let rejected = raw.contains("peg-native") && !availableTools.isEmpty
                    if rejected { ToolSupport.block(ToolSupport.currentModelIdentity) }
                    // a stream cut by the restart that followed a GPU failure is that failure
                    let gpu = stream?.gpu == true
                        || (stream?.cut == true && GPURecovery.shared.restarted(port: port, since: tSent))
                    // a draft that a failed turn leaves is no answer
                    if drafted { accumulator.visible = "" }
                    contextNeeded = stream?.contextTokens
                    let message = rejected
                        ? "Este modelo escribe mal las llamadas a herramientas y el motor cortó la respuesta; se le han desactivado, vuelve a enviar / this model writes tool calls in the wrong shape and the engine stopped the answer; they are now off for it, send again"
                        : gpu ? Self.gpuFailureMessage(told: stream?.gpu == true ? raw : nil,
                                                       outlook: stream?.gpu == true ? GPURecovery.shared.outlook(port: port) : .restarting)
                        : stream?.cut == true ? Self.cutConnectionMessage()
                        : raw
                    await MainActor.run {
                        guard store?.runSeq == myRun else { return }
                        store?.lastError = message
                    }
                }
            }

            // Tell the pump to stop; the final transcript is published below.
            buffer.finish()

            let finalSpeed: Double? = tFirst.flatMap { start in
                let dt = Date().timeIntervalSince(start)
                return dt > 0.4 && nTokens > 1 ? Double(nTokens) / dt : nil
            }
            let ttft: Double? = tFirst.map { $0.timeIntervalSince(tSent) * 1000 }
            let hasVisibleAnswer = !accumulator.visible.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            // a turn that ended inside its reasoning keeps it, under the warning, instead of losing it
            let keepsReasoning = !accumulator.reasoning.isEmpty && !cancelled && !reportedError
            let streamedText = hasVisibleAnswer || keepsReasoning ? composed() : ""
            let finalUsage = accumulator.usage
            let finalAccept = accumulator.mtpAccept
            let finalTimings: ChatTimings? = {
                var t = accumulator.timings
                t?.timeToFirstTokenMilliseconds = ttft
                return t
            }()
            let finalFinishReason = accumulator.finishReason
            let wasCancelled = cancelled
            let didReportError = reportedError
            let hadReasoning = !accumulator.reasoning.isEmpty
            let streamedCalls = accumulator.toolCalls.filter { !$0.name.isEmpty }
            let answer = accumulator.visible
            let closing: String? = {
                guard !wasCancelled, !didReportError, agentRun?.finalizing != true else { return nil }
                if let text = agentRun?.mathGuard.closing(toolNames: streamedCalls.map(\.name),
                                                          arguments: streamedCalls.map(\.arguments)) { return text }
                // the first round of a calculation may end only in a math call or a question
                guard gate, let index = streamedCalls.firstIndex(where: { $0.name == MathTranscriptionService.clarifyToolName })
                else { return nil }
                let missing = (try? ChatToolsService.parseArguments(streamedCalls[index].arguments))?["missing"] as? String
                return MathTranscriptionService.unresolvedMessage(missing: missing)
            }()
            let mathRequired = gate || agentRun?.mathRequired == true
            let finalToolCalls = closing == nil ? streamedCalls : []
            let round = finalToolCalls.isEmpty ? (content: closing ?? streamedText, interim: String?.none)
                : ChatMessage.toolRound(reasoning: accumulator.reasoning, visible: accumulator.visible)
            let finalText = round.content
            let nextAgentRun = AgentRunContext(
                port: port, temperature: temperature, maxTokens: maxTokens,
                system: system, thinking: thinking, sampling: sampling,
                modalities: modalities,
                remainingTurns: agentRun?.remainingTurns ?? agentTurnLimit,
                tools: availableTools, workingDirectory: toolCwd,
                mathGuard: agentRun?.mathGuard ?? MathTurnGuard(),
                regrounded: agentRun?.regrounded ?? false, mathRequired: mathRequired)
            let store = self
            let retry = retryWithoutAgent
            let wasAgentTurn = agentTurn
            let passTokens = agentPassTokens
            let finalMeta = agentMeta
            let needed = contextNeeded
            let declined = wasAgentTurn && !wasCancelled && !didReportError && !hasVisibleAnswer
                && finalToolCalls.isEmpty && Self.agentDeclined(finalMeta)
            let (shouldDeliverQueued, followed): (Bool, Bool) = await MainActor.run {
                // This run lost the store to a newer one (Stop, then a fresh send):
                // publishing here would clear the new stream's state and watchdog.
                guard store?.runSeq == myRun else { return (false, false) }
                if retry || declined, let index = store?.conversations.firstIndex(where: { $0.id == convID }) {
                    if retry { Self.serverAgentMissing = true }
                    else { AppLog.chat.notice("the agent left this turn to the chat's own tools") }
                    store?.finish(conversation: convID, text: "", speed: nil)
                    store?.stream(into: index, port: port, temperature: temperature, maxTokens: maxTokens,
                                  system: system, thinking: thinking, sampling: sampling, modalities: modalities,
                                  agentDeclined: declined)
                    return (false, true)
                }
                store?.lastTurnUsedServerAgent = wasAgentTurn
                if wasAgentTurn, let used = ((finalMeta?["context"] as? [String: Any])?["used"] as? NSNumber)?.intValue {
                    store?.setContextUsed(used, for: convID)
                } else if wasAgentTurn, let passTokens {
                    store?.setContextUsed(passTokens, for: convID)
                } else if !wasAgentTurn, let finalUsage {
                    store?.setContextUsed(finalUsage.prompt + finalUsage.completion, for: convID)
                }
                let shouldDeliverQueued = store?.queuedMessage?.conversationID == convID
                var step = MathFinalStep.keep
                let messages = store?.conversations.first(where: { $0.id == convID })?.messages
                if wasAgentTurn, !wasCancelled, !didReportError {
                    if let meta = finalMeta, meta["version"] as? Int == 1, let outcome = meta["outcome"] as? String {
                        AppLog.chat.notice("agent turn \(outcome, privacy: .public), \((meta["passes"] as? Int) ?? 0) passes")
                        if let intent = (meta["intent"] as? String).flatMap(MathIntent.init(rawValue:)) {
                            store?.lastMathIntent = intent
                        }
                    } else if let messages {
                        // the server grounds its answers; one that comes without its report is checked here
                        AppLog.chat.error("agent answer without its metadata, checked in the app")
                        step = MathGrounding.step(messages: messages, answer: answer, closing: nil, finalizing: true,
                                                  regrounded: true, required: store?.lastMathIntent?.requiresTools ?? true)
                    }
                } else if !wasCancelled, !didReportError, !shouldDeliverQueued, finalToolCalls.isEmpty, let messages {
                    step = MathGrounding.step(messages: messages, answer: answer, closing: closing,
                                              finalizing: agentRun?.finalizing == true,
                                              regrounded: agentRun?.regrounded == true, required: mathRequired)
                }
                switch step {
                case .keep: break
                case .replace: AppLog.chat.notice("math answer replaced by its validated results")
                case .again(let note): AppLog.chat.notice("math answer sent back: \(String(note.prefix(240)), privacy: .public)")
                case .finalize: AppLog.chat.notice("math turn ends on its validated results")
                }
                var shown = finalText
                if case .replace(let text) = step { shown = text }
                var followUp: AgentRunContext?
                if case .again(let note) = step {
                    followUp = nextAgentRun
                    followUp?.instruction = note
                    followUp?.regrounded = true
                } else if case .finalize(let note) = step {
                    followUp = nextAgentRun
                    followUp?.instruction = note
                    followUp?.finalizing = true
                } else if Self.shouldAutoFinalizeEmptyResponse(
                    wasServerAgentTurn: wasAgentTurn,
                    wasCancelled: wasCancelled,
                    didReportError: didReportError,
                    shouldDeliverQueued: shouldDeliverQueued,
                    hasVisibleAnswer: hasVisibleAnswer,
                    hasToolCalls: !finalToolCalls.isEmpty,
                    hasClosing: closing != nil,
                    alreadyFinalizing: agentRun?.finalizing == true,
                    hadReasoning: hadReasoning,
                    inAgentLoop: agentRun != nil,
                    finishReason: finalFinishReason
                ) {
                    AppLog.chat.notice("empty visible response triggers single-shot finalization pass (finish_reason=\(finalFinishReason ?? "nil", privacy: .public), had_reasoning=\(hadReasoning))")
                    followUp = nextAgentRun
                    followUp?.thinking = false
                    followUp?.instruction = Self.emptyResponseFinalizationNote
                    followUp?.finalizing = true
                }
                if followUp == nil {
                    if !wasCancelled && !didReportError && hadReasoning && !hasVisibleAnswer
                        && finalToolCalls.isEmpty && closing == nil {
                        store?.lastError = Self.emptyResponseMessage(finishReason: finalFinishReason)
                    } else if !wasCancelled && !didReportError && hasVisibleAnswer && finalToolCalls.isEmpty
                                && finalFinishReason == "length" && !answer.hasSuffix("incomplete._")
                                && !answer.hasSuffix("incompleta._") {
                        // an answer cut at its token limit must not read as a finished one, nor one the context cut
                        // as cut by its limit: Continue would not fit
                        store?.lastError = Self.cutByContext(usage: finalUsage, maxTokens: maxTokens,
                                                             context: Self.contextLimitSetting())
                            ? Self.contextCutMessage() : Self.cutAnswerMessage()
                    } else if !wasCancelled && !didReportError && !hasVisibleAnswer && !hadReasoning
                                && finalToolCalls.isEmpty && closing == nil {
                        store?.lastError = Self.noAnswerMessage()
                    }
                } else {
                    shown = ""
                }
                store?.finish(conversation: convID, text: shown, speed: finalSpeed,
                              mtpAccept: finalAccept, timings: finalTimings,
                              toolCalls: finalToolCalls, interim: round.interim)
                // what the request that did not fit needed fills the meter, and the summary below frees it
                if let needed { store?.setContextUsed(needed, for: convID) }
                if wasAgentTurn, followUp == nil, let kept = finalMeta?["keep"] as? String, !kept.isEmpty {
                    store?.keepLines(kept, conversation: convID)
                }
                if wasAgentTurn, followUp == nil, let request = finalMeta?["map_request"] as? [String: Any] {
                    store?.attachMapRequest(request, conversation: convID, port: port)
                }
                if wasAgentTurn, followUp == nil,
                   let sketches = (finalMeta?["sketches"] as? [[String: Any]])?.compactMap(ChatSketch.init),
                   !sketches.isEmpty {
                    store?.attachSketches(sketches, conversation: convID)
                }
                if shouldDeliverQueued {
                    if !finalToolCalls.isEmpty { store?.interruptPendingToolCalls(conversation: convID) }
                } else if !wasCancelled && !didReportError && !finalToolCalls.isEmpty {
                    store?.beginToolPermissions(conversation: convID, context: nextAgentRun)
                } else if let followUp, let index = store?.conversations.firstIndex(where: { $0.id == convID }) {
                    store?.agentContext = followUp
                    store?.stream(into: index, port: followUp.port, temperature: followUp.temperature,
                                  maxTokens: followUp.maxTokens, system: followUp.system, thinking: followUp.thinking,
                                  sampling: followUp.sampling, modalities: followUp.modalities, agentRun: followUp)
                } else {
                    store?.agentContext = nil
                    store?.compactIfNeeded(conversation: convID, port: port)
                }
                return (shouldDeliverQueued, followUp != nil)
            }
            // Persist the conversation's KV after a real answer, so reopening it
            // (or restarting the engine) skips re-prefilling the history.
            if !wasCancelled && !didReportError && hasVisibleAnswer && !followed,
               await MainActor.run(body: { store?.runSeq == myRun }) == true {
                await store?.saveSlot(convID: convID, port: port)
            }
            if shouldDeliverQueued {
                await MainActor.run {
                    store?.deliverQueuedMessage(conversation: convID, context: nextAgentRun)
                }
            }
            pump.cancel()
        }
    }

    private func finish(conversation id: UUID, text: String, speed: Double?,
                        mtpAccept: Double? = nil, timings: ChatTimings? = nil,
                        toolCalls: [ChatToolCall] = [], interim: String? = nil) {
        if let i = conversations.firstIndex(where: { $0.id == id }) {
            if let j = conversations[i].messages.indices.last,
               conversations[i].messages[j].role == "assistant" {
                if text.isEmpty && toolCalls.isEmpty {
                    conversations[i].messages.removeLast()
                    Self.clampSummary(&conversations[i])
                } else {
                    conversations[i].messages[j].content = text
                    conversations[i].messages[j].interim = interim
                    conversations[i].messages[j].genSpeed = speed
                    conversations[i].messages[j].mtpAccept = mtpAccept
                    conversations[i].messages[j].timings = timings
                    conversations[i].messages[j].toolCalls = toolCalls.isEmpty ? nil : toolCalls
                    conversations[i].messages[j].model = Self.replyModel()
                    if toolCalls.isEmpty { Self.carryDrawnMap(&conversations[i], to: j) }
                }
            }
            conversations[i].updated = Date()
        }
        // Publish the completed transcript before replacing StreamingBubble.
        // Otherwise SwiftUI can briefly create and retain an empty bubble.
        generating = false
        generatingConvID = nil
        live.reset()
        task = nil
        watchdog?.cancel()
        watchdog = nil
        save()
    }

    private func beginToolPermissions(conversation id: UUID, context: AgentRunContext) {
        guard context.remainingTurns > 0 else {
            agentContext = context
            pendingAgentContinuation = PendingAgentContinuation(conversationID: id)
            return
        }
        agentContext = context
        advanceToolPermissions(conversation: id)
    }

    private func advanceToolPermissions(conversation id: UUID) {
        if queuedMessage?.conversationID == id, let context = agentContext {
            interruptPendingToolCalls(conversation: id)
            deliverQueuedMessage(conversation: id, context: context)
            return
        }
        guard let conversationIndex = conversations.firstIndex(where: { $0.id == id }),
              let messageIndex = conversations[conversationIndex].messages.lastIndex(where: {
                  $0.role == "assistant" && !($0.toolCalls ?? []).isEmpty
              }) else {
            agentContext = nil
            return
        }
        let message = conversations[conversationIndex].messages[messageIndex]
        if let call = message.toolCalls?.first(where: { $0.state == .pending }) {
            let info = agentContext?.tools.first(where: { $0.name == call.name })
            let request = PendingToolPermission(
                conversationID: id, messageID: message.id, callID: call.id,
                name: call.name, displayName: info?.displayName ?? call.name,
                arguments: call.arguments, writesData: info?.writesData ?? true,
                serverID: info?.mcpServerID,
                serverName: info?.mcpServerID.flatMap { serverID in
                    MCPServerStore.load().first(where: { $0.id == serverID })?.name
                })
            pendingToolPermission = request
            updateToolCall(request, state: .awaitingPermission)
            if ChatToolsService.isAlwaysAllowed(call.name, bundled: info?.mcpServerID == nil) {
                respondToToolPermission(.once)
            }
            return
        }

        guard var context = agentContext else { return }
        if context.mathGuard.next == .stop {
            // a second refused math call: what was validated is still stated, nothing else is computed
            if case .finalize(let note) = MathGrounding.stopStep(messages: conversations[conversationIndex].messages) {
                AppLog.chat.notice("math turn ends on its validated results")
                context.instruction = note
                context.finalizing = true
                agentContext = context
                stream(into: conversationIndex, port: context.port, temperature: context.temperature,
                       maxTokens: context.maxTokens, system: context.system, thinking: context.thinking,
                       sampling: context.sampling, modalities: context.modalities, agentRun: context)
                return
            }
            conversations[conversationIndex].messages.append(ChatMessage(
                role: "assistant", content: MathTranscriptionService.unresolvedMessage()))
            conversations[conversationIndex].updated = Date()
            agentContext = nil
            save()
            return
        }
        context.remainingTurns -= 1
        agentContext = context
        guard context.remainingTurns > 0 else {
            pendingAgentContinuation = PendingAgentContinuation(conversationID: id)
            return
        }
        stream(into: conversationIndex, port: context.port, temperature: context.temperature,
               maxTokens: context.maxTokens, system: context.system, thinking: context.thinking,
               sampling: context.sampling, modalities: context.modalities, agentRun: context)
    }

    func queueMessage(text: String, attachments: [ChatAttachment], images: [String]) {
        guard let conversationID = currentID,
              !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                || !attachments.isEmpty || !images.isEmpty else { return }
        queuedMessage = QueuedChatMessage(conversationID: conversationID, text: text,
                                          attachments: attachments, imageURIs: images)
        if !generating, pendingToolPermission?.conversationID == conversationID,
           let context = agentContext {
            interruptPendingToolCalls(conversation: conversationID)
            deliverQueuedMessage(conversation: conversationID, context: context)
        }
    }

    func cancelQueuedMessage() {
        queuedMessage = nil
    }

    private func interruptPendingToolCalls(conversation id: UUID) {
        pendingToolPermission = nil
        guard let i = conversations.firstIndex(where: { $0.id == id }),
              let j = conversations[i].messages.lastIndex(where: {
                  $0.role == "assistant" && !($0.toolCalls ?? []).isEmpty
              }) else { return }
        let interruption = "Tool execution was interrupted by a new user message."
        var resultMessages: [ChatMessage] = []
        for index in conversations[i].messages[j].toolCalls?.indices ?? 0..<0 {
            guard conversations[i].messages[j].toolCalls?[index].state == .pending
                    || conversations[i].messages[j].toolCalls?[index].state == .awaitingPermission else { continue }
            conversations[i].messages[j].toolCalls?[index].state = .denied
            conversations[i].messages[j].toolCalls?[index].result = interruption
            conversations[i].messages[j].toolCalls?[index].finishedAt = Date()
            if let call = conversations[i].messages[j].toolCalls?[index] {
                resultMessages.append(ChatMessage(role: "tool", content: interruption,
                                                  toolCallID: call.serverID ?? call.id.uuidString))
            }
        }
        conversations[i].messages[j].settleInterim()
        conversations[i].messages.append(contentsOf: resultMessages)
        save()
    }

    private func deliverQueuedMessage(conversation id: UUID, context: AgentRunContext) {
        guard let queued = queuedMessage, queued.conversationID == id,
              let i = conversations.firstIndex(where: { $0.id == id }) else { return }
        queuedMessage = nil
        pendingToolPermission = nil
        pendingAgentContinuation = nil
        agentContext = nil
        conversations[i].messages.append(ChatMessage(
            role: "user", content: queued.text,
            attachments: queued.attachments.isEmpty ? nil : queued.attachments,
            imageURIs: queued.imageURIs.isEmpty ? nil : queued.imageURIs))
        lastError = nil
        stream(into: i, port: context.port, temperature: context.temperature,
               maxTokens: context.maxTokens, system: context.system, thinking: context.thinking,
               sampling: context.sampling, modalities: context.modalities)
    }

    func respondToAgentContinuation(_ shouldContinue: Bool) {
        guard let pending = pendingAgentContinuation else { return }
        pendingAgentContinuation = nil
        lastError = nil
        guard shouldContinue, var context = agentContext,
              let conversationIndex = conversations.firstIndex(where: { $0.id == pending.conversationID }) else {
            agentContext = nil
            return
        }
        context.remainingTurns = Self.configuredAgentTurnLimit
        agentContext = context
        stream(into: conversationIndex, port: context.port, temperature: context.temperature,
               maxTokens: context.maxTokens, system: context.system, thinking: context.thinking,
               sampling: context.sampling, modalities: context.modalities, agentRun: context)
    }

    func respondToToolPermission(_ decision: ToolPermissionDecision) {
        guard let request = pendingToolPermission else { return }
        pendingToolPermission = nil
        if decision == .deny {
            let result = request.name == ChatRoadRoute.toolName ? ChatRoadRoute.declined : "Tool execution was denied by the user."
            completeToolCall(request, result: result, state: .denied)
            advanceToolPermissions(conversation: request.conversationID)
            return
        }
        if decision == .always {
            ChatToolsService.allowAlways(request.name)
        } else if decision == .alwaysServer, let serverID = request.serverID,
                  let context = agentContext {
            for tool in context.tools where tool.mcpServerID == serverID {
                ChatToolsService.allowAlways(tool.name)
            }
        }
        updateToolCall(request, state: .running, startedAt: Date())
        task = Task { [weak self] in
            do {
                let arguments = try ChatToolsService.parseArguments(request.arguments)
                guard let context = self?.agentContext else { return }
                guard Self.isDispatchable(request.name, among: context.tools) else {
                    self?.completeToolCall(request,
                                           result: "The tool \(request.name) is not enabled in this conversation.",
                                           state: .failed)
                    self?.advanceToolPermissions(conversation: request.conversationID)
                    return
                }
                let result: ToolExecutionResult
                if let tool = context.tools.first(where: { $0.name == request.name }),
                   let serverID = tool.mcpServerID, let remoteName = tool.remoteName {
                    result = try await ToshMCPService.shared.call(
                        serverID: serverID, name: remoteName, arguments: arguments)
                } else if request.name == JavaScriptSandboxService.toolName {
                    result = await JavaScriptSandboxService.execute(arguments: arguments)
                } else if ChatMemoryService.toolNames.contains(request.name) {
                    result = await MainActor.run {
                        self?.runMemoryTool(request.name, arguments: arguments)
                            ?? ToolExecutionResult(content: "No open conversation.", isError: true)
                    }
                } else if request.name == ChatMapTool.toolName {
                    result = await MainActor.run {
                        self?.drawMap(arguments: arguments, for: request)
                            ?? ToolExecutionResult(content: "No open conversation.", isError: true)
                    }
                } else if request.name == ChatRoadRoute.toolName {
                    let routed = await ChatRoadRoute.route(arguments: arguments, loc: Localizer())
                    await MainActor.run { self?.attachMap(routed.map, for: request) }
                    result = routed.result
                } else if request.name == "exec_shell_command" {
                    result = try await ChatToolsService.executeStreaming(
                        name: request.name, arguments: arguments, port: context.port,
                        workingDirectory: context.workingDirectory
                    ) { [weak self] partial in
                        await MainActor.run { self?.updateToolCallResult(request, result: partial) }
                    }
                } else if MathTranscriptionService.isMathTool(request.name) {
                    let source = await MainActor.run { () -> [String: Any]? in
                        guard let messages = self?.conversations.first(where: { $0.id == request.conversationID })?.messages
                        else { return nil }
                        return MathTranscriptionService.source(messages: messages)
                    }
                    result = try await MathTranscriptionService.execute(
                        name: request.name, arguments: arguments, source: source, port: context.port,
                        workingDirectory: context.workingDirectory)
                } else {
                    result = try await ChatToolsService.execute(
                        name: request.name, arguments: arguments, port: context.port,
                        workingDirectory: context.workingDirectory)
                }
                guard !Task.isCancelled else { return }
                self?.agentContext?.mathGuard.record(tool: request.name, result: result.content)
                self?.completeToolCall(request, result: result.content,
                                       state: result.isError ? .failed : .completed,
                                       imageURIs: result.imageURIs)
                self?.advanceToolPermissions(conversation: request.conversationID)
            } catch {
                guard !Task.isCancelled else { return }
                self?.completeToolCall(request, result: error.localizedDescription, state: .failed)
                self?.advanceToolPermissions(conversation: request.conversationID)
            }
        }
    }

    private func updateToolCall(_ request: PendingToolPermission, state: ChatToolCallState,
                                startedAt: Date? = nil) {
        guard let i = conversations.firstIndex(where: { $0.id == request.conversationID }),
              let j = conversations[i].messages.firstIndex(where: { $0.id == request.messageID }),
              let k = conversations[i].messages[j].toolCalls?.firstIndex(where: { $0.id == request.callID })
        else { return }
        conversations[i].messages[j].toolCalls?[k].state = state
        if let startedAt { conversations[i].messages[j].toolCalls?[k].startedAt = startedAt }
        save()
    }

    private func completeToolCall(_ request: PendingToolPermission, result: String,
                                  state: ChatToolCallState, imageURIs: [String] = []) {
        guard let i = conversations.firstIndex(where: { $0.id == request.conversationID }),
              let j = conversations[i].messages.firstIndex(where: { $0.id == request.messageID }),
              let k = conversations[i].messages[j].toolCalls?.firstIndex(where: { $0.id == request.callID })
        else { return }
        let accepted = state == .completed && ToolResultStatus.acceptedOnly(result)
        conversations[i].messages[j].toolCalls?[k].state = state
        conversations[i].messages[j].toolCalls?[k].result = result
        conversations[i].messages[j].toolCalls?[k].accepted = accepted ? true : nil
        conversations[i].messages[j].toolCalls?[k].finishedAt = Date()
        conversations[i].messages[j].settleInterim()
        let serverID = conversations[i].messages[j].toolCalls?[k].serverID ?? request.callID.uuidString
        // The card keeps the whole output; only what the model reads is capped.
        conversations[i].messages.append(ChatMessage(role: "tool",
                                                     content: (accepted ? ToolResultStatus.note : "") + ToolResultLimit.apply(result),
                                                     toolCallID: serverID,
                                                     imageURIs: imageURIs.isEmpty ? nil : imageURIs))
        conversations[i].updated = Date()
        save()
    }

    private func updateToolCallResult(_ request: PendingToolPermission, result: String) {
        guard let i = conversations.firstIndex(where: { $0.id == request.conversationID }),
              let j = conversations[i].messages.firstIndex(where: { $0.id == request.messageID }),
              let k = conversations[i].messages[j].toolCalls?.firstIndex(where: { $0.id == request.callID })
        else { return }
        conversations[i].messages[j].toolCalls?[k].result = result
    }

    // MARK: KV slot persistence

    /// Read live from defaults so toggling it in Settings takes effect next turn.
    nonisolated var slotPersistEnabled: Bool {
        guard !headless else { return false }
        let d = UserDefaults.standard
        guard d.bool(forKey: SettingsKeys.persistCache) else { return false }
        guard d.object(forKey: SettingsKeys.faAmd) as? Bool ?? ServerSettings.defaultFaAmd else { return false }
        // Only an actually loaded projector blocks slot save/restore; with the
        // vision eye off the model runs text-only and persistence works.
        guard d.object(forKey: SettingsKeys.loadVision) as? Bool ?? true else { return true }
        return ServerSettings.mmprojPath(forModel: d.string(forKey: SettingsKeys.modelPath) ?? "") == nil
    }

    nonisolated private static func slotFile(_ id: UUID) -> String { "\(id.uuidString).bin" }

    /// POST /slots/0?action=save|restore (best-effort; a missing file on restore
    /// just means a cold prefill, which is harmless).
    nonisolated private func slotAction(_ action: String, convID: UUID, port: Int) async {
        guard var comps = URLComponents(string: "http://127.0.0.1:\(port)/slots/0") else { return }
        comps.queryItems = [URLQueryItem(name: "action", value: action)]
        guard let url = comps.url else { return }
        let filename = Self.slotFile(convID)
        for attempt in 1...3 {
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            if let key = ServerSettings.activeAPIKey() {
                req.setValue("Bearer " + key, forHTTPHeaderField: "Authorization")
            }
            guard let body = try? JSONSerialization.data(withJSONObject: ["filename": filename]) else {
                AppLog.chat.warning("slot \(action) attempt \(attempt): JSON encoding failed for \(convID.uuidString)")
                if attempt < 3 { try? await Task.sleep(for: .milliseconds(200)) }
                continue
            }
            req.httpBody = body
            do {
                let (_, response) = try await NetworkManager.session.data(for: req)
                // The response was being discarded, so a 500 from the engine —
                // slot unsupported, KV type mismatch, filename rejected — took the
                // same path as success. The caller then marked the slot as holding
                // this conversation, and the conversation never regained its KV
                // reuse again: every turn re-prefilled from scratch, with the
                // cache switch visibly on and nothing said.
                if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
                    AppLog.chat.warning("slot \(action) attempt \(attempt) for \(convID.uuidString): HTTP \(http.statusCode)")
                    if attempt < 3 { try? await Task.sleep(for: .milliseconds(200)) }
                    continue
                }
                if attempt > 1 {
                    AppLog.chat.info("slot \(action) succeeded on attempt \(attempt) for \(convID.uuidString)")
                }
                return
            } catch {
                AppLog.chat.warning("slot \(action) attempt \(attempt) failed for \(convID.uuidString): \(error.localizedDescription)")
                if attempt < 3 { try? await Task.sleep(for: .milliseconds(200)) }
            }
        }
        AppLog.chat.error("slot \(action) failed after 3 attempts for \(convID.uuidString)")
    }

    /// Before a turn: if slot 0 doesn't already hold this conversation, restore
    /// its persisted KV so only the new tokens get prefilled.
    func prepareSlot(convID: UUID, port: Int) async {
        guard slotPersistEnabled, slotConvID != convID else { return }
        // No file yet (new conversation or KV layout change): skip the failing restore.
        let file = ServerSettings.primarySlotCacheDir.appendingPathComponent(Self.slotFile(convID))
        guard FileManager.default.fileExists(atPath: file.path) else { slotConvID = convID; return }
        await slotAction("restore", convID: convID, port: port)
        slotConvID = convID
    }

    /// After a turn completes: persist the conversation's KV to disk.
    nonisolated func saveSlot(convID: UUID, port: Int) async {
        guard slotPersistEnabled else { return }
        await slotAction("save", convID: convID, port: port)
    }

    /// Drop slot files with no matching conversation (deleted while disabled, or
    /// left over). Bounds disk use to the conversations that still exist.
    private func pruneOrphanSlots() {
        let dir = ServerSettings.primarySlotCacheDir
        guard let files = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) else { return }
        let ids = Set(conversations.map { $0.id.uuidString })
        for f in files where f.pathExtension == "bin" {
            let base = f.deletingPathExtension().lastPathComponent
            // Only prune per-conversation slot files (named by UUID); leave other
            // files like the external-client prefix (external.bin) untouched.
            guard UUID(uuidString: base) != nil else { continue }
            if !ids.contains(base) { try? FileManager.default.removeItem(at: f) }
        }
    }

    // MARK: stall watchdog

    private func startWatchdog(_ stream: StreamBuffer) {
        watchdog?.cancel()
        watchdog = Task { [weak self] in
            while true {
                try? await Task.sleep(for: .seconds(5))
                guard let self, !Task.isCancelled, self.generating else { return }
                if stream.stalled() {
                    self.handleStreamStall(reason: stream.stallReport())
                    return
                }
            }
        }
    }

    /// The engine stopped producing tokens while alive: treat it as a driver
    /// deadlock, stop the engine to free its memory, and tell the user.
    private func handleStreamStall(reason: String) {
        AppLog.chat.error("stream stalled, \(reason, privacy: .public); stopping engine")
        task?.cancel()
        task = nil
        watchdog = nil
        ServerManager.shared.active.note("the chat stopped the engine: \(reason)")
        ServerManager.shared.active.stop()
        lastError = Self.stallMessage(moe: ServerSettings.modelIsMoE(
            at: UserDefaults.standard.string(forKey: SettingsKeys.modelPath) ?? ""))
        // The turn is over here, not merely paused: a call left in `.pending`
        // would strand its card in the transcript with nothing left to settle it.
        if let id = generatingConvID ?? currentID { interruptPendingToolCalls(conversation: id) }
        generating = false
        generatingConvID = nil
        live.reset()
        save()
    }

    nonisolated static func stallMessage(moe: Bool) -> String {
        moe
            ? "El motor dejó de responder y se detuvo para liberar memoria. Suele pasar con modelos MoE grandes en GPU AMD: usa un modelo denso (8B) o sube 'Expertos MoE en CPU'. / The engine stopped responding and was stopped to free memory. This happens with large MoE models on AMD GPUs: use a dense model (8B) or raise 'MoE experts on CPU'."
            : "El motor dejó de responder y se detuvo para liberar memoria. / The engine stopped responding and was stopped to free memory."
    }

    /// The set advertised to the model is the allowlist for what may run. A call
    /// naming anything else is either a hallucination or a tool a filter meant to
    /// hide, and must not reach the engine: `ChatToolsService.execute` posts the
    /// bare name, so the settings filters that build `availableTools` would
    /// otherwise only affect what the model is shown.
    nonisolated static func isDispatchable(_ name: String, among tools: [BuiltinToolInfo]) -> Bool {
        tools.contains { $0.name == name }
    }

    /// Tools the chat runs itself, beyond the math ones the agent covers; the map tools never count, so turning
    /// them on takes no turn away from the server agent.
    nonisolated static func hasOwnTools(_ tools: [BuiltinToolInfo]) -> Bool {
        tools.contains {
            ![ChatMapTool.toolName, ChatRoadRoute.toolName].contains($0.name)
                && !(MathTranscriptionService.isMathTool($0.name) && ChatToolsService.isAlwaysAllowed($0.name, bundled: $0.mcpServerID == nil))
        }
    }

    /// The agent ran nothing and left the turn to the chat.
    nonisolated static func agentDeclined(_ meta: [String: Any]?) -> Bool {
        meta?["version"] as? Int == 1 && meta?["outcome"] as? String == "declined"
    }

    // MARK: auto-compaction

    /// The conversation as the server agent takes it: what the user and the answers said. Tool calls
    /// stay out, since the agent refuses them: the tools run on the server. Only the last request carries
    /// its images and audio; an agent that cannot use them hands the turn back.
    nonisolated static func agentHistory(system: String, summary: String?, messages: [ChatMessage], from start: Int,
                                         modalities: ModelModalities? = nil, kept: [String]? = nil) -> [[String: Any]] {
        var sys = system.trimmingCharacters(in: .whitespaces)
        if let earlier = summarySystem(summary, kept: kept) {
            sys += (sys.isEmpty ? "" : "\n\n") + earlier
        }
        var history: [[String: Any]] = sys.isEmpty ? [] : [["role": "system", "content": sys]]
        let last = messages.lastIndex { $0.role == "user" }
        for (index, message) in messages.enumerated() where index >= min(max(0, start), messages.count) {
            if message.role == "user" {
                let parts = index == last ? mediaParts(message, text: message.wireContent, modalities: modalities) : nil
                history.append(["role": "user", "content": parts ?? message.wireContent])
            } else if message.role == "assistant", (message.toolCalls ?? []).isEmpty {
                let body = message.parts.body.trimmingCharacters(in: .whitespacesAndNewlines)
                if !body.isEmpty { history.append(["role": "assistant", "content": body]) }
            }
        }
        return history
    }

    nonisolated static func requestHistory(system: String, summary: String?,
                                           messages: [ChatMessage], from start: Int,
                                           archived: [ArchivedBlock]? = nil,
                                           modalities: ModelModalities? = nil,
                                           kept: [String]? = nil, trimBefore: Int = 0) -> [[String: Any]] {
        var history: [[String: Any]] = []
        var sys = system.trimmingCharacters(in: .whitespaces)
        if let earlier = summarySystem(summary, kept: kept) {
            sys += (sys.isEmpty ? "" : "\n\n") + earlier
        }
        if !sys.isEmpty { history.append(["role": "system", "content": sys]) }
        let safeStart = min(max(0, start), messages.count)
        let skipped = ChatMemoryService.archivedIndices(archived)
        history += messages[safeStart...].enumerated().compactMap { offset, m -> [String: Any]? in
            guard !skipped.contains(safeStart + offset) else { return nil }
            // in a conversation near the end of its context, older turns go without their media and with their tool
            // results cut down, before the summary takes them
            let trimmed = safeStart + offset < trimBefore
            if m.role == "tool", let callID = m.toolCallID {
                guard !trimmed else {
                    return ["role": "tool", "tool_call_id": callID, "content": ToolResultLimit.shortened(m.content)]
                }
                guard let uris = m.imageURIs, !uris.isEmpty, modalities?.vision != false else {
                    return ["role": "tool", "tool_call_id": callID, "content": m.content]
                }
                var parts: [[String: Any]] = [["type": "text", "text": m.content]]
                parts += uris.map { ["type": "image_url", "image_url": ["url": $0]] }
                return ["role": "tool", "tool_call_id": callID, "content": parts]
            }
            let text = m.role == "assistant" ? m.parts.body : m.wireContent
            if m.role == "assistant", let calls = m.toolCalls, !calls.isEmpty {
                // the engine rejects the whole request over one call whose arguments are not a JSON object,
                // as when the model cut it short; the call's result already tells it that it failed
                let payload: [[String: Any]] = calls.map { call in
                    ["id": call.serverID ?? call.id.uuidString,
                     "type": "function",
                     "function": ["name": call.name,
                                  "arguments": (try? ChatToolsService.parseArguments(call.arguments)) == nil ? "{}" : call.arguments]]
                }
                let said = [text, m.settledInterim ?? ""].filter { !$0.isEmpty }.joined(separator: "\n\n")
                return ["role": "assistant", "content": said, "tool_calls": payload]
            }
            guard m.role != "assistant" || !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            else { return nil }
            if m.role == "user", trimmed, mediaParts(m, text: text, modalities: modalities) != nil {
                return ["role": m.role, "content": text + "\n\n" + mediaLeftOut]
            }
            if m.role == "user", let parts = mediaParts(m, text: text, modalities: modalities) {
                return ["role": m.role, "content": parts]
            }
            return ["role": m.role, "content": text]
        }
        return history
    }

    nonisolated static let keptHeader = "Kept from earlier answers, as written:"
    nonisolated static let mediaLeftOut = "[The images, audio or video sent with this message earlier are not sent again, to save context.]"
    /// How many of the lines an agent marked are kept through summaries, newest first.
    nonisolated static let keptLimit = 20

    /// The part of the system message that stands for the summarized messages: their summary, then what the agent
    /// marked to keep of its answers, as written, which the agent finds its own state by.
    nonisolated static func summarySystem(_ summary: String?, kept: [String]?) -> String? {
        var parts: [String] = []
        if let summary, !summary.isEmpty { parts.append("Summary of the earlier part of this conversation:\n" + summary) }
        if let kept, !kept.isEmpty { parts.append(keptHeader + "\n" + kept.joined(separator: "\n---\n")) }
        return parts.isEmpty ? nil : parts.joined(separator: "\n\n")
    }

    /// Where older turns start going without media and with shorter tool results: before the last two exchanges,
    /// once the conversation passes 85% of the context; nowhere before that.
    nonisolated static func trimStart(_ c: Conversation, limit: Int, toolTokens: Int = 0) -> Int {
        guard limit > 0, Double(contextForDecisions(c, toolTokens: toolTokens)) > 0.85 * Double(limit) else { return 0 }
        let users = c.messages.indices.filter { c.messages[$0].role == "user" }
        return users.count >= 2 ? users[users.count - 2] : 0
    }

    func keepLines(_ text: String, conversation id: UUID) {
        guard let i = conversations.firstIndex(where: { $0.id == id }),
              let j = conversations[i].messages.indices.last, conversations[i].messages[j].role == "assistant" else { return }
        conversations[i].messages[j].kept = text
        save()
    }

    /// A user turn with images, audio or video as the OpenAI multimodal content array (text part + media
    /// parts), or nil when the model takes none of them and it stays a plain string.
    nonisolated static func mediaParts(_ m: ChatMessage, text: String, modalities: ModelModalities?) -> [[String: Any]]? {
        let media = m.attachments?.filter { $0.mediaKind != nil && $0.base64Payload != nil } ?? []
        guard !(m.imageURIs ?? []).isEmpty || !media.isEmpty else { return nil }
        var parts: [[String: Any]] = []
        if !text.isEmpty { parts.append(["type": "text", "text": text]) }
        if modalities?.vision != false {
            for uri in m.imageURIs ?? [] {
                parts.append(["type": "image_url", "image_url": ["url": uri]])
            }
        }
        for attachment in media {
            guard let data = attachment.base64Payload else { continue }
            if attachment.mediaKind == "audio" {
                guard modalities?.audio != false else { continue }
                parts.append(["type": "input_audio",
                              "input_audio": ["data": data, "format": attachment.audioInputFormat]])
            } else if modalities?.video != false {
                parts.append(["type": "input_video",
                              "input_video": ["data": data, "format": attachment.videoInputFormat]])
            }
        }
        return parts.contains { $0["type"] as? String != "text" } ? parts : nil
    }

    /// Plain text of a message's content, whether it's a string or the
    /// multimodal parts array. Used to detect a typed /no_think | /think switch.
    private static func messageText(_ content: Any?) -> String {
        if let s = content as? String { return s }
        if let parts = content as? [[String: Any]] {
            return parts.compactMap { $0["text"] as? String }.joined(separator: " ")
        }
        return ""
    }

    nonisolated static func compactionCutoff(messages: [ChatMessage], alreadyCompacted: Int,
                                             keepTokens: Int = 0) -> Int? {
        var cutoff = messages.count - 4
        if keepTokens > 0 {
            var kept = 0
            var i = messages.count - 1
            while i >= 0, kept < keepTokens {
                kept += messages[i].estimatedTokens
                i -= 1
            }
            cutoff = min(cutoff, i + 1)
        }
        while cutoff > 0 && messages[cutoff].role != "user" { cutoff -= 1 }
        guard cutoff >= alreadyCompacted + 2 else { return nil }
        return cutoff
    }


    /// A map a tool call of this turn drew goes under the answer: the call itself is shown in a block of tools,
    /// which draws no map.
    nonisolated static func carryDrawnMap(_ conversation: inout Conversation, to answer: Int) {
        let start = (conversation.messages[..<answer].lastIndex { $0.role == "user" } ?? -1) + 1
        var layers: [ChatMap.Layer] = []
        for k in start..<answer where conversation.messages[k].role == "assistant" {
            if let map = conversation.messages[k].map {
                layers += map.layers
                conversation.messages[k].map = nil
            }
        }
        guard !layers.isEmpty else { return }
        conversation.messages[answer].map = ChatMap(layers: (conversation.messages[answer].map?.layers ?? []) + layers)
    }

    /// Draws the map the model asked for on the message that asked for it; the answer takes it when it ends.
    private func drawMap(arguments: [String: Any], for request: PendingToolPermission) -> ToolExecutionResult {
        let conversation = conversations.first(where: { $0.id == request.conversationID })
        let asked = conversation?.messages.last(where: { $0.role == "user" })?.content ?? ""
        let drawn = ChatMapTool.draw(arguments: arguments, loc: Localizer(), request: asked)
        attachMap(drawn.map, for: request)
        return drawn.result
    }

    /// Adds a tool's layers to the message that called it, beside those of another call of the same message.
    private func attachMap(_ map: ChatMap?, for request: PendingToolPermission) {
        guard let map, let i = conversations.firstIndex(where: { $0.id == request.conversationID }),
              let j = conversations[i].messages.firstIndex(where: { $0.id == request.messageID }) else { return }
        conversations[i].messages[j].map = ChatMap(layers: (conversations[i].messages[j].map?.layers ?? []) + map.layers)
        save()
    }

    func runMemoryTool(_ name: String, arguments: [String: Any]) -> ToolExecutionResult {
        guard ChatMemoryService.isEnabled else {
            return ToolExecutionResult(content: "Conversation memory tools are turned off.", isError: true)
        }
        guard let i = currentIndex else {
            return ToolExecutionResult(content: "No open conversation.", isError: true)
        }
        switch name {
        case ChatMemoryService.listName:   return memoryList(i)
        case ChatMemoryService.archiveName: return memoryArchive(i, arguments: arguments)
        case ChatMemoryService.recallName:  return memoryRecall(i, arguments: arguments)
        default:
            return ToolExecutionResult(content: "Unknown memory tool.", isError: true)
        }
    }

    private func memoryList(_ i: Int) -> ToolExecutionResult {
        let c = conversations[i]
        let skipped = ChatMemoryService.archivedIndices(c.archived)
        var lines: [String] = []
        if let covered = c.summarizedCount, covered > 0 {
            lines.append("0-\(covered - 1): already summarized, cannot be archived")
        }
        for (index, m) in c.messages.enumerated() where index >= (c.summarizedCount ?? 0) {
            let text = m.role == "assistant" ? m.parts.body : m.wireContent
            let state = skipped.contains(index) ? " [archived]" : ""
            lines.append("\(index) \(m.role)\(state): \(ChatMemoryService.preview(text))")
        }
        if let blocks = c.archived, !blocks.isEmpty {
            lines.append("")
            lines.append("Archived ranges:")
            for b in blocks { lines.append("  \(b.from)-\(b.to - 1): \(b.note)") }
        }
        return ToolExecutionResult(content: lines.joined(separator: "\n"), isError: false)
    }

    private func memoryArchive(_ i: Int, arguments: [String: Any]) -> ToolExecutionResult {
        guard let from = (arguments["from_index"] as? NSNumber)?.intValue,
              let to = (arguments["to_index"] as? NSNumber)?.intValue else {
            return ToolExecutionResult(content: "from_index and to_index are required.", isError: true)
        }
        let note = (arguments["note"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let d = UserDefaults.standard
        let limit = d.object(forKey: SettingsKeys.ctx) == nil ? 16384 : d.integer(forKey: SettingsKeys.ctx)
        let used = Self.contextForDecisions(conversations[i], toolTokens: toolTokens)
        if let percent = ChatMemoryService.archiveRefusal(used: used, limit: limit) {
            return ToolExecutionResult(
                content: "Not archived: the context is \(percent)% full, so every turn still fits. Answer from the conversation.",
                isError: true)
        }
        guard let range = ChatMemoryService.validate(from: from, to: to,
                                                     messageCount: conversations[i].messages.count,
                                                     summarized: conversations[i].summarizedCount ?? 0) else {
            return ToolExecutionResult(
                content: "That range cannot be archived: it must be inside the conversation and leave the last exchange in place.",
                isError: true)
        }
        var blocks = conversations[i].archived ?? []
        blocks.append(ArchivedBlock(from: range.from, to: range.to,
                                    note: note.isEmpty ? "archived" : note))
        conversations[i].archived = blocks
        conversations[i].updated = Date()
        save()
        AppLog.chat.info("archived messages \(range.from)..<\(range.to)")
        // The turns leave the context here, so this is the one moment an external index can
        // still see them without reading the transcript file.
        MemoryArchiveHook.send(
            conversationID: conversations[i].id.uuidString,
            title: conversations[i].title,
            from: range.from, to: range.to,
            note: note.isEmpty ? "archived" : note,
            messages: conversations[i].messages[range.from..<range.to].enumerated().map {
                (index: range.from + $0.offset,
                 role: $0.element.role,
                 content: $0.element.role == "assistant" ? $0.element.parts.body : $0.element.wireContent)
            })
        let freed = conversations[i].messages[range.from..<range.to]
            .reduce(0) { $0 + $1.estimatedTokens }
        return ToolExecutionResult(
            content: "Archived turns \(range.from)-\(range.to - 1), about \(freed) tokens freed. Use memory_recall to bring them back.",
            isError: false)
    }

    private func memoryRecall(_ i: Int, arguments: [String: Any]) -> ToolExecutionResult {
        guard let query = (arguments["query"] as? String)?
                .trimmingCharacters(in: .whitespacesAndNewlines), !query.isEmpty else {
            return ToolExecutionResult(content: "query is required.", isError: true)
        }
        let limit = max(1, min(20, (arguments["max_results"] as? NSNumber)?.intValue ?? 4))
        let c = conversations[i]
        guard let blocks = c.archived, !blocks.isEmpty else {
            return ToolExecutionResult(content: "Nothing has been archived in this conversation.",
                                       isError: false)
        }
        var texts: [Int: String] = [:]
        for index in ChatMemoryService.archivedIndices(blocks) where index < c.messages.count {
            let m = c.messages[index]
            texts[index] = m.role == "assistant" ? m.parts.body : m.wireContent
        }
        let hits = ChatMemoryService.matches(query: query, in: blocks, texts: texts, limit: limit)
        guard !hits.isEmpty else {
            return ToolExecutionResult(content: "No archived turn matches \"\(query)\".", isError: false)
        }
        var out = ""
        for index in hits {
            let line = "[\(index)] \(c.messages[index].role): \(texts[index] ?? "")\n\n"
            if out.count + line.count > ChatMemoryService.maximumRecallCharacters { break }
            out += line
        }
        return ToolExecutionResult(content: out, isError: false)
    }

    private func compactIfNeeded(conversation id: UUID, port: Int) {
        let d = UserDefaults.standard
        let enabled = d.object(forKey: SettingsKeys.chatAutoCompact) == nil
            ? true : d.bool(forKey: SettingsKeys.chatAutoCompact)
        let limit = d.object(forKey: SettingsKeys.ctx) == nil
            ? 16384 : d.integer(forKey: SettingsKeys.ctx)
        guard enabled, !generating, !compacting, limit > 0,
              let i = conversations.firstIndex(where: { $0.id == id }),
              Double(Self.contextForDecisions(conversations[i], toolTokens: toolTokens)) / Double(limit) > 0.7
        else { return }
        let start = conversations[i].summarizedCount ?? 0
        guard let cutoff = Self.compactionCutoff(messages: conversations[i].messages,
                                                 alreadyCompacted: start,
                                                 keepTokens: limit / 4) else { return }
        compact(conversation: id, index: i, from: start, through: cutoff, port: port)
    }

    func compactCurrent(port: Int) {
        guard !generating, !compacting, let i = currentIndex,
              conversations[i].messages.last?.role == "assistant" else { return }
        let start = conversations[i].summarizedCount ?? 0
        let cutoff = conversations[i].messages.count
        guard cutoff > start else { return }
        compact(conversation: conversations[i].id, index: i,
                from: start, through: cutoff, port: port)
    }

    var canCompactCurrent: Bool {
        guard !generating, !compacting, let i = currentIndex,
              conversations[i].messages.last?.role == "assistant" else { return false }
        return conversations[i].messages.count > (conversations[i].summarizedCount ?? 0)
    }

    private func compact(conversation id: UUID, index i: Int,
                         from start: Int, through cutoff: Int, port: Int) {
        let prompt = Self.summaryPrompt(prior: conversations[i].summary, messages: conversations[i].messages[start..<cutoff],
                                        limit: Self.contextLimitSetting())

        compacting = true
        AppLog.chat.info("compacting conversation through message \(cutoff)")
        Task.detached(priority: .utility) { [weak self] in
            let summary = await Self.summarize(prompt: prompt, port: port)
            let store = self
            await MainActor.run {
                store?.applyCompaction(conversation: id, cutoff: cutoff, summary: summary)
            }
        }
    }

    /// Where `id` sits in `branches`, taking `hint` only when it really points there.
    ///
    /// The hint comes from a map shared by every conversation, so on a duplicated
    /// branch id it names a slot in whichever array wrote it last. Checking the id
    /// at that slot — not just that the slot is in range — is what makes the hit
    /// trustworthy: in range but holding a different branch would have put the
    /// transcript on the wrong one, and out of range dropped the conversation
    /// silently. Both fall back to the scan, which is the previous behaviour.
    nonisolated static func branchSlot(_ id: UUID, in branches: [ChatBranch], hint: Int?) -> Int? {
        if let hint, branches.indices.contains(hint), branches[hint].id == id { return hint }
        return branches.firstIndex(where: { $0.id == id })
    }

    private func applyCompaction(conversation id: UUID, cutoff: Int, summary: String?) {
        compacting = false
        guard let summary, let i = conversations.firstIndex(where: { $0.id == id }),
              cutoff <= conversations[i].messages.count else { return }
        let start = min(conversations[i].summarizedCount ?? 0, cutoff)
        let marked = conversations[i].messages[start..<cutoff].compactMap(\.kept).filter { !$0.isEmpty }
        conversations[i].kept = Array(((conversations[i].kept ?? []) + marked).suffix(Self.keptLimit))
        conversations[i].summary = summary
        conversations[i].summarizedCount = cutoff
        // the server's count was of the conversation before the summary: the meter estimates until the next turn
        conversations[i].contextUsed = nil
        conversations[i].contextUsedAt = nil
        save()
    }

    /// The messages a summary is asked for, each cut to its share of half the context when together they would not
    /// fit: a summary that fails for being too long leaves the conversation as full as it was.
    nonisolated static func summaryPrompt(prior: String?, messages: ArraySlice<ChatMessage>, limit: Int) -> String {
        var prompt = ""
        if let prior, !prior.isEmpty { prompt += "Previous summary:\n" + prior + "\n\n" }
        prompt += "Conversation to summarize:\n\n"
        let texts = messages.map { ($0.role == "user" ? "User: " : "Assistant: ") + ($0.role == "assistant" ? $0.parts.body : $0.content) }
        // four characters a token, half the context for the messages
        let budget = max(2000, limit * 2 - prompt.count)
        let total = texts.reduce(0) { $0 + $1.count }
        let share = total > budget ? max(200, budget / max(1, texts.count)) : Int.max
        for text in texts {
            prompt += (text.count > share ? String(text.prefix(share * 2 / 3)) + " […] " + String(text.suffix(share / 3)) : text)
                + "\n\n"
        }
        return prompt
    }

    /// Non-streamed completion that condenses old turns. Returns nil on any
    /// failure; compaction is then retried after the next exchange.
    nonisolated private static func summarize(prompt: String, port: Int) async -> String? {
        guard let url = URL(string: "http://127.0.0.1:\(port)/v1/chat/completions") else { return nil }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("off", forHTTPHeaderField: "X-Tosh-Agent")
        if let key = ServerSettings.activeAPIKey() {
            req.setValue("Bearer " + key, forHTTPHeaderField: "Authorization")
        }
        let instructions = "You summarize conversations. Write a compact summary (at most ~250 words) of the conversation below, in the same language the conversation itself uses. Preserve key facts, decisions, names, numbers, code references and pending questions. Reply with the summary only."
        var body: [String: Any] = [
            "messages": [["role": "system", "content": instructions],
                         ["role": "user", "content": prompt]],
            "stream": false,
            "temperature": 0.3,
            "max_tokens": 512,
            "chat_template_kwargs": ["enable_thinking": false],
        ]
        if let model = ServerSettings.activeRouterModel() { body["model"] = model }
        req.httpBody = try? JSONSerialization.data(withJSONObject: body)
        guard let (data, response) = try? await NetworkManager.session.data(for: req),
              (response as? HTTPURLResponse)?.statusCode == 200,
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let choices = obj["choices"] as? [[String: Any]],
              let message = choices.first?["message"] as? [String: Any],
              let content = message["content"] as? String else {
            AppLog.chat.error("compaction summarize request failed")
            return nil
        }
        // Reasoning models may emit a think block anyway; keep only the body.
        let text = ChatMessage(role: "assistant",
                               content: content.trimmingCharacters(in: .whitespacesAndNewlines)).parts.body
        return text.isEmpty ? nil : text
    }

    /// Maps llama-server HTTP errors ({"error":{"message":…}}) to readable,
    /// actionable text, following the same bilingual style as Server.diagnose.
    nonisolated static func describeServerError(status: Int, body: String) -> String {
        var message = body
        if let data = body.data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let err = obj["error"] as? [String: Any],
           let m = err["message"] as? String {
            if let told = failureMessage(err) { return told }
            message = m
        }
        if message.lowercased().contains("reasoning effort")
            || message.lowercased().contains("reasoning_effort") {
            return "El modelo no acepta ese esfuerzo de razonamiento; elige otro o «Predeterminado del modelo» en los ajustes del chat. El motor respondió: \(message.prefix(200)) / the model does not accept that reasoning effort; pick another one or “Model default” in the chat settings. The engine answered: \(message.prefix(200))"
        }
        // only the engine's own wording: other errors may quote the model's text, which can say anything
        if message.range(of: #"(?i)^(the )?(request|input) .{0,40}(exceeds the available|is larger than the max) context size|^context size has been exceeded"#,
                         options: .regularExpression) != nil {
            return "Contexto lleno: el mensaje, los archivos adjuntos y el historial juntos superan el contexto. Sube el contexto en Ajustes, adjunta menos o inicia un chat nuevo / context full: your message, attached files and history together exceed the context. Raise the context size in Settings, attach less, or start a new chat"
        }
        // std::bad_function_call comes from both a context overflow on a tool turn
        // and a missing ffmpeg/ffprobe on video; name both, not just video.
        if message.contains("bad_function_call") {
            return "La solicitud falló. Con herramientas activas suele ser que el archivo o la conversación superan el contexto: súbelo en Ajustes o usa un archivo más pequeño. Si adjuntaste un video, verifica que ffmpeg y ffprobe estén disponibles / the request failed. With tools enabled this is usually the file or conversation exceeding the context: raise it in Settings or use a smaller file. If you attached a video, make sure ffmpeg and ffprobe are available"
        }
        return "HTTP \(status): \(message.prefix(300))"
    }

    nonisolated static func errorObject(_ body: String) -> [String: Any]? {
        guard let data = body.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        return object["error"] as? [String: Any]
    }

    nonisolated static func isGPUFailure(_ error: [String: Any]?) -> Bool {
        guard let error else { return false }
        return error["type"] as? String == "engine_gpu_error"
            || (error["message"] as? String ?? "").range(of: #"(?i)^compute error|error state|kIOAccel|failed to process mtmd"#,
                                                        options: .regularExpression) != nil
    }

    /// What the user is told after a GPU failure: whether the server restarts, or already did so too recently to again.
    nonisolated static func gpuFailureMessage(told: String?, outlook: GPURecovery.Outlook) -> String {
        let loc = Localizer()
        let failure = told ?? loc.t("El motor falló en la GPU mientras procesaba la petición, así que no terminó.",
                                    "The engine failed on the GPU while processing the request, so it did not finish.")
        let next = outlook == .restarting
            ? loc.t("El servidor se reinicia solo; vuelve a enviar el mensaje cuando esté listo.",
                    "The server restarts by itself; send the message again once it is ready.")
            : loc.t("El servidor ya se reinició solo por un fallo de la GPU hace menos de 10 minutos, así que esta vez no: reinícialo desde el panel del servidor y vuelve a enviar el mensaje.",
                    "The server already restarted by itself after a GPU failure less than 10 minutes ago, so it does not this time: restart it from the server panel and send the message again.")
        return failure + " " + next
    }

    nonisolated static func cutConnectionMessage() -> String {
        Localizer().t("La conexión con el servidor se cortó antes de que terminara la respuesta, así que está incompleta. Vuelve a enviar el mensaje.",
                      "The connection to the server was cut before the answer ended, so it is incomplete. Send the message again.")
    }

    nonisolated static func streamedError(from object: [String: Any]) -> String? {
        // JSONSerialization hands back NSNull for an explicit `"error": null`,
        // which is not nil — every branch below would fall through to the generic
        // message and throw, so a chunk that merely reports no error ended the
        // whole stream. JavaScriptSandboxService already guards this way.
        guard let error = object["error"], !(error is NSNull) else { return nil }
        if let details = error as? [String: Any],
           let message = details["message"] as? String, !message.isEmpty {
            return failureMessage(details) ?? message
        }
        if let message = error as? String, !message.isEmpty { return message }
        return "El motor interrumpió la respuesta / the engine interrupted the response"
    }

    /// The engine's own failures, by the type the server or its agent gives them: a request too large for the
    /// context and a GPU that failed while working. An agent's message already says it; the engine's raw one does not.
    nonisolated static func failureMessage(_ error: [String: Any]) -> String? {
        let loc = Localizer()
        let type = error["type"] as? String ?? ""
        let message = error["message"] as? String ?? ""
        // whether the server restarts is told where the failure reaches the chat, which knows the server
        if isGPUFailure(error) {
            return type == "engine_gpu_error" ? message
                : loc.t("El motor falló en la GPU mientras procesaba la petición, así que no terminó.",
                        "The engine failed on the GPU while processing the request, so it did not finish.")
        }
        if type == "exceed_context_size_error",
           let tokens = (error["n_prompt_tokens"] as? NSNumber)?.intValue, let context = (error["n_ctx"] as? NSNumber)?.intValue {
            return loc.t("La petición necesita %@ tokens pero el contexto admite %@: el mensaje, los adjuntos y el historial no caben. Si hay mensajes antiguos, la app los resume ahora y puedes volver a enviar el mensaje; si no, sube el contexto en Ajustes, adjunta menos o inicia un chat nuevo.",
                         "The request needs %@ tokens but the context holds %@: the message, attachments and history do not fit. If there are older messages, the app summarizes them now and the message can be sent again; otherwise raise the context size in Settings, attach less, or start a new chat.",
                         String(tokens), String(context))
        }
        return nil
    }

    nonisolated static func contextTokens(_ error: [String: Any]?) -> Int? {
        guard let error, error["type"] as? String == "exceed_context_size_error" else { return nil }
        return (error["n_prompt_tokens"] as? NSNumber)?.intValue
    }

    nonisolated static func contextLimitSetting() -> Int {
        let d = UserDefaults.standard
        return d.object(forKey: SettingsKeys.ctx) == nil ? 16384 : d.integer(forKey: SettingsKeys.ctx)
    }

    /// Whether an answer stopped for "length" ran out of context rather than of its own limit: it did not write as
    /// many tokens as it was allowed, or it filled the context, which the engine stops at one token before the end.
    nonisolated static func cutByContext(usage: (prompt: Int, completion: Int)?, maxTokens: Int, context: Int) -> Bool {
        guard let usage else { return false }
        if context > 0 && usage.prompt + usage.completion + 1 >= context { return true }
        return maxTokens > 0 && usage.completion < maxTokens
    }

    nonisolated static func contextCutMessage() -> String {
        let loc = Localizer()
        return loc.t("La respuesta se cortó porque la conversación llenó el contexto del modelo, así que está incompleta. La app resume los mensajes antiguos si puede; Continuar no cabría hasta entonces.",
                     "The answer was cut because the conversation filled the model's context, so it is incomplete. The app summarizes older messages if it can; Continue would not fit until then.")
    }

    nonisolated static func noAnswerMessage() -> String {
        let loc = Localizer()
        return loc.t("El servidor terminó el turno sin respuesta; vuelve a enviar el mensaje.",
                     "The server ended the turn without an answer; send the message again.")
    }

    nonisolated static func cutAnswerMessage() -> String {
        let loc = Localizer()
        return loc.t("La respuesta se cortó al llegar al máximo de tokens, así que está incompleta. Sube Máx. tokens o pulsa Continuar.",
                     "The answer was cut at the max tokens limit, so it is incomplete. Raise Max tokens or press Continue.")
    }

    nonisolated static func emptyResponseMessage(finishReason: String?) -> String {
        let loc = Localizer()
        if finishReason == "length" {
            return loc.t("El modelo agotó el máximo de tokens durante el razonamiento; aumenta Máx. o desactiva Razonamiento.",
                         "The model used all max tokens while reasoning; raise Max or turn Reasoning off.")
        }
        return loc.t("El modelo terminó el razonamiento sin producir una respuesta visible; intenta regenerar o desactiva Razonamiento.",
                     "The model finished reasoning without a visible answer; regenerate or turn Reasoning off.")
    }

    func stop() {
        // Ending the turn by hand has to settle anything still waiting, exactly
        // as a new user message does; otherwise the cards keep spinning.
        if let id = generatingConvID ?? currentID { interruptPendingToolCalls(conversation: id) }
        watchdog?.cancel()
        watchdog = nil
        task?.cancel()
        if let stream = activeStream, let url = ChatStreamIdentity.stopURL(port: stream.port, identity: stream.identity) {
            activeStream = nil
            var req = URLRequest(url: url)
            req.httpMethod = "DELETE"
            req.timeoutInterval = 5
            if let key = ServerSettings.activeAPIKey() {
                req.setValue("Bearer " + key, forHTTPHeaderField: "Authorization")
            }
            Task.detached { _ = try? await URLSession.shared.data(for: req) }
        }
    }

    nonisolated static func clampSummary(_ c: inout Conversation) {
        c.archived = ChatMemoryService.clamped(c.archived, toCount: c.messages.count)
        guard let covered = c.summarizedCount else { return }
        if covered > c.messages.count { c.summarizedCount = c.messages.count }
        if c.summarizedCount == 0 { c.summary = nil; c.summarizedCount = nil }
    }

    func editMessage(_ messageID: UUID) -> ChatMessage? {
        // Cutting the branch while a tool waits for permission would discard the
        // round the agent is still holding.
        guard !agentFlowActive, let i = currentIndex,
              let j = conversations[i].messages.firstIndex(where: { $0.id == messageID }),
              conversations[i].messages[j].role == "user" else { return nil }
        let message = conversations[i].messages[j]
        beginAlternativeBranch(conversationIndex: i,
                               messages: Array(conversations[i].messages[..<j]))
        conversations[i].summary = nil
        conversations[i].summarizedCount = nil
        conversations[i].archived = nil
        conversations[i].updated = Date()
        conversations[i].contextUsed = nil
        save()
        return message
    }

    func deleteMessageAndFollowing(_ messageID: UUID) {
        guard !generating, let i = currentIndex,
              let j = conversations[i].messages.firstIndex(where: { $0.id == messageID }) else { return }
        conversations[i].messages.removeSubrange(j...)
        conversations[i].summary = nil
        conversations[i].summarizedCount = nil
        conversations[i].archived = nil
        conversations[i].updated = Date()
        conversations[i].contextUsed = nil
        save()
    }

    var currentBranchPosition: (index: Int, count: Int)? {
        guard let c = current, let branches = c.branches, branches.count > 1,
              let active = c.activeBranchID,
              let index = branches.firstIndex(where: { $0.id == active }) else { return nil }
        return (index + 1, branches.count)
    }

    func switchBranch(_ branchID: UUID) {
        guard !generating, let i = currentIndex,
              conversations[i].activateBranch(branchID) else { return }
        conversations[i].summary = nil
        conversations[i].summarizedCount = nil
        conversations[i].archived = nil
        conversations[i].updated = Date()
        conversations[i].contextUsed = nil
        save()
    }

    func toggleTool(_ name: String, allTools: [BuiltinToolInfo]) {
        guard let i = currentIndex else { return }
        var selected = Set(conversations[i].enabledToolNames ?? allTools.map(\.name))
        if selected.contains(name) { selected.remove(name) } else { selected.insert(name) }
        conversations[i].enabledToolNames = selected.sorted()
        save()
    }

    func enableAllTools() {
        guard let i = currentIndex else { return }
        conversations[i].enabledToolNames = nil
        save()
    }

    func disableAllTools() {
        guard let i = currentIndex else { return }
        conversations[i].enabledToolNames = []
        save()
    }

    private func beginAlternativeBranch(conversationIndex i: Int, messages: [ChatMessage]) {
        conversations[i].beginAlternativeBranch(messages: messages)
    }

    @discardableResult
    func forkConversation(at messageID: UUID, title: String? = nil,
                          includeAttachments: Bool = true) -> Conversation? {
        guard let source = current,
              let j = source.messages.firstIndex(where: { $0.id == messageID }) else { return nil }
        var messages = Array(source.messages[...j])
        if !includeAttachments {
            for index in messages.indices {
                messages[index].attachments = nil
                messages[index].imageURIs = nil
            }
        }
        let proposed = title?.trimmingCharacters(in: .whitespacesAndNewlines)
        let name: String
        if let p = proposed, !p.isEmpty {
            name = p
        } else {
            name = "Fork of \(displayTitle(source))"
        }
        let fork = Conversation(title: name, messages: messages, created: Date(), updated: Date(),
                                projectID: source.projectID, systemPrompt: source.systemPrompt)
        conversations.insert(fork, at: 0)
        currentID = fork.id
        save()
        return fork
    }

    func updateDraft(conversationID: UUID, text: String,
                     attachments: [ChatAttachment], imageURIs: [String]) {
        guard let i = conversations.firstIndex(where: { $0.id == conversationID }) else { return }
        let draft = ChatDraft(text: text, attachments: attachments, imageURIs: imageURIs)
        conversations[i].draft = draft.isEmpty ? nil : draft
        save()
    }

    // MARK: persistence

    /// What reading one store file found.
    private enum StoreRead<T> {
        /// No file: a fresh install, or a store that has not been written yet.
        case absent
        /// The file decoded; `skipped` entries could not be read and were left out.
        case loaded([T], skipped: Int)
        /// The file is there but this build cannot read it.
        case unreadable
    }

    private nonisolated static func readStore<T: Decodable>(_ type: T.Type, at url: URL) -> StoreRead<T> {
        guard FileManager.default.fileExists(atPath: url.path) else { return .absent }
        guard let data = try? Data(contentsOf: url),
              let wrapped = try? JSONDecoder().decode([LenientDecodable<T>].self, from: data) else {
            return .unreadable
        }
        let items = wrapped.compactMap(\.value)
        return .loaded(items, skipped: wrapped.count - items.count)
    }

    /// Keeps a copy of a file the current build cannot read, so the next save cannot erase the
    /// only version the user has. An unreadable primary is moved aside and the backup then gets
    /// its turn; a file with some skipped entries stays in place and is copied.
    private nonisolated static func preserveUnreadable(_ url: URL, removeOriginal: Bool) -> Bool {
        let fm = FileManager.default
        guard fm.fileExists(atPath: url.path) else { return true }
        let stamp = Int(Date().timeIntervalSince1970 * 1000)
        let dest = url.deletingLastPathComponent()
            .appendingPathComponent("\(url.lastPathComponent).corrupt-\(stamp)")
        do {
            if removeOriginal {
                try fm.moveItem(at: url, to: dest)
            } else {
                try fm.copyItem(at: url, to: dest)
            }
            AppLog.chat.error("ChatStore: kept unreadable \(url.lastPathComponent, privacy: .public) as \(dest.lastPathComponent, privacy: .public)")
            return true
        } catch {
            AppLog.chat.error("ChatStore: could not keep \(url.lastPathComponent, privacy: .public): \(error.localizedDescription, privacy: .public)")
            return false
        }
    }

    /// Applies one store file to `target`. False means the file could not be read.
    private func apply<T>(_ read: StoreRead<T>, from url: URL, to target: inout [T]) -> Bool {
        switch read {
        case .absent:
            return false
        case .unreadable:
            saveBlocked = !Self.preserveUnreadable(url, removeOriginal: true) || saveBlocked
            return false
        case .loaded(let items, let skipped):
            target = items
            if skipped > 0 {
                _ = Self.preserveUnreadable(url, removeOriginal: false)
                AppLog.chat.error("ChatStore: skipped \(skipped) unreadable record(s) in \(url.lastPathComponent, privacy: .public)")
            }
            return true
        }
    }

    /// The four files a launch reads, decoded together off the main thread.
    private struct StoreReads {
        let conversations: StoreRead<Conversation>
        let conversationsBackup: StoreRead<Conversation>
        let projects: StoreRead<ChatProject>
        let projectsBackup: StoreRead<ChatProject>
    }

    private nonisolated static func readAll(primary: URL, backup: URL,
                                            projects: URL, projectsBackup: URL) -> StoreReads {
        StoreReads(conversations: readStore(Conversation.self, at: primary),
                   conversationsBackup: readStore(Conversation.self, at: backup),
                   projects: readStore(ChatProject.self, at: projects),
                   projectsBackup: readStore(ChatProject.self, at: projectsBackup))
    }

    private func applyAll(_ read: StoreReads) {
        let hadPrimary = FileManager.default.fileExists(atPath: fileURL.path)
        let hadBackup = FileManager.default.fileExists(atPath: backupURL.path)
        if !apply(read.conversations, from: fileURL, to: &conversations) {
            if apply(read.conversationsBackup, from: backupURL, to: &conversations) {
                AppLog.chat.error("ChatStore: restored conversations from backup")
            } else if hadPrimary || hadBackup {
                AppLog.chat.error("ChatStore: failed to load conversations (primary + backup)")
            }
        }
        let hadProjects = FileManager.default.fileExists(atPath: projectsURL.path)
        let hadBackupProjects = FileManager.default.fileExists(atPath: backupProjectsURL.path)
        if !apply(read.projects, from: projectsURL, to: &projects) {
            if apply(read.projectsBackup, from: backupProjectsURL, to: &projects) {
                AppLog.chat.error("ChatStore: restored projects from backup")
            } else if hadProjects || hadBackupProjects {
                AppLog.chat.error("ChatStore: failed to load projects (primary + backup)")
            }
        }
        finishLoading()
    }

    /// Runs once the history is in memory: headless stores read synchronously, the app's store
    /// after its detached read lands.
    private func finishLoading() {
        loading = false
        // Open ready to type a new message: reuse the most recent empty
        // conversation or start a fresh one. Earlier chats stay one click away.
        if let empty = conversations.first(where: { $0.messages.isEmpty }) {
            currentID = empty.id
        } else {
            newConversation()
        }
        if storageDirectory == nil { pruneOrphanSlots() }
    }

    private func load() {
        applyAll(Self.readAll(primary: fileURL, backup: backupURL,
                              projects: projectsURL, projectsBackup: backupProjectsURL))
    }

    // Serial queue: keeps writes ordered while encoding off the main thread,
    // since the full history JSON grows with use and would cause hitches.
    // `nonisolated(unsafe)`: the quit path reads `saveWork` from a nonisolated
    // context, and every access is already serialised by `saveLock`.
    private nonisolated static let saveQueue = DispatchQueue(label: "dev.engel.toshllm.chat-save", qos: .utility)
    nonisolated(unsafe) private static var saveWork: ChatSaveJob?
    /// When the write that is still pending was first asked for, and the lock that
    /// guards it: the debounce must not postpone a save for ever while calls keep
    /// arriving (the last exchange would then never reach disk).
    nonisolated(unsafe) private static var savePendingSince: Date?
    private nonisolated static let saveLock = NSLock()

    /// Runs a pending save right now instead of waiting out its debounce. Quit
    /// paths call it; without it the final exchange is silently dropped.
    nonisolated static func flushPendingSave() {
        saveLock.lock()
        let work = saveWork
        saveWork = nil
        savePendingSince = nil
        saveLock.unlock()
        guard let work else { return }
        // Do not cancel first: a cancelled job refuses to run, which is exactly
        // the final save this flush exists to keep.
        saveQueue.sync { work.run() }
    }

    func save() {
        // Until the history has been read, `conversations` is empty: a save now would write that
        // empty list over the file still being decoded.
        guard !loading else { return }
        // A file this build could not read is only overwritten once a copy of it is on disk;
        // otherwise the first save would be the last word on the user's history.
        guard !saveBlocked else {
            AppLog.chat.error("ChatStore: save skipped — an unreadable store file could not be preserved")
            return
        }
        // Debounce: cancel previous pending save and schedule a new one after 150ms,
        // so rapid successive calls (delete, rename, new conversation) collapse into
        // a single disk write. The delay has a 1s ceiling (see below) so a steady
        // stream of calls still reaches the disk.
        // Read under the lock: `flushPendingSave()` nils it from the quit path.
        Self.saveLock.lock()
        Self.saveWork?.cancel()
        Self.saveLock.unlock()
        for i in conversations.indices {
            guard let active = conversations[i].activeBranchID,
                  let j = conversations[i].branches?.firstIndex(where: { $0.id == active }) else { continue }
            conversations[i].branches?[j].messages = conversations[i].messages
        }
        // Copy the live transcript onto the active branch of each conversation. The
        // lookup was a per-conversation `firstIndex` scan, which made every
        // keystroke's save O(conversations x branches) on the main thread; with a
        // long history that is hundreds of conversations. Branch ids are UUIDs, so
        // one map serves the whole list.
        var branchIndex: [UUID: Int] = [:]
        var totalBranches = 0
        for conversation in conversations { totalBranches += conversation.branches?.count ?? 0 }
        // Below this size the map costs more to build than the scan saves.
        if totalBranches > 16 {
            for conversation in conversations {
                for (i, branch) in (conversation.branches ?? []).enumerated() { branchIndex[branch.id] = i }
            }
        }
        for i in conversations.indices {
            guard let active = conversations[i].activeBranchID,
                  let branches = conversations[i].branches else { continue }
            guard let j = Self.branchSlot(active, in: branches, hint: branchIndex[active]) else { continue }
            conversations[i].branches?[j].messages = conversations[i].messages
        }
        let snapshot = conversations
        let projectsSnapshot = projects
        let url = fileURL
        let pURL = projectsURL
        let bkURL = backupURL
        let bkPURL = backupProjectsURL
        let work = ChatSaveJob {
            ChatStore.saveLock.lock()
            ChatStore.savePendingSince = nil
            ChatStore.saveLock.unlock()
            // Snapshot previous version as backup before overwriting
            let fm = FileManager.default
            if fm.fileExists(atPath: url.path) {
                try? fm.removeItem(at: bkURL)
                do {
                    try fm.copyItem(at: url, to: bkURL)
                } catch {
                    AppLog.chat.error("ChatStore: failed to create conversations backup — data may be lost if write also fails: \(error.localizedDescription)")
                }
            }
            if fm.fileExists(atPath: pURL.path) {
                try? fm.removeItem(at: bkPURL)
                do {
                    try fm.copyItem(at: pURL, to: bkPURL)
                } catch {
                    AppLog.chat.error("ChatStore: failed to create projects backup — data may be lost if write also fails: \(error.localizedDescription)")
                }
            }
            if let data = try? JSONEncoder().encode(snapshot) {
                do {
                    try data.write(to: url, options: .atomic)
                } catch {
                    AppLog.chat.error("ChatStore: failed to write conversations file: \(error.localizedDescription)")
                }
            } else {
                AppLog.chat.error("ChatStore: failed to encode conversations")
            }
            if let data = try? JSONEncoder().encode(projectsSnapshot) {
                do {
                    try data.write(to: pURL, options: .atomic)
                } catch {
                    AppLog.chat.error("ChatStore: failed to write projects file: \(error.localizedDescription)")
                }
            } else {
                AppLog.chat.error("ChatStore: failed to encode projects")
            }
        }
        // Debounce with a ceiling: successive calls collapse into one write, but
        // never more than 1s after the first of them asked for it.
        Self.saveLock.lock()
        let now = Date()
        let delay: TimeInterval
        if let since = Self.savePendingSince {
            delay = max(0, min(0.15, 1.0 - now.timeIntervalSince(since)))
        } else {
            Self.savePendingSince = now
            delay = 0.15
        }
        Self.saveWork = work
        Self.saveLock.unlock()
        Self.saveQueue.asyncAfter(deadline: .now() + delay) { work.run() }
    }

    func exportText(_ c: Conversation, _ loc: Localizer) -> String {
        let user = loc.t("Tú", "You")
        let assistant = loc.t("Asistente", "Assistant")
        return c.messages.map { m in
            let who = m.role == "user" ? user : assistant
            return "## \(who)\n\n\(m.role == "assistant" ? m.parts.body : m.content)"
        }.joined(separator: "\n\n---\n\n")
    }

    func exportArchiveData() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        return try encoder.encode(ChatArchive(conversations: conversations, projects: projects))
    }

    func exportJSONLData() throws -> Data {
        try ChatJSONL.encode(conversations)
    }

    func importArchiveData(_ data: Data) throws -> Int {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let imported: ChatArchive
        if let archive = try? decoder.decode(ChatArchive.self, from: data) {
            imported = archive
        } else if let legacy = try? JSONDecoder().decode([Conversation].self, from: data) {
            imported = ChatArchive(conversations: legacy, projects: [])
        } else if let jsonl = try? ChatJSONL.decode(data) {
            imported = ChatArchive(conversations: jsonl, projects: [])
        } else {
            throw ChatArchiveError.unsupported
        }

        let existingConversationIDs = Set(conversations.map(\.id))
        let additions = imported.conversations.filter { !existingConversationIDs.contains($0.id) }
        let existingProjectIDs = Set(projects.map(\.id))
        projects.append(contentsOf: imported.projects.filter { !existingProjectIDs.contains($0.id) })
        conversations.insert(contentsOf: additions, at: 0)
        if currentID == nil { currentID = conversations.first?.id }
        save()
        return additions.count
    }
}
