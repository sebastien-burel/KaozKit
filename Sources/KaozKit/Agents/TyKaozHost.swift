import Foundation
import KaozJSCore
import KaozJS
import KaozHostC

/// TyKaoz's host capabilities for a running JS agent. The C target
/// (`KaozHostC`) installs `host.*` functions that marshal arguments and hand
/// `(bridge, id, json)` to the `@_cdecl` entry points below; each recovers this
/// object from the bridge context and settles the call via `HostReply`
/// (`xsServiceResolve` / `xsServiceEmit`). No `xsSlot` ever crosses into
/// Swift — only opaque ids and UTF-8 JSON.
///
/// Concurrency: the entry points run on the engine's private XS thread. Work
/// touching `@MainActor` state (tools, memory, provider) hops via
/// `Task { @MainActor in … }` and settles through the thread-safe `HostReply`,
/// which wakes the engine's run loop. We never block the XS thread.
/// A provider the host exposes to JS for discovery (`host.providers()`). `model`
/// is the provider's configured/default model, so an agent can instantiate an
/// element directly: `host.provider(item.id, { model: item.model }).chat(...)`
/// (nil for providers that take no model, e.g. Apple Intelligence).
public struct ProviderDescriptor: Sendable {
    public let id: String
    public let name: String
    public let model: String?
    public init(id: String, name: String, model: String? = nil) {
        self.id = id
        self.name = name
        self.model = model
    }
}

public nonisolated final class TyKaozHost {

    public let makeProvider: @Sendable () -> (any LLMProvider)?
    /// Resolve a provider the JS named via `host.provider(id, opts)`. `id` is
    /// the provider identifier; `options` carries the rest of the selector
    /// (`model`, `baseURL`, …). The consumer maps ids to concrete providers
    /// (HTTP, MLX, Apple), injecting secrets itself — JS never sees API keys.
    /// nil (or a nil result) → `host.llm`'s default `makeProvider` is used.
    public let resolveProvider: (@Sendable (_ id: String, _ options: [String: Any]) -> (any LLMProvider)?)?
    /// The provider ids/names surfaced to JS via `host.providers()`.
    public let providerCatalog: [ProviderDescriptor]
    public let tools: ToolRegistry
    public let memory: MemoryStoring
    public let log: @Sendable (String) -> Void
    /// Optional hard cap on cumulative tokens (prompt+completion) across this
    /// host's chats; once exceeded, further `host.llm.chat` calls reject. nil =
    /// unbounded. The agent can also read `host.usage()` and self-limit.
    public let tokenBudget: Int?
    /// Base persona / identity ("SOUL"): prepended as the leading system message
    /// of every `host.llm.chat` (merged with the agent's own system message if
    /// it supplies one), so the model keeps a consistent voice and standing
    /// instructions without the agent re-stating them each turn.
    public let persona: String?

    // Cumulative usage across all chats on this host (thread-safe).
    private let usageLock = NSLock()
    private var totalPromptTokens = 0
    private var totalCompletionTokens = 0
    private var chatCalls = 0

    /// Set by the owning runtime before a run: the agent's result (`__report`)
    /// and failure (`__fail`) channels. Set once, no real race.
    public nonisolated(unsafe) var onReport: ((String) -> Void)?
    public nonisolated(unsafe) var onFail: ((String) -> Void)?
    /// JS-tool result delivery (`__toolResult`) for `JSToolBundle`.
    public nonisolated(unsafe) var onToolResult: (([Any]) -> Void)?
    /// Resident delivery outcome (`__deliverResult`, keyed by deliveryId) for
    /// `AgentHost` — settles one delivery without ending the run.
    public nonisolated(unsafe) var onDeliverResult: ((UInt32, String, Bool) -> Void)?
    /// Self-scheduling (`host.schedule`/`host.every`): the host arms a timer that
    /// later delivers a `tick`. Returns a cancel handle. `onCancel` disarms it.
    public nonisolated(unsafe) var onSchedule: ((_ delayMs: Double, _ repeating: Bool, _ payloadJSON: String) -> UInt32)?
    public nonisolated(unsafe) var onCancel: ((UInt32) -> Void)?
    /// Checkpoint request (`host.snapshot`): JS asks for the heap to be written.
    /// The write itself cannot happen here (the JS stack is live), so this only
    /// records the ask; the host honours it once the delivery has settled.
    /// Returns whether this host can persist at all — that is what JS sees.
    public nonisolated(unsafe) var onSnapshotRequest: ((_ reason: String) -> Bool)?

    public init(
        makeProvider: @escaping @Sendable () -> (any LLMProvider)?,
        resolveProvider: (@Sendable (_ id: String, _ options: [String: Any]) -> (any LLMProvider)?)? = nil,
        providerCatalog: [ProviderDescriptor] = [],
        tools: ToolRegistry,
        memory: MemoryStoring,
        tokenBudget: Int? = nil,
        persona: String? = nil,
        log: @escaping @Sendable (String) -> Void = { _ in }
    ) {
        self.makeProvider = makeProvider
        self.resolveProvider = resolveProvider
        self.providerCatalog = providerCatalog
        self.tools = tools
        self.memory = memory
        self.tokenBudget = tokenBudget
        self.persona = persona
        self.log = log
    }

    /// Cumulative token usage + chat-call count for `host.usage()`.
    public func usageSnapshot() -> (prompt: Int, completion: Int, calls: Int) {
        usageLock.lock(); defer { usageLock.unlock() }
        return (totalPromptTokens, totalCompletionTokens, chatCalls)
    }

    private func addUsage(prompt: Int, completion: Int) {
        usageLock.lock()
        totalPromptTokens += prompt
        totalCompletionTokens += completion
        usageLock.unlock()
    }

    /// True if a hard budget is set and already exceeded.
    private func budgetExceeded() -> Bool {
        guard let tokenBudget else { return false }
        usageLock.lock(); defer { usageLock.unlock() }
        return totalPromptTokens + totalCompletionTokens >= tokenBudget
    }

    // MARK: - Handlers (settle via HostReply)

    /// Defensive cap on provider → tool → provider iterations, mirroring
    /// `ChatSession.maxToolRounds`.
    private static let maxToolRounds = 20

    public func chat(params: [Any], reply: HostReply) {
        // params: [messages, toolNames, selector]. selector = {id?, model?, …}
        // from host.provider(id, opts); a nil/absent id → the default provider.
        if budgetExceeded() {
            reply.reject(AgentJSON.string("token budget exceeded (\(tokenBudget ?? 0))"))
            return
        }
        usageLock.lock(); chatCalls += 1; usageLock.unlock()
        let selector = (params.count > 2 ? params[2] as? [String: Any] : nil) ?? [:]
        let provider: (any LLMProvider)?
        if let id = selector["id"] as? String {
            provider = resolveProvider?(id, selector)
        } else {
            provider = makeProvider()
        }
        guard let provider else {
            reply.reject(AgentJSON.string(
                (selector["id"] as? String).map { "provider indisponible : \($0)" }
                    ?? "no LLM provider configured"))
            return
        }
        var history = AgentJSON.decodeMessages(params.first)
        // Prepend the persona as the leading system message (merging with the
        // agent's own system message if present), so it applies to every turn.
        if let persona, !persona.isEmpty {
            if let first = history.first, first.role == .system {
                history[0] = ChatMessage(role: .system, content: persona + "\n\n" + first.content)
            } else {
                history.insert(ChatMessage(role: .system, content: persona), at: 0)
            }
        }
        let requestedNames: [String] = (params.count > 1 ? params[1] as? [Any] : nil)?
            .compactMap { $0 as? String } ?? []

        Task { @MainActor in
            let available = self.tools.specs
            var specs: [ToolSpec] = []
            var warned: Set<String> = []
            for name in requestedNames {
                guard let spec = available.first(where: { $0.name == name }) else {
                    // An agent written against a tool this host was not given
                    // (`web_search` without its key, say) still deserves an
                    // answer: drop the tool, say so once, and let the model work
                    // with what is there. Failing the whole turn over one
                    // missing capability is what a first-time user hits before
                    // anything else works.
                    if warned.insert(name).inserted {
                        let hint = self.tools.unavailable[name].map { " (\($0))" } ?? ""
                        self.log("warning: tool \"\(name)\" is unavailable\(hint); continuing without it")
                    }
                    continue
                }
                specs.append(spec)
            }

            do {
                var lastText = ""
                for _ in 0..<Self.maxToolRounds {
                    var text = ""
                    var reasoning = ""
                    var pendingCalls: [(id: String, name: String, args: String, signature: String?)] = []

                    for try await event in provider.chat(messages: history, tools: specs) {
                        switch event {
                        case .textDelta(let delta):
                            text += delta
                            reply.emit(AgentJSON.string(delta))
                        case .reasoningDelta(let delta):
                            reasoning += delta
                        case .toolCall(let id, let name, let args, let signature):
                            pendingCalls.append((id, name, args, signature))
                        case .metrics(let m):
                            self.addUsage(prompt: m.promptTokens ?? 0,
                                          completion: m.completionTokens ?? 0)
                        case .imageOutput, .loadingModel, .prefill, .activity, .queued, .sources, .approvalRequest:
                            break
                        }
                    }

                    if pendingCalls.isEmpty {
                        reply.resolve(AgentJSON.string(text))
                        return
                    }

                    if !text.isEmpty || !reasoning.isEmpty {
                        history.append(ChatMessage(
                            role: .assistant,
                            content: text,
                            reasoningContent: reasoning.isEmpty ? nil : reasoning))
                    }
                    for call in pendingCalls {
                        history.append(ChatMessage(
                            role: .toolCall,
                            content: call.args,
                            toolCallID: call.id,
                            toolName: call.name,
                            thoughtSignature: call.signature))
                    }
                    for call in pendingCalls {
                        let result = await self.tools.execute(
                            ToolCall(id: call.id, toolName: call.name, arguments: Data(call.args.utf8)))
                        history.append(ChatMessage(
                            role: .toolResult,
                            content: result.content,
                            toolCallID: result.callID,
                            toolIsError: result.isError))
                    }
                    lastText = text
                }
                reply.resolve(AgentJSON.string(lastText))
            } catch {
                reply.reject(AgentJSON.string(error.localizedDescription))
            }
        }
    }

    public func toolList(reply: HostReply) {
        let tools = self.tools
        Task { @MainActor in reply.resolve(Self.toolListJSON(tools)) }
    }

    public func toolCall(params: [Any], reply: HostReply) {
        guard let name = params.first as? String else {
            reply.reject(AgentJSON.string("tool.call expects [name, args]"))
            return
        }
        let argsJSON = params.count > 1 ? AgentJSON.string(params[1]) : "{}"
        let tools = self.tools
        Task { @MainActor in
            let result = await tools.execute(
                ToolCall(id: UUID().uuidString, toolName: name, arguments: Data(argsJSON.utf8)))
            result.isError
                ? reply.reject(AgentJSON.string(result.content))
                : reply.resolve(AgentJSON.string(result.content))
        }
    }

    public func memorySave(params: [Any], reply: HostReply) {
        let title = (params.first as? String) ?? ""
        let content = (params.count > 1 ? params[1] as? String : nil) ?? ""
        let memory = self.memory
        Task { @MainActor in
            let saved = memory.remember(title: title, content: content).memory
            reply.resolve(AgentJSON.string(saved.id.uuidString))
        }
    }

    public func memoryRead(params: [Any], reply: HostReply) {
        guard let idString = params.first as? String, let id = UUID(uuidString: idString) else {
            reply.reject(AgentJSON.string("memory.read expects a valid id"))
            return
        }
        let memory = self.memory
        Task { @MainActor in
            guard let found = memory.memory(id: id) else { reply.resolve("null"); return }
            reply.resolve(AgentJSON.string([
                "id": found.id.uuidString, "title": found.title, "content": found.content
            ]))
        }
    }

    public func memoryList(reply: HostReply) {
        let memory = self.memory
        Task { @MainActor in
            let list = memory.memories.map { ["id": $0.id.uuidString, "title": $0.title] }
            reply.resolve(AgentJSON.string(list))
        }
    }

    public func memorySearch(params: [Any], reply: HostReply) {
        guard let query = params.first as? String else {
            reply.reject(AgentJSON.string("memory.search expects [query, limit?]"))
            return
        }
        let limit = (params.count > 1 ? (params[1] as? NSNumber)?.intValue : nil) ?? 5
        let memory = self.memory
        Task { @MainActor in
            guard let retriever = memory as? MemoryRetrieving else {
                reply.reject(AgentJSON.string("this memory store has no semantic search"))
                return
            }
            let results = await retriever.search(query, limit: limit)
            reply.resolve(AgentJSON.string(results.map {
                ["id": $0.memory.id.uuidString, "title": $0.memory.title,
                 "content": $0.memory.content, "score": Double($0.score)]
            }))
        }
    }

    // MARK: - Helpers

    @MainActor
    private static func toolListJSON(_ tools: ToolRegistry) -> String {
        let entries: [[String: Any]] = tools.specs.map { spec in
            var schema: Any = [:]
            if let data = spec.inputSchemaJSON.data(using: .utf8),
               let parsed = try? JSONSerialization.jsonObject(with: data) {
                schema = parsed
            }
            return ["name": spec.name, "description": spec.description, "input_schema": schema]
        }
        return AgentJSON.string(entries)
    }
}

extension XSEngine {
    /// Create an engine with TyKaoz's host functions installed, the bridge
    /// context pointed at `host`, and the JS orchestrator (`host.llm.chat`,
    /// `__runAgent`, `__callTool`) installed. All XS access on the XS thread.
    public static func tyKaoz(host: TyKaozHost, name: String = "XSBridge") -> XSEngine? {
        _ = JSResource.registerTrustedPrefix   // bundle JS trusted for absolute import
        guard let engine = XSEngine(name: name) else { return nil }
        let hostPtr = Unmanaged.passUnretained(host).toOpaque()
        engine.withMachine { machine in
            xsBridgeTyKaozInstall(machine)
            xsBridgeSetContext(machine, hostPtr)
        }
        // Import the orchestrator AND configure the run in one call to its `init`
        // export — this replaces the side-effect import plus a separate
        // `globalThis.__providerCatalog = …` eval.
        guard let orchestrator = JSResource.path("agent-orchestrator") else { return nil }
        let catalog = host.providerCatalog.map { d -> [String: Any] in
            var e: [String: Any] = ["id": d.id, "name": d.name]
            if let model = d.model { e["model"] = model }
            return e
        }
        _ = try? engine.callModule(
            orchestrator, export: "init",
            params: AgentJSON.string(["providerCatalog": catalog]))
        // A missing or broken orchestrator rejects asynchronously, which would
        // otherwise surface much later as a delivery that never settles. The
        // module sets this marker as its last act, so its absence here is a loud,
        // immediate failure instead.
        guard (try? engine.eval("globalThis.__kaozOrchestrator ?? 0")) == "3" else { return nil }
        return engine
    }
}

/// Settles or streams an in-flight async host call from any thread — the flat-C
/// replacement for the old `HostResponder`. Thread-safe: the settle functions
/// queue the result and wake the engine's run loop.
public nonisolated struct HostReply {
    public let bridge: UnsafeMutableRawPointer
    public let id: UInt32
    public func resolve(_ json: String) { json.withCString { xsServiceResolve(bridge, id, $0) } }
    public func reject(_ json: String) { json.withCString { xsServiceReject(bridge, id, $0) } }
    public func emit(_ json: String) { json.withCString { xsServiceEmit(bridge, id, $0) } }
}

/// Recover the `TyKaozHost` a bridge points at (set via `xsBridgeSetContext`
/// after install). Unretained — the host outlives the engine by construction.
private func tyHost(_ bridge: UnsafeMutableRawPointer) -> TyKaozHost? {
    guard let ctx = xsBridgeGetContext(bridge) else { return nil }
    return Unmanaged<TyKaozHost>.fromOpaque(ctx).takeUnretainedValue()
}

private func string(_ p: UnsafePointer<CChar>?) -> String { p.map { String(cString: $0) } ?? "" }

// MARK: - C-callable entry points (installed by KaozHostC, resolved at link)
//
// `public` is load-bearing, not style. An internal `@_cdecl` emits its C symbol
// as a *private extern*, which resolves fine when every object is handed to the
// linker at once (SwiftPM). Xcode pre-links each target with `ld -r`, and that
// demotes private externs to local — the symbol then disappears from KaozKit.o
// and KaozHostC.o fails to find it. Public keeps them externally visible.

@_cdecl("xsbTyLog")
public func xsbTyLog(_ bridge: UnsafeMutableRawPointer?, _ text: UnsafePointer<CChar>?) {
    guard let bridge, let host = tyHost(bridge) else { return }
    host.log(string(text))
}

@_cdecl("xsbTyReport")
public func xsbTyReport(_ bridge: UnsafeMutableRawPointer?, _ json: UnsafePointer<CChar>?) {
    guard let bridge, let host = tyHost(bridge) else { return }
    host.onReport?(string(json))
}

@_cdecl("xsbTyFail")
public func xsbTyFail(_ bridge: UnsafeMutableRawPointer?, _ text: UnsafePointer<CChar>?) {
    guard let bridge, let host = tyHost(bridge) else { return }
    host.onFail?(string(text))
}

@_cdecl("xsbTyChat")
public func xsbTyChat(_ bridge: UnsafeMutableRawPointer?, _ id: UInt32, _ json: UnsafePointer<CChar>?) {
    guard let bridge, let host = tyHost(bridge) else { return }
    host.chat(params: AgentJSON.params(string(json)), reply: HostReply(bridge: bridge, id: id))
}

@_cdecl("xsbTyToolList")
public func xsbTyToolList(_ bridge: UnsafeMutableRawPointer?, _ id: UInt32) {
    guard let bridge, let host = tyHost(bridge) else { return }
    host.toolList(reply: HostReply(bridge: bridge, id: id))
}

@_cdecl("xsbTyToolCall")
public func xsbTyToolCall(_ bridge: UnsafeMutableRawPointer?, _ id: UInt32, _ json: UnsafePointer<CChar>?) {
    guard let bridge, let host = tyHost(bridge) else { return }
    host.toolCall(params: AgentJSON.params(string(json)), reply: HostReply(bridge: bridge, id: id))
}

@_cdecl("xsbTyMemorySave")
public func xsbTyMemorySave(_ bridge: UnsafeMutableRawPointer?, _ id: UInt32, _ json: UnsafePointer<CChar>?) {
    guard let bridge, let host = tyHost(bridge) else { return }
    host.memorySave(params: AgentJSON.params(string(json)), reply: HostReply(bridge: bridge, id: id))
}

@_cdecl("xsbTyMemoryRead")
public func xsbTyMemoryRead(_ bridge: UnsafeMutableRawPointer?, _ id: UInt32, _ json: UnsafePointer<CChar>?) {
    guard let bridge, let host = tyHost(bridge) else { return }
    host.memoryRead(params: AgentJSON.params(string(json)), reply: HostReply(bridge: bridge, id: id))
}

@_cdecl("xsbTyMemoryList")
public func xsbTyMemoryList(_ bridge: UnsafeMutableRawPointer?, _ id: UInt32) {
    guard let bridge, let host = tyHost(bridge) else { return }
    host.memoryList(reply: HostReply(bridge: bridge, id: id))
}

@_cdecl("xsbTyToolResult")
public func xsbTyToolResult(_ bridge: UnsafeMutableRawPointer?, _ json: UnsafePointer<CChar>?) {
    guard let bridge, let host = tyHost(bridge) else { return }
    host.onToolResult?(AgentJSON.params(string(json)))
}

@_cdecl("xsbTyDeliverResult")
public func xsbTyDeliverResult(
    _ bridge: UnsafeMutableRawPointer?, _ id: UInt32,
    _ json: UnsafePointer<CChar>?, _ isError: Int32
) {
    guard let bridge, let host = tyHost(bridge) else { return }
    host.onDeliverResult?(id, string(json), isError != 0)
}

@_cdecl("xsbTySchedule")
public func xsbTySchedule(
    _ bridge: UnsafeMutableRawPointer?, _ delayMs: Double,
    _ repeating: Int32, _ payload: UnsafePointer<CChar>?
) -> UInt32 {
    guard let bridge, let host = tyHost(bridge) else { return 0 }
    return host.onSchedule?(delayMs, repeating != 0, string(payload)) ?? 0
}

@_cdecl("xsbTyCancel")
public func xsbTyCancel(_ bridge: UnsafeMutableRawPointer?, _ handle: UInt32) {
    guard let bridge, let host = tyHost(bridge) else { return }
    host.onCancel?(handle)
}

@_cdecl("xsbTySnapshot")
public func xsbTySnapshot(
    _ bridge: UnsafeMutableRawPointer?, _ reason: UnsafePointer<CChar>?
) -> Int32 {
    guard let bridge, let host = tyHost(bridge) else { return 0 }
    return (host.onSnapshotRequest?(string(reason)) ?? false) ? 1 : 0
}

@_cdecl("xsbTyMemorySearch")
public func xsbTyMemorySearch(
    _ bridge: UnsafeMutableRawPointer?, _ id: UInt32, _ json: UnsafePointer<CChar>?
) {
    guard let bridge, let host = tyHost(bridge) else { return }
    host.memorySearch(
        params: AgentJSON.params(string(json)), reply: HostReply(bridge: bridge, id: id))
}

@_cdecl("xsbTyUsage")
public func xsbTyUsage(
    _ bridge: UnsafeMutableRawPointer?,
    _ prompt: UnsafeMutablePointer<Double>?,
    _ completion: UnsafeMutablePointer<Double>?,
    _ calls: UnsafeMutablePointer<Double>?
) {
    guard let bridge, let host = tyHost(bridge) else { return }
    let u = host.usageSnapshot()
    prompt?.pointee = Double(u.prompt)
    completion?.pointee = Double(u.completion)
    calls?.pointee = Double(u.calls)
}
