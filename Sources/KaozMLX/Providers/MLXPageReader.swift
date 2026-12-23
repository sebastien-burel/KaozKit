import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import MLXHuggingFace
import HuggingFace
import Tokenizers

/// What reading one page gave.
public struct PageReading: Sendable, Equatable {
    /// How the reading ended. Only `.finished` is the page read whole; for
    /// the two others, the caller keeps another reading of the page.
    public enum End: Sendable, Equatable {
        /// The model said it was done.
        case finished
        /// The model wrote the same short run over and over, and was stopped.
        case repeated
        /// The model reached `MLXPageReader.maxTokens` before it was done.
        case tooLong
    }

    /// Markdown, tables as HTML.
    public let text: String
    public let end: End
    /// Tokens written.
    public let tokens: Int
    /// From the page handed over to the last token.
    public let seconds: Double

    public init(text: String, end: End, tokens: Int, seconds: Double) {
        self.text = text
        self.end = end
        self.tokens = tokens
        self.seconds = seconds
    }
}

/// Reads a page image into text with a local OCR model: an entry of the
/// catalogue's `ocr` category, LightOnOCR-3 today. Kept apart from
/// `MLXChatActor` on purpose: read through the chat path, a table lost its
/// column headers (OCR bench, 21 December 2026). Here the model is asked as
/// its card says, and in no other way.
///
/// One actor per model, loaded on the first page from its folder on disk —
/// downloaded first if missing — and unloaded once idle. Pages are read one
/// at a time: MLX has one Metal queue per process.
public actor MLXPageReader {
    private static var instances: [String: MLXPageReader] = [:]

    @MainActor
    static public func shared(for modelID: String) -> MLXPageReader {
        if let existing = instances[modelID] { return existing }
        let reader = MLXPageReader(modelID: modelID)
        instances[modelID] = reader
        return reader
    }

    /// The long side a page is read at, in pixels, as the model card asks.
    /// A larger image is brought down to it. Left alone, mlx-swift-lm would
    /// bring any image down to about 1.3 megapixels, small print and all.
    public static let pageSide = 2_048

    /// The most tokens one page may take. The densest page of the bench
    /// took 3,270.
    public static let maxTokens = 6_000

    public let modelID: String
    private var container: ModelContainer?
    private let downloader: any Downloader
    private let tokenizerLoader: any TokenizerLoader

    /// Pages come one after another while a document is read: two idle
    /// minutes mean it is done, and the model's memory goes back to the
    /// chat model.
    private let idleTimeout: Duration = .seconds(120)
    private var lastUsedAt: Date = .distantPast
    private var idleUnloadTask: Task<Void, Never>?
    /// The page being read, or the model being loaded, if any: done once
    /// that has returned.
    private var pageInFlight: Task<Void, Never>?

    private init(modelID: String) {
        self.modelID = modelID
        self.downloader = #hubDownloader()
        self.tokenizerLoader = ReaderTokenizerLoader()
    }

    /// `#huggingFaceTokenizerLoader()`, but a tokenizer class swift-transformers
    /// does not list is read as the BPE tokenizer instead of refused.
    /// LightOnOCR-3 names `Qwen3_5Tokenizer`, which swift-transformers 1.4
    /// maps to that tokenizer and 1.3 does not know.
    private struct ReaderTokenizerLoader: TokenizerLoader {
        func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
            let upstream = try await AutoTokenizer.from(modelFolder: directory, strict: false)
            return #adaptHuggingFaceTokenizer(upstream)
        }
    }

    // MARK: - Public

    /// Loads the model without reading a page, downloading it first when it
    /// is not on disk. The settings call it as the model is chosen, so that
    /// an architecture this build cannot run shows then, not at the first
    /// document. Unloaded once idle, as after a page.
    public func load() async throws {
        let turn = await takeTurn()
        defer { turn.finish() }
        try Task.checkCancellation()
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        defer {
            lastUsedAt = Date()
            scheduleIdleUnload()
        }
        _ = try await loadIfNeeded()
    }

    /// Reads one page. The first page of a session loads the model, and
    /// downloads it first when it is not on disk. `seed` picks the draw: the
    /// same seed reads the same page the same way, and a page that looped
    /// may read to the end from another.
    public func read(_ page: CGImage, seed: UInt64 = 0) async throws -> PageReading {
        let turn = await takeTurn()
        defer { turn.finish() }
        try Task.checkCancellation()

        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        defer {
            lastUsedAt = Date()
            scheduleIdleUnload()
        }
        let container = try await loadIfNeeded()
        let started = Date()

        var processing = UserInput.Processing()
        processing.maxPixels = Self.pageSide * Self.pageSide
        // The card's way: the image alone, no instruction, no thinking.
        let input = UserInput(
            chat: [.user("", images: [.ciImage(CIImage(cgImage: page))])],
            processing: processing,
            additionalContext: ["enable_thinking": false])
        let prepared = try await container.prepare(input: input)
        // The card's sampling, from the seed given: a reading can be played
        // again as it was, on the bench or for a customer's report.
        let parameters = GenerateParameters(
            maxTokens: Self.maxTokens, temperature: 0.2, topP: 0.9, seed: seed)
        // `ModelContainer.generate` drops the task that runs the model; it is
        // kept here so that a reading stopped early can wait for the model to
        // leave the GPU. A process that ended first died on a Metal assertion.
        // The first page loads the vision tower within the prefill, on this
        // thread, where `generate` would have loaded it just before.
        let run = try await container.perform(nonSendable: prepared) { context, input in
            let iterator = try TokenIterator(
                input: input, model: context.model, parameters: parameters)
            let (events, task) = generateTask(
                promptTokenCount: input.text.tokens.size,
                modelConfiguration: context.configuration,
                tokenizer: context.tokenizer,
                iterator: iterator)
            return Run(events: events, task: task)
        }

        var text = ""
        var chunks = 0
        var repeated = false
        var info: GenerateCompletionInfo?
        reading: for await generation in run.events {
            switch generation {
            case .chunk(let chunk):
                text += chunk
                chunks += 1
                if Self.endsInRepetition(text) {
                    repeated = true
                    break reading
                }
            case .info(let completion):
                info = completion
            default:
                break
            }
            if Task.isCancelled { break reading }
        }
        // Stops a generation the loop left early; it ends at its next token.
        run.task.cancel()
        await run.task.value
        try Task.checkCancellation()

        let end: PageReading.End = repeated ? .repeated
            : info?.stopReason == .length ? .tooLong
            : .finished
        return PageReading(
            text: text.trimmingCharacters(in: .whitespacesAndNewlines),
            end: end,
            tokens: info?.generationTokenCount ?? chunks,
            seconds: Date().timeIntervalSince(started))
    }

    /// Drops the loaded model, reclaiming its memory. The next page reloads
    /// it.
    public func unload() {
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        container = nil
    }

    /// Unloads every reader — the manual "décharger" command, beside
    /// `MLXChatActor.unloadAll()` and `MLXEmbeddingActor.unloadAll()`.
    @MainActor
    static public func unloadAll() async {
        for reader in instances.values { await reader.unload() }
    }

    /// True when `text` ends with one short run — `maxPeriod` bytes at most —
    /// written `minRepeats` times in a row, over `minSpan` bytes at least: a
    /// model caught in a loop, as the 16-bit LightOnOCR-3 wrote the same
    /// table cell 963 times. The span keeps a form's long line of
    /// underscores from passing for one. A false alarm costs only the page's
    /// reading by the caller's other means.
    public static func endsInRepetition(
        _ text: String, maxPeriod: Int = 64, minRepeats: Int = 50, minSpan: Int = 256
    ) -> Bool {
        let tail = Array(text.utf8.suffix(max(maxPeriod * minRepeats, minSpan)))
        for period in 1...maxPeriod {
            let span = max(period * minRepeats, minSpan)
            // Spans only grow with the period.
            guard span <= tail.count else { break }
            var periodic = true
            for i in (tail.count - span)..<(tail.count - period) where tail[i] != tail[i + period] {
                periodic = false
                break
            }
            if periodic { return true }
        }
        return false
    }

    // MARK: - Internals

    /// Waits for the page before this one, and holds the model until the
    /// returned turn is finished. One page at a time, in the order asked, as
    /// `MLXChatActor` runs its turns: two at once would load the model twice
    /// and hold twice the memory the catalogue announces. The turn is taken
    /// and replaced without a suspension in between.
    private func takeTurn() async -> AsyncStream<Void>.Continuation {
        let previous = pageInFlight
        let (released, release) = AsyncStream<Void>.makeStream()
        pageInFlight = Task { for await _ in released {} }
        await previous?.value
        return release
    }

    /// A generation under way: what it writes, and the task that runs it.
    private struct Run: Sendable {
        let events: AsyncStream<Generation>
        let task: Task<Void, Never>
    }

    private func loadIfNeeded() async throws -> ModelContainer {
        if let container { return container }
        // The snapshot on disk, downloaded first if it is not: by id, the hub
        // would be asked to resolve the revision at every load.
        let snapshot = try await MLXModelStore.shared.download(modelID: modelID)
        let loaded: ModelContainer
        do {
            loaded = try await VLMModelFactory.shared.loadContainer(
                from: downloader,
                using: tokenizerLoader,
                configuration: ModelConfiguration(directory: snapshot)
            )
        } catch let error as ModelFactoryError {
            // As for a chat model: an architecture this build of
            // mlx-swift-lm does not know is no fault of the model.
            switch error {
            case .unsupportedModelType(let type), .unsupportedProcessorType(let type):
                throw MLXChatActor.ChatError.architectureNotImplemented(modelID: modelID, type: type)
            default:
                throw error
            }
        }
        container = loaded
        // Recently used, for the eviction pass at the next launch.
        await MLXModelStore.shared.touch(modelID: modelID)
        return loaded
    }

    private func scheduleIdleUnload() {
        idleUnloadTask?.cancel()
        let scheduledAt = lastUsedAt
        let timeout = idleTimeout
        idleUnloadTask = Task { [weak self] in
            try? await Task.sleep(for: timeout)
            if Task.isCancelled { return }
            await self?.unloadIfStill(scheduledAt: scheduledAt)
        }
    }

    private func unloadIfStill(scheduledAt: Date) {
        guard lastUsedAt == scheduledAt else { return }
        unload()
    }
}
