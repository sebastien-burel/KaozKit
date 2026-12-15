import Foundation

/// Generic OpenAI-compatible provider for self-hosted inference servers:
/// vLLM, LM Studio, llama.cpp's `server`, etc. The user supplies the
/// base URL (and optionally an API key) in the settings panel; the
/// model list comes from `/v1/models` like any cloud OpenAI host.
public struct LocalOpenAIProvider: LLMProvider {
    public let id: String = "localOpenAI"
    public let displayName: String = "Compatible OpenAI"

    public let baseURL: URL
    public let apiKey: String
    public let model: String
    /// Sent as `reasoning_effort`; nil leaves the server's default.
    public let reasoningEffort: String?
    /// Sent as `max_tokens`; nil leaves the server's default.
    public let maxTokens: Int?
    /// Where this server reads the reasoning effort.
    public let reasoningEffortField: OpenAICompatibleClient.ReasoningEffortField

    /// Caps one answer, reasoning included. Some servers (basalt) set no
    /// default limit, and a model stuck repeating a tool call would then
    /// fill the whole context (150,000 tokens seen) before stopping. Far
    /// above a normal turn, even at `xhigh`.
    public static let defaultMaxTokens = 32_768

    private let client: OpenAICompatibleClient

    public init(
        baseURL: URL, apiKey: String, model: String, reasoningEffort: String? = nil,
        maxTokens: Int? = LocalOpenAIProvider.defaultMaxTokens,
        reasoningEffortField: OpenAICompatibleClient.ReasoningEffortField = .topLevel,
        session: URLSession = .shared
    ) {
        // Cloud providers we wrap with OpenAICompatibleClient bake the
        // `/v1` (or `/v4`) prefix into a static base URL. Local servers
        // (vLLM, LM Studio, llama.cpp) speak the standard `/v1/*`
        // endpoints, but users type just `http://host:port` in
        // settings — so we append `/v1` when it isn't already there.
        let normalized = Self.normalize(baseURL)
        self.baseURL = normalized
        self.apiKey = apiKey
        self.model = model
        self.reasoningEffort = reasoningEffort
        self.maxTokens = maxTokens
        self.reasoningEffortField = reasoningEffortField
        // vLLM streams the reasoning as `reasoning`: shown, and sent back
        // like the `reasoning_content` of llama.cpp or LM Studio.
        self.client = OpenAICompatibleClient(
            baseURL: normalized, apiKey: apiKey, session: session,
            keepsReasoningField: true, echoesReasoning: true)
    }

    /// What a server's `/v1/models` does not say of an open model, and the
    /// app needs to know: the efforts its reasoning takes, and whether it
    /// sees images and videos. Known by its family in the id, whatever the
    /// server or the quantisation (`Qwen/Qwen4-35B-A3B-FP8`).
    public struct KnownModel: Equatable, Sendable {
        public let reasoning: OpenAICompatibleModelsResponse.Reasoning?
        public let seesImages: Bool
        public let seesVideos: Bool

        public static func of(_ model: String) -> KnownModel? {
            let id = model.lowercased()
            if id.contains("qwen4") {
                // `medium` and `max` are refused; `none` is `enable_thinking: false`.
                return KnownModel(
                    reasoning: .init(values: ["none", "low", "high", "xhigh"], defaultValue: "high"),
                    seesImages: true, seesVideos: true)
            }
            return nil
        }

        /// What the server declares first (Basalt does: the efforts it
        /// takes, `image` and `video` among the inputs), then the family.
        public static func of(_ model: String, reasoning: OpenAICompatibleModelsResponse.Reasoning?,
                              inputs: [String]?) -> KnownModel? {
            let family = of(model)
            guard reasoning != nil || inputs != nil else { return family }
            return KnownModel(
                reasoning: reasoning ?? family?.reasoning,
                seesImages: inputs.map { $0.contains("image") } ?? family?.seesImages ?? false,
                seesVideos: inputs.map { $0.contains("video") } ?? family?.seesVideos ?? false)
        }
    }

    /// Adds `/v1` when the path doesn't already end in `/v<digits>`.
    /// Pure function so the settings UI can show the user the real
    /// URL their queries will hit.
    public static func normalize(_ url: URL) -> URL {
        let path = url.path
        let regex = /\/v\d+\/?$/
        if path.contains(regex) { return url }
        return url.appending(path: "/v1")
    }

    public func availability() async -> ProviderAvailability {
        // No key required for most local servers (vLLM/LM Studio/llama.cpp
        // default to no auth). Reachability check below catches a typo
        // in the URL.
        do {
            let models = try await client.listModels()
            guard models.contains(where: { $0.id == model }) else {
                return .unavailable(
                    reason: "Model \"\(model)\" is not served by this server."
                )
            }
            return .ready
        } catch let error as OpenAICompatibleError {
            return .unavailable(reason: error.errorDescription ?? "Erreur.")
        } catch {
            return .unavailable(reason: error.localizedDescription)
        }
    }

    public func chat(messages: [ChatMessage], tools: [ToolSpec]) -> AsyncThrowingStream<StreamEvent, Error> {
        chat(messages: messages, tools: tools, temperature: nil)
    }

    public func chat(
        messages: [ChatMessage], tools: [ToolSpec], temperature: Double?
    ) -> AsyncThrowingStream<StreamEvent, Error> {
        client.chat(
            model: model, messages: messages, tools: tools, reasoningEffort: reasoningEffort,
            temperature: temperature, maxTokens: maxTokens, reasoningEffortField: reasoningEffortField)
    }

    /// A task's sampling over the provider's own: `max_tokens` is always
    /// sent, the task's cap or the provider's, never the server's default.
    public func chat(
        messages: [ChatMessage], tools: [ToolSpec], sampling: SamplingOptions
    ) -> AsyncThrowingStream<StreamEvent, Error> {
        client.chat(
            model: model, messages: messages, tools: tools,
            reasoningEffort: sampling.reasoningEffort ?? reasoningEffort,
            temperature: sampling.temperature,
            maxTokens: sampling.maxTokens ?? maxTokens ?? Self.defaultMaxTokens,
            topP: sampling.topP, presencePenalty: sampling.presencePenalty,
            reasoningEffortField: reasoningEffortField)
    }
}
