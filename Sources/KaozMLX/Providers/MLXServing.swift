import Foundation
import MLX
import MLXLMCommon
import Synchronization

/// How the chat models of this process are kept, set by whoever answers
/// several people — a server — and left alone by an app for one.
public struct MLXServing: Sendable, Equatable {
    /// How many conversations each model keeps the prompt cache of. One:
    /// another conversation's turn starts over, as does the next one of the
    /// first.
    public var conversations: Int
    /// What the caches kept aside may weigh, in bytes, per model.
    public var cacheBytes: Int
    /// Whether the model last used stays loaded once idle. The others still
    /// leave: a server that shares several must not end with all of them.
    public var keepsLoaded: Bool

    public init(conversations: Int = 1, cacheBytes: Int = 0, keepsLoaded: Bool = false) {
        self.conversations = conversations
        self.cacheBytes = cacheBytes
        self.keepsLoaded = keepsLoaded
    }

    private static let state = Mutex((serving: MLXServing(), lastUsed: ""))

    public static var current: MLXServing {
        get { state.withLock { $0.serving } }
        set { state.withLock { $0.serving = newValue } }
    }

    /// The model of the last turn, of all those in the process.
    static var lastUsed: String {
        get { state.withLock { $0.lastUsed } }
        set { state.withLock { $0.lastUsed = newValue } }
    }
}

/// The prompt caches of the conversations a model is not answering right
/// now, oldest first.
struct ParkedCaches {
    struct Entry {
        let cache: [KVCache]
        let tokens: [Int]
        let snapshot: MLXChatActor.Snapshot?
        /// Whose questions built it; nil for this Mac's own.
        var owner: String? = nil

        var bytes: Int { cache.reduce(0) { $0 + $1.state.reduce(0) { $0 + $1.nbytes } } }
    }

    private(set) var entries: [Entry] = []

    /// Shorter prompts are as quick to read again: a title, a check.
    static let worthKeeping = 512

    /// Puts a conversation aside, and drops the oldest beyond what `serving`
    /// keeps — the one being answered counted.
    mutating func park(_ entry: Entry?, serving: MLXServing) {
        if let entry, entry.tokens.count >= Self.worthKeeping { entries.append(entry) }
        var bytes = entries.map(\.bytes)
        while !entries.isEmpty, entries.count > serving.conversations - 1 || bytes.reduce(0, +) > serving.cacheBytes {
            entries.removeFirst()
            bytes.removeFirst()
        }
    }

    /// What `prompt` may start from: the conversation it goes on with, taken
    /// out; or, when it only opens as another does — the same instructions,
    /// the same memory — a copy of that one's, which stays. Only `owner`'s:
    /// another's would answer sooner when guessed, and so give it away.
    mutating func resume(for prompt: [Int], owner: String? = nil) -> Entry? {
        let common = entries.map { $0.owner == owner ? MLXChatActor.commonPrefixLength($0.tokens, prompt) : 0 }
        guard let best = entries.indices.max(by: { common[$0] < common[$1] }), common[best] > 0 else { return nil }
        if common[best] * 2 >= entries[best].tokens.count { return entries.remove(at: best) }
        return Self.fork(entries[best])
    }

    /// A copy of which a turn may write into without the original changing.
    /// A leaf that comes back from a snapshot is copied from it by `restore`;
    /// it is copied here too, for the prompt that only cuts back.
    static func fork(_ entry: Entry) -> Entry? {
        // Only what is known to copy: the base class traps.
        guard entry.cache.allSatisfy({ $0 is KVCacheSimple || $0 is RotatingKVCache || $0 is ArraysCache })
        else { return nil }
        return Entry(cache: entry.cache.map { $0.copy() }, tokens: entry.tokens, snapshot: entry.snapshot,
                     owner: entry.owner)
    }

    mutating func removeAll() { entries = [] }
}
