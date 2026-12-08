import Foundation

/// The body of a refused request, for the user to see what the provider
/// complained about. Read as UTF-8, as JSON is: taken byte by byte as
/// scalars, an "é" came out as "Ã©".
enum HTTPErrorBody {
    static let limit = 1500

    static func read(_ bytes: URLSession.AsyncBytes) async throws -> String? {
        var data = Data()
        for try await byte in bytes {
            data.append(byte)
            if data.count > limit { break }
        }
        return text(data)
    }

    static func text(_ data: Data) -> String? {
        let text = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return text.isEmpty ? nil : text
    }
}
