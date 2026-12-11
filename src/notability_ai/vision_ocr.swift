// Offline text reader for variant_filter (Apple Vision, macOS): one PNG path per stdin line ->
// "<path>\t<text>" per line, the top candidate of every text observation, left to right, joined by spaces.
// No language correction: a glyph must be read for its shape, not guessed from a dictionary.
import AppKit
import Foundation
import Vision

while let path = readLine() {
    guard let img = NSImage(contentsOfFile: path),
        let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil)
    else {
        print("\(path)\t")
        continue
    }
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = false
    try? VNImageRequestHandler(cgImage: cg, options: [:]).perform([req])
    let obs = (req.results ?? []).sorted { $0.boundingBox.minX < $1.boundingBox.minX }
    let text = obs.compactMap { $0.topCandidates(1).first?.string }.joined(separator: " ")
    print("\(path)\t\(text.replacingOccurrences(of: "\t", with: " "))")
}
