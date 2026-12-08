import Foundation
import Vision
import AppKit

// Fast native macOS Apple Vision batch OCR for handwritten line/glyph crops.
// Usage: vision_ocr <dir_or_list_file> <out_jsonl> [--no-lm]
let args = CommandLine.arguments
guard args.count >= 3 else {
    fputs("Usage: vision_ocr <dir_or_txt_list> <out_jsonl> [--no-lm]\n", stderr)
    exit(1)
}
let inputPath = args[1]
let outPath = args[2]
let useLM = !args.contains("--no-lm")

var files: [String] = []
var isDir: ObjCBool = false
if FileManager.default.fileExists(atPath: inputPath, isDirectory: &isDir), isDir.boolValue {
    let items = (try? FileManager.default.contentsOfDirectory(atPath: inputPath)) ?? []
    files = items.filter { $0.hasSuffix(".png") || $0.hasSuffix(".jpg") }.sorted().map { (inputPath as NSString).appendingPathComponent($0) }
} else {
    let txt = (try? String(contentsOfFile: inputPath, encoding: .utf8)) ?? ""
    files = txt.split(separator: "\n").map { String($0).trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
}

FileManager.default.createFile(atPath: outPath, contents: nil)
guard let fh = FileHandle(forWritingAtPath: outPath) else { exit(2) }
let lock = NSLock()
var done = 0
let total = files.count

DispatchQueue.concurrentPerform(iterations: total) { idx in
    autoreleasepool {
        let path = files[idx]
        var text = ""
        var conf: Float = 0.0
        if let nsImg = NSImage(contentsOfFile: path),
           let cgImg = nsImg.cgImage(forProposedRect: nil, context: nil, hints: nil) {
            let req = VNRecognizeTextRequest()
            req.recognitionLevel = .accurate
            req.recognitionLanguages = ["en-US", "zh-Hant"]
            req.usesLanguageCorrection = useLM
            let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
            try? handler.perform([req])
            if let obs = req.results {
                let parts = obs.compactMap { $0.topCandidates(1).first }
                text = parts.map { $0.string }.joined(separator: " ")
                if !parts.isEmpty {
                    conf = parts.map { $0.confidence }.reduce(0, +) / Float(parts.count)
                }
            }
        }
        let rec: [String: Any] = [
            "id": ((path as NSString).lastPathComponent as NSString).deletingPathExtension,
            "file": path,
            "text": text,
            "conf": round(Double(conf) * 1000.0) / 1000.0
        ]
        if let data = try? JSONSerialization.data(withJSONObject: rec),
           let line = String(data: data, encoding: .utf8) {
            lock.lock()
            fh.write((line + "\n").data(using: .utf8)!)
            done += 1
            if done % 500 == 0 || done == total {
                fputs("OCR progress: \(done)/\(total)\n", stderr)
            }
            lock.unlock()
        }
    }
}
fh.closeFile()
