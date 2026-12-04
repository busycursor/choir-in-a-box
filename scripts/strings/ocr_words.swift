// Every line of printed text on a page image, with its box in pixels from the top left, through Apple's Vision
// framework (on the Neural Engine and GPU): the expression words of an edition (cresc., dim., sempre pp, dolce),
// which Tesseract misses in italic. Output: one JSON list per image.
//   swiftc -O scripts/strings/ocr_words.swift -o engine/tools/ocr_words && engine/tools/ocr_words page.png ...
import Foundation
import Vision
import AppKit

var out: [[String: Any]] = []
for path in CommandLine.arguments.dropFirst() {
    guard let img = NSImage(contentsOfFile: path), let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { continue }
    let w = Double(cg.width), h = Double(cg.height)
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = false
    req.recognitionLanguages = ["it-IT", "de-DE", "en-US"]
    try VNImageRequestHandler(cgImage: cg, options: [:]).perform([req])
    for obs in req.results ?? [] {
        guard let top = obs.topCandidates(1).first else { continue }
        let b = obs.boundingBox
        out.append(["image": path, "text": top.string, "confidence": top.confidence,
                    "x": b.minX * w, "y": (1 - b.maxY) * h, "w": b.width * w, "h": b.height * h])
    }
}
let data = try JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted])
FileHandle.standardOutput.write(data)
