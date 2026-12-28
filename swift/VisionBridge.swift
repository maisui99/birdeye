// VisionBridge -- macOS native decode / detection bridge for birdeye
// Responsibilities:
//   analyze builds a low-res proxy + foreground instance mask + saliency boxes + animal pose + image classification
//   crop    crops a full-resolution region from the original (RAW included) by normalised coordinates
// Coordinates are always top-left origin, normalised 0..1.

import Foundation
import Vision
import ImageIO
import CoreGraphics

func fail(_ msg: String) -> Never {
    FileHandle.standardError.write((msg + "\n").data(using: .utf8)!)
    exit(2)
}

func openSource(_ path: String) -> CGImageSource {
    let url = URL(fileURLWithPath: path) as CFURL
    guard let src = CGImageSourceCreateWithURL(url, nil) else { fail("ERR_OPEN cannot open: \(path)") }
    return src
}

func writeJSON(_ obj: Any, _ path: String) {
    guard let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]) else { fail("ERR_JSON") }
    try? data.write(to: URL(fileURLWithPath: path))
}

// Proxy image: only used for detection and quick review; long side capped at maxPx
func writeProxy(_ src: CGImageSource, to path: String, maxPx: Int) -> [String: Any] {
    // Prefer the embedded preview first (RAW files usually embed a full-size JPEG that decodes much faster);
    // fall back to decoding the RAW fully only if the preview is too small or missing.
    let lazy: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: false,
        kCGImageSourceCreateThumbnailWithTransform: true,
        kCGImageSourceThumbnailMaxPixelSize: maxPx,
    ]
    var thumb = CGImageSourceCreateThumbnailAtIndex(src, 0, lazy as CFDictionary)
    if thumb == nil || thumb!.width < 1000 {
        let full: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPx,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        thumb = CGImageSourceCreateThumbnailAtIndex(src, 0, full as CFDictionary)
    }
    guard let image = thumb else { fail("ERR_PROXY cannot build proxy image") }
    let w = image.width, h = image.height
    let uti = "public.jpeg" as CFString
    guard let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, uti, 1, nil) else {
        fail("ERR_PROXY_DEST")
    }
    // Large images go through JPEG compression: faster to read and write
    let jpegOpts: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: 0.92]
    CGImageDestinationAddImage(dest, image, jpegOpts as CFDictionary)
    CGImageDestinationFinalize(dest)
    return ["width": w, "height": h]
}

func writeMask(_ obs: VNInstanceMaskObservation, to path: String) -> [String: Any] {
    guard let mask = try? obs.generateMask(forInstances: obs.allInstances) else { fail("ERR_MASK") }
    CVPixelBufferLockBaseAddress(mask, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(mask, .readOnly) }
    let w = CVPixelBufferGetWidth(mask), h = CVPixelBufferGetHeight(mask)
    guard let base = CVPixelBufferGetBaseAddress(mask) else { fail("ERR_MASK_BASE") }
    let src = UnsafeBufferPointer(start: base.assumingMemoryBound(to: Float32.self), count: w * h)
    var out = [UInt8](repeating: 0, count: w * h)
    for i in 0..<(w * h) { out[i] = src[i] > 0 ? 255 : 0 }
    try? Data(out).write(to: URL(fileURLWithPath: path))
    return ["mask_w": w, "mask_h": h]
}

func runAnalyze() {
    let imgPath = CommandLine.arguments[2]
    let jsonPath = CommandLine.arguments[3]
    let maskPath = CommandLine.arguments[4]
    let proxyPath = CommandLine.arguments.count > 5 ? CommandLine.arguments[5] : ""
    let maxPx = CommandLine.arguments.count > 6 ? Int(CommandLine.arguments[6]) ?? 2048 : 2048

    let src = openSource(imgPath)
    var info: [String: Any] = [:]
    if let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any] {
        info["pixel_width"] = props[kCGImagePropertyPixelWidth] ?? 0
        info["pixel_height"] = props[kCGImagePropertyPixelHeight] ?? 0
        info["orientation"] = props[kCGImagePropertyOrientation] ?? 1
    }
    if !proxyPath.isEmpty { info.merge(writeProxy(src, to: proxyPath, maxPx: maxPx)) { a, _ in a } }

    // Proxy for detection (reuse proxyPath to avoid decoding twice)
    guard let detSrc = CGImageSourceCreateWithURL(URL(fileURLWithPath: proxyPath.isEmpty ? imgPath : proxyPath) as CFURL, nil),
          let detImg = CGImageSourceCreateImageAtIndex(detSrc, 0, nil) else { fail("ERR_DECODE") }
    let handler = VNImageRequestHandler(cgImage: detImg, options: [:])

    let maskReq = VNGenerateForegroundInstanceMaskRequest()
    try? handler.perform([maskReq])
    if let obs = maskReq.results?.first {
        info.merge(writeMask(obs, to: maskPath)) { a, _ in a }
        info["instance_count"] = obs.allInstances.count
    } else {
        info["instance_count"] = 0
    }

    var saliency: [[String: Double]] = []
    let salReq = VNGenerateAttentionBasedSaliencyImageRequest()
    try? handler.perform([salReq])
    for o in (salReq.results?.first?.salientObjects ?? []) {
        let b = o.boundingBox
        saliency.append(["x": b.origin.x, "y": 1 - (b.origin.y + b.height), "w": b.width, "h": b.height, "conf": Double(o.confidence)])
    }
    info["saliency"] = saliency

    // Whole-image classification: tells whether there is a bird in the frame at all
    var birdConf = 0.0
    var topLabel = ""
    let clsReq = VNClassifyImageRequest()
    try? handler.perform([clsReq])
    for o in (clsReq.results ?? []) {
        if topLabel.isEmpty { topLabel = o.identifier }
        if o.identifier == "bird" { birdConf = Double(o.confidence) }
    }
    info["bird_conf"] = birdConf
    info["top_label"] = topLabel

    var pose: [[String: Any]] = []
    let poseReq = VNDetectAnimalBodyPoseRequest()
    try? handler.perform([poseReq])
    for o in (poseReq.results ?? []) {
        var joints: [String: [Double]] = [:]
        if let pts = try? o.recognizedPoints(.all) {
            for (k, p) in pts where p.confidence > 0.3 {
                let key = String(describing: k.rawValue)
                joints[key.replacingOccurrences(of: "animal_joint_", with: "")] = [Double(p.location.x), Double(1 - p.location.y), Double(p.confidence)]
            }
        }
        pose.append(["confidence": Double(o.confidence), "joints": joints])
    }
    info["pose"] = pose

    writeJSON(info, jsonPath)
}

func runCrop() {
    // crop <img> <out.png> <x> <y> <w> <h> [maxPx]
    let imgPath = CommandLine.arguments[2]
    let outPath = CommandLine.arguments[3]
    let x = Double(CommandLine.arguments[4]) ?? 0
    let y = Double(CommandLine.arguments[5]) ?? 0
    let w = Double(CommandLine.arguments[6]) ?? 1
    let h = Double(CommandLine.arguments[7]) ?? 1
    let maxPx = CommandLine.arguments.count > 8 ? Int(CommandLine.arguments[8]) ?? 1024 : 1024

    let src = openSource(imgPath)
    guard let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { fail("ERR_DECODE") }
    let W = CGFloat(img.width), H = CGFloat(img.height)
    var rect = CGRect(x: x * W, y: y * H, width: w * W, height: h * H).integral
    rect = rect.intersection(CGRect(x: 0, y: 0, width: W, height: H))
    guard rect.width > 2, rect.height > 2 else { fail("ERR_CROP_RECT") }

    guard let cropped = img.cropping(to: rect) else { fail("ERR_CROP") }

    // Downsample only when the long side exceeds maxPx
    var final = cropped
    let longSide = max(cropped.width, cropped.height)
    if longSide > maxPx {
        let scale = CGFloat(maxPx) / CGFloat(longSide)
        let nw = max(1, Int(CGFloat(cropped.width) * scale))
        let nh = max(1, Int(CGFloat(cropped.height) * scale))
        let space = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(data: nil, width: nw, height: nh, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: space,
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { fail("ERR_CROP_SCALE") }
        ctx.interpolationQuality = .high
        ctx.draw(cropped, in: CGRect(x: 0, y: 0, width: nw, height: nh))
        if let drawn = ctx.makeImage() { final = drawn }
    }

    guard let dest = CGImageDestinationCreateWithURL(URL(fileURLWithPath: outPath) as CFURL, "public.png" as CFString, 1, nil) else {
        fail("ERR_CROP_DEST")
    }
    CGImageDestinationAddImage(dest, final, nil)
    CGImageDestinationFinalize(dest)
    print("{\"width\":\(final.width),\"height\":\(final.height),\"x\":\(x),\"y\":\(y),\"w\":\(w),\"h\":\(h)}")
}

let args = CommandLine.arguments
guard args.count >= 2 else { fail("usage: visionbridge analyze <img> <json> <maskbin> [proxyjpg] [maxPx]\n       visionbridge crop <img> <out.png> <x> <y> <w> <h> [maxPx]") }
switch args[1] {
case "analyze": runAnalyze()
case "crop": runCrop()
default: fail("unknown subcommand: \(args[1])")
}
