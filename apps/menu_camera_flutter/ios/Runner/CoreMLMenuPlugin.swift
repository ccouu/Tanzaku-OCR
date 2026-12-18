// Stage 4 Native iOS Core ML + AVFoundation + Read-Only SQLite Flutter Plugin.
//
// Exposes typed MethodChannel ("com.menucamera.stage4/coreml_backend") for:
//   - initialize / getCapabilities (manifest & compiled .mlmodelc resource inspection)
//   - startCameraPreview / capturePreviewStreamFrame / stopCameraPreview (AVFoundation exact stream buffer)
//   - runDetectorOBB1024 (V5 YOLO11n-OBB Core ML -> raw [1,7,21504] Float32)
//   - runRecognizerCrop (split RecognizerFeatureExtractor + host valid_T slice + RecognizerRecurrentHead)
//   - lookupSqlTerms / lookupPhrasePlan (read-only SQLite culinary_menu.db)
//   - loadBundledAssetBytes (loads bundled vocab / gzipped CharLM V2 / Lexicon V3)
//
// Zero Python, zero localhost server, zero cloud APIs on iOS.
// Compilation & on-device execution remain unverified until macOS/Xcode/iPhone 15 CI & device testing.

import Flutter
import Foundation
import PhotosUI
import SwiftUI
#if canImport(Translation)
import Translation
#endif
import UIKit
import Vision

enum Stage4PluginError: Error {
    case assetsNotBundled(missing: [String])
    case invalidArguments(String)
    case inferenceFailure(String)

    var flutterError: FlutterError {
        switch self {
        case .assetsNotBundled(let missing):
            return FlutterError(
                code: "COREML_ASSETS_NOT_BUNDLED",
                message: "Missing compiled Stage 4 iOS bundle resources: \(missing.joined(separator: ", ")).",
                details: ["missing_assets": missing]
            )
        case .invalidArguments(let msg):
            return FlutterError(code: "INVALID_ARGUMENTS", message: msg, details: nil)
        case .inferenceFailure(let msg):
            return FlutterError(code: "INFERENCE_FAILURE", message: msg, details: nil)
        }
    }
}

public final class CoreMLMenuPlugin: NSObject, FlutterPlugin {
    private let inferenceQueue = DispatchQueue(label: "com.menucamera.stage4.inference")
    private let inference = Stage4CoreMLInference()
    private let sqliteStore = Stage4SQLiteStore()
    private let camera: Stage4NativeCamera
    private var lastSpotlightRoiImage: UIImage?
    private var lastSpotlightRegCG: CGImage?
    private var lastSpotlightGray64: [UInt8]?
    private var lastSpotlightRoiSize: CGSize = .zero
    private var lastSpotlightKeyframeId: Int = 0
    private var stabilityAnchorRegCG: CGImage?
    private var stabilityAnchorGray64: [UInt8]?
    private var stabilityAnchorRoiSize: CGSize = .zero
    private var lastSpotlightFrameGen: UInt64 = 0
    private var lastSpotlightDxPx: Double = 0.0
    private var lastSpotlightDyPx: Double = 0.0
    private var lastSpotlightKeyframeValid: Bool = false
    private var lastSpotlightStabilityStable: Bool = false
    private var lastSpotlightStabilityDrift: Double = 0.0
    private var nativeFrameCache: [String: UIImage] = [:]
    private var nativeFrameOrder: [String] = []
    private var pendingPhotoPickerResult: FlutterResult?
    private var nativeFrameCounter: Int = 0

    private static let spotlightRegGrid = 128

    private func downsample128To64(_ gray128: [UInt8]) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: 64 * 64)
        for y in 0..<64 {
            let r0 = (y * 2) * 128
            let r1 = r0 + 128
            let dst = y * 64
            for x in 0..<64 {
                let x2 = x * 2
                let sum = Int(gray128[r0 + x2]) + Int(gray128[r0 + x2 + 1]) +
                    Int(gray128[r1 + x2]) + Int(gray128[r1 + x2 + 1])
                out[dst + x] = UInt8(sum >> 2)
            }
        }
        return out
    }

    private func makeGrayCGImage(_ gray: [UInt8], size: Int) -> CGImage? {
        let data = Data(gray)
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        return CGImage(
            width: size,
            height: size,
            bitsPerComponent: 8,
            bitsPerPixel: 8,
            bytesPerRow: size,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        )
    }

    private func computeGray64EdgeMean(_ gray64: [UInt8]) -> Double {
        var sum = 0
        for y in 0..<63 {
            let row = y * 64
            let next = row + 64
            for x in 0..<63 {
                let v = Int(gray64[row + x])
                let dx = Int(gray64[row + x + 1]) - v
                let dy = Int(gray64[next + x]) - v
                sum += (dx >= 0 ? dx : -dx) + (dy >= 0 ? dy : -dy)
            }
        }
        return Double(sum) / Double(63 * 63 * 2)
    }

    private func shiftedGray64Mad(prev: [UInt8], curr: [UInt8], shiftX: Int, shiftY: Int) -> Double {
        let sz = 64
        let xStart = max(0, shiftX)
        let xEnd = min(sz, sz + shiftX)
        let yStart = max(0, shiftY)
        let yEnd = min(sz, sz + shiftY)
        let w = xEnd - xStart
        let h = yEnd - yStart
        if w <= 0 || h <= 0 || (w * h) < (sz * sz * 2) / 5 {
            return 255.0
        }
        var sum = 0
        for y in yStart..<yEnd {
            let py = y - shiftY
            let cRow = y * sz
            let pRow = py * sz
            for x in xStart..<xEnd {
                let px = x - shiftX
                let diff = Int(curr[cRow + x]) - Int(prev[pRow + px])
                sum += diff >= 0 ? diff : -diff
            }
        }
        return Double(sum) / Double(w * h)
    }

    private func estimateSpotlightMotion(
        prevRegCG: CGImage,
        prevGray64: [UInt8],
        prevRoiSize: CGSize,
        currRegCG: CGImage,
        currGray64: [UInt8],
        currRoiSize: CGSize
    ) -> (tracked: Bool, dxPx: Double, dyPx: Double, mad: Double) {
        let w = Double(currRoiSize.width)
        let h = Double(currRoiSize.height)
        if Int(prevRoiSize.width) != Int(currRoiSize.width) ||
            Int(prevRoiSize.height) != Int(currRoiSize.height) || w <= 0 || h <= 0 {
            return (false, 0.0, 0.0, 255.0)
        }
        let mad0 = shiftedGray64Mad(prev: prevGray64, curr: currGray64, shiftX: 0, shiftY: 0)
        if mad0 < 9.0 {
            return (true, 0.0, 0.0, mad0)
        }

        // Run translational registration on tiny 128x128 grayscale CGImages (~1ms, zero full-frame raster).
        let req = VNTranslationalImageRegistrationRequest(targetedCGImage: prevRegCG, options: [:])
        let handler = VNImageRequestHandler(cgImage: currRegCG, options: [:])
        do {
            try handler.perform([req])
            guard let obs = req.results?.first as? VNImageTranslationAlignmentObservation else {
                return (false, 0.0, 0.0, mad0)
            }
            let regSz = Double(Self.spotlightRegGrid)
            let txPx = Double(obs.alignmentTransform.tx) * (w / regSz)
            let tyPx = Double(obs.alignmentTransform.ty) * (h / regSz)
            // Verify sign against 64x64 grayscale overlap SAD so top-left vs bottom-left origin is guaranteed.
            let candA = (dx: txPx, dy: -tyPx)
            let candB = (dx: -txPx, dy: tyPx)
            let madA = shiftedGray64Mad(
                prev: prevGray64,
                curr: currGray64,
                shiftX: Int((candA.dx / w * 64.0).rounded()),
                shiftY: Int((candA.dy / h * 64.0).rounded())
            )
            let madB = shiftedGray64Mad(
                prev: prevGray64,
                curr: currGray64,
                shiftX: Int((candB.dx / w * 64.0).rounded()),
                shiftY: Int((candB.dy / h * 64.0).rounded())
            )
            let best = madA <= madB ? (candA.dx, candA.dy, madA) : (candB.dx, candB.dy, madB)
            let chosen = mad0 <= best.2 ? (0.0, 0.0, mad0) : best
            let tracked = chosen.2 < 32.0 && abs(chosen.0) <= w * 0.25 && abs(chosen.1) <= h * 0.25
            return (tracked, chosen.0, chosen.1, chosen.2)
        } catch {
            return (false, 0.0, 0.0, mad0)
        }
    }

    private func storeNativeFrame(_ image: UIImage) -> String {
        nativeFrameCounter += 1
        let frameId = "ios_frame_\(nativeFrameCounter)"
        if nativeFrameOrder.count >= 4, let oldest = nativeFrameOrder.first {
            nativeFrameOrder.removeFirst()
            nativeFrameCache.removeValue(forKey: oldest)
        }
        nativeFrameCache[frameId] = image
        nativeFrameOrder.append(frameId)
        return frameId
    }

    private func resolveSourceImage(args: [String: Any]) throws -> UIImage {
        if let frameId = args["native_frame_id"] as? String,
           let cached = nativeFrameCache[frameId] {
            return cached
        }
        if let typed = args["image_bytes"] as? FlutterStandardTypedData,
           let uiImg = UIImage(data: typed.data) {
            return uiImg
        }
        throw Stage4PluginError.invalidArguments("Expected valid 'native_frame_id' or 'image_bytes'.")
    }

    init(textureRegistry: FlutterTextureRegistry?) {
        self.camera = Stage4NativeCamera(textureRegistry: textureRegistry)
        super.init()
    }

    public static func register(with registrar: FlutterPluginRegistrar) {
        let channel = FlutterMethodChannel(
            name: "com.menucamera.stage4/coreml_backend",
            binaryMessenger: registrar.messenger()
        )
        let instance = CoreMLMenuPlugin(textureRegistry: registrar.textures())
        registrar.addMethodCallDelegate(instance, channel: channel)
    }

    public func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
        switch call.method {
        case "initialize", "getCapabilities":
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                let missing = self.inference.missingRequiredResources()
                var sqliteReady = false
                if missing.isEmpty, let dbURL = self.inference.bundledResourceURL("culinary_menu.db") {
                    do {
                        try self.sqliteStore.open(path: dbURL.path)
                        sqliteReady = true
                    } catch {
                        sqliteReady = false
                    }
                }
                DispatchQueue.main.async {
                    result([
                        "status": missing.isEmpty ? "ready" : "assets_not_bundled",
                        "backend_id": "ios_coreml_native",
                        "device_name": UIDevice.current.model,
                        "os_version": UIDevice.current.systemVersion,
                        "bundle_id": Stage4CoreMLInference.bundleId,
                        "missing_assets": missing,
                        "capabilities": [
                            "avfoundation_stream_camera": true,
                            "coreml_split_recognizer": true,
                            "coreml_obb_1024_detector": true,
                            "readonly_sqlite_store": sqliteReady,
                            "compiled_models_present": missing.isEmpty,
                            "l6_recognizer_present": self.inference.hasL6Recognizer,
                            "active_recognizer_variant": self.inference.activeRecognizerVariant,
                        ],
                    ])
                }
                if missing.isEmpty {
                    // Non-blocking background pre-warm on serial inferenceQueue while user aims camera.
                    self.inferenceQueue.async { [weak self] in
                        self?.inference.warmupModelsIfNeeded()
                    }
                }
            }

        case "setRecognizerVariant":
            let args = call.arguments as? [String: Any] ?? [:]
            let variant = (args["variant"] as? String) ?? "l5"
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                self.inference.setRecognizerVariant(variant)
                let active = self.inference.activeRecognizerVariant
                let hasL6 = self.inference.hasL6Recognizer
                DispatchQueue.main.async {
                    result([
                        "active_recognizer_variant": active,
                        "l6_recognizer_present": hasL6,
                    ])
                }
            }

        case "startCameraPreview":
            camera.startPreview { res in
                DispatchQueue.main.async {
                    switch res {
                    case .success(let payload): result(payload)
                    case .failure(let err):
                        result(FlutterError(code: "CAMERA_START_FAILED", message: err.localizedDescription, details: nil))
                    }
                }
            }

        case "stopCameraPreview":
            camera.stopPreview {
                DispatchQueue.main.async { result(["stopped": true]) }
            }

        case "setCameraFocusPoint":
            let args = call.arguments as? [String: Any] ?? [:]
            let x = (args["x"] as? NSNumber)?.doubleValue ?? 0.5
            let y = (args["y"] as? NSNumber)?.doubleValue ?? 0.5
            camera.setFocusPoint(x: x, y: y) { ok in
                DispatchQueue.main.async { result(["focused": ok]) }
            }

        case "capturePreviewStreamFrame":
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                do {
                    let snap = try self.camera.captureLatestCGImage()
                    let uiImg = UIImage(cgImage: snap.cgImage)
                    let frameId = self.storeNativeFrame(uiImg)
                    // Hardware-accelerated JPEG for Flutter UI display (~15ms vs ~200ms PNG),
                    // while Core ML runs directly on the lossless native CGImage via native_frame_id.
                    guard let previewBytes = uiImg.jpegData(compressionQuality: 0.92) ?? uiImg.pngData() else {
                        throw Stage4PluginError.inferenceFailure("Failed to encode shutter preview frame.")
                    }
                    let frame: [String: Any] = [
                        "png_bytes": FlutterStandardTypedData(bytes: previewBytes),
                        "stream_width": snap.width,
                        "stream_height": snap.height,
                        "stream_rotation": 0,
                        "capture_source": "ios_avfoundation_stream_buffer",
                        "native_frame_id": frameId,
                    ]
                    DispatchQueue.main.async { result(frame) }
                } catch {
                    DispatchQueue.main.async {
                        result(FlutterError(code: "CAMERA_CAPTURE_FAILED", message: error.localizedDescription, details: nil))
                    }
                }
            }

        case "runDetectorDiagnostic":
            let args = call.arguments as? [String: Any] ?? [:]
            let typed = args["image_bytes"] as? FlutterStandardTypedData
            let cpuOnly = args["cpu_only"] as? Bool ?? false
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                do {
                    let imageData: Data
                    if let typed = typed {
                        imageData = typed.data
                    } else if let url = self.inference.bundledResourceURL("menu-101.jpg") {
                        imageData = try Data(contentsOf: url)
                    } else {
                        throw Stage4PluginError.assetsNotBundled(missing: ["menu-101.jpg"])
                    }
                    guard let image = UIImage(data: imageData) else {
                        throw Stage4PluginError.invalidArguments("Cannot decode diagnostic source image")
                    }
                    let (bytes, canvasSz, meta) = try self.inference.runDetectorPPv6_960(image: image, cpuOnly: cpuOnly, captureDiagnostics: true)
                    let report: [String: Any] = [
                        "status": "passed", "stage": "native_detector_complete",
                        "detector_type": "ppocrv6_dbnet_960",
                        "native": self.inference.lastDetectorDiagnostics,
                        "prob_map_f32": FlutterStandardTypedData(bytes: bytes),
                        "canvas_size": canvasSz, "ppv6_meta": meta,
                    ]
                    DispatchQueue.main.async { result(report) }
                } catch {
                    let report: [String: Any] = ["status": "failed", "stage": "native_detector_error", "error": String(describing: error), "native": self.inference.lastDetectorDiagnostics]
                    DispatchQueue.main.async { result(report) }
                }
            }

        case "runDetectorOBB1024":
            guard let args = call.arguments as? [String: Any] else {
                result(Stage4PluginError.invalidArguments("Expected arguments map for runDetectorOBB1024.").flutterError)
                return
            }
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                do {
                    let uiImg = try self.resolveSourceImage(args: args)
                    let (probBytes, canvasSz, meta) = try self.inference.runDetectorPPv6_960(image: uiImg)
                    DispatchQueue.main.async {
                        result([
                            "detector_type": "ppocrv6_dbnet_960",
                            "prob_map_f32": FlutterStandardTypedData(bytes: probBytes),
                            "canvas_size": canvasSz,
                            "ppv6_meta": meta,
                        ])
                    }
                } catch let err as Stage4PluginError {
                    DispatchQueue.main.async { result(err.flutterError) }
                } catch {
                    DispatchQueue.main.async { result(Stage4PluginError.inferenceFailure(error.localizedDescription).flutterError) }
                }
            }

        case "runRecognizerCrop":
            guard let args = call.arguments as? [String: Any],
                  let poly = args["polygon"] as? [[Double]],
                  let ori = args["orientation_flag"] as? Int else {
                result(Stage4PluginError.invalidArguments("Expected polygon, orientation_flag, and native_frame_id/image_bytes.").flutterError)
                return
            }
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                do {
                    let uiImg = try self.resolveSourceImage(args: args)
                    let out = try self.inference.recognizeCrop(
                        sourceImage: uiImg,
                        polygon: poly,
                        orientationFlag: ori
                    )
                    DispatchQueue.main.async { result(out) }
                } catch let err as Stage4PluginError {
                    DispatchQueue.main.async { result(err.flutterError) }
                } catch {
                    DispatchQueue.main.async { result(Stage4PluginError.inferenceFailure(error.localizedDescription).flutterError) }
                }
            }

        case "runRecognizerBatch":
            guard let args = call.arguments as? [String: Any],
                  let rawCrops = args["crops"] as? [[String: Any]] else {
                result(Stage4PluginError.invalidArguments("Expected crops list and native_frame_id/image_bytes for runRecognizerBatch.").flutterError)
                return
            }
            var parsed: [(polygon: [[Double]], orientationFlag: Int)] = []
            parsed.reserveCapacity(rawCrops.count)
            for item in rawCrops {
                guard let poly = item["polygon"] as? [[Double]],
                      let ori = item["orientation_flag"] as? Int else {
                    result(Stage4PluginError.invalidArguments("Invalid crop entry in runRecognizerBatch.").flutterError)
                    return
                }
                parsed.append((polygon: poly, orientationFlag: ori))
            }
            let reqVariant = args["recognizer_variant"] as? String
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                do {
                    let uiImg = try self.resolveSourceImage(args: args)
                    let batchOut = try self.inference.recognizeCropBatch(
                        sourceImage: uiImg,
                        crops: parsed,
                        recognizerVariant: reqVariant
                    )
                    DispatchQueue.main.async { result(batchOut) }
                } catch let err as Stage4PluginError {
                    DispatchQueue.main.async { result(err.flutterError) }
                } catch {
                    DispatchQueue.main.async { result(Stage4PluginError.inferenceFailure(error.localizedDescription).flutterError) }
                }
            }

        case "runLiveSpotlightDetect":
            let args = call.arguments as? [String: Any] ?? [:]
            let roiXNorm = (args["roi_x"] as? NSNumber)?.doubleValue ?? 0.15
            let roiYNorm = (args["roi_y"] as? NSNumber)?.doubleValue ?? 0.28
            let roiWNorm = (args["roi_w"] as? NSNumber)?.doubleValue ?? 0.70
            let roiHNorm = (args["roi_h"] as? NSNumber)?.doubleValue ?? 0.36
            let stillDriftThresh = max(
                0.02,
                min(0.15, (args["stability_drift_threshold"] as? NSNumber)?.doubleValue ?? 0.06)
            )
            let stillMadThresh = min(35.0, 14.0 + stillDriftThresh * 200.0)
            // Support both explicit request_detect and legacy allow_skip_detect.
            let requestDetect: Bool
            if let explicit = args["request_detect"] as? Bool {
                requestDetect = explicit
            } else {
                requestDetect = !((args["allow_skip_detect"] as? Bool) ?? false)
            }
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                do {
                    // Grab latest camera pixel buffer + monotonic generation with zero rasterization.
                    let snap = try self.camera.copyLatestBufferSnapshot()
                    let sw = Double(snap.width)
                    let sh = Double(snap.height)
                    let x0 = max(0.0, min(sw - 64.0, (roiXNorm * sw).rounded(.down)))
                    let y0 = max(0.0, min(sh - 64.0, (roiYNorm * sh).rounded(.down)))
                    let rw = max(64.0, min(sw - x0, (roiWNorm * sw).rounded(.up)))
                    let rh = max(64.0, min(sh - y0, (roiHNorm * sh).rounded(.up)))
                    let roiSize = CGSize(width: rw, height: rh)

                    // Deduplicate identical camera frame generations when only tracking (zero pixel work).
                    if !requestDetect && snap.generation == self.lastSpotlightFrameGen &&
                        self.stabilityAnchorGray64 != nil {
                        DispatchQueue.main.async {
                            result([
                                "skipped_detect": true,
                                "unchanged_frame": true,
                                "frame_generation": Int(snap.generation),
                                "keyframe_id": self.lastSpotlightKeyframeId,
                                "motion_tracked": self.lastSpotlightKeyframeValid,
                                "motion_dx_px": self.lastSpotlightDxPx,
                                "motion_dy_px": self.lastSpotlightDyPx,
                                "motion_mad": 0.0,
                                "stability_stable": self.lastSpotlightStabilityStable,
                                "stability_drift_norm": self.lastSpotlightStabilityDrift,
                                "blurry": false,
                                "roi_px_x": x0,
                                "roi_px_y": y0,
                                "roi_px_w": rw,
                                "roi_px_h": rh,
                                "stream_width": snap.width,
                                "stream_height": snap.height,
                            ])
                        }
                        return
                    }

                    // Sample 128x128 grayscale ROI directly from 32BGRA pixel buffer (no CIContext / no full-frame raster).
                    let currGray128 = self.camera.sampleRoiGrayFromBuffer(
                        pixelBuffer: snap.pixelBuffer,
                        x0: Int(x0),
                        y0: Int(y0),
                        rw: Int(rw),
                        rh: Int(rh),
                        gridSize: Self.spotlightRegGrid
                    )
                    let currGray64 = self.downsample128To64(currGray128)
                    let edgeMean = self.computeGray64EdgeMean(currGray64)
                    let isBlurry = edgeMean < 5.5
                    guard let currRegCG = self.makeGrayCGImage(currGray128, size: Self.spotlightRegGrid) else {
                        throw Stage4PluginError.inferenceFailure("Failed to build grayscale registration image.")
                    }

                    // 1) Track against detection keyframe anchor (safety movement threshold: <= 18% of ROI).
                    var kfMotion = (tracked: false, dxPx: 0.0, dyPx: 0.0, mad: 255.0)
                    if let prevRegCG = self.lastSpotlightRegCG,
                       let prevGray64 = self.lastSpotlightGray64 {
                        kfMotion = self.estimateSpotlightMotion(
                            prevRegCG: prevRegCG,
                            prevGray64: prevGray64,
                            prevRoiSize: self.lastSpotlightRoiSize,
                            currRegCG: currRegCG,
                            currGray64: currGray64,
                            currRoiSize: roiSize
                        )
                    }
                    let keyframeValid = kfMotion.tracked &&
                        abs(kfMotion.dxPx) <= rw * 0.18 &&
                        abs(kfMotion.dyPx) <= rh * 0.18

                    // 2) Track accumulated drift against stability anchor (allows <=2.5% jitter; resets on slow pan).
                    var stabilityStable = false
                    var stabilityDriftNorm = 0.0
                    if let stRegCG = self.stabilityAnchorRegCG,
                       let stGray64 = self.stabilityAnchorGray64 {
                        let stMotion = self.estimateSpotlightMotion(
                            prevRegCG: stRegCG,
                            prevGray64: stGray64,
                            prevRoiSize: self.stabilityAnchorRoiSize,
                            currRegCG: currRegCG,
                            currGray64: currGray64,
                            currRoiSize: roiSize
                        )
                        stabilityDriftNorm = max(abs(stMotion.dxPx) / max(1.0, rw), abs(stMotion.dyPx) / max(1.0, rh))
                        stabilityStable = stMotion.tracked && stabilityDriftNorm <= stillDriftThresh && stMotion.mad < stillMadThresh
                    }
                    if !stabilityStable {
                        self.stabilityAnchorRegCG = currRegCG
                        self.stabilityAnchorGray64 = currGray64
                        self.stabilityAnchorRoiSize = roiSize
                    }

                    self.lastSpotlightFrameGen = snap.generation
                    self.lastSpotlightDxPx = kfMotion.dxPx
                    self.lastSpotlightDyPx = kfMotion.dyPx
                    self.lastSpotlightKeyframeValid = keyframeValid
                    self.lastSpotlightStabilityStable = stabilityStable
                    self.lastSpotlightStabilityDrift = stabilityDriftNorm

                    // Cheap tracking-only fast path: zero CIContext, zero full-res raster, zero PP-OCRv6.
                    if !requestDetect {
                        DispatchQueue.main.async {
                            result([
                                "skipped_detect": true,
                                "unchanged_frame": false,
                                "frame_generation": Int(snap.generation),
                                "keyframe_id": self.lastSpotlightKeyframeId,
                                "motion_tracked": keyframeValid,
                                "motion_dx_px": kfMotion.dxPx,
                                "motion_dy_px": kfMotion.dyPx,
                                "motion_mad": kfMotion.mad,
                                "stability_stable": stabilityStable,
                                "stability_drift_norm": stabilityDriftNorm,
                                "blurry": isBlurry,
                                "roi_px_x": x0,
                                "roi_px_y": y0,
                                "roi_px_w": rw,
                                "roi_px_h": rh,
                                "stream_width": snap.width,
                                "stream_height": snap.height,
                            ])
                        }
                        return
                    }

                    // Keyframe detection path: rasterize ONLY the full-resolution ROI crop
                    // and preserve exact poly960 detection + full-res OCR quality.
                    let roiCG = try self.camera.rasterizeRoiCGImage(
                        pixelBuffer: snap.pixelBuffer,
                        streamWidth: snap.width,
                        streamHeight: snap.height,
                        x0: x0,
                        y0: y0,
                        rw: rw,
                        rh: rh
                    )
                    let roiUI = UIImage(cgImage: roiCG)
                    self.lastSpotlightKeyframeId += 1
                    self.lastSpotlightRoiImage = roiUI
                    self.lastSpotlightRegCG = currRegCG
                    self.lastSpotlightGray64 = currGray64
                    self.lastSpotlightRoiSize = roiSize
                    self.lastSpotlightDxPx = 0.0
                    self.lastSpotlightDyPx = 0.0
                    self.lastSpotlightKeyframeValid = true

                    let (probBytes, canvasSz, meta) = try self.inference.runDetectorPPv6_960(image: roiUI)
                    DispatchQueue.main.async {
                        result([
                            "skipped_detect": false,
                            "unchanged_frame": false,
                            "frame_generation": Int(snap.generation),
                            "keyframe_id": self.lastSpotlightKeyframeId,
                            "motion_tracked": kfMotion.tracked,
                            "motion_dx_px": kfMotion.dxPx,
                            "motion_dy_px": kfMotion.dyPx,
                            "motion_mad": kfMotion.mad,
                            "stability_stable": stabilityStable,
                            "stability_drift_norm": stabilityDriftNorm,
                            "blurry": isBlurry,
                            "detector_type": "ppocrv6_dbnet_960",
                            "prob_map_f32": FlutterStandardTypedData(bytes: probBytes),
                            "canvas_size": canvasSz,
                            "ppv6_meta": meta,
                            "roi_px_x": x0,
                            "roi_px_y": y0,
                            "roi_px_w": Double(roiCG.width),
                            "roi_px_h": Double(roiCG.height),
                            "stream_width": snap.width,
                            "stream_height": snap.height,
                        ])
                    }
                } catch let err as Stage4PluginError {
                    DispatchQueue.main.async { result(err.flutterError) }
                } catch {
                    DispatchQueue.main.async { result(Stage4PluginError.inferenceFailure(error.localizedDescription).flutterError) }
                }
            }

        case "runLiveSpotlightRecognizeBatch":
            guard let args = call.arguments as? [String: Any],
                  let rawCrops = args["crops"] as? [[String: Any]] else {
                result(Stage4PluginError.invalidArguments("Expected crops list for runLiveSpotlightRecognizeBatch.").flutterError)
                return
            }
            var parsed: [(polygon: [[Double]], orientationFlag: Int)] = []
            parsed.reserveCapacity(rawCrops.count)
            for item in rawCrops {
                guard let poly = item["polygon"] as? [[Double]],
                      let ori = item["orientation_flag"] as? Int else {
                    result(Stage4PluginError.invalidArguments("Invalid crop entry in runLiveSpotlightRecognizeBatch.").flutterError)
                    return
                }
                parsed.append((polygon: poly, orientationFlag: ori))
            }
            let reqVariant = args["recognizer_variant"] as? String
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                guard let roiUI = self.lastSpotlightRoiImage else {
                    DispatchQueue.main.async { result([]) }
                    return
                }
                do {
                    let batchOut = try self.inference.recognizeCropBatch(
                        sourceImage: roiUI,
                        crops: parsed,
                        includePreviewPng: false,
                        recognizerVariant: reqVariant
                    )
                    DispatchQueue.main.async { result(batchOut) }
                } catch let err as Stage4PluginError {
                    DispatchQueue.main.async { result(err.flutterError) }
                } catch {
                    DispatchQueue.main.async { result(Stage4PluginError.inferenceFailure(error.localizedDescription).flutterError) }
                }
            }

        case "clearLiveSpotlightCache":
            inferenceQueue.async { [weak self] in
                self?.lastSpotlightRoiImage = nil
                self?.lastSpotlightRegCG = nil
                self?.lastSpotlightGray64 = nil
                self?.lastSpotlightRoiSize = .zero
                self?.lastSpotlightKeyframeId = 0
                self?.stabilityAnchorRegCG = nil
                self?.stabilityAnchorGray64 = nil
                self?.stabilityAnchorRoiSize = .zero
                self?.lastSpotlightFrameGen = 0
                self?.lastSpotlightDxPx = 0.0
                self?.lastSpotlightDyPx = 0.0
                self?.lastSpotlightKeyframeValid = false
                self?.lastSpotlightStabilityStable = false
                self?.lastSpotlightStabilityDrift = 0.0
                DispatchQueue.main.async { result(["cleared": true]) }
            }

        case "lookupSqlTerms":
            guard let args = call.arguments as? [String: Any],
                  let terms = args["terms"] as? [String] else {
                result(Stage4PluginError.invalidArguments("Expected 'terms' list.").flutterError)
                return
            }
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                if let dbURL = self.inference.bundledResourceURL("culinary_menu.db") {
                    try? self.sqliteStore.open(path: dbURL.path)
                }
                let rows = self.sqliteStore.lookupTerms(terms)
                DispatchQueue.main.async { result(rows) }
            }

        case "lookupSqlTermsV6":
            guard let args = call.arguments as? [String: Any],
                  let terms = args["terms"] as? [String] else {
                result(Stage4PluginError.invalidArguments("Expected 'terms' list for lookupSqlTermsV6.").flutterError)
                return
            }
            let lang = (args["lang"] as? String) ?? "en"
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                if let dbURL = self.inference.bundledResourceURL("culinary_menu.db") {
                    try? self.sqliteStore.open(path: dbURL.path)
                }
                let rows = self.sqliteStore.lookupTermsV6(terms, lang: lang)
                DispatchQueue.main.async { result(rows) }
            }

        case "lookupSakeBrands":
            guard let args = call.arguments as? [String: Any],
                  let names = args["names"] as? [String] else {
                result(Stage4PluginError.invalidArguments("Expected 'names' list for lookupSakeBrands.").flutterError)
                return
            }
            let lang = (args["lang"] as? String) ?? "en"
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                if let dbURL = self.inference.bundledResourceURL("culinary_menu.db") {
                    try? self.sqliteStore.open(path: dbURL.path)
                }
                let rows = self.sqliteStore.lookupSakeBrands(names, lang: lang)
                DispatchQueue.main.async { result(rows) }
            }

        case "lookupFishProfiles":
            guard let args = call.arguments as? [String: Any],
                  let names = args["names"] as? [String] else {
                result(Stage4PluginError.invalidArguments("Expected 'names' list for lookupFishProfiles.").flutterError)
                return
            }
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                if let dbURL = self.inference.bundledResourceURL("culinary_menu.db") {
                    try? self.sqliteStore.open(path: dbURL.path)
                }
                let rows = self.sqliteStore.lookupFishProfiles(names)
                DispatchQueue.main.async { result(rows) }
            }

        case "loadAmbiguousSenses":
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                if let dbURL = self.inference.bundledResourceURL("culinary_menu.db") {
                    try? self.sqliteStore.open(path: dbURL.path)
                }
                let rows = self.sqliteStore.loadAmbiguousSenses()
                DispatchQueue.main.async { result(rows) }
            }

        case "lookupPhrasePlan":
            guard let args = call.arguments as? [String: Any],
                  let phrase = args["phrase"] as? String else {
                result(Stage4PluginError.invalidArguments("Expected 'phrase' string.").flutterError)
                return
            }
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                if let dbURL = self.inference.bundledResourceURL("culinary_menu.db") {
                    try? self.sqliteStore.open(path: dbURL.path)
                }
                let plan = self.sqliteStore.lookupPhrasePlan(phrase)
                DispatchQueue.main.async { result(plan) }
            }

        case "loadBundledAssetBytes":
            guard let args = call.arguments as? [String: Any],
                  let name = args["filename"] as? String else {
                result(Stage4PluginError.invalidArguments("Expected 'filename' string.").flutterError)
                return
            }
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                guard let url = self.inference.bundledResourceURL(name),
                      let data = try? Data(contentsOf: url) else {
                    DispatchQueue.main.async {
                        result(Stage4PluginError.assetsNotBundled(missing: [name]).flutterError)
                    }
                    return
                }
                DispatchQueue.main.async {
                    result(FlutterStandardTypedData(bytes: data))
                }
            }

        case "pickPhotoFromLibrary":
            DispatchQueue.main.async { [weak self] in
                self?.presentPhotoLibraryPicker(result: result)
            }

        case "translateBatchAppleOnDevice":
            guard let args = call.arguments as? [String: Any],
                  let texts = args["texts"] as? [String] else {
                result(Stage4PluginError.invalidArguments("Expected 'texts' list for translateBatchAppleOnDevice.").flutterError)
                return
            }
            let targetLang = (args["target_lang"] as? String) ?? "en"
            DispatchQueue.main.async { [weak self] in
                self?.runAppleOnDeviceBatchTranslation(
                    texts: texts,
                    targetLang: targetLang,
                    result: result
                )
            }

        case "openExternalUrl":
            guard let args = call.arguments as? [String: Any],
                  let urlStr = args["url"] as? String,
                  let url = URL(string: urlStr),
                  let scheme = url.scheme?.lowercased(),
                  (scheme == "https" || scheme == "http") else {
                result(false)
                return
            }
            DispatchQueue.main.async {
                UIApplication.shared.open(url, options: [:]) { ok in
                    result(ok)
                }
            }

        default:
            result(FlutterMethodNotImplemented)
        }
    }

    private func topMostViewController() -> UIViewController? {
        let scenes = UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .filter { $0.activationState == .foregroundActive }
        let root = scenes.first?.windows.first(where: { $0.isKeyWindow })?.rootViewController
            ?? UIApplication.shared.connectedScenes
                .compactMap { $0 as? UIWindowScene }
                .flatMap { $0.windows }
                .first?.rootViewController
        var top = root
        while let presented = top?.presentedViewController {
            top = presented
        }
        return top
    }

    private func normalizeUprightImage(_ image: UIImage) -> UIImage {
        if image.imageOrientation == .up { return image }
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: image.size, format: format)
        return renderer.image { _ in
            image.draw(in: CGRect(origin: .zero, size: image.size))
        }
    }

    private func presentPhotoLibraryPicker(result: @escaping FlutterResult) {
        if let prev = pendingPhotoPickerResult {
            prev(nil)
            pendingPhotoPickerResult = nil
        }
        guard let presenter = topMostViewController() else {
            result(FlutterError(code: "NO_VIEW_CONTROLLER", message: "No active view controller to present photo library.", details: nil))
            return
        }
        var config = PHPickerConfiguration(photoLibrary: .shared())
        config.filter = .images
        config.selectionLimit = 1
        config.preferredAssetRepresentationMode = .current
        let picker = PHPickerViewController(configuration: config)
        picker.delegate = self
        picker.presentationController?.delegate = self
        pendingPhotoPickerResult = result
        presenter.present(picker, animated: true)
    }
}

extension CoreMLMenuPlugin: PHPickerViewControllerDelegate, UIAdaptivePresentationControllerDelegate {
    public func presentationControllerDidDismiss(_ presentationController: UIPresentationController) {
        if let cb = pendingPhotoPickerResult {
            pendingPhotoPickerResult = nil
            cb(nil)
        }
    }

    public func picker(_ picker: PHPickerViewController, didFinishPicking results: [PHPickerResult]) {
        picker.dismiss(animated: true)
        guard let cb = pendingPhotoPickerResult else { return }
        pendingPhotoPickerResult = nil
        guard let first = results.first else {
            cb(nil)
            return
        }
        let provider = first.itemProvider
        let suggestedName = provider.suggestedName ?? "photo_library"
        guard provider.canLoadObject(ofClass: UIImage.self) else {
            cb(FlutterError(code: "PHOTO_LOAD_FAILED", message: "Selected item is not a readable image.", details: nil))
            return
        }
        provider.loadObject(ofClass: UIImage.self) { [weak self] object, error in
            guard let self = self else { return }
            if let error = error {
                DispatchQueue.main.async {
                    cb(FlutterError(code: "PHOTO_LOAD_FAILED", message: error.localizedDescription, details: nil))
                }
                return
            }
            guard let rawImg = object as? UIImage else {
                DispatchQueue.main.async {
                    cb(FlutterError(code: "PHOTO_LOAD_FAILED", message: "Could not decode selected photo.", details: nil))
                }
                return
            }
            self.inferenceQueue.async {
                let encodeStart = CFAbsoluteTimeGetCurrent()
                let upright = self.normalizeUprightImage(rawImg)
                let frameId = self.storeNativeFrame(upright)
                let width = Int(upright.cgImage?.width ?? Int(upright.size.width))
                let height = Int(upright.cgImage?.height ?? Int(upright.size.height))
                guard let jpegData = upright.jpegData(compressionQuality: 0.94) ?? upright.pngData() else {
                    DispatchQueue.main.async {
                        cb(FlutterError(code: "PHOTO_ENCODE_FAILED", message: "Failed to encode selected photo.", details: nil))
                    }
                    return
                }
                let encodeMs = (CFAbsoluteTimeGetCurrent() - encodeStart) * 1000.0
                DispatchQueue.main.async {
                    cb([
                        "bytes": FlutterStandardTypedData(bytes: jpegData),
                        "filename": "\(suggestedName).jpg",
                        "width": width,
                        "height": height,
                        "native_frame_id": frameId,
                        "encode_ms": encodeMs,
                    ])
                }
            }
        }
    }

    private func runAppleOnDeviceBatchTranslation(
        texts: [String],
        targetLang: String,
        result: @escaping FlutterResult
    ) {
        if texts.isEmpty {
            result(["status": "ok", "translations": [String]()])
            return
        }
        #if canImport(Translation)
        if #available(iOS 18.0, *) {
            guard let presenter = topMostViewController() else {
                result(["status": "no_presenter", "translations": [String]()])
                return
            }
            var completed = false
            var hostRef: UIHostingController<AppleBatchTranslationBridgeView>?
            let finish: ([String: Any]) -> Void = { payload in
                DispatchQueue.main.async {
                    guard !completed else { return }
                    completed = true
                    if let host = hostRef {
                        host.willMove(toParent: nil)
                        host.view.removeFromSuperview()
                        host.removeFromParent()
                        hostRef = nil
                    }
                    result(payload)
                }
            }

            let bridgeView = AppleBatchTranslationBridgeView(
                texts: texts,
                targetLang: targetLang,
                onComplete: { translated, errMsg in
                    if let errMsg = errMsg {
                        finish(["status": "error", "error": errMsg, "translations": translated])
                    } else {
                        finish(["status": "ok", "translations": translated])
                    }
                }
            )
            let host = UIHostingController(rootView: bridgeView)
            hostRef = host
            host.view.backgroundColor = .clear
            host.view.isUserInteractionEnabled = false
            host.view.frame = CGRect(x: 0, y: 0, width: 1, height: 1)
            presenter.addChild(host)
            presenter.view.addSubview(host.view)
            host.didMove(toParent: presenter)

            // Safety timeout in case user dismisses language download sheet or system stalls
            DispatchQueue.main.asyncAfter(deadline: .now() + 25.0) {
                finish(["status": "timeout", "translations": [String]()])
            }
            return
        }
        #endif
        result(["status": "ios18_required", "translations": [String]()])
    }
}

#if canImport(Translation)
@available(iOS 18.0, *)
private struct AppleBatchTranslationBridgeView: View {
    let texts: [String]
    let targetLang: String
    let onComplete: ([String], String?) -> Void

    private static func mapLocaleId(_ code: String) -> String {
        switch code {
        case "zh-Hans": return "zh-Hans"
        case "zh-Hant": return "zh-Hant"
        case "ko": return "ko"
        case "de": return "de"
        default: return "en"
        }
    }

    var body: some View {
        Color.clear
            .translationTask(
                source: Locale.Language(identifier: "ja"),
                target: Locale.Language(identifier: Self.mapLocaleId(targetLang))
            ) { session in
                do {
                    try await session.prepareTranslation()
                    let requests = texts.enumerated().map { idx, txt in
                        TranslationSession.Request(sourceText: txt, clientIdentifier: "\(idx)")
                    }
                    let responses = try await session.translations(from: requests)
                    var out = Array(repeating: "", count: texts.count)
                    for resp in responses {
                        if let cid = resp.clientIdentifier, let idx = Int(cid), idx >= 0 && idx < out.count {
                            out[idx] = resp.targetText
                        }
                    }
                    onComplete(out, nil)
                } catch {
                    onComplete([], error.localizedDescription)
                }
            }
    }
}
#endif
