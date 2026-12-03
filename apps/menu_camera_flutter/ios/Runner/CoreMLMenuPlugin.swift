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
import UIKit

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
    private var nativeFrameCache: [String: UIImage] = [:]
    private var nativeFrameOrder: [String] = []
    private var nativeFrameCounter: Int = 0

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
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                do {
                    let uiImg = try self.resolveSourceImage(args: args)
                    let batchOut = try self.inference.recognizeCropBatch(sourceImage: uiImg, crops: parsed)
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
            inferenceQueue.async { [weak self] in
                guard let self = self else { return }
                do {
                    let snap = try self.camera.captureLatestCGImage()
                    let sw = Double(snap.width)
                    let sh = Double(snap.height)
                    let x0 = max(0.0, min(sw - 64.0, (roiXNorm * sw).rounded(.down)))
                    let y0 = max(0.0, min(sh - 64.0, (roiYNorm * sh).rounded(.down)))
                    let rw = max(64.0, min(sw - x0, (roiWNorm * sw).rounded(.up)))
                    let rh = max(64.0, min(sh - y0, (roiHNorm * sh).rounded(.up)))
                    let cropRect = CGRect(x: x0, y: y0, width: rw, height: rh)
                    guard let roiCG = snap.cgImage.cropping(to: cropRect) else {
                        throw Stage4PluginError.inferenceFailure("Failed to crop live spotlight ROI.")
                    }
                    let roiUI = UIImage(cgImage: roiCG)
                    self.lastSpotlightRoiImage = roiUI
                    let (probBytes, canvasSz, meta) = try self.inference.runDetectorPPv6_960(image: roiUI)
                    DispatchQueue.main.async {
                        result([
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
                        includePreviewPng: false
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

        default:
            result(FlutterMethodNotImplemented)
        }
    }
}
