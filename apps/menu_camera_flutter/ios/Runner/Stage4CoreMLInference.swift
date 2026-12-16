// Stage 4 v2 Native iOS Core ML Inference Engine:
//   - PP-OCRv6_small_det (960x960 BGR ImageNet-normalized top-left canvas -> prob_map [1, 1, 960, 960] Float32)
//   - Exact Split Recognizer (L2_v09 EMA 2,250 chars + blank = 2,251 classes):
//       1) RecognizerFeatureExtractor_fp32.mlmodelc on physical replicate-padded bucket [64,128,256,384,512]
//          with per_crop_std(std_floor=0.05, valid_only=True)
//       2) Host valid_T = (validW + 3) / 4 prefix slice BEFORE backward LSTM
//       3) RecognizerRecurrentHead_fp32.mlmodelc on [1, 256, valid_T] -> [valid_T, 1, 2251] Float32
//   - CoreImage clipped perspective rectification + once-only 90° CCW vertical rotation + H64 aspect strip.

import CoreGraphics
import CoreImage
import CoreML
import Foundation
import UIKit

final class Stage4CoreMLInference {
    static let bundleId = "stage4_l4v10_ema_2326_ppv6_lmv3_lexv3_20261201"
    static let detectorImgSz = 960
    static let recognizerBuckets: [Int] = [64, 128, 256, 384, 512]
    static let perCropStdFloor: Float = 0.05
    static let detImageNetMean: [Float] = [0.485, 0.456, 0.406]
    static let detImageNetStd: [Float] = [0.229, 0.224, 0.225]

    private var detectorModel: MLModel?
    private var detectorCPUOnly = false
    private(set) var lastDetectorDiagnostics: [String: Any] = [:]
    private var unifiedRecognizerModel: MLModel?
    private var unifiedL6RecognizerModel: MLModel?
    private var featExtractorModel: MLModel?
    private var recurrentHeadModel: MLModel?
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private(set) var modelsLoaded = false
    private(set) var activeRecognizerVariant: String = "l5"

    var hasL6Recognizer: Bool {
        return unifiedL6RecognizerModel != nil || bundledResourceURL("RecognizerL6Unified_fp32.mlmodelc") != nil
    }

    func setRecognizerVariant(_ variant: String) {
        let norm = variant.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        activeRecognizerVariant = (norm == "l6") ? "l6" : "l5"
    }

    func bundledResourceURL(_ filename: String) -> URL? {
        let ns = filename as NSString
        let name = ns.deletingPathExtension
        let ext = ns.pathExtension
        if let u = Bundle.main.url(forResource: name, withExtension: ext, subdirectory: "Stage4Bundle") {
            return u
        }
        return Bundle.main.url(forResource: name, withExtension: ext)
    }

    func missingRequiredResources() -> [String] {
        var required = [
            "PPOCRv6SmallDet960_fp32.mlmodelc",
            "target_vocab_active.json",
            "char_lm_4g_hp1010_v2.json.gz",
            "lexicon_index_v3_22112026.json.gz",
            "culinary_menu.db",
        ]
        if bundledResourceURL("RecognizerUnified_fp32.mlmodelc") == nil {
            required.append("RecognizerFeatureExtractor_fp32.mlmodelc")
            required.append("RecognizerRecurrentHead_fp32.mlmodelc")
        }
        return required.filter { bundledResourceURL($0) == nil }
    }

    private func loadDetectorIfNeeded(cpuOnly: Bool = false) throws {
        if detectorModel != nil && detectorCPUOnly == cpuOnly { return }
        guard let url = bundledResourceURL("PPOCRv6SmallDet960_fp32.mlmodelc") else {
            throw Stage4PluginError.assetsNotBundled(missing: ["PPOCRv6SmallDet960_fp32.mlmodelc"])
        }
        let config = MLModelConfiguration()
        config.computeUnits = cpuOnly ? .cpuOnly : .all
        detectorModel = try MLModel(contentsOf: url, configuration: config)
        detectorCPUOnly = cpuOnly
    }

    func loadModelsIfNeeded() throws {
        if modelsLoaded { return }
        let missing = missingRequiredResources()
        if !missing.isEmpty {
            throw Stage4PluginError.assetsNotBundled(missing: missing)
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all

        try loadDetectorIfNeeded()
        if let unifiedURL = bundledResourceURL("RecognizerUnified_fp32.mlmodelc") {
            unifiedRecognizerModel = try MLModel(contentsOf: unifiedURL, configuration: cfg)
        } else if let featURL = bundledResourceURL("RecognizerFeatureExtractor_fp32.mlmodelc"),
                  let headURL = bundledResourceURL("RecognizerRecurrentHead_fp32.mlmodelc") {
            featExtractorModel = try MLModel(contentsOf: featURL, configuration: cfg)
            recurrentHeadModel = try MLModel(contentsOf: headURL, configuration: cfg)
        } else {
            throw Stage4PluginError.assetsNotBundled(missing: missingRequiredResources())
        }
        // Optional dual-model warm load: load L6D-CTCSl-S2e4 alongside L5 into RAM for instant HUD toggle
        if let l6URL = bundledResourceURL("RecognizerL6Unified_fp32.mlmodelc") {
            unifiedL6RecognizerModel = try? MLModel(contentsOf: l6URL, configuration: cfg)
        }
        modelsLoaded = true
    }

    /// Background pre-warm: loads Core ML models and runs 1 tiny zero-tensor prediction
    /// per model so ANE/GPU execution plans are compiled before the user taps shutter.
    func warmupModelsIfNeeded() {
        do {
            try loadModelsIfNeeded()
            if let det = detectorModel {
                let detIn = try MLMultiArray(shape: [1, 3, 960, 960], dataType: .float32)
                let detProv = try MLDictionaryFeatureProvider(dictionary: [
                    "image_norm": MLFeatureValue(multiArray: detIn)
                ])
                _ = try? det.prediction(from: detProv)
            }
            if let unified = unifiedRecognizerModel {
                let img = try MLMultiArray(shape: [1, 3, 64, 128], dataType: .float32)
                let ori = try MLMultiArray(shape: [1], dataType: .float32)
                ori[0] = 0.0
                let lens = try MLMultiArray(shape: [8], dataType: .float32)
                for i in 0..<8 { lens[i] = 32.0 }
                let prov = try MLDictionaryFeatureProvider(dictionary: [
                    "image": MLFeatureValue(multiArray: img),
                    "orientation": MLFeatureValue(multiArray: ori),
                    "valid_lengths": MLFeatureValue(multiArray: lens),
                ])
                _ = try? unified.prediction(from: prov)
                // Warm-load L6 unified model into RAM as well so HUD toggle is instant
                if let unifiedL6 = unifiedL6RecognizerModel {
                    _ = try? unifiedL6.prediction(from: prov)
                }
            } else {
                if let feat = featExtractorModel {
                    let img = try MLMultiArray(shape: [1, 3, 64, 128], dataType: .float32)
                    let ori = try MLMultiArray(shape: [1], dataType: .float32)
                    ori[0] = 0.0
                    let featProv = try MLDictionaryFeatureProvider(dictionary: [
                        "image": MLFeatureValue(multiArray: img),
                        "orientation": MLFeatureValue(multiArray: ori),
                    ])
                    _ = try? feat.prediction(from: featProv)
                }
                if let head = recurrentHeadModel {
                    let vf = try MLMultiArray(shape: [1, 256, 16], dataType: .float32)
                    let headProv = try MLDictionaryFeatureProvider(dictionary: [
                        "valid_features": MLFeatureValue(multiArray: vf)
                    ])
                    _ = try? head.prediction(from: headProv)
                }
            }
        } catch {
            // Best-effort warmup; any real load error will still be surfaced on capture.
        }
    }

    /// Resize image preserving aspect ratio (max side == 960), place top-left on 960x960 BGR ImageNet-normalized
    /// canvas (0.0 pad on right/bottom), and run PP-OCRv6_small_det Core ML model.
    func runDetectorPPv6_960(image: UIImage, cpuOnly: Bool = false, captureDiagnostics: Bool = false) throws -> (probMapBytes: Data, canvasSize: Int, meta: [String: Double]) {
        let start = ProcessInfo.processInfo.systemUptime
        lastDetectorDiagnostics = [
            "stage": "load_detector",
            "detector_type": "ppocrv6_dbnet_960",
            "precision": "fp32",
            "compute_units": cpuOnly ? "cpuOnly" : "all",
            "ui_image_orientation": image.imageOrientation.rawValue,
        ]
        try loadDetectorIfNeeded(cpuOnly: cpuOnly)
        lastDetectorDiagnostics["model_load_ms"] = (ProcessInfo.processInfo.systemUptime - start) * 1000
        lastDetectorDiagnostics["stage"] = "prepare_image"
        guard let model = detectorModel, let cg = image.cgImage else {
            throw Stage4PluginError.inferenceFailure("PP-OCRv6 detector model or CGImage unavailable.")
        }

        let sz = Self.detectorImgSz
        let srcW = Double(cg.width)
        let srcH = Double(cg.height)
        let gain = Double(sz) / max(srcW, srcH)
        let newW = max(32, min(sz, Int((srcW * gain).rounded())))
        let newH = max(32, min(sz, Int((srcH * gain).rounded())))

        lastDetectorDiagnostics["source_width"] = cg.width
        lastDetectorDiagnostics["source_height"] = cg.height
        lastDetectorDiagnostics["input_shape"] = [1, 3, sz, sz]
        if captureDiagnostics {
            lastDetectorDiagnostics["source_preview_png_b64"] = image.pngData()?.base64EncodedString() ?? ""
        }

        var rgba = [UInt8](repeating: 0, count: sz * sz * 4)
        for i in stride(from: 3, to: rgba.count, by: 4) { rgba[i] = 255 }

        let colorSpace = CGColorSpaceCreateDeviceRGB()
        rgba.withUnsafeMutableBytes { ptr in
            if let ctx = CGContext(
                data: ptr.baseAddress,
                width: sz,
                height: sz,
                bitsPerComponent: 8,
                bytesPerRow: sz * 4,
                space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) {
                ctx.interpolationQuality = .medium
                // CoreGraphics origin is bottom-left; place resized image at top-left (y = sz - newH)
                ctx.draw(cg, in: CGRect(x: 0, y: sz - newH, width: newW, height: newH))
            }
        }

        let inputArr = try MLMultiArray(shape: [1, 3, NSNumber(value: sz), NSNumber(value: sz)], dataType: .float32)
        let dst = inputArr.dataPointer.bindMemory(to: Float.self, capacity: 3 * sz * sz)
        let plane = sz * sz
        for i in 0..<(3 * plane) { dst[i] = 0.0 }

        let m0 = Self.detImageNetMean[0], m1 = Self.detImageNetMean[1], m2 = Self.detImageNetMean[2]
        let s0 = Self.detImageNetStd[0], s1 = Self.detImageNetStd[1], s2 = Self.detImageNetStd[2]
        for y in 0..<newH {
            let rowOff = y * sz
            for x in 0..<newW {
                let p = rowOff + x
                let base = p * 4
                let r = Float(rgba[base]) / 255.0
                let g = Float(rgba[base + 1]) / 255.0
                let b = Float(rgba[base + 2]) / 255.0
                // PP-OCRv6 expects BGR order with mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                dst[p] = (b - m0) / s0
                dst[plane + p] = (g - m1) / s1
                dst[2 * plane + p] = (r - m2) / s2
            }
        }

        if captureDiagnostics {
            let provider = CGDataProvider(data: Data(rgba) as CFData)
            if let provider = provider, let preview = CGImage(
                width: sz, height: sz, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: sz * 4,
                space: colorSpace, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
            ) {
                lastDetectorDiagnostics["detector_input_png_b64"] = UIImage(cgImage: preview).pngData()?.base64EncodedString() ?? ""
            }
        }
        lastDetectorDiagnostics["model_resource"] = "PPOCRv6SmallDet960_fp32.mlmodelc"
        lastDetectorDiagnostics["app_version"] = Bundle.main.infoDictionary?["CFBundleShortVersionString"] ?? "unknown"
        lastDetectorDiagnostics["build_number"] = Bundle.main.infoDictionary?["CFBundleVersion"] ?? "unknown"
        lastDetectorDiagnostics["os_version"] = UIDevice.current.systemVersion
        lastDetectorDiagnostics["device"] = UIDevice.current.model
        lastDetectorDiagnostics["ppv6_meta"] = ["src_w": srcW, "src_h": srcH, "new_w": Double(newW), "new_h": Double(newH), "canvas_size": Double(sz)]
        lastDetectorDiagnostics["stage"] = "coreml_predict"

        let predictStart = ProcessInfo.processInfo.systemUptime
        let provider = try MLDictionaryFeatureProvider(dictionary: ["image_norm": MLFeatureValue(multiArray: inputArr)])
        let out = try model.prediction(from: provider)
        guard let probArr = out.featureValue(for: "prob_map")?.multiArrayValue else {
            throw Stage4PluginError.inferenceFailure("Detector output 'prob_map' missing.")
        }
        lastDetectorDiagnostics["predict_ms"] = (ProcessInfo.processInfo.systemUptime - predictStart) * 1000
        lastDetectorDiagnostics["stage"] = "read_output"

        let shape = probArr.shape.map { $0.intValue }
        lastDetectorDiagnostics["output_shape"] = shape
        lastDetectorDiagnostics["output_strides"] = probArr.strides.map { $0.intValue }
        lastDetectorDiagnostics["output_dtype"] = String(describing: probArr.dataType)
        let count = shape.reduce(1, *)
        guard count == sz * sz || count == 2 * sz * sz else {
            throw Stage4PluginError.inferenceFailure("Unexpected detector prob_map shape: \(shape)")
        }
        let floatData = multiArrayToContiguousFloat32Data(probArr, count: count)
        floatData.withUnsafeBytes { bytes in
            let values = bytes.bindMemory(to: Float.self)
            var finiteCount = 0
            var maxProb: Float = 0
            var ge020 = 0
            var ge045 = 0
            for v in values {
                if v.isFinite {
                    finiteCount += 1
                    if v > maxProb { maxProb = v }
                    if v >= 0.20 { ge020 += 1 }
                    if v >= 0.45 { ge045 += 1 }
                }
            }
            lastDetectorDiagnostics["finite_output_values"] = finiteCount
            lastDetectorDiagnostics["nonfinite_output_values"] = count - finiteCount
            lastDetectorDiagnostics["max_class_confidence"] = Double(maxProb)
            lastDetectorDiagnostics["pixels_ge_020_045"] = [ge020, ge045]
        }
        lastDetectorDiagnostics["stage"] = "detector_complete"
        lastDetectorDiagnostics["detector_total_ms"] = (ProcessInfo.processInfo.systemUptime - start) * 1000
        return (
            floatData,
            sz,
            ["src_w": srcW, "src_h": srcH, "new_w": Double(newW), "new_h": Double(newH), "canvas_size": Double(sz)]
        )
    }

    /// Rectify one polygon -> upright crop + H64 strip -> split Core ML recognizer -> raw FP32 logits.
    func recognizeCrop(
        sourceImage: UIImage,
        polygon: [[Double]],
        orientationFlag: Int
    ) throws -> [String: Any] {
        let batch = try recognizeCropBatch(
            sourceImage: sourceImage,
            crops: [(polygon: polygon, orientationFlag: orientationFlag)],
            includePreviewPng: true
        )
        guard let first = batch.first else {
            throw Stage4PluginError.inferenceFailure("Empty crop recognition output.")
        }
        return first
    }

    /// Extract compact per-frame Top-K payload for one batch element `batchIdx` across `0..<validT`.
    private func extractUnifiedTopK(
        blankArr: MLMultiArray,
        valsArr: MLMultiArray,
        idsArr: MLMultiArray,
        batchIdx: Int,
        validT: Int
    ) -> (blankData: Data, valsData: Data, idsData: Data, topk: Int) {
        let topk = valsArr.shape.count >= 3 ? valsArr.shape[2].intValue : 12
        var blankOut = Data(count: validT * MemoryLayout<Float>.stride)
        var valsOut = Data(count: validT * topk * MemoryLayout<Float>.stride)
        var idsOut = Data(count: validT * topk * MemoryLayout<UInt16>.stride)

        let bS0 = blankArr.strides[0].intValue
        let bS1 = blankArr.strides[1].intValue
        let vS0 = valsArr.strides[0].intValue
        let vS1 = valsArr.strides[1].intValue
        let vS2 = valsArr.strides[2].intValue
        let iS0 = idsArr.strides[0].intValue
        let iS1 = idsArr.strides[1].intValue
        let iS2 = idsArr.strides[2].intValue

        blankOut.withUnsafeMutableBytes { bRaw in
            let dst = bRaw.bindMemory(to: Float.self).baseAddress!
            let baseB = batchIdx * bS0
            if blankArr.dataType == .float32 {
                let src = blankArr.dataPointer.assumingMemoryBound(to: Float.self)
                if bS1 == 1 {
                    memcpy(dst, src.advanced(by: baseB), validT * MemoryLayout<Float>.stride)
                } else {
                    for t in 0..<validT { dst[t] = src[baseB + t * bS1] }
                }
            } else if #available(iOS 16.0, *), blankArr.dataType == .float16 {
                let src = blankArr.dataPointer.assumingMemoryBound(to: UInt16.self)
                for t in 0..<validT { dst[t] = Float(Float16(bitPattern: src[baseB + t * bS1])) }
            } else {
                for t in 0..<validT { dst[t] = blankArr[[NSNumber(value: batchIdx), NSNumber(value: t)]].floatValue }
            }
        }

        valsOut.withUnsafeMutableBytes { vRaw in
            let dst = vRaw.bindMemory(to: Float.self).baseAddress!
            let baseV = batchIdx * vS0
            if valsArr.dataType == .float32 {
                let src = valsArr.dataPointer.assumingMemoryBound(to: Float.self)
                if vS2 == 1 {
                    let rowBytes = topk * MemoryLayout<Float>.stride
                    for t in 0..<validT {
                        memcpy(dst.advanced(by: t * topk), src.advanced(by: baseV + t * vS1), rowBytes)
                    }
                } else {
                    for t in 0..<validT {
                        let sRow = baseV + t * vS1
                        let dRow = t * topk
                        for k in 0..<topk { dst[dRow + k] = src[sRow + k * vS2] }
                    }
                }
            } else if #available(iOS 16.0, *), valsArr.dataType == .float16 {
                let src = valsArr.dataPointer.assumingMemoryBound(to: UInt16.self)
                for t in 0..<validT {
                    let sRow = baseV + t * vS1
                    let dRow = t * topk
                    for k in 0..<topk { dst[dRow + k] = Float(Float16(bitPattern: src[sRow + k * vS2])) }
                }
            } else {
                for t in 0..<validT {
                    let dRow = t * topk
                    for k in 0..<topk {
                        dst[dRow + k] = valsArr[[NSNumber(value: batchIdx), NSNumber(value: t), NSNumber(value: k)]].floatValue
                    }
                }
            }
        }

        idsOut.withUnsafeMutableBytes { iRaw in
            let dst = iRaw.bindMemory(to: UInt16.self).baseAddress!
            let baseI = batchIdx * iS0
            if idsArr.dataType == .int32 {
                let src = idsArr.dataPointer.assumingMemoryBound(to: Int32.self)
                for t in 0..<validT {
                    let sRow = baseI + t * iS1
                    let dRow = t * topk
                    for k in 0..<topk {
                        let v = src[sRow + k * iS2]
                        dst[dRow + k] = UInt16(clamping: v)
                    }
                }
            } else {
                for t in 0..<validT {
                    let dRow = t * topk
                    for k in 0..<topk {
                        let v = idsArr[[NSNumber(value: batchIdx), NSNumber(value: t), NSNumber(value: k)]].intValue
                        dst[dRow + k] = UInt16(clamping: v)
                    }
                }
            }
        }
        return (blankOut, valsOut, idsOut, topk)
    }

    private func argmaxPerFrameFromTopK(blankData: Data, valsData: Data, idsData: Data, validT: Int, topk: Int) -> [Int] {
        var path = [Int](repeating: 0, count: validT)
        blankData.withUnsafeBytes { bRaw in
            valsData.withUnsafeBytes { vRaw in
                idsData.withUnsafeBytes { iRaw in
                    let bPtr = bRaw.bindMemory(to: Float.self)
                    let vPtr = vRaw.bindMemory(to: Float.self)
                    let iPtr = iRaw.bindMemory(to: UInt16.self)
                    for t in 0..<validT {
                        let bLp = bPtr[t]
                        let topLp = vPtr[t * topk]
                        path[t] = bLp >= topLp ? 0 : Int(iPtr[t * topk])
                    }
                }
            }
        }
        return path
    }

    /// Batched page-level crop recognition: parallel CPU/CoreImage rectification +
    /// unified N=8 Core ML inference (or split fallback) with compact Top-K output.
    func recognizeCropBatch(
        sourceImage: UIImage,
        crops: [(polygon: [[Double]], orientationFlag: Int)],
        includePreviewPng: Bool = false,
        recognizerVariant: String? = nil
    ) throws -> [[String: Any]] {
        try loadModelsIfNeeded()
        guard let cg = sourceImage.cgImage else {
            throw Stage4PluginError.inferenceFailure("Source CGImage unavailable.")
        }
        let reqVar = (recognizerVariant ?? activeRecognizerVariant).lowercased()
        let unifiedModel: MLModel? = (reqVar == "l6" && unifiedL6RecognizerModel != nil)
            ? unifiedL6RecognizerModel
            : unifiedRecognizerModel
        if unifiedModel == nil && (featExtractorModel == nil || recurrentHeadModel == nil) {
            throw Stage4PluginError.inferenceFailure("Recognizer Core ML model unavailable.")
        }
        if crops.isEmpty { return [] }

        let tRectStart = CFAbsoluteTimeGetCurrent()
        var results = Array<[String: Any]>(repeating: [:], count: crops.count)
        struct SingleWork {
            let idx: Int
            let validT: Int
            let previewPNG: Data
            let featProvider: MLDictionaryFeatureProvider
        }
        struct MultiWork {
            let idx: Int
            let stripCG: CGImage
            let orientationFlag: Int
            let previewPNG: Data
        }
        enum PrepItem {
            case none
            case single(SingleWork)
            case multi(MultiWork)
            case failure(Error)
        }

        // Precompute expanded AABBs for fast neighbor overlap detection
        var expandedAABBs: [(minX: Double, minY: Double, maxX: Double, maxY: Double)] = []
        expandedAABBs.reserveCapacity(crops.count)
        for item in crops {
            let xs = item.polygon.map { $0[0] }
            let ys = item.polygon.map { $0[1] }
            let minX = xs.min() ?? 0.0
            let maxX = xs.max() ?? 0.0
            let minY = ys.min() ?? 0.0
            let maxY = ys.max() ?? 0.0
            let padX = max(2.0, (maxX - minX) * 0.08)
            let padY = max(2.0, (maxY - minY) * 0.08)
            expandedAABBs.append((minX - padX, minY - padY, maxX + padX, maxY + padY))
        }

        // Parallelize crop perspective rectification + H64 scaling + normalization across CPU cores!
        var prepared = Array<PrepItem>(repeating: .none, count: crops.count)
        prepared.withUnsafeMutableBufferPointer { buf in
            DispatchQueue.concurrentPerform(iterations: crops.count) { i in
                let item = crops[i]
                guard item.polygon.count >= 4 else {
                    buf[i] = .failure(Stage4PluginError.inferenceFailure("Invalid crop polygon at index \(i)."))
                    return
                }
                let boxI = expandedAABBs[i]
                var neighborPolys: [[[Double]]] = []
                for j in 0..<crops.count where j != i {
                    let boxJ = expandedAABBs[j]
                    if boxI.minX <= boxJ.maxX && boxI.maxX >= boxJ.minX &&
                       boxI.minY <= boxJ.maxY && boxI.maxY >= boxJ.minY {
                        neighborPolys.append(crops[j].polygon)
                    }
                }
                do {
                    let stripCG = try self.rectifyAndScaleToH64(
                        cgImage: cg,
                        polygon: item.polygon,
                        orientationFlag: item.orientationFlag,
                        neighborPolygons: neighborPolys
                    )
                    let previewPNG = includePreviewPng ? (UIImage(cgImage: stripCG).pngData() ?? Data()) : Data()
                    if stripCG.width > 512 {
                        buf[i] = .multi(MultiWork(idx: i, stripCG: stripCG, orientationFlag: item.orientationFlag, previewPNG: previewPNG))
                    } else {
                        let (featProvider, validT) = try self.buildFeatureExtractorInput(stripCG: stripCG, orientationFlag: item.orientationFlag)
                        buf[i] = .single(SingleWork(idx: i, validT: validT, previewPNG: previewPNG, featProvider: featProvider))
                    }
                } catch {
                    buf[i] = .failure(error)
                }
            }
        }

        var singles: [SingleWork] = []
        singles.reserveCapacity(crops.count)
        var multis: [MultiWork] = []
        for p in prepared {
            switch p {
            case .single(let sw): singles.append(sw)
            case .multi(let mw): multis.append(mw)
            case .failure(let err): throw err
            case .none: break
            }
        }
        let rectMs = (CFAbsoluteTimeGetCurrent() - tRectStart) * 1000.0

        // Handle rare >512px multi-window lines
        for mw in multis {
            let ranges = computeWindowRanges(width: mw.stripCG.width, maxWidth: 512, overlap: 100)
            var windowPaths: [[Int]] = []
            for r in ranges {
                let left = r[0]
                let right = r[1]
                let rect = CGRect(x: left, y: 0, width: right - left, height: mw.stripCG.height)
                guard let winCG = mw.stripCG.cropping(to: rect) else { continue }
                if let uModel = unifiedModel {
                    let (prov, validT) = try buildFeatureExtractorInput(stripCG: winCG, orientationFlag: mw.orientationFlag)
                    let lens8 = try MLMultiArray(shape: [8], dataType: .float32)
                    let lPtr = lens8.dataPointer.bindMemory(to: Float.self, capacity: 8)
                    for k in 0..<8 { lPtr[k] = Float(validT) }
                    let uProv = try MLDictionaryFeatureProvider(dictionary: [
                        "image": prov.featureValue(for: "image")!,
                        "orientation": prov.featureValue(for: "orientation")!,
                        "valid_lengths": MLFeatureValue(multiArray: lens8),
                    ])
                    let out = try uModel.prediction(from: uProv)
                    if let bArr = out.featureValue(for: "blank_logp")?.multiArrayValue,
                       let vArr = out.featureValue(for: "topk_vals")?.multiArrayValue,
                       let iArr = out.featureValue(for: "topk_ids")?.multiArrayValue {
                        let (bD, vD, iD, topk) = extractUnifiedTopK(blankArr: bArr, valsArr: vArr, idsArr: iArr, batchIdx: 0, validT: validT)
                        windowPaths.append(argmaxPerFrameFromTopK(blankData: bD, valsData: vD, idsData: iD, validT: validT, topk: topk))
                    }
                } else if let featModel = featExtractorModel, let headModel = recurrentHeadModel {
                    let (logitsData, validT, numClasses) = try runSplitRecognizerOnStrip(
                        stripCG: winCG,
                        orientationFlag: mw.orientationFlag,
                        featModel: featModel,
                        headModel: headModel
                    )
                    windowPaths.append(argmaxPerFrame(logitsData: logitsData, validT: validT, classes: numClasses))
                }
            }
            results[mw.idx] = [
                "multi_window": true,
                "window_count": ranges.count,
                "window_ranges": ranges,
                "window_paths": windowPaths,
                "valid_T": 0,
                "logits_f32": FlutterStandardTypedData(bytes: Data()),
                "crop_preview_png": FlutterStandardTypedData(bytes: mw.previewPNG),
            ]
        }

        var featMs = 0.0
        var headMs = 0.0
        var copyMs = 0.0
        var b8Calls = 0
        var b1Calls = 0

        if !singles.isEmpty, let uModel = unifiedModel {
            // UNIFIED SINGLE-MODEL N=8 PATH (Backbone + Masked Conformer + Fused LogSoftmax + Top-K)
            struct BucketOriKey: Hashable, Comparable {
                let bw: Int
                let ori: Int
                static func < (lhs: BucketOriKey, rhs: BucketOriKey) -> Bool {
                    lhs.bw != rhs.bw ? lhs.bw < rhs.bw : lhs.ori < rhs.ori
                }
            }
            var byBucketOri: [BucketOriKey: [SingleWork]] = [:]
            for sw in singles {
                let bw = sw.featProvider.featureValue(for: "image")?.multiArrayValue?.shape[3].intValue ?? 128
                let oriF = sw.featProvider.featureValue(for: "orientation")?.multiArrayValue?.dataPointer.bindMemory(to: Float.self, capacity: 1)[0] ?? 0.0
                let key = BucketOriKey(bw: bw, ori: oriF >= 0.5 ? 1 : 0)
                byBucketOri[key, default: []].append(sw)
            }

            let miniBatchSize = 8
            for key in byBucketOri.keys.sorted() {
                let bw = key.bw
                let group = byBucketOri[key]!
                var offset = 0
                while offset < group.count {
                    let end = min(offset + miniBatchSize, group.count)
                    let chunk = Array(group[offset..<end])
                    offset = end

                    if chunk.count >= 4 {
                        b8Calls += 1
                        let tInfStart = CFAbsoluteTimeGetCurrent()
                        let imgSize = 3 * 64 * bw
                        let img8 = try MLMultiArray(shape: [NSNumber(value: miniBatchSize), 3, 64, NSNumber(value: bw)], dataType: .float32)
                        let ori1 = try MLMultiArray(shape: [1], dataType: .float32)
                        ori1.dataPointer.bindMemory(to: Float.self, capacity: 1)[0] = Float(key.ori)
                        let lens8 = try MLMultiArray(shape: [8], dataType: .float32)
                        let lPtr = lens8.dataPointer.bindMemory(to: Float.self, capacity: 8)
                        let dstImg = img8.dataPointer.bindMemory(to: Float.self, capacity: miniBatchSize * imgSize)
                        for b in 0..<miniBatchSize {
                            let sw = b < chunk.count ? chunk[b] : chunk[chunk.count - 1]
                            lPtr[b] = Float(sw.validT)
                            if let srcImgArr = sw.featProvider.featureValue(for: "image")?.multiArrayValue {
                                let srcImg = srcImgArr.dataPointer.bindMemory(to: Float.self, capacity: imgSize)
                                memcpy(dstImg.advanced(by: b * imgSize), srcImg, imgSize * MemoryLayout<Float>.stride)
                            }
                        }
                        let prov8 = try MLDictionaryFeatureProvider(dictionary: [
                            "image": MLFeatureValue(multiArray: img8),
                            "orientation": MLFeatureValue(multiArray: ori1),
                            "valid_lengths": MLFeatureValue(multiArray: lens8),
                        ])
                        let out8 = try uModel.prediction(from: prov8)
                        featMs += (CFAbsoluteTimeGetCurrent() - tInfStart) * 1000.0

                        let tCpStart = CFAbsoluteTimeGetCurrent()
                        guard let bArr = out8.featureValue(for: "blank_logp")?.multiArrayValue,
                              let vArr = out8.featureValue(for: "topk_vals")?.multiArrayValue,
                              let iArr = out8.featureValue(for: "topk_ids")?.multiArrayValue else {
                            throw Stage4PluginError.inferenceFailure("Missing unified Top-K outputs.")
                        }
                        for (b, sw) in chunk.enumerated() {
                            let (bData, vData, iData, topk) = extractUnifiedTopK(
                                blankArr: bArr, valsArr: vArr, idsArr: iArr, batchIdx: b, validT: sw.validT
                            )
                            results[sw.idx] = [
                                "multi_window": false,
                                "window_count": 1,
                                "window_ranges": [],
                                "window_paths": [],
                                "valid_T": sw.validT,
                                "is_topk": true,
                                "topk": topk,
                                "blank_f32": FlutterStandardTypedData(bytes: bData),
                                "topk_vals_f32": FlutterStandardTypedData(bytes: vData),
                                "topk_ids_u16": FlutterStandardTypedData(bytes: iData),
                                "crop_preview_png": FlutterStandardTypedData(bytes: sw.previewPNG),
                            ]
                        }
                        copyMs += (CFAbsoluteTimeGetCurrent() - tCpStart) * 1000.0
                    } else {
                        for sw in chunk {
                            b1Calls += 1
                            let tInfStart = CFAbsoluteTimeGetCurrent()
                            let lens8 = try MLMultiArray(shape: [8], dataType: .float32)
                            let lPtr = lens8.dataPointer.bindMemory(to: Float.self, capacity: 8)
                            for k in 0..<8 { lPtr[k] = Float(sw.validT) }
                            let prov1 = try MLDictionaryFeatureProvider(dictionary: [
                                "image": sw.featProvider.featureValue(for: "image")!,
                                "orientation": sw.featProvider.featureValue(for: "orientation")!,
                                "valid_lengths": MLFeatureValue(multiArray: lens8),
                            ])
                            let out1 = try uModel.prediction(from: prov1)
                            featMs += (CFAbsoluteTimeGetCurrent() - tInfStart) * 1000.0

                            let tCpStart = CFAbsoluteTimeGetCurrent()
                            guard let bArr = out1.featureValue(for: "blank_logp")?.multiArrayValue,
                                  let vArr = out1.featureValue(for: "topk_vals")?.multiArrayValue,
                                  let iArr = out1.featureValue(for: "topk_ids")?.multiArrayValue else {
                                throw Stage4PluginError.inferenceFailure("Missing unified Top-K tail outputs.")
                            }
                            let (bData, vData, iData, topk) = extractUnifiedTopK(
                                blankArr: bArr, valsArr: vArr, idsArr: iArr, batchIdx: 0, validT: sw.validT
                            )
                            results[sw.idx] = [
                                "multi_window": false,
                                "window_count": 1,
                                "window_ranges": [],
                                "window_paths": [],
                                "valid_T": sw.validT,
                                "is_topk": true,
                                "topk": topk,
                                "blank_f32": FlutterStandardTypedData(bytes: bData),
                                "topk_vals_f32": FlutterStandardTypedData(bytes: vData),
                                "topk_ids_u16": FlutterStandardTypedData(bytes: iData),
                                "crop_preview_png": FlutterStandardTypedData(bytes: sw.previewPNG),
                            ]
                            copyMs += (CFAbsoluteTimeGetCurrent() - tCpStart) * 1000.0
                        }
                    }
                }
            }
        } else if !singles.isEmpty, let featModel = featExtractorModel, let headModel = recurrentHeadModel {
            // Helper: fast stride-aware pointer slice of [B, 256, T_bucket] -> [1, 256, validT]
            func sliceTemporalFeature(_ arr: MLMultiArray, batchIdx: Int, validT: Int) throws -> MLMultiArray {
                let sliced = try MLMultiArray(shape: [1, 256, NSNumber(value: validT)], dataType: .float32)
                let dst = sliced.dataPointer.bindMemory(to: Float.self, capacity: 256 * validT)
                let s0 = arr.strides[0].intValue
                let s1 = arr.strides[1].intValue
                let s2 = arr.strides[2].intValue
                if arr.dataType == .float32 {
                    let src = arr.dataPointer.bindMemory(to: Float.self, capacity: arr.count)
                    let baseB = batchIdx * s0
                    if s2 == 1 {
                        let rowBytes = validT * MemoryLayout<Float>.stride
                        for c in 0..<256 {
                            memcpy(dst.advanced(by: c * validT), src.advanced(by: baseB + c * s1), rowBytes)
                        }
                    } else {
                        for c in 0..<256 {
                            let srcOff = baseB + c * s1
                            let dstOff = c * validT
                            for t in 0..<validT { dst[dstOff + t] = src[srcOff + t * s2] }
                        }
                    }
                } else if #available(iOS 16.0, *), arr.dataType == .float16 {
                    let src = arr.dataPointer.bindMemory(to: UInt16.self, capacity: arr.count)
                    let baseB = batchIdx * s0
                    for c in 0..<256 {
                        let srcOff = baseB + c * s1
                        let dstOff = c * validT
                        for t in 0..<validT {
                            dst[dstOff + t] = Float(Float16(bitPattern: src[srcOff + t * s2]))
                        }
                    }
                } else {
                    for c in 0..<256 {
                        let dstOff = c * validT
                        for t in 0..<validT {
                            dst[dstOff + t] = arr[[NSNumber(value: batchIdx), NSNumber(value: c), NSNumber(value: t)]].floatValue
                        }
                    }
                }
                return sliced
            }

            // Group singles by (bucketW, orientation) for true N=8 same-bucket ANE mini-batching
            // (Core ML static orientation=(1,) broadcasts across all 8 items in the batch)
            struct BucketOriKey: Hashable, Comparable {
                let bw: Int
                let ori: Int
                static func < (lhs: BucketOriKey, rhs: BucketOriKey) -> Bool {
                    lhs.bw != rhs.bw ? lhs.bw < rhs.bw : lhs.ori < rhs.ori
                }
            }
            var byBucketOri: [BucketOriKey: [SingleWork]] = [:]
            for sw in singles {
                let bw = sw.featProvider.featureValue(for: "image")?.multiArrayValue?.shape[3].intValue ?? 128
                let oriF = sw.featProvider.featureValue(for: "orientation")?.multiArrayValue?.dataPointer.bindMemory(to: Float.self, capacity: 1)[0] ?? 0.0
                let key = BucketOriKey(bw: bw, ori: oriF >= 0.5 ? 1 : 0)
                byBucketOri[key, default: []].append(sw)
            }

            var orderedWork: [SingleWork] = []
            var headProviders: [MLFeatureProvider] = []
            orderedWork.reserveCapacity(singles.count)
            headProviders.reserveCapacity(singles.count)

            let tFeatStart = CFAbsoluteTimeGetCurrent()
            let miniBatchSize = 8
            for key in byBucketOri.keys.sorted() {
                let bw = key.bw
                let group = byBucketOri[key]!
                var offset = 0
                while offset < group.count {
                    let end = min(offset + miniBatchSize, group.count)
                    let chunk = Array(group[offset..<end])
                    offset = end

                    if chunk.count >= 4 {
                        b8Calls += 1
                        // Pack into true [8, 3, 64, bw] + static [1] orientation for single ANE dispatch
                        let imgSize = 3 * 64 * bw
                        let img8 = try MLMultiArray(shape: [NSNumber(value: miniBatchSize), 3, 64, NSNumber(value: bw)], dataType: .float32)
                        let ori1 = try MLMultiArray(shape: [1], dataType: .float32)
                        ori1.dataPointer.bindMemory(to: Float.self, capacity: 1)[0] = Float(key.ori)
                        let dstImg = img8.dataPointer.bindMemory(to: Float.self, capacity: miniBatchSize * imgSize)
                        for b in 0..<miniBatchSize {
                            let sw = b < chunk.count ? chunk[b] : chunk[chunk.count - 1]
                            if let srcImgArr = sw.featProvider.featureValue(for: "image")?.multiArrayValue {
                                let srcImg = srcImgArr.dataPointer.bindMemory(to: Float.self, capacity: imgSize)
                                memcpy(dstImg.advanced(by: b * imgSize), srcImg, imgSize * MemoryLayout<Float>.stride)
                            }
                        }
                        let prov8 = try MLDictionaryFeatureProvider(dictionary: [
                            "image": MLFeatureValue(multiArray: img8),
                            "orientation": MLFeatureValue(multiArray: ori1),
                        ])
                        let out8 = try featModel.prediction(from: prov8)
                        guard let tempFeats = out8.featureValue(for: "temporal_features")?.multiArrayValue,
                              tempFeats.shape.count == 3, tempFeats.shape[1].intValue == 256 else {
                            throw Stage4PluginError.inferenceFailure("Invalid batch-8 temporal_features output.")
                        }
                        for (b, sw) in chunk.enumerated() {
                            let sliced = try sliceTemporalFeature(tempFeats, batchIdx: b, validT: sw.validT)
                            orderedWork.append(sw)
                            headProviders.append(try MLDictionaryFeatureProvider(dictionary: [
                                "valid_features": MLFeatureValue(multiArray: sliced)
                            ]))
                        }
                    } else {
                        b1Calls += chunk.count
                        // Small tail (1..3 crops): dispatch N=1 directly
                        let featBatchIn = MLArrayBatchProvider(array: chunk.map { $0.featProvider })
                        let featBatchOut = try featModel.predictions(fromBatch: featBatchIn)
                        for (b, sw) in chunk.enumerated() {
                            guard let tempFeats = featBatchOut.features(at: b).featureValue(for: "temporal_features")?.multiArrayValue,
                                  tempFeats.shape.count == 3, tempFeats.shape[1].intValue == 256 else {
                                throw Stage4PluginError.inferenceFailure("Missing temporal_features in tail output.")
                            }
                            let sliced = try sliceTemporalFeature(tempFeats, batchIdx: 0, validT: sw.validT)
                            orderedWork.append(sw)
                            headProviders.append(try MLDictionaryFeatureProvider(dictionary: [
                                "valid_features": MLFeatureValue(multiArray: sliced)
                            ]))
                        }
                    }
                }
            }
            featMs = (CFAbsoluteTimeGetCurrent() - tFeatStart) * 1000.0

            let tHeadStart = CFAbsoluteTimeGetCurrent()
            let headBatchIn = MLArrayBatchProvider(array: headProviders)
            let headBatchOut = try headModel.predictions(fromBatch: headBatchIn)
            headMs = (CFAbsoluteTimeGetCurrent() - tHeadStart) * 1000.0

            let tCopyStart = CFAbsoluteTimeGetCurrent()
            for (k, sw) in orderedWork.enumerated() {
                let headOut = headBatchOut.features(at: k)
                guard let logitsArr = headOut.featureValue(for: "logits")?.multiArrayValue else {
                    throw Stage4PluginError.inferenceFailure("Missing 'logits' in batch output \(k).")
                }
                let numClasses = logitsArr.shape.count >= 3 ? logitsArr.shape[2].intValue : 2331
                let logitsData = multiArrayToContiguousFloat32Data(logitsArr, count: sw.validT * numClasses)
                results[sw.idx] = [
                    "multi_window": false,
                    "window_count": 1,
                    "window_ranges": [],
                    "window_paths": [],
                    "valid_T": sw.validT,
                    "is_log_probs": true,
                    "logits_f32": FlutterStandardTypedData(bytes: logitsData),
                    "crop_preview_png": FlutterStandardTypedData(bytes: sw.previewPNG),
                ]
            }
            copyMs = (CFAbsoluteTimeGetCurrent() - tCopyStart) * 1000.0
        }
        if !results.isEmpty {
            results[0]["batch_timing_ms"] = [
                "rect_ms": rectMs,
                "feat_ms": featMs,
                "head_ms": headMs,
                "copy_ms": copyMs,
                "b8_calls": b8Calls,
                "b1_calls": b1Calls,
            ]
        }
        return results
    }

    private func buildFeatureExtractorInput(
        stripCG: CGImage,
        orientationFlag: Int
    ) throws -> (MLDictionaryFeatureProvider, Int) {
        let validW = max(1, min(512, stripCG.width))
        let bucketW = Self.recognizerBuckets.first(where: { $0 >= validW }) ?? 512
        let validT = max(1, (validW + 3) / 4)

        let h = 64
        var rgba = [UInt8](repeating: 255, count: h * validW * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        rgba.withUnsafeMutableBytes { ptr in
            if let ctx = CGContext(
                data: ptr.baseAddress,
                width: validW,
                height: h,
                bitsPerComponent: 8,
                bytesPerRow: validW * 4,
                space: cs,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) {
                ctx.interpolationQuality = .high
                ctx.draw(stripCG, in: CGRect(x: 0, y: 0, width: validW, height: h))
            }
        }

        // Single-pass Float mean/std computation over [0..<64, 0..<validW]
        let validCount = Float(h * validW)
        let inv255: Float = 1.0 / 255.0
        var sumR: Float = 0, sumG: Float = 0, sumB: Float = 0
        var sqR: Float = 0, sqG: Float = 0, sqB: Float = 0
        rgba.withUnsafeBufferPointer { rPtr in
            let nPix = h * validW
            for p in 0..<nPix {
                let base = p * 4
                let r = Float(rPtr[base]) * inv255
                let g = Float(rPtr[base + 1]) * inv255
                let b = Float(rPtr[base + 2]) * inv255
                sumR += r; sumG += g; sumB += b
                sqR += r * r; sqG += g * g; sqB += b * b
            }
        }
        let mR = sumR / validCount
        let mG = sumG / validCount
        let mB = sumB / validCount
        let invSR = 1.0 / max(sqrt(max(0.0, sqR / validCount - mR * mR)), Self.perCropStdFloor)
        let invSG = 1.0 / max(sqrt(max(0.0, sqG / validCount - mG * mG)), Self.perCropStdFloor)
        let invSB = 1.0 / max(sqrt(max(0.0, sqB / validCount - mB * mB)), Self.perCropStdFloor)

        let imgArr = try MLMultiArray(shape: [1, 3, 64, NSNumber(value: bucketW)], dataType: .float32)
        let dst = imgArr.dataPointer.bindMemory(to: Float.self, capacity: 3 * h * bucketW)
        let plane = h * bucketW
        let plane2 = 2 * plane
        rgba.withUnsafeBufferPointer { rPtr in
            for y in 0..<h {
                let dstRow = y * bucketW
                let srcRow = y * validW
                for x in 0..<validW {
                    let base = (srcRow + x) * 4
                    let idx = dstRow + x
                    dst[idx] = (Float(rPtr[base]) * inv255 - mR) * invSR
                    dst[plane + idx] = (Float(rPtr[base + 1]) * inv255 - mG) * invSG
                    dst[plane2 + idx] = (Float(rPtr[base + 2]) * inv255 - mB) * invSB
                }
                if validW < bucketW {
                    let lastIdx = dstRow + validW - 1
                    let rLast = dst[lastIdx]
                    let gLast = dst[plane + lastIdx]
                    let bLast = dst[plane2 + lastIdx]
                    for x in validW..<bucketW {
                        let idx = dstRow + x
                        dst[idx] = rLast
                        dst[plane + idx] = gLast
                        dst[plane2 + idx] = bLast
                    }
                }
            }
        }
        let oriArr = try MLMultiArray(shape: [1], dataType: .float32)
        oriArr[0] = NSNumber(value: Float(orientationFlag))
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(multiArray: imgArr),
            "orientation": MLFeatureValue(multiArray: oriArr),
        ])
        return (provider, validT)
    }

    private func runSplitRecognizerOnStrip(
        stripCG: CGImage,
        orientationFlag: Int,
        featModel: MLModel,
        headModel: MLModel
    ) throws -> (Data, Int, Int) {
        let validW = max(1, min(512, stripCG.width))
        let bucketW = Self.recognizerBuckets.first(where: { $0 >= validW }) ?? 512
        let validT = max(1, (validW + 3) / 4)

        let h = 64
        var rgba = [UInt8](repeating: 255, count: h * validW * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        rgba.withUnsafeMutableBytes { ptr in
            if let ctx = CGContext(
                data: ptr.baseAddress,
                width: validW,
                height: h,
                bitsPerComponent: 8,
                bytesPerRow: validW * 4,
                space: cs,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) {
                ctx.interpolationQuality = .high
                ctx.draw(stripCG, in: CGRect(x: 0, y: 0, width: validW, height: h))
            }
        }

        // Compute per_crop_std(std_floor=0.05, valid_only=True) strictly over [0..<64, 0..<validW]
        let validCount = Double(h * validW)
        var sumC = [Double](repeating: 0.0, count: 3)
        for y in 0..<h {
            for x in 0..<validW {
                let base = (y * validW + x) * 4
                sumC[0] += Double(rgba[base]) / 255.0
                sumC[1] += Double(rgba[base + 1]) / 255.0
                sumC[2] += Double(rgba[base + 2]) / 255.0
            }
        }
        let meanC = sumC.map { $0 / validCount }
        var varC = [Double](repeating: 0.0, count: 3)
        for y in 0..<h {
            for x in 0..<validW {
                let base = (y * validW + x) * 4
                let dr = Double(rgba[base]) / 255.0 - meanC[0]
                let dg = Double(rgba[base + 1]) / 255.0 - meanC[1]
                let db = Double(rgba[base + 2]) / 255.0 - meanC[2]
                varC[0] += dr * dr
                varC[1] += dg * dg
                varC[2] += db * db
            }
        }
        let mF = meanC.map { Float($0) }
        let sF = varC.map { max(Float(sqrt($0 / validCount)), Self.perCropStdFloor) }

        let imgArr = try MLMultiArray(shape: [1, 3, 64, NSNumber(value: bucketW)], dataType: .float32)
        let dst = imgArr.dataPointer.bindMemory(to: Float.self, capacity: 3 * h * bucketW)
        let plane = h * bucketW
        for y in 0..<h {
            for x in 0..<bucketW {
                let srcX = min(x, validW - 1) // physical replicate padding
                let base = (y * validW + srcX) * 4
                let r = (Float(rgba[base]) / 255.0 - mF[0]) / sF[0]
                let g = (Float(rgba[base + 1]) / 255.0 - mF[1]) / sF[1]
                let b = (Float(rgba[base + 2]) / 255.0 - mF[2]) / sF[2]
                let idx = y * bucketW + x
                dst[idx] = r
                dst[plane + idx] = g
                dst[2 * plane + idx] = b
            }
        }

        let oriArr = try MLMultiArray(shape: [1], dataType: .float32)
        oriArr[0] = NSNumber(value: Float(orientationFlag))

        // Step 1: Feature extractor on full physical bucket canvas
        let featIn = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(multiArray: imgArr),
            "orientation": MLFeatureValue(multiArray: oriArr),
        ])
        let featOut = try featModel.prediction(from: featIn)
        guard let tempFeats = featOut.featureValue(for: "temporal_features")?.multiArrayValue else {
            throw Stage4PluginError.inferenceFailure("Missing 'temporal_features' output from feature extractor.")
        }

        // Step 2: Host slice valid prefix [1, 256, 0..<validT] BEFORE backward LSTM!
        guard tempFeats.shape.count == 3, tempFeats.shape[1].intValue == 256, tempFeats.shape[2].intValue >= validT else {
            throw Stage4PluginError.inferenceFailure("Invalid temporal feature shape \(tempFeats.shape) for validT=\(validT)")
        }
        let sliced = try MLMultiArray(shape: [1, 256, NSNumber(value: validT)], dataType: .float32)
        let sPtr = sliced.dataPointer.bindMemory(to: Float.self, capacity: 256 * validT)
        for c in 0..<256 {
            let dstRow = c * validT
            for t in 0..<validT {
                sPtr[dstRow + t] = tempFeats[[NSNumber(value: 0), NSNumber(value: c), NSNumber(value: t)]].floatValue
            }
        }

        // Step 3: Recurrent head on exact valid_T prefix -> [valid_T, 1, numClasses]
        let headIn = try MLDictionaryFeatureProvider(dictionary: [
            "valid_features": MLFeatureValue(multiArray: sliced)
        ])
        let headOut = try headModel.prediction(from: headIn)
        guard let logitsArr = headOut.featureValue(for: "logits")?.multiArrayValue else {
            throw Stage4PluginError.inferenceFailure("Missing 'logits' output from recurrent head.")
        }
        let numClasses = logitsArr.shape.count >= 3 ? logitsArr.shape[2].intValue : 2251
        let logitsData = multiArrayToContiguousFloat32Data(logitsArr, count: validT * numClasses)
        return (logitsData, validT, numClasses)
    }

    /// Clipped 4-corner perspective rectification + neighbor-contour overlap masking
    /// (`neighbor & ~self + Hard Mask + Head/Tail Mean Fill`) + once-only 90° CCW vertical rotation + H64 scaling.
    private func rectifyAndScaleToH64(
        cgImage: CGImage,
        polygon: [[Double]],
        orientationFlag: Int,
        neighborPolygons: [[[Double]]] = []
    ) throws -> CGImage {
        let imgW = Double(cgImage.width)
        let imgH = Double(cgImage.height)
        let fullCI = CIImage(cgImage: cgImage)
        var ci: CIImage
        var expQuadTL: [[Double]]? = nil

        if polygon.count == 4 {
            // Polygon is ordered [topLeft, topRight, botRight, botLeft] in top-left image coords.
            // Expand slightly outward by 6% of short side and clip strictly to [0, imgW-1] x [0, imgH-1].
            let cx = 0.25 * (polygon[0][0] + polygon[1][0] + polygon[2][0] + polygon[3][0])
            let cy = 0.25 * (polygon[0][1] + polygon[1][1] + polygon[2][1] + polygon[3][1])
            func expTL(_ p: [Double]) -> [Double] {
                let ex = min(max(0.0, cx + (p[0] - cx) * 1.06), imgW - 1.0)
                let ey = min(max(0.0, cy + (p[1] - cy) * 1.06), imgH - 1.0)
                return [ex, ey]
            }
            let q0 = expTL(polygon[0])
            let q1 = expTL(polygon[1])
            let q2 = expTL(polygon[2])
            let q3 = expTL(polygon[3])
            // CoreImage uses bottom-left origin
            let tl = CGPoint(x: q0[0], y: imgH - q0[1])
            let tr = CGPoint(x: q1[0], y: imgH - q1[1])
            let br = CGPoint(x: q2[0], y: imgH - q2[1])
            let bl = CGPoint(x: q3[0], y: imgH - q3[1])
            if let filter = CIFilter(name: "CIPerspectiveCorrection") {
                filter.setValue(fullCI, forKey: kCIInputImageKey)
                filter.setValue(CIVector(cgPoint: tl), forKey: "inputTopLeft")
                filter.setValue(CIVector(cgPoint: tr), forKey: "inputTopRight")
                filter.setValue(CIVector(cgPoint: br), forKey: "inputBottomRight")
                filter.setValue(CIVector(cgPoint: bl), forKey: "inputBottomLeft")
                if let out = filter.outputImage, out.extent.width >= 2 && out.extent.height >= 2 {
                    ci = out
                    expQuadTL = [q0, q1, q2, q3]
                } else {
                    ci = axisAlignedFallbackCrop(fullCI: fullCI, polygon: polygon, imgW: imgW, imgH: imgH)
                }
            } else {
                ci = axisAlignedFallbackCrop(fullCI: fullCI, polygon: polygon, imgW: imgW, imgH: imgH)
            }
        } else {
            ci = axisAlignedFallbackCrop(fullCI: fullCI, polygon: polygon, imgW: imgW, imgH: imgH)
        }

        // Apply neighbor-contour overlap masking in pre-rotated rectified space before vertical rotation
        let isVertical = (orientationFlag == 1 && ci.extent.height > ci.extent.width)
        if !neighborPolygons.isEmpty, let srcQuad = expQuadTL {
            let ext = ci.extent
            let dstW: Int
            let dstH: Int
            if isVertical {
                let scale = 64.0 / max(1.0, Double(ext.width))
                dstW = 64
                dstH = max(4, Int((Double(ext.height) * scale).rounded()))
            } else {
                let scale = 64.0 / max(1.0, Double(ext.height))
                dstW = max(4, Int((Double(ext.width) * scale).rounded()))
                dstH = 64
            }
            let sx = Double(dstW) / max(1.0, Double(ext.width))
            let sy = Double(dstH) / max(1.0, Double(ext.height))
            let scaledPre = ci.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
            if let preCG = ciContext.createCGImage(
                scaledPre,
                from: CGRect(x: scaledPre.extent.minX, y: scaledPre.extent.minY, width: CGFloat(dstW), height: CGFloat(dstH))
            ),
               let maskedCG = applyNeighborOverlapMask(
                   rectifiedCG: preCG,
                   srcQuadTL: srcQuad,
                   selfPolyTL: polygon,
                   neighborPolysTL: neighborPolygons,
                   isVertical: isVertical
               ) {
                if isVertical {
                    let rotatedCI = CIImage(cgImage: maskedCG).oriented(.left)
                    if let outRot = ciContext.createCGImage(rotatedCI, from: rotatedCI.extent) {
                        return outRot
                    }
                }
                return maskedCG
            }
        }

        // Once-only 90° CCW rotation for vertical text lines (matching Python native_strip)
        if isVertical {
            ci = ci.oriented(.left)
        }
        let extent = ci.extent
        let scale = 64.0 / max(1.0, Double(extent.height))
        let targetW = max(4, Int((Double(extent.width) * scale).rounded()))
        let scaled = ci.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        guard let outCG = ciContext.createCGImage(
            scaled,
            from: CGRect(x: scaled.extent.minX, y: scaled.extent.minY, width: CGFloat(targetW), height: 64)
        ) else {
            throw Stage4PluginError.inferenceFailure("Failed to rasterize H64 rectified crop.")
        }
        return outCG
    }

    /// Solve 3x3 homography H mapping 4 source points -> 4 destination points (top-left coordinates).
    private func solveHomography3x3(src: [[Double]], dst: [[Double]]) -> [Double]? {
        guard src.count == 4, dst.count == 4 else { return nil }
        var a = Array(repeating: Array(repeating: 0.0, count: 9), count: 8)
        for i in 0..<4 {
            let x = src[i][0], y = src[i][1]
            let u = dst[i][0], v = dst[i][1]
            a[2 * i]     = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u]
            a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v]
        }
        for col in 0..<8 {
            var pivot = col
            var maxVal = abs(a[col][col])
            for row in (col + 1)..<8 {
                let v = abs(a[row][col])
                if v > maxVal { maxVal = v; pivot = row }
            }
            if maxVal < 1e-12 { return nil }
            if pivot != col { a.swapAt(col, pivot) }
            let div = a[col][col]
            for j in col..<9 { a[col][j] /= div }
            for row in 0..<8 where row != col {
                let factor = a[row][col]
                if abs(factor) > 1e-15 {
                    for j in col..<9 { a[row][j] -= factor * a[col][j] }
                }
            }
        }
        return [a[0][8], a[1][8], a[2][8], a[3][8], a[4][8], a[5][8], a[6][8], a[7][8], 1.0]
    }

    private func projectPoint(_ h: [Double], _ p: [Double]) -> CGPoint {
        let x = p[0], y = p[1]
        let w = max(1e-9, h[6] * x + h[7] * y + h[8])
        return CGPoint(
            x: (h[0] * x + h[1] * y + h[2]) / w,
            y: (h[3] * x + h[4] * y + h[5]) / w
        )
    }

    private func rasterizeMask(width: Int, height: Int, polygons: [[CGPoint]]) -> [UInt8]? {
        var buf = [UInt8](repeating: 0, count: width * height)
        let colorSpace = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(
            data: &buf,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else { return nil }
        // Flip to top-left origin so CGPoint(x, y) matches top-left pixel buffer rows
        ctx.translateBy(x: 0, y: CGFloat(height))
        ctx.scaleBy(x: 1.0, y: -1.0)
        ctx.setFillColor(gray: 1.0, alpha: 1.0)
        for poly in polygons where poly.count >= 3 {
            ctx.beginPath()
            ctx.move(to: poly[0])
            for pt in poly.dropFirst() { ctx.addLine(to: pt) }
            ctx.closePath()
            ctx.fillPath()
        }
        return buf
    }

    /// Applies `neighbor_contour & ~self_contour + Hard Mask + Head/Tail Mean Fill` to a rectified strip.
    private func applyNeighborOverlapMask(
        rectifiedCG: CGImage,
        srcQuadTL: [[Double]],
        selfPolyTL: [[Double]],
        neighborPolysTL: [[[Double]]],
        isVertical: Bool
    ) -> CGImage? {
        let w = rectifiedCG.width
        let h = rectifiedCG.height
        let dstQuad = [[0.0, 0.0], [Double(w - 1), 0.0], [Double(w - 1), Double(h - 1)], [0.0, Double(h - 1)]]
        guard let H = solveHomography3x3(src: srcQuadTL, dst: dstQuad) else { return nil }

        let selfProj = selfPolyTL.map { projectPoint(H, $0) }
        let nbProjs = neighborPolysTL.map { nb in nb.map { projectPoint(H, $0) } }
        guard let selfMask = rasterizeMask(width: w, height: h, polygons: [selfProj]),
              let nbMask = rasterizeMask(width: w, height: h, polygons: nbProjs) else {
            return nil
        }

        let total = w * h
        var hardMask = [Bool](repeating: false, count: total)
        var maskedCount = 0
        for i in 0..<total {
            if nbMask[i] > 127 && selfMask[i] <= 127 {
                hardMask[i] = true
                maskedCount += 1
            }
        }
        if Double(maskedCount) / Double(max(1, total)) < 0.005 {
            return nil
        }

        var rgba = [UInt8](repeating: 0, count: total * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        ctx.draw(rectifiedCG, in: CGRect(x: 0, y: 0, width: w, height: h))

        // Head/Tail Mean Fill RGB from unmasked first 15% and last 15% along text axis
        var htR = 0.0, htG = 0.0, htB = 0.0, htN = 0.0
        var allR = 0.0, allG = 0.0, allB = 0.0, allN = 0.0
        let headEndX = max(1, Int(Double(w) * 0.15))
        let tailStartX = min(w - 1, Int(Double(w) * 0.85))
        let headEndY = max(1, Int(Double(h) * 0.15))
        let tailStartY = min(h - 1, Int(Double(h) * 0.85))

        for y in 0..<h {
            let rowOff = y * w
            for x in 0..<w {
                let idx = rowOff + x
                if hardMask[idx] { continue }
                let p = idx * 4
                let r = Double(rgba[p]), g = Double(rgba[p + 1]), b = Double(rgba[p + 2])
                allR += r; allG += g; allB += b; allN += 1.0
                let inHeadTail = isVertical
                    ? (y < headEndY || y >= tailStartY)
                    : (x < headEndX || x >= tailStartX)
                if inHeadTail {
                    htR += r; htG += g; htB += b; htN += 1.0
                }
            }
        }
        let fillR: UInt8
        let fillG: UInt8
        let fillB: UInt8
        if htN > 0 {
            fillR = UInt8(min(255, max(0, Int((htR / htN).rounded()))))
            fillG = UInt8(min(255, max(0, Int((htG / htN).rounded()))))
            fillB = UInt8(min(255, max(0, Int((htB / htN).rounded()))))
        } else if allN > 0 {
            fillR = UInt8(min(255, max(0, Int((allR / allN).rounded()))))
            fillG = UInt8(min(255, max(0, Int((allG / allN).rounded()))))
            fillB = UInt8(min(255, max(0, Int((allB / allN).rounded()))))
        } else {
            fillR = 235; fillG = 235; fillB = 235
        }

        for i in 0..<total where hardMask[i] {
            let p = i * 4
            rgba[p] = fillR
            rgba[p + 1] = fillG
            rgba[p + 2] = fillB
            rgba[p + 3] = 255
        }

        return ctx.makeImage()
    }

    private func axisAlignedFallbackCrop(fullCI: CIImage, polygon: [[Double]], imgW: Double, imgH: Double) -> CIImage {
        let xs = polygon.map { $0[0] }
        let ys = polygon.map { $0[1] }
        let minX = max(0.0, xs.min() ?? 0.0)
        let maxX = min(imgW, xs.max() ?? imgW)
        let minY = max(0.0, ys.min() ?? 0.0)
        let maxY = min(imgH, ys.max() ?? imgH)
        let cropW = max(2.0, maxX - minX)
        let cropH = max(2.0, maxY - minY)
        return fullCI.cropped(to: CGRect(x: minX, y: imgH - maxY, width: cropW, height: cropH))
    }

    private func computeWindowRanges(width: Int, maxWidth: Int, overlap: Int) -> [[Int]] {
        if width <= maxWidth { return [[0, width]] }
        let step = maxWidth - overlap
        var out: [[Int]] = []
        var left = 0
        while true {
            let right = min(left + maxWidth, width)
            out.append([left, right])
            if right >= width { break }
            left += step
            if width - left < maxWidth { left = width - maxWidth }
        }
        return out
    }

    private func argmaxPerFrame(logitsData: Data, validT: Int, classes: Int) -> [Int] {
        var path: [Int] = []
        path.reserveCapacity(validT)
        logitsData.withUnsafeBytes { raw in
            let ptr = raw.bindMemory(to: Float.self)
            for t in 0..<validT {
                let base = t * classes
                var bestI = 0
                var bestV = ptr[base]
                for c in 1..<classes {
                    let v = ptr[base + c]
                    if v > bestV { bestV = v; bestI = c }
                }
                path.append(bestI)
            }
        }
        return path
    }

    private func multiArrayToContiguousFloat32Data(_ arr: MLMultiArray, count: Int) -> Data {
        let shape = arr.shape.map { $0.intValue }
        let strides = arr.strides.map { $0.intValue }
        precondition(count == shape.reduce(1, *), "Unexpected Core ML logical element count")
        if count == 0 { return Data() }

        // Check if layout is strictly row-major contiguous
        var expectedStride = 1
        var isContiguous = true
        for axis in stride(from: shape.count - 1, through: 0, by: -1) {
            if shape[axis] > 1 && strides[axis] != expectedStride {
                isContiguous = false
                break
            }
            expectedStride *= shape[axis]
        }

        let byteCount = count * MemoryLayout<Float>.stride
        if arr.dataType == .float32 {
            if isContiguous {
                return Data(bytes: arr.dataPointer, count: byteCount)
            }
            // Fast row-memcpy path for 3D [T, B, C] (most common Core ML padded-stride layout)
            var out = Data(count: byteCount)
            out.withUnsafeMutableBytes { outRaw in
                let dst = outRaw.bindMemory(to: Float.self).baseAddress!
                let src = arr.dataPointer.assumingMemoryBound(to: Float.self)
                if shape.count == 3 {
                    let d0 = shape[0], d1 = shape[1], d2 = shape[2]
                    let s0 = strides[0], s1 = strides[1], s2 = strides[2]
                    if s2 == 1 {
                        let rowBytes = d2 * MemoryLayout<Float>.stride
                        var dstOff = 0
                        for i0 in 0..<d0 {
                            let b0 = i0 * s0
                            for i1 in 0..<d1 {
                                memcpy(dst.advanced(by: dstOff), src.advanced(by: b0 + i1 * s1), rowBytes)
                                dstOff += d2
                            }
                        }
                    } else {
                        var dstOff = 0
                        for i0 in 0..<d0 {
                            let b0 = i0 * s0
                            for i1 in 0..<d1 {
                                let b1 = b0 + i1 * s1
                                for i2 in 0..<d2 {
                                    dst[dstOff] = src[b1 + i2 * s2]
                                    dstOff += 1
                                }
                            }
                        }
                    }
                } else {
                    var coords = [Int](repeating: 0, count: shape.count)
                    for linear in 0..<count {
                        var offset = 0
                        for a in 0..<shape.count { offset += coords[a] * strides[a] }
                        dst[linear] = src[offset]
                        for a in stride(from: shape.count - 1, through: 0, by: -1) {
                            coords[a] += 1
                            if coords[a] < shape[a] { break }
                            coords[a] = 0
                        }
                    }
                }
            }
            return out
        }

        if #available(iOS 16.0, *), arr.dataType == .float16 {
            var out = Data(count: byteCount)
            out.withUnsafeMutableBytes { outRaw in
                let dst = outRaw.bindMemory(to: Float.self).baseAddress!
                let src = arr.dataPointer.assumingMemoryBound(to: UInt16.self)
                if isContiguous {
                    for i in 0..<count { dst[i] = Float(Float16(bitPattern: src[i])) }
                } else if shape.count == 3 {
                    let d0 = shape[0], d1 = shape[1], d2 = shape[2]
                    let s0 = strides[0], s1 = strides[1], s2 = strides[2]
                    var dstOff = 0
                    for i0 in 0..<d0 {
                        let b0 = i0 * s0
                        for i1 in 0..<d1 {
                            let b1 = b0 + i1 * s1
                            for i2 in 0..<d2 {
                                dst[dstOff] = Float(Float16(bitPattern: src[b1 + i2 * s2]))
                                dstOff += 1
                            }
                        }
                    }
                } else {
                    var coords = [Int](repeating: 0, count: shape.count)
                    for linear in 0..<count {
                        var offset = 0
                        for a in 0..<shape.count { offset += coords[a] * strides[a] }
                        dst[linear] = Float(Float16(bitPattern: src[offset]))
                        for a in stride(from: shape.count - 1, through: 0, by: -1) {
                            coords[a] += 1
                            if coords[a] < shape[a] { break }
                            coords[a] = 0
                        }
                    }
                }
            }
            return out
        }

        var out = [Float](repeating: 0, count: count)
        var coords = [Int](repeating: 0, count: shape.count)
        for linear in 0..<count {
            out[linear] = arr[coords.map { NSNumber(value: $0) }].floatValue
            for a in stride(from: shape.count - 1, through: 0, by: -1) {
                coords[a] += 1
                if coords[a] < shape[a] { break }
                coords[a] = 0
            }
        }
        return out.withUnsafeBufferPointer { Data(buffer: $0) }
    }
}
