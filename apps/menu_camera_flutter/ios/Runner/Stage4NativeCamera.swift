// Stage 4 Native iOS AVFoundation Camera Preview & Exact Preview-Stream Shutter Capture.
//
// Captures the EXACT negotiated AVCaptureVideoDataOutput preview stream pixel buffer
// (modulo justified 90/270 orientation swap) and encodes lossless PNG.
// Zero live YOLO/OCR inference runs on preview frames.

import AVFoundation
import CoreVideo
import Flutter
import Foundation
import UIKit

final class Stage4NativeCamera: NSObject, FlutterTexture, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let session = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let sessionQueue = DispatchQueue(label: "com.menucamera.stage4.camera_session")
    private let bufferLock = NSLock()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    private weak var textureRegistry: FlutterTextureRegistry?
    private var captureDevice: AVCaptureDevice?
    private var textureId: Int64 = -1
    private var latestPixelBuffer: CVPixelBuffer?
    private var latestWidth: Int = 0
    private var latestHeight: Int = 0
    private var latestFrameGeneration: UInt64 = 0
    private var isConfigured = false
    private var isRunning = false

    struct LatestCameraBufferSnapshot {
        let pixelBuffer: CVPixelBuffer
        let width: Int
        let height: Int
        let generation: UInt64
    }

    init(textureRegistry: FlutterTextureRegistry?) {
        self.textureRegistry = textureRegistry
        super.init()
    }

    func startPreview(completion: @escaping (Result<[String: Any], Error>) -> Void) {
        sessionQueue.async { [weak self] in
            guard let self = self else { return }
            do {
                try self.configureIfNeeded()
                if self.textureId < 0, let reg = self.textureRegistry {
                    self.textureId = reg.register(self)
                }
                if !self.session.isRunning {
                    self.session.startRunning()
                    self.isRunning = true
                }
                let dims = self.currentStreamDimensions()
                completion(.success([
                    "texture_id": self.textureId,
                    "stream_width": dims.width,
                    "stream_height": dims.height,
                    "running": self.isRunning,
                ]))
            } catch {
                completion(.failure(error))
            }
        }
    }

    func stopPreview(completion: @escaping () -> Void) {
        sessionQueue.async { [weak self] in
            guard let self = self else { completion(); return }
            if self.session.isRunning {
                self.session.stopRunning()
            }
            self.isRunning = false
            if self.textureId >= 0, let reg = self.textureRegistry {
                reg.unregisterTexture(self.textureId)
                self.textureId = -1
            }
            self.bufferLock.lock()
            self.latestPixelBuffer = nil
            self.latestFrameGeneration = 0
            self.bufferLock.unlock()
            completion()
        }
    }

    func copyLatestBufferSnapshot() throws -> LatestCameraBufferSnapshot {
        bufferLock.lock()
        let pb = latestPixelBuffer
        let w = latestWidth
        let h = latestHeight
        let gen = latestFrameGeneration
        bufferLock.unlock()

        guard let pixelBuffer = pb, w > 0, h > 0 else {
            throw NSError(
                domain: "Stage4NativeCamera",
                code: 1001,
                userInfo: [NSLocalizedDescriptionKey: "No preview stream frame available yet."]
            )
        }
        return LatestCameraBufferSnapshot(
            pixelBuffer: pixelBuffer,
            width: w,
            height: h,
            generation: gen
        )
    }

    /// Directly sample a small `gridSize x gridSize` grayscale buffer from the 32BGRA CVPixelBuffer ROI
    /// with zero CIContext and zero full-frame CGImage rasterization.
    func sampleRoiGrayFromBuffer(
        pixelBuffer: CVPixelBuffer,
        x0: Int,
        y0: Int,
        rw: Int,
        rh: Int,
        gridSize: Int
    ) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: gridSize * gridSize)
        guard gridSize > 0, rw > 0, rh > 0 else { return out }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return out }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let bufW = CVPixelBufferGetWidth(pixelBuffer)
        let bufH = CVPixelBufferGetHeight(pixelBuffer)
        let ptr = base.assumingMemoryBound(to: UInt8.self)

        for gy in 0..<gridSize {
            let sy = min(bufH - 1, max(0, y0 + ((gy * rh + (rh >> 1)) / gridSize)))
            let rowOff = sy * bytesPerRow
            let dstRow = gy * gridSize
            for gx in 0..<gridSize {
                let sx = min(bufW - 1, max(0, x0 + ((gx * rw + (rw >> 1)) / gridSize)))
                let px = rowOff + (sx << 2)
                let b = Int(ptr[px])
                let g = Int(ptr[px + 1])
                let r = Int(ptr[px + 2])
                out[dstRow + gx] = UInt8((77 * r + 150 * g + 29 * b) >> 8)
            }
        }
        return out
    }

    /// Rasterize ONLY the requested top-left ROI rect from CVPixelBuffer to full-resolution CGImage.
    func rasterizeRoiCGImage(
        pixelBuffer: CVPixelBuffer,
        streamWidth: Int,
        streamHeight: Int,
        x0: Double,
        y0: Double,
        rw: Double,
        rh: Double
    ) throws -> CGImage {
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        // CIImage uses bottom-left origin while top-left cropRect uses top-left origin.
        let ciY = max(0.0, Double(streamHeight) - y0 - rh)
        let ciRect = CGRect(x: x0, y: ciY, width: rw, height: rh)
        guard let cgImage = ciContext.createCGImage(ciImage, from: ciRect) else {
            throw NSError(
                domain: "Stage4NativeCamera",
                code: 1002,
                userInfo: [NSLocalizedDescriptionKey: "Failed to rasterize ROI CVPixelBuffer to CGImage."]
            )
        }
        return cgImage
    }

    func captureLatestCGImage() throws -> (cgImage: CGImage, width: Int, height: Int) {
        let snap = try copyLatestBufferSnapshot()
        let ciImage = CIImage(cvPixelBuffer: snap.pixelBuffer)
        guard let cgImage = ciContext.createCGImage(ciImage, from: CGRect(x: 0, y: 0, width: snap.width, height: snap.height)) else {
            throw NSError(
                domain: "Stage4NativeCamera",
                code: 1002,
                userInfo: [NSLocalizedDescriptionKey: "Failed to rasterize CVPixelBuffer to CGImage."]
            )
        }
        return (cgImage: cgImage, width: snap.width, height: snap.height)
    }

    func captureExactStreamFrame() throws -> [String: Any] {
        let snap = try captureLatestCGImage()
        let uiImage = UIImage(cgImage: snap.cgImage)
        guard let pngData = uiImage.pngData() else {
            throw NSError(
                domain: "Stage4NativeCamera",
                code: 1003,
                userInfo: [NSLocalizedDescriptionKey: "Failed to encode stream buffer to lossless PNG."]
            )
        }
        return [
            "png_bytes": FlutterStandardTypedData(bytes: pngData),
            "stream_width": snap.width,
            "stream_height": snap.height,
            "stream_rotation": 0,
            "capture_source": "ios_avfoundation_stream_buffer",
        ]
    }

    private func configureIfNeeded() throws {
        if isConfigured { return }
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        session.sessionPreset = .hd1920x1080
        // Prefer virtual multi-camera devices so iOS automatically switches to Ultra-Wide macro
        // when held close to a menu, falling back gracefully to standard wide-angle.
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInTripleCamera, .builtInDualWideCamera, .builtInWideAngleCamera],
            mediaType: .video,
            position: .back
        )
        guard let device = discovery.devices.first
            ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw NSError(
                domain: "Stage4NativeCamera",
                code: 1000,
                userInfo: [NSLocalizedDescriptionKey: "Back camera unavailable on this device."]
            )
        }
        captureDevice = device
        configureAutoFocus(on: device)

        let input = try AVCaptureDeviceInput(device: device)
        if session.canAddInput(input) {
            session.addInput(input)
        }

        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)
        ]
        videoOutput.setSampleBufferDelegate(self, queue: sessionQueue)
        if session.canAddOutput(videoOutput) {
            session.addOutput(videoOutput)
        }
        if let conn = videoOutput.connection(with: .video), conn.isVideoOrientationSupported {
            conn.videoOrientation = .portrait
        }
        isConfigured = true
    }

    private func configureAutoFocus(on device: AVCaptureDevice) {
        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }
            if device.isFocusModeSupported(.continuousAutoFocus) {
                device.focusMode = .continuousAutoFocus
            }
            if device.isAutoFocusRangeRestrictionSupported {
                device.autoFocusRangeRestriction = .near
            }
            if device.isSmoothAutoFocusSupported {
                device.isSmoothAutoFocusEnabled = true
            }
            if device.isExposureModeSupported(.continuousAutoExposure) {
                device.exposureMode = .continuousAutoExposure
            }
            device.isSubjectAreaChangeMonitoringEnabled = true
        } catch {
            // Best-effort configuration; preview still runs.
        }
    }

    /// Tap-to-focus at normalized portrait preview coordinates (x in [0,1], y in [0,1]).
    func setFocusPoint(x: Double, y: Double, completion: @escaping (Bool) -> Void) {
        sessionQueue.async { [weak self] in
            guard let self = self, let device = self.captureDevice else {
                completion(false)
                return
            }
            // Convert portrait UI coords (x, y) to landscape-right sensor coords (y, 1 - x).
            let pt = CGPoint(
                x: min(max(y, 0.0), 1.0),
                y: min(max(1.0 - x, 0.0), 1.0)
            )
            do {
                try device.lockForConfiguration()
                if device.isFocusPointOfInterestSupported {
                    device.focusPointOfInterest = pt
                }
                if device.isFocusModeSupported(.continuousAutoFocus) {
                    device.focusMode = .continuousAutoFocus
                } else if device.isFocusModeSupported(.autoFocus) {
                    device.focusMode = .autoFocus
                }
                if device.isExposurePointOfInterestSupported {
                    device.exposurePointOfInterest = pt
                }
                if device.isExposureModeSupported(.continuousAutoExposure) {
                    device.exposureMode = .continuousAutoExposure
                }
                device.unlockForConfiguration()
                completion(true)
            } catch {
                completion(false)
            }
        }
    }

    private func currentStreamDimensions() -> (width: Int, height: Int) {
        bufferLock.lock()
        defer { bufferLock.unlock() }
        return (latestWidth, latestHeight)
    }

    // MARK: - AVCaptureVideoDataOutputSampleBufferDelegate
    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        bufferLock.lock()
        latestPixelBuffer = pb
        latestWidth = CVPixelBufferGetWidth(pb)
        latestHeight = CVPixelBufferGetHeight(pb)
        latestFrameGeneration &+= 1
        let tid = textureId
        bufferLock.unlock()

        if tid >= 0 {
            textureRegistry?.textureFrameAvailable(tid)
        }
    }

    // MARK: - FlutterTexture
    func copyPixelBuffer() -> Unmanaged<CVPixelBuffer>? {
        bufferLock.lock()
        defer { bufferLock.unlock() }
        guard let pb = latestPixelBuffer else { return nil }
        return Unmanaged.passRetained(pb)
    }
}
