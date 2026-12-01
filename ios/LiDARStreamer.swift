import ARKit
import Foundation
import simd

/// iPhone 18 Pro / Pro 系列 ARKit 硬件 dToF LiDAR 实时扫描推流器。
///
/// 采集 `ARFrame.sceneDepth`（深度图 + 置信度图）并同步从 `ARFrame.capturedImage`
/// 采样真实 RGB 颜色，结合相机内参和世界位姿通过 Wi-Fi 实时推送到 LiDAR Studio。
final class LiDARStreamer: NSObject, ObservableObject, ARSessionDelegate {
    let session = ARSession()

    @Published var isRunning = false
    @Published var sentFrames = 0
    @Published var lastPointCount = 0
    @Published var statusMessage = "就绪"

    var serverURL: URL
    var deviceModel: String = "iPhone 18 Pro"
    var targetFPS: Double = 5.0
    var stride: Int = 2           // 降采样步长（推荐 2，降低 Wi-Fi 负载）
    var minConfidence: Int = 1    // 0=low, 1=medium, 2=high

    private var lastSentAt: TimeInterval = 0
    private var isUploading = false
    private let uploadQueue = DispatchQueue(label: "lidar.iphone.streamer")

    init(serverURL: URL) {
        self.serverURL = serverURL
        super.init()
        session.delegate = self
    }

    func start() {
        guard ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) else {
            DispatchQueue.main.async {
                self.statusMessage = "当前设备不支持硬件 LiDAR (sceneDepth)"
            }
            return
        }
        let config = ARWorldTrackingConfiguration()
        config.frameSemantics.insert(.sceneDepth)
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        DispatchQueue.main.async {
            self.isRunning = true
            self.statusMessage = "硬件 LiDAR 扫描推流中…"
        }
    }

    func stop() {
        session.pause()
        DispatchQueue.main.async {
            self.isRunning = false
            self.statusMessage = "已暂停扫描"
        }
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let now = frame.timestamp
        guard now - lastSentAt >= (1.0 / max(targetFPS, 0.5)), !isUploading else { return }
        guard let sceneDepth = frame.sceneDepth else { return }

        lastSentAt = now
        isUploading = true

        let depthBuffer = sceneDepth.depthMap
        let confBuffer = sceneDepth.confidenceMap
        let colorBuffer = frame.capturedImage
        let intrinsics = frame.camera.intrinsics
        let imageRes = frame.camera.imageResolution
        let transform = frame.camera.transform

        uploadQueue.async { [weak self] in
            guard let self = self else { return }
            defer { self.isUploading = false }
            self.sendDepthFrame(
                depthBuffer: depthBuffer,
                confBuffer: confBuffer,
                colorBuffer: colorBuffer,
                intrinsics: intrinsics,
                imageResolution: imageRes,
                pose: transform,
                timestamp: Date().timeIntervalSince1970
            )
        }
    }

    private func sendDepthFrame(
        depthBuffer: CVPixelBuffer,
        confBuffer: CVPixelBuffer?,
        colorBuffer: CVPixelBuffer,
        intrinsics: simd_float3x3,
        imageResolution: CGSize,
        pose: simd_float4x4,
        timestamp: TimeInterval
    ) {
        CVPixelBufferLockBaseAddress(depthBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(depthBuffer, .readOnly) }

        let w = CVPixelBufferGetWidth(depthBuffer)
        let h = CVPixelBufferGetHeight(depthBuffer)
        guard let basePtr = CVPixelBufferGetBaseAddress(depthBuffer) else { return }

        let rowBytes = CVPixelBufferGetBytesPerRow(depthBuffer)
        let step = max(1, stride)
        let outW = (w + step - 1) / step
        let outH = (h + step - 1) / step

        var depthFlat = [Float]()
        depthFlat.reserveCapacity(outW * outH)

        for y in Swift.stride(from: 0, to: h, by: step) {
            let rowPtr = basePtr.advanced(by: y * rowBytes).assumingMemoryBound(to: Float32.self)
            for x in Swift.stride(from: 0, to: w, by: step) {
                let d = rowPtr[x]
                depthFlat.append(d.isFinite ? d : 0.0)
            }
        }

        // 采样置信度图
        var confFlat: [Int]? = nil
        if let cb = confBuffer {
            CVPixelBufferLockBaseAddress(cb, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(cb, .readOnly) }
            if let cBase = CVPixelBufferGetBaseAddress(cb) {
                let cRowBytes = CVPixelBufferGetBytesPerRow(cb)
                var arr = [Int]()
                arr.reserveCapacity(outW * outH)
                for y in Swift.stride(from: 0, to: h, by: step) {
                    let rowPtr = cBase.advanced(by: y * cRowBytes).assumingMemoryBound(to: UInt8.self)
                    for x in Swift.stride(from: 0, to: w, by: step) {
                        arr.append(Int(rowPtr[x]))
                    }
                }
                confFlat = arr
            }
        }

        // 从 ARFrame.capturedImage (NV12 YCbCr) 同步采样真实 RGB 颜色
        let rgbFlat = sampleRGBFromYCbCr(colorBuffer, depthW: w, depthH: h, step: step)

        // 将相机内参按深度图缩放比例换算到 outW x outH
        let sx = Float(outW) / Float(imageResolution.width)
        let sy = Float(outH) / Float(imageResolution.height)
        let fx = intrinsics.columns.0.x * sx
        let fy = intrinsics.columns.1.y * sy
        let cx = intrinsics.columns.2.x * sx
        let cy = intrinsics.columns.2.y * sy

        let poseRowMajor: [[Float]] = (0..<4).map { r in
            [pose.columns.0[r], pose.columns.1[r], pose.columns.2[r], pose.columns.3[r]]
        }

        var payload: [String: Any] = [
            "device_model": deviceModel,
            "width": outW,
            "height": outH,
            "depth": depthFlat,
            "intrinsics": [fx, fy, cx, cy],
            "pose": poseRowMajor,
            "min_confidence": minConfidence,
            "timestamp": timestamp,
        ]
        if let confFlat = confFlat { payload["confidence"] = confFlat }
        if let rgbFlat = rgbFlat { payload["rgb"] = rgbFlat }

        guard let body = try? JSONSerialization.data(withJSONObject: payload) else { return }

        var req = URLRequest(url: serverURL)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = body
        req.timeoutInterval = 3.0

        let sem = DispatchSemaphore(value: 0)
        URLSession.shared.dataTask(with: req) { [weak self] data, _, err in
            defer { sem.signal() }
            guard let self = self else { return }
            if let err = err {
                DispatchQueue.main.async {
                    self.statusMessage = "推流失败：\(err.localizedDescription)"
                }
                return
            }
            if let data = data,
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let pts = obj["point_count"] as? Int {
                DispatchQueue.main.async {
                    self.sentFrames += 1
                    self.lastPointCount = pts
                    self.statusMessage = "已推 #\(self.sentFrames) 帧 · \(pts) 点"
                }
            }
        }.resume()
        _ = sem.wait(timeout: .now() + 3.5)
    }

    private func sampleRGBFromYCbCr(
        _ buffer: CVPixelBuffer,
        depthW: Int,
        depthH: Int,
        step: Int
    ) -> [Int]? {
        guard CVPixelBufferGetPlaneCount(buffer) >= 2 else { return nil }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }

        guard let yBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 0),
              let uvBase = CVPixelBufferGetBaseAddressOfPlane(buffer, 1) else { return nil }

        let yW = CVPixelBufferGetWidthOfPlane(buffer, 0)
        let yH = CVPixelBufferGetHeightOfPlane(buffer, 0)
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        let uvW = CVPixelBufferGetWidthOfPlane(buffer, 1)
        let uvH = CVPixelBufferGetHeightOfPlane(buffer, 1)
        let uvStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)

        let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
        let uvPtr = uvBase.assumingMemoryBound(to: UInt8.self)

        var out = [Int]()
        out.reserveCapacity(((depthW + step - 1) / step) * ((depthH + step - 1) / step) * 3)

        for dy in Swift.stride(from: 0, to: depthH, by: step) {
            let cy = min(yH - 1, dy * yH / depthH)
            let uvy = min(uvH - 1, dy * uvH / depthH)
            for dx in Swift.stride(from: 0, to: depthW, by: step) {
                let cx = min(yW - 1, dx * yW / depthW)
                let uvx = min(uvW - 1, dx * uvW / depthW)

                let yVal = Float(yPtr[cy * yStride + cx])
                let cb = Float(uvPtr[uvy * uvStride + uvx * 2]) - 128.0
                let cr = Float(uvPtr[uvy * uvStride + uvx * 2 + 1]) - 128.0

                let r = Int(max(0, min(255, yVal + 1.402 * cr)))
                let g = Int(max(0, min(255, yVal - 0.344136 * cb - 0.714136 * cr)))
                let b = Int(max(0, min(255, yVal + 1.772 * cb)))
                out.append(r); out.append(g); out.append(b)
            }
        }
        return out
    }
}
