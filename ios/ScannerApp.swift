import ARKit
import SwiftUI

/// 完整的 iPhone 18 Pro 硬件 LiDAR 扫描 App 界面示例。
///
/// 使用步骤：
/// 1. 在 Xcode 中新建 iOS App 工程（SwiftUI 生命周期），Target iOS 16+。
/// 2. 将 `LiDARStreamer.swift` 和本文件加入工程。
/// 3. 在 Info.plist 中添加：
///    - `NSCameraUsageDescription`: "用于 LiDAR 3D 点云扫描"
///    - `NSAppTransportSecurity` -> `NSAllowsLocalNetworking = YES`（允许局域网 HTTP 推送）
/// 4. 真机运行到 iPhone 18 Pro，填入电脑局域网地址即可实时硬件扫描！
@main
struct LiDARScannerApp: App {
    var body: some Scene {
        WindowGroup {
            ScannerView()
        }
    }
}

struct ARPreviewContainer: UIViewRepresentable {
    let session: ARSession

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session = session
        view.automaticallyUpdatesLighting = true
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}

struct ScannerView: View {
    @State private var serverInput = "http://192.168.1.100:5000/api/lidar/iphone/push"
    @State private var minConfidence = 1
    @StateObject private var streamer = LiDARStreamer(
        serverURL: URL(string: "http://192.168.1.100:5000/api/lidar/iphone/push")!
    )

    var body: some View {
        ZStack(alignment: .bottom) {
            ARPreviewContainer(session: streamer.session)
                .ignoresSafeArea()

            VStack(spacing: 10) {
                HStack {
                    Circle()
                        .fill(streamer.isRunning ? Color.green : Color.gray)
                        .frame(width: 9, height: 9)
                    Text(streamer.statusMessage)
                        .font(.footnote.monospaced())
                        .foregroundColor(.white)
                    Spacer()
                }

                TextField("电脑推流地址", text: $serverInput)
                    .textFieldStyle(.roundedBorder)
                    .autocapitalization(.none)
                    .disableAutocorrection(true)
                    .font(.caption.monospaced())

                Picker("置信度过滤", selection: $minConfidence) {
                    Text("全部 (0)").tag(0)
                    Text("中+高 (1)").tag(1)
                    Text("仅高 (2)").tag(2)
                }
                .pickerStyle(.segmented)
                .onChange(of: minConfidence) { _, newVal in
                    streamer.minConfidence = newVal
                }

                Button(action: toggleScan) {
                    Text(streamer.isRunning ? "停止 LiDAR 扫描" : "开始硬件 LiDAR 实时扫描")
                        .font(.headline)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 12)
                        .background(streamer.isRunning ? Color.red : Color.blue)
                        .foregroundColor(.white)
                        .cornerRadius(12)
                }
            }
            .padding(14)
            .background(.ultraThinMaterial)
            .cornerRadius(16)
            .padding()
        }
    }

    private func toggleScan() {
        if streamer.isRunning {
            streamer.stop()
        } else {
            if let url = URL(string: serverInput.trimmingCharacters(in: .whitespacesAndNewlines)) {
                streamer.serverURL = url
            }
            streamer.deviceModel = "iPhone 18 Pro"
            streamer.minConfidence = minConfidence
            streamer.start()
        }
    }
}
