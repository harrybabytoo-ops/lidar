# LiDAR Point Cloud Studio

一个面向浏览器的 LiDAR 点云分析、多厂家实时雷达流接入与激光器上位机控制平台，后端基于 Flask + NumPy + Open3D，前端基于 Three.js + OpenCASCADE WASM + Chart.js。

## 核心功能

### 1. 点云文件解析与 3D 预览（`/`）
- **支持 12 种点云格式**：`.ply`、`.pcd`、`.pts`、`.xyz`、`.xyzn`、`.xyzrgb`、`.txt`、`.csv`、`.asc`、`.las`、`.laz`、`.pcap`
- **PCAP 雷达抓包直读**：支持禾赛（Pandar40P / Pandar64 / XT32 / AT128 / OT128）与速腾（RS-LiDAR-EMX / RS-LiDAR-16 / RS-LiDAR-32）UDP 包解析
- **多通道着色**：高度渐变、原始 RGB（兼容 8-bit / 16-bit LAS）、反射强度（LAS / PCAP / 文本 4 列或 7 列）、线束（Ring ID）、纯色，内置 5 套配色方案（Turbo / Viridis / Jet / Plasma / Hot）
- **标准 Z-up 视图与 3D 测量工具**：`+X` 前 / `+Y` 左 / `+Z` 上坐标系、等轴测/顶/正/后/左/右 6 视角预设、双击点云聚焦旋转中心、实时准星选点查坐标（支持单点/全部清除）、两点距离、三点角度、包围盒尺寸标注、PNG 截图

### 2. 多厂家实时雷达接入（`/` 左侧「实时雷达接入」面板）
- **统一适配层（`lidar_adapters/`）**：内置 **速腾聚创 (RoboSense)**、**禾赛 (Hesai)**、**华为 (Huawei MDC)** 与 **Apple iPhone Pro LiDAR (ARKit dToF)** 四大适配器及 `LidarStreamManager` 流管理器，支持通过 `@register_adapter` 扩展新厂商
- **速腾 RS-LiDAR-EMX 真机 UDP 直连**：
  - 自动兼容 `1004` 字节（240 通道）与 `812` 字节（192 通道）MSOP 点云包（UDP `6699`）
  - 实时解析 DIFOP 遥测与 FPGA 温度（UDP `7788`）及 DIFOP2 出厂俯仰角标定包（UDP `7766`）
  - 支持与本地仿真模式无缝切换（默认主机静态 IP `192.168.1.102`，雷达 IP `192.168.1.200`）
- **iPhone Pro 真机 Wi-Fi 推流**：
  - 接收端点：`POST /api/lidar/iphone/push`（自动识别并反投影 ARKit `sceneDepth` 深度图、JSON 彩色点云或紧凑二进制 `float32` 流）
  - 局域网地址查询：`GET /api/lidar/iphone/info`
  - iOS Swift (ARKit) 采集端示例：[ios/LiDARStreamer.swift](ios/LiDARStreamer.swift)
  - 无真机时可切换「本地室内仿真 (RGB-D)」模式进行完整联调
- **实时推流与在线调参**：选择厂商/型号一键连接并推流、动态调整采集帧率、暂停/恢复、实时 FPS 统计与能力标签展示
- **实时抓帧导出**：支持将当前实时点云帧导出为 `.ply`（含 RGB/强度）或 `.xyz` 文件

### 3. 3D 传感器模型叠加（`/`）
- **11 款内置传感器外形**：禾赛 / 速腾 / 华为常见机械式与半固态雷达
- **自定义模型上传**：支持 `.glb`、`.gltf`、`.obj`、`.stl`、`.ply`、`.fbx`、`.dae` 以及浏览器端 OpenCASCADE WASM 解析 `.stp`/`.step` CAD 文件，支持自动归一化、透明度与缩放控制

### 4. 激光上位机控制面板（`/laser`）
- 串口/波特率仿真连接、工作模式（CW / Pulsed / Burst）、功率/频率/脉宽参数调节
- 启停 / 紧急停止 / 故障复位状态机保护、实时功率（含设定功率）/温度/电流曲线、超温报警与操作日志控制台
- 顶栏支持在「点云 & 雷达工作台」与「激光上位机」之间一键切换

## 安装与运行

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 app.py
```

- 点云 & 雷达工作台：`http://127.0.0.1:5000/`
- 激光上位机面板：`http://127.0.0.1:5000/laser`
- Open3D 桌面端直接查看：`python3 viewer.py path/to/pointcloud.ply`

## 测试

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```
