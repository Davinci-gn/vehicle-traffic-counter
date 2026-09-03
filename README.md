🚗 基于 YOLOv5 + DeepSORT 的高速车流量检测与计数系统







利用深度学习目标检测与多目标跟踪技术，实现高速公路监控视频中车辆的实时检测、跟踪与双向计数。
📌 项目简介
在高速公路管理中，车流量统计对交通调度、拥堵预警、道路规划至关重要。本项目基于YOLOv5目标检测算法和DeepSORT多目标跟踪算法，实现对监控视频中车辆的自动检测、跟踪和双向计数。
核心能力
功能	描述
🎯 车辆检测	基于 YOLOv5 检测轿车、卡车、巴士等车辆
🔄 多目标跟踪	基于 DeepSORT 为每个车辆分配唯一 ID
📊 双向计数	通过虚拟计数线区分左右方向通行量
📹 视频输出	在原始画面上叠加检测框、ID 和计数结果
⚡ 实时处理	单帧推理 < 50ms，支持 29 FPS 实时处理
📸 效果展示
处理后效果
<img width="1274" height="704" alt="image" src="https://github.com/user-attachments/assets/d620055a-4274-41a8-b362-187715ce05a9" />

示例视频为 4K 超高清（3840×2160）高速公路监控画面
🧰 技术栈
类别	技术
编程语言	Python 3.12
深度学习框架	PyTorch 2.8.0
目标检测	Ultralytics YOLOv5
目标跟踪	DeepSORT
图像处理	OpenCV, NumPy
开发环境	Linux (Ubuntu 22.04), AutoDL GPU
📁 项目结构
vehicle-traffic-counter/
├── README.md # 项目说明
├── requirements.txt # Python 依赖
├── count_cars.py # 主程序脚本
├── count_cars_track.py # 带跟踪功能的版本
├── screenshots/ # 效果截图
└── LICENSE # MIT License
## 🚀 快速开始

### 1. 安装依赖

```bash
pip install ultralytics opencv-python torch numpy
2. 运行
bash
python count_cars_track.py
⚙️ 核心代码
车辆检测与跟踪
python
from ultralytics import YOLO

model = YOLO('yolov5n.pt')
results = model.track(frame, classes=[2, 3, 5, 7], conf=0.3, persist=True)
计数逻辑
python
line_y = h - 300
center_x = w // 2

if abs(cy - line_y) < 30 and track_id not in counted:
    counted.add(track_id)
    count_left += 1 if cx < center_x else count_right += 1
📊 量化成果
指标	数据
测试视频分辨率	3840 × 2160 (4K)
处理帧率	29 FPS
单帧推理速度	< 50ms
检测类别	轿车、卡车、巴士、摩托车
保证每个已检测车辆仅计数一次（Track ID 去重，无重复计数）
📄 License
MIT License

📬 联系方式
高宁 | 417510406@qq.com

GitHub：Davinci-gn

