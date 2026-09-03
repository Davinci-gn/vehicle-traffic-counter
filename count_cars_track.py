from ultralytics import YOLO
import cv2
import numpy as np

# 加载模型
model = YOLO('yolov5n.pt')

# 打开视频
cap = cv2.VideoCapture('example.mp4')
fps = int(cap.get(cv2.CAP_PROP_FPS))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter('output_count.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

# 计数变量
count_left = 0
count_right = 0
counted = set()
line_y = h - 150
center_x = w // 2

# 逐帧处理
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # 使用 track 方法启用跟踪
    results = model.track(frame, classes=[2, 3, 5, 7], conf=0.3, persist=True, verbose=False)
    
    # 绘制计数线
    cv2.line(frame, (0, line_y), (center_x-50, line_y), (0, 255, 0), 3)
    cv2.line(frame, (center_x+50, line_y), (w, line_y), (255, 0, 0), 3)
    
    # 处理检测结果
    if results[0].boxes is not None:
        boxes = results[0].boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            # 获取跟踪ID
            track_id = int(box.id[0]) if box.id is not None else None
            
            # 计数逻辑
            if track_id is not None and track_id not in counted:
                cy = (y1 + y2) // 2
                if abs(cy - line_y) < 20:
                    counted.add(track_id)
                    cx = (x1 + x2) // 2
                    if cx > center_x:
                        count_right += 1
                    else:
                        count_left += 1
            
            # 绘制检测框
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f'car {conf:.2f}'
            if track_id is not None:
                label = f'{track_id} car {conf:.2f}'
            cv2.putText(frame, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # 显示计数
    cv2.putText(frame, f'Left: {count_left}', (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f'Right: {count_right}', (w-250, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.putText(frame, f'Total: {count_left+count_right}', (w//2-100, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    out.write(frame)

cap.release()
out.release()
print(f'✅ 完成！左: {count_left}, 右: {count_right}, 总计: {count_left+count_right}')
