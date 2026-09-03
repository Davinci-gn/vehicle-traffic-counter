from ultralytics import YOLO
import cv2

print('🚀 高清版：不缩小 + 不跳帧，处理 4K（人和车）')

model = YOLO('yolov5n.pt')
cap = cv2.VideoCapture('3007580-uhd_3840_2160_30fps.mp4')

fps = int(cap.get(cv2.CAP_PROP_FPS))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f'📹 原始尺寸: {w}x{h}')

out = cv2.VideoWriter('output_4k_hd.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

count_person = 0
count_car = 0
counted_ids = set()
line_y = h - 500
center_x = w // 2
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1
    
    results = model.track(frame, classes=[0, 2, 3, 5, 7], conf=0.3, persist=True, verbose=False)
    
    cv2.line(frame, (0, line_y), (center_x-50, line_y), (0, 255, 0), 6)
    cv2.line(frame, (center_x+50, line_y), (w, line_y), (255, 0, 0), 6)
    
    if results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            track_id = int(box.id[0]) if box.id is not None else None
            
            if cls == 0:
                label_name = 'person'
                color = (0, 0, 255)
            elif cls in [2, 3, 5, 7]:
                label_name = 'car'
                color = (0, 255, 0)
            else:
                continue
            
            if track_id is not None:
                cy = (y1 + y2) // 2
                cx = (x1 + x2) // 2
                if abs(cy - line_y) < 30 and track_id not in counted_ids:
                    counted_ids.add(track_id)
                    if label_name == 'person':
                        count_person += 1
                    else:
                        count_car += 1
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            label = f'{track_id} {label_name} {conf:.2f}'
            cv2.putText(frame, label, (x1, y1-12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    cv2.putText(frame, f'Person: {count_person}', (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    cv2.putText(frame, f'Car: {count_car}', (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    cv2.putText(frame, f'Total: {count_person + count_car}', (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 3)
    
    out.write(frame)
    
    if frame_count % 50 == 0:
        print(f'📊 已处理 {frame_count} 帧，人: {count_person}, 车: {count_car}')

cap.release()
out.release()
print(f'✅ 完成！人: {count_person}, 车: {count_car}, 总计: {count_person + count_car}')
print(f'📁 输出文件: output_4k_hd.mp4')
