import gradio as gr
import cv2
import tempfile
import os
from ultralytics import YOLO

model = YOLO('yolov5n.pt')

def process_video(video_file):
    if video_file is None:
        return None, "请上传视频文件"
    
    print(f"📁 收到文件: {video_file.name}")
    
    temp_input = video_file.name
    output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
    
    cap = cv2.VideoCapture(temp_input)
    if not cap.isOpened():
        return None, "❌ 视频无法打开，请检查文件格式"
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📹 视频信息: {w}x{h}, {fps} FPS, 总帧数: {total_frames}")
    
    if fps <= 0 or w <= 0 or h <= 0:
        return None, "❌ 视频参数读取失败"
    
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    count_left = 0
    count_right = 0
    counted = set()
    line_y = h - 300
    center_x = w // 2
    frame_count = 0
    detect_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        # if frame_count % 3 != 0:
        
        results = model.track(frame, classes=[2, 3, 5, 7], conf=0.3, persist=True, verbose=False)
        
        cv2.line(frame, (0, line_y), (center_x-50, line_y), (0, 255, 0), 3)
        cv2.line(frame, (center_x+50, line_y), (w, line_y), (255, 0, 0), 3)
        
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            detect_count += len(results[0].boxes)
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                track_id = int(box.id[0]) if box.id is not None else None
                
                if track_id is not None and track_id not in counted:
                    cy = (y1 + y2) // 2
                    if abs(cy - line_y) < 30:
                        counted.add(track_id)
                        cx = (x1 + x2) // 2
                        if cx > center_x:
                            count_right += 1
                        else:
                            count_left += 1
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f'{track_id} car {conf:.2f}' if track_id else f'car {conf:.2f}'
                cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.putText(frame, f'Left: {count_left}', (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
        cv2.putText(frame, f'Right: {count_right}', (w-250, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 2)
        cv2.putText(frame, f'Total: {count_left+count_right}', (w//2-120, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
        
        out.write(frame)
    
    cap.release()
    out.release()
    
    print(f"📊 处理完成: 总帧数 {frame_count}, 检测到目标 {detect_count} 个, 计数 {count_left}+{count_right}={count_left+count_right}")
    
    return output_path, f"✅ 处理完成！左: {count_left}, 右: {count_right}, 总计: {count_left+count_right}"

with gr.Blocks(title="高速车流量计数器") as demo:
    gr.Markdown("""
    # 🚗 高速车流量计数器
    ### 上传高速公路监控视频，自动检测和统计车辆数量（双向计数）
    """)
    
    with gr.Row():
        with gr.Column():
            video_input = gr.File(label="📤 上传视频文件", file_types=[".mp4", ".avi", ".mov"])
            submit_btn = gr.Button("🚀 开始检测", variant="primary")
        with gr.Column():
            video_output = gr.Video(label="📹 处理结果")
            result_text = gr.Textbox(label="📊 计数结果", lines=2)
    
    submit_btn.click(
        fn=process_video,
        inputs=video_input,
        outputs=[video_output, result_text]
    )

if __name__ == "__main__":
    demo.launch(share=False, server_name="0.0.0.0", server_port=6006)
