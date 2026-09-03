import torch
import numpy as np
import cv2

from .sort.tracker import Tracker
from .sort.detection import Detection
from .sort.nn_matching import NearestNeighborDistanceMetric
from .sort import preprocessing as prep
from .sort.kalman_filter import KalmanFilter

class DeepSort(object):
    def __init__(self, model_path, device, max_dist=0.2, min_confidence=0.3, 
                 max_iou_distance=0.7, max_age=70, n_init=3, nn_budget=100):
        self.min_confidence = min_confidence
        self.max_iou_distance = max_iou_distance
        self.max_age = max_age
        self.n_init = n_init
        self.device = device
        
        # 距离度量
        metric = NearestNeighborDistanceMetric("cosine", max_dist, nn_budget)
        self.tracker = Tracker(metric, max_iou_distance=max_iou_distance, max_age=max_age, n_init=n_init)
    
    def update(self, bbox_xywh, confidences, classes, ori_img):
        # 预处理检测结果
        detections = []
        for box, conf, cls in zip(bbox_xywh, confidences, classes):
            if conf >= self.min_confidence:
                detections.append(Detection(box, conf, cls))
        
        # 特征提取（使用简单特征）
        if len(detections) > 0:
            boxes = np.array([d.tlwh for d in detections])
            features = self._extract_features(ori_img, boxes)
            for i, det in enumerate(detections):
                det.feature = features[i]
        
        # 更新跟踪器 - 传入 classes
        self.tracker.predict()
        self.tracker.update(detections, classes)
        
        # 返回跟踪结果
        tracks = self.tracker.tracks
        outputs = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            box = track.to_tlbr()
            track_id = track.track_id
            # 获取类别
            cls = getattr(track, 'cls', 0)
            outputs.append(np.array([box[0], box[1], box[2], box[3], track_id, cls]))
        
        return outputs
    
    def _extract_features(self, image, boxes):
        """提取简单的图像特征"""
        features = []
        for box in boxes:
            x, y, w, h = box.astype(int)
            if y < 0: y = 0
            if x < 0: x = 0
            if h <= 0: h = 1
            if w <= 0: w = 1
            
            crop = image[y:y+h, x:x+w]
            if crop.size > 0:
                crop = cv2.resize(crop, (64, 128))
                feat = np.array([
                    np.mean(crop, axis=(0,1)),
                    np.std(crop, axis=(0,1)),
                ]).flatten()
                features.append(feat)
            else:
                features.append(np.zeros(6))
        return np.array(features)
    
    def increment_ages(self):
        for track in self.tracker.tracks:
            track.increment_age()
