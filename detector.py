"""
detector.py - People detection module using Ultralytics YOLO.

This module wraps the YOLO model for person detection in video frames.
It provides a simple interface to:
- Load a pretrained YOLO model
- Detect people in video frames
- Count detected people
- Draw bounding boxes around detections
"""

import cv2
import numpy as np
from ultralytics import YOLO


class PeopleDetector:
    """Person detection using YOLOv8s pretrained on COCO dataset.

    Optimized for improved recall of small/distant people in dense crowds.
    """

    def __init__(self, model_name="yolov8s.pt", confidence_threshold=0.25, imgsz=1280):
        """Initialize the detector with a pretrained YOLO model.

        Args:
            model_name: Path or name of the YOLO model file (default: yolov8s.pt).
                Use yolov8s.pt for better recall, yolov8m.pt for even better performance
                if the hardware can handle it.
            confidence_threshold: Confidence threshold for detections (0-1).
                Lower values (0.20-0.25) improve recall for small people.
            imgsz: Inference resolution. Higher values (1280+) help detect small people.
        """
        self.confidence_threshold = confidence_threshold
        self.imgsz = imgsz
        self.model = YOLO(model_name)
        # COCO class 0 = person
        self.person_class_id = 0

    def detect(self, frame):
        """
        Detect people in a single frame.

        Args:
            frame: numpy array representing the image frame (BGR format from OpenCV)

        Returns:
            tuple: (annotated_frame, person_count, detections)
                - annotated_frame: frame with bounding boxes drawn
                - person_count: number of people detected
                - detections: list of dicts with 'bbox' (x1, y1, x2, y2) and 'confidence'
        """
        # Run YOLO inference with increased resolution and adjusted confidence
        # Added iou and max_det for improved crowded-scene detection:
        # - Lower IoU keeps overlapping detections for nearby/occluded people
        # - Higher max_det allows many people in dense crowds
        results = self.model(
            frame,
            verbose=False,
            conf=self.confidence_threshold,
            imgsz=self.imgsz,
            iou=0.45,      # Lower IoU threshold for crowded scenes
            max_det=300,   # Allow many detections per frame
        )

        person_count = 0
        detections = []

        # Process results
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get class ID
                class_id = int(box.cls[0])
                # Get confidence
                confidence = float(box.conf[0])

                # Only count people (class 0 in COCO)
                if class_id == self.person_class_id and confidence >= self.confidence_threshold:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                    detections.append({
                        "bbox": (x1, y1, x2, y2),
                        "confidence": confidence,
                    })

                    person_count += 1

        # Create annotated frame by drawing bounding boxes
        annotated_frame = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            # Draw bounding box (green color)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            # Draw label background
            label = f"Person: {det['confidence']:.2f}"
            cv2.rectangle(annotated_frame, (x1, y1 - 20), (x2, y1), (0, 255, 0), -1)
            # Draw label text
            cv2.putText(
                annotated_frame,
                label,
                (x1 + 5, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
            )

        return annotated_frame, person_count, detections

    def get_crowd_status(self, count, low_threshold, high_threshold):
        """
        Determine crowd status based on count and thresholds.

        Args:
            count: Number of people detected
            low_threshold: Threshold for LOW crowd status
            high_threshold: Threshold for HIGH crowd status

        Returns:
            str: One of "LOW", "MEDIUM", "HIGH"
        """
        if count <= low_threshold:
            return "LOW"
        elif count >= high_threshold:
            return "HIGH"
        else:
            return "MEDIUM"