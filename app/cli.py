"""CLI entry point — allows docker run with --model_path and --video arguments."""
from __future__ import annotations
import argparse
import sys
import os


def parse_args():
    parser = argparse.ArgumentParser(description="Hailo YOLOv8 Detection Server")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to .hef model file (e.g. model/yolov8s.hef)")
    parser.add_argument("--video", type=str, default=None,
                        help="Video source: camera index (0,1..), device path (/dev/video0), or video file path")
    parser.add_argument("--confidence", type=float, default=0.5,
                        help="Detection confidence threshold (default: 0.5)")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="NMS IoU threshold (default: 0.45)")
    parser.add_argument("--port", type=int, default=8000,
                        help="Server port (default: 8000)")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.model_path:
        os.environ["HAILO_MODEL_PATH"] = args.model_path
    if args.video is not None:
        os.environ["HAILO_VIDEO_SOURCE"] = args.video
    if args.confidence:
        os.environ["HAILO_CONFIDENCE"] = str(args.confidence)
    if args.iou:
        os.environ["HAILO_IOU"] = str(args.iou)

    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
