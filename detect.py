import argparse
import warnings

from ultralytics import RTDETR


warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="Run prediction with an RT-DETR/RT-DETR-HR checkpoint.")
    parser.add_argument("--model", type=str, default="weights/rtdetr_hr_gc10_best.pt")
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="rtdetr_hr_gc10")
    parser.add_argument("--save", action="store_true", default=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model = RTDETR(args.model)
    model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        save=args.save,
    )
