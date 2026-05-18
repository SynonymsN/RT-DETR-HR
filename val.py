import argparse
import warnings

from ultralytics import RTDETR


warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description="Validate an RT-DETR/RT-DETR-HR checkpoint.")
    parser.add_argument("--model", type=str, default="weights/rtdetr_hr_gc10_best.pt")
    parser.add_argument("--data", type=str, default="dataset/gc10_net/data.yaml")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--project", type=str, default="runs/val")
    parser.add_argument("--name", type=str, default="rtdetr_hr_gc10")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model = RTDETR(args.model)
    model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
    )
