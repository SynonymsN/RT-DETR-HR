import argparse
import os
import sys
import warnings

import torch
import yaml

sys.path.insert(0, os.getcwd())

from ultralytics import RTDETR

warnings.filterwarnings("ignore")


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value}")


def parse_args():
    parser = argparse.ArgumentParser(description="RT-DETR Table 3 training entrypoint")
    parser.add_argument("--cfg", action="append", default=[], help="Repeatable YAML config. Later files override earlier files.")
    parser.add_argument(
        "--model",
        type=str,
        default="ultralytics/cfg/ablation_paper_hwd_slim1111/models/rtdetr-r18-slim1111-hwd-lsk-p2-hybridslim192.yaml",
    )
    parser.add_argument("--data", type=str, default="dataset/gc10_net/data.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", type=str, default="runs/train")
    parser.add_argument("--name", type=str, default="exp")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--amp", nargs="?", const=True, default=False, type=str2bool)
    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--lr0", type=float, default=1e-4)
    parser.add_argument("--lrf", type=float, default=1.0)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=float, default=3.0)
    parser.add_argument("--warmup_momentum", type=float, default=0.8)
    parser.add_argument("--warmup_bias_lr", type=float, default=0.1)
    parser.add_argument("--close_mosaic", type=int, default=20)
    parser.add_argument("--hsv_h", type=float, default=0.015)
    parser.add_argument("--hsv_s", type=float, default=0.7)
    parser.add_argument("--hsv_v", type=float, default=0.4)
    parser.add_argument("--degrees", type=float, default=0.0)
    parser.add_argument("--translate", type=float, default=0.1)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--shear", type=float, default=0.0)
    parser.add_argument("--perspective", type=float, default=0.0)
    parser.add_argument("--flipud", type=float, default=0.5)
    parser.add_argument("--fliplr", type=float, default=0.5)
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--mixup", type=float, default=0.15)
    parser.add_argument("--copy_paste", type=float, default=0.3)
    parser.add_argument("--bbox_iou", type=str, default="siou", choices=["siou", "giou", "wiou"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deterministic", nargs="?", const=True, default=True, type=str2bool)
    parser.add_argument("--pretrained", nargs="?", const=True, default=True, type=str2bool)
    parser.add_argument("--weights", type=str, default="")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--exist_ok", nargs="?", const=True, default=False, type=str2bool)
    return parser.parse_args()


def merge_cfg(args):
    if not args.cfg:
        return args

    cli_keys = set()
    for token in os.sys.argv[1:]:
        if token.startswith("--"):
            cli_keys.add(token.lstrip("-").split("=")[0])

    for cfg_path in args.cfg:
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"Config not found: {cfg_path}")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        for key, value in cfg.items():
            if key in cli_keys:
                continue
            if hasattr(args, key):
                setattr(args, key, value)
    return args


def allow_safe_checkpoint_classes():
    try:
        import ultralytics.nn.modules
        import ultralytics.nn.modules.conv
        import ultralytics.nn.tasks

        torch.serialization.add_safe_globals(
            [
                ultralytics.nn.tasks.DetectionModel,
                torch.nn.modules.container.Sequential,
                ultralytics.nn.modules.conv.Conv,
                ultralytics.nn.modules.Conv,
            ]
        )
    except Exception:
        pass


def patch_rtdetr_bbox_loss(mode):
    mode = mode.lower()
    if mode not in {"siou", "giou", "wiou"}:
        raise ValueError(f"Unsupported bbox_iou mode: {mode}")

    import torch.nn.functional as F
    from ultralytics.models.utils.loss import DETRLoss, bbox_iou, wasserstein_loss

    def _get_loss_bbox(self, pred_bboxes, gt_bboxes, postfix=""):
        name_bbox = f"loss_bbox{postfix}"
        name_giou = f"loss_giou{postfix}"

        loss = {}
        if len(gt_bboxes) == 0:
            loss[name_bbox] = torch.tensor(0.0, device=self.device)
            loss[name_giou] = torch.tensor(0.0, device=self.device)
            return loss

        loss[name_bbox] = self.loss_gain["bbox"] * F.l1_loss(pred_bboxes, gt_bboxes, reduction="sum") / len(gt_bboxes)

        if mode == "wiou" and hasattr(self, "wiou_loss"):
            loss[name_giou] = self.wiou_loss(pred_bboxes, gt_bboxes, ret_iou=False, ratio=0.7, d=0.0, u=0.95)
        elif mode == "siou":
            loss[name_giou] = 1.0 - bbox_iou(pred_bboxes, gt_bboxes, xywh=True, SIoU=True)
        else:
            loss[name_giou] = 1.0 - bbox_iou(pred_bboxes, gt_bboxes, xywh=True, GIoU=True)

        if getattr(self, "nwd_loss", False):
            nwd = wasserstein_loss(pred_bboxes, gt_bboxes)
            loss[name_giou] = self.iou_ratio * (loss[name_giou].sum() / len(gt_bboxes)) + (
                1.0 - self.iou_ratio
            ) * ((1.0 - nwd).sum() / len(gt_bboxes))
        else:
            loss[name_giou] = loss[name_giou].sum() / len(gt_bboxes)

        loss[name_giou] = self.loss_gain["giou"] * loss[name_giou]
        return {k: v.squeeze() for k, v in loss.items()}

    DETRLoss._get_loss_bbox = _get_loss_bbox
    print(f"[INFO] Patched RT-DETR bbox loss mode: {mode.upper()}")


if __name__ == "__main__":
    args = merge_cfg(parse_args())
    allow_safe_checkpoint_classes()
    patch_rtdetr_bbox_loss(args.bbox_iou)

    model = RTDETR(args.model)
    if args.weights:
        try:
            model.load(args.weights)
        except Exception as exc:
            print(f"[WARN] Could not load weights '{args.weights}': {exc}")

    train_kwargs = dict(
        data=args.data,
        cache=False,
        imgsz=args.imgsz,
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        warmup_momentum=args.warmup_momentum,
        warmup_bias_lr=args.warmup_bias_lr,
        close_mosaic=args.close_mosaic,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        shear=args.shear,
        perspective=args.perspective,
        flipud=args.flipud,
        fliplr=args.fliplr,
        mosaic=args.mosaic,
        mixup=args.mixup,
        copy_paste=args.copy_paste,
        seed=args.seed,
        deterministic=args.deterministic,
        pretrained=args.pretrained,
        amp=args.amp,
    )
    if args.resume:
        train_kwargs["resume"] = args.resume

    model.train(**train_kwargs)
