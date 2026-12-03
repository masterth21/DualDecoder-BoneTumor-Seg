"""
Chấm một checkpoint trên TEST theo đúng các cột của Bảng I (bài báo):
  Dice macro  = trung bình Dice gộp pixel (toàn tập, kể cả ảnh bình thường) của lớp lành và lớp ác
  Dice micro  = Dice gộp pixel cộng chung TP/FP/FN của hai lớp u (đúng lớp mới tính TP)
  Precision / Recall / IoU = micro, cùng TP/FP/FN như Dice micro
  HD95 (px)   = trung vị HD95 u nhị phân trên các ảnh có cả GT và dự đoán (384×384)
  Params      = số tham số của model
Không lọc / hậu xử lý (giống chiến lược "raw" trong eval_conf).

Cách dùng (chạy từ thư mục gốc repo):
  python evaluate_table.py --name UNet_s42 --overrides '["MODEL.DUAL_DECODER=false","MODEL.DECODER.TYPE=unet_std"]' \
      --weights checkpoint/UNet_s42_xxx.weights.h5 --images <test/images> --masks <test/masks> --out results/table1.csv
"""
import os
import sys
import csv
import json
import argparse
import contextlib
import io

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

EPS = 1e-7


def load_cfg(overrides):
    from hydra import initialize_config_dir, compose
    from hydra.core.global_hydra import GlobalHydra
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base=None):
        return compose(config_name="config", overrides=list(overrides))


def build_model(cfg):
    from models.dual_decoder_resnet import build_dual_decoder_resnet
    with contextlib.redirect_stdout(io.StringIO()):
        return build_dual_decoder_resnet(cfg)


def table_metrics(preds, gts):
    """preds, gts: iterable các bản đồ lớp (H,W) giá trị {0,1,2}. Trả dict chỉ số Bảng I + phụ."""
    from utils.seg_metrics import hd95, summarize_hd95
    tp = {1: 0, 2: 0}; fp = {1: 0, 2: 0}; fn = {1: 0, 2: 0}
    hd, n, missed, false_pos = [], 0, 0, 0
    for pr, g in zip(preds, gts):
        n += 1
        for c in (1, 2):
            t, p = g == c, pr == c
            tp[c] += int((t & p).sum()); fp[c] += int((~t & p).sum()); fn[c] += int((t & ~p).sum())
        gu, pu = g > 0, pr > 0
        hd.append(hd95(pu, gu))
        missed += int(gu.any() and not pu.any()); false_pos += int(pu.any() and not gu.any())
    gd = lambda a, b, c: (2 * a + EPS) / (2 * a + b + c + EPS)
    TP, FP, FN = tp[1] + tp[2], fp[1] + fp[2], fn[1] + fn[2]
    H = summarize_hd95(hd)
    return {
        "dice_macro": (gd(tp[1], fp[1], fn[1]) + gd(tp[2], fp[2], fn[2])) / 2,
        "dice_micro": gd(TP, FP, FN),
        "precision": (TP + EPS) / (TP + FP + EPS),
        "recall": (TP + EPS) / (TP + FN + EPS),
        "iou": (TP + EPS) / (TP + FP + FN + EPS),
        "hd95_median": H["median"],
        "hd95_mean": H["mean"],
        "dice_benign": gd(tp[1], fp[1], fn[1]),
        "dice_malignant": gd(tp[2], fp[2], fn[2]),
        "n_images": n, "missed": missed, "false_pos": false_pos,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--overrides", required=True, help="JSON list các override Hydra (giống lúc train)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--out", default="results/table1.csv")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    import tensorflow as tf
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass
    from utils.images_utils import prepare_image, prepare_mask, image_to_mask_name

    tf.keras.mixed_precision.set_global_policy("float32")
    cfg = load_cfg(json.loads(args.overrides))
    model = build_model(cfg)
    model(tf.zeros((1, cfg.INPUT.HEIGHT, cfg.INPUT.WIDTH, cfg.INPUT.CHANNELS)), training=False)
    model.load_weights(args.weights)
    print(f"[{args.name}] {model.name} | params {model.count_params() / 1e6:.2f}M | weights: {args.weights}")

    R, P = cfg.PREPROCESS_DATA.RESIZE, cfg.PREPROCESS_DATA.IMAGE_PREPROCESSING_TYPE
    names = sorted(os.listdir(args.images))
    preds, gts = [], []
    for i in range(0, len(names), args.batch):
        chunk = names[i:i + args.batch]
        x = np.stack([prepare_image(os.path.join(args.images, n), R, P) for n in chunk])
        out = model.predict(x, verbose=0)
        if isinstance(out, (list, tuple)):
            out = dict(zip(model.output_names, out))["refined_output"]
        elif isinstance(out, dict):
            out = out["refined_output"]
        preds.extend(np.argmax(out, axis=-1).astype(np.uint8))
        gts.extend(prepare_mask(os.path.join(args.masks, image_to_mask_name(n)), R,
                                cfg.PREPROCESS_DATA.NORMALIZE_MASK).astype(np.uint8) for n in chunk)
        print(f"  {min(i + args.batch, len(names))}/{len(names)}", end="\r", flush=True)

    m = table_metrics(preds, gts)
    row = {"method": args.name, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()},
           "params_M": round(model.count_params() / 1e6, 2)}
    print(f"\n===== {args.name} ({m['n_images']} ảnh) =====")
    print(f"Dice macro {m['dice_macro']:.3f} | Dice micro {m['dice_micro']:.3f} | Precision {m['precision']:.3f} | "
          f"Recall {m['recall']:.3f} | IoU {m['iou']:.3f} | HD95 {m['hd95_median']:.1f} px | Params {row['params_M']:.2f} M")
    print(f"(phụ) Dice lành {m['dice_benign']:.3f} | ác {m['dice_malignant']:.3f} | bỏ sót {m['missed']} | báo nhầm {m['false_pos']}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"Đã ghi thêm 1 dòng vào {args.out}")


if __name__ == "__main__":
    main()
