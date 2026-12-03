"""
Kiểm tra các baseline Bảng I (U-Net / UNet++ / Attention U-Net), chạy được trên CPU:
  python tests/test_baselines.py            # build + forward + 2 bước train (AMP) + chỉ số Bảng I
Mặc định encoder random init (không tải ImageNet); đặt BASELINE_TEST_WEIGHTS=imagenet để thử bản thật.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

from evaluate_table import load_cfg, build_model, table_metrics
from losses.dual_decoder_loss import region_dice_ce_loss

WEIGHTS = os.environ.get("BASELINE_TEST_WEIGHTS", "none")
BASE = ["MODEL.DUAL_DECODER=false", "MODEL.BOTTLENECK_ATTENTION=none",
        "MODEL.SKIP_ATTENTION.REGION.TYPE=none", "MODEL.SKIP_ATTENTION.BOUNDARY.TYPE=none",
        f"MODEL.BACKBONE.WEIGHTS={WEIGHTS}"]
BASELINES = {"UNet": "unet_std", "UNetPP": "unetpp", "AttUNet": "attention_unet"}


def ov(dec):
    return BASE + [f"MODEL.DECODER.TYPE={dec}"]


def test_build_forward_and_params():
    tf.keras.mixed_precision.set_global_policy("float32")
    params = {}
    for name, dec in list(BASELINES.items()) + [("M0_u3p", "unet3plus")]:
        cfg = load_cfg(ov(dec))
        m = build_model(cfg)
        assert m.output_names == ["refined_output"], m.output_names
        y = m(tf.random.uniform((1, 384, 384, 3)), training=False)
        assert tuple(y.shape) == (1, 384, 384, 3), y.shape
        assert not bool(tf.reduce_any(tf.math.is_nan(y)))
        np.testing.assert_allclose(tf.reduce_sum(y, -1).numpy(), 1.0, atol=1e-4)
        params[name] = m.count_params() / 1e6
        if dec == "attention_unet":
            assert sum("_gate_psi" in l.name for l in m.layers) == 4, "Attention U-Net phải có 4 gate"
        tf.keras.backend.clear_session()
    print("Params (M):", {k: round(v, 2) for k, v in params.items()})
    assert abs(params["M0_u3p"] - 27.95) < 0.02, "M0 phải giữ nguyên 27.95M (không đổi code cũ)"
    return params


def test_dual_decoder_rejects_baseline():
    cfg = load_cfg(ov("unet_std") + ["MODEL.DUAL_DECODER=true"])
    try:
        build_model(cfg)
    except ValueError:
        tf.keras.backend.clear_session()
        return
    raise AssertionError("DUAL_DECODER=true + baseline phải báo lỗi")


def test_train_steps_amp():
    """2 bước train với mixed_float16 + LossScaleOptimizer như train_dual_decoder.py."""
    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    rng = np.random.default_rng(0)
    x = rng.random((2, 384, 384, 3), dtype=np.float32)
    lab = np.zeros((2, 384, 384), np.int32); lab[0, 100:180, 120:200] = 1; lab[1, 50:90, 60:140] = 2
    y = np.eye(3, dtype=np.float32)[lab]
    for name, dec in BASELINES.items():
        m = build_model(load_cfg(ov(dec)))
        opt = tf.keras.mixed_precision.LossScaleOptimizer(tf.keras.optimizers.Adam(1e-4, clipnorm=1.0), dynamic=True)
        m.compile(optimizer=opt, loss={"refined_output": region_dice_ce_loss}, jit_compile=False)
        h = m.fit(x, y, batch_size=2, epochs=2, verbose=0)
        loss = h.history["loss"]
        assert all(np.isfinite(loss)), (name, loss)
        print(f"  {name}: loss {loss[0]:.4f} -> {loss[-1]:.4f}")
        tf.keras.backend.clear_session()
    tf.keras.mixed_precision.set_global_policy("float32")


def test_table_metrics():
    g = np.zeros((2, 64, 64), np.uint8); g[0, 10:30, 10:30] = 1; g[1, 5:20, 5:40] = 2
    m = table_metrics(list(g), list(g))
    for k in ("dice_macro", "dice_micro", "precision", "recall", "iou"):
        assert abs(m[k] - 1.0) < 1e-6, (k, m[k])
    assert m["hd95_median"] == 0.0
    p = g.copy(); p[0][p[0] == 1] = 2           # đúng vùng, sai lớp -> TP = 0 ở ảnh 0
    m2 = table_metrics(list(p), list(g))
    assert m2["dice_micro"] < 1.0 and m2["hd95_median"] == 0.0
    # Dice micro = 2PR/(P+R) và IoU = D/(2-D)
    q = g.copy(); q[0, 10:30, 25:35] = 1
    m3 = table_metrics(list(q), list(g))
    P, R = m3["precision"], m3["recall"]
    assert abs(m3["dice_micro"] - 2 * P * R / (P + R)) < 1e-6
    assert abs(m3["iou"] - m3["dice_micro"] / (2 - m3["dice_micro"])) < 1e-6


if __name__ == "__main__":
    test_table_metrics(); print("OK  table_metrics")
    test_build_forward_and_params(); print("OK  build + forward + params")
    test_dual_decoder_rejects_baseline(); print("OK  DUAL_DECODER=true bị chặn")
    test_train_steps_amp(); print("OK  train 2 bước AMP")
    print("\nTẤT CẢ TEST BASELINE OK")
