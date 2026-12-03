"""
Decoder của các mô hình so sánh (Bảng I): U-Net, UNet++ và Attention U-Net.

Cả ba dùng ĐÚNG encoder ResNet34 ImageNet (+ Rescaling 255) như M0/B0 và được gọi bên trong
build_dual_decoder_resnet ở chế độ một nhánh (MODEL.DUAL_DECODER=false), nên dùng chung toàn bộ
pipeline: dữ liệu, augmentation, loss region_dice_ce_loss, callback, chọn checkpoint, đánh giá.
Chỉ khác phần decoder.

Đặc trưng encoder (384x384): e1 192²x64 (relu0), e2 96²x64, e3 48²x128, e4 24²x256, e5 12²x512.

Chọn qua MODEL.DECODER.TYPE:
  "unet_std"        U-Net (Ronneberger 2015), decoder kiểu segmentation_models: (256,128,64,32,16)
  "unetpp"          UNet++ (Zhou 2018), nested dense skip, kênh mỗi tầng (32,64,128,256)
  "attention_unet"  Attention U-Net (Oktay 2018): U-Net + additive attention gate ở cả 4 skip
Đầu ra: bản đồ đặc trưng 384²x16; build_dual_decoder_resnet gắn Conv1x1 'refined_output'.
"""
from tensorflow.keras import layers

BASELINE_DECODERS = ("unet_std", "unetpp", "attention_unet")
UNET_FILTERS = (256, 128, 64, 32, 16)
UNETPP_FILTERS = (32, 64, 128, 256)


def _conv_bn_relu(x, filters, name):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.Activation("relu", name=f"{name}_relu")(x)


def _double_conv(x, filters, name):
    x = _conv_bn_relu(x, filters, f"{name}_a")
    return _conv_bn_relu(x, filters, f"{name}_b")


def _up(x, name):
    return layers.UpSampling2D(2, interpolation="nearest", name=f"{name}_up")(x)


def _attention_gate(x, g, name):
    """
    Additive attention gate (Oktay et al., 2018).
    x: skip (độ phân giải cao, H×W), g: tín hiệu gating từ decoder (H/2×W/2).
    alpha = sigmoid(psi(ReLU(W_x x_(stride 2) + W_g g))), nội suy lên H×W; out = BN(W(x·alpha)).
    """
    c = int(x.shape[-1])
    inter = max(c // 2, 16)
    theta_x = layers.Conv2D(inter, 2, strides=2, padding="same", use_bias=False, name=f"{name}_theta_x")(x)
    phi_g = layers.Conv2D(inter, 1, padding="same", use_bias=True, name=f"{name}_phi_g")(g)
    f = layers.Activation("relu", name=f"{name}_relu")(layers.Add(name=f"{name}_add")([theta_x, phi_g]))
    psi = layers.Conv2D(1, 1, padding="same", activation="sigmoid", name=f"{name}_psi")(f)
    alpha = layers.UpSampling2D(2, interpolation="bilinear", name=f"{name}_alpha_up")(psi)
    alpha = layers.Concatenate(name=f"{name}_alpha_rep")([alpha] * c)   # lặp kênh, tránh phụ thuộc broadcast
    y = layers.Multiply(name=f"{name}_mul")([x, alpha])
    y = layers.Conv2D(c, 1, padding="same", use_bias=False, name=f"{name}_W")(y)
    return layers.BatchNormalization(name=f"{name}_W_bn")(y)


def unet_decoder(enc, prefix="reg", attention=False, filters=UNET_FILTERS):
    e1, e2, e3, e4, e5 = enc
    skips = [e4, e3, e2, e1, None]
    x = e5
    for i, (skip, f) in enumerate(zip(skips, filters)):
        name = f"{prefix}_{'att' if attention else 'unet'}_dec{4 - i}"
        if skip is not None and attention:
            skip = _attention_gate(skip, x, f"{name}_gate")
        x = _up(x, name)
        if skip is not None:
            x = layers.Concatenate(name=f"{name}_concat")([x, skip])
        x = _double_conv(x, f, name)
    return x


def unetpp_decoder(enc, prefix="reg", filters=UNETPP_FILTERS, final_filters=16):
    """
    X[i][0] = encoder tầng i (i=0: 192², ..., i=4: 12²).
    X[i][j] = conv(concat(X[i][0..j-1], up(X[i+1][j-1]))), i+j <= 4. Đầu ra X[0][4] rồi lên 384².
    """
    X = {(i, 0): e for i, e in enumerate(enc)}
    for j in range(1, 5):
        for i in range(0, 5 - j):
            name = f"{prefix}_upp_x{i}{j}"
            ins = [X[(i, k)] for k in range(j)] + [_up(X[(i + 1, j - 1)], name)]
            x = layers.Concatenate(name=f"{name}_concat")(ins)
            X[(i, j)] = _double_conv(x, filters[i], name)
    x = _up(X[(0, 4)], f"{prefix}_upp_full")
    return _double_conv(x, final_filters, f"{prefix}_upp_full")


def build_baseline_decoder(decoder_type, enc, prefix="reg"):
    decoder_type = str(decoder_type).lower()
    if decoder_type == "unet_std":
        return unet_decoder(enc, prefix, attention=False)
    if decoder_type == "attention_unet":
        return unet_decoder(enc, prefix, attention=True)
    if decoder_type == "unetpp":
        return unetpp_decoder(enc, prefix)
    raise ValueError(f"Decoder baseline không hợp lệ: '{decoder_type}' ({' | '.join(BASELINE_DECODERS)})")
