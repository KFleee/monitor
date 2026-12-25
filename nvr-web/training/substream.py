"""v3 训练时在等比缩放后、Mosaic 与补边前模拟子码流。无离线变体。"""

import random
from pathlib import Path


def install_simulation(dataset, policy, seed, current_epoch):
    """仅对训练数据使用。每张高清图每轮独立抽样，恢复断点时可复现。"""
    import cv2

    if not dataset.augment or dataset.rect or dataset.imgsz != policy["stream_size"][0]:
        raise ValueError("子码流模拟只适用于 640 非矩形训练批次")
    original = dataset.load_image
    hd_hw = tuple(reversed(policy["hd_size"]))
    stream_wh = tuple(policy["stream_size"])

    def load_image(i, *args, **kwargs):
        image, hw, resized = original(i, *args, **kwargs)
        if tuple(hw) != hd_hw:
            return image, hw, resized
        rng = random.Random(f"{seed}:{current_epoch()}:{Path(dataset.im_files[i]).name}")
        if rng.random() >= policy["simulate_probability"]:
            return image, hw, resized
        # 等视野拉伸保留归一化 xywh，后续变换使用新的像素宽高。
        # 不原地修改 Ultralytics 的缓存，避免增强跨轮累积。
        image = cv2.resize(image, stream_wh, interpolation=cv2.INTER_LINEAR)
        if rng.random() < policy["blur_probability"]:
            image = cv2.GaussianBlur(image, (3, 3), 0)
        if rng.random() < policy["jpeg_probability"]:
            quality = rng.randint(*policy["jpeg_quality"])
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise ValueError(f"模拟压缩失败 {dataset.im_files[i]}")
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return image, hw, image.shape[:2]

    dataset.load_image = load_image
