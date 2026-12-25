"""单张图像的人体框去重。仅使用当前帧归一化 xyxy 和检测置信度。"""
import math


def iou(a, b):
    x = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = ((a[2] - a[0]) * (a[3] - a[1]) +
             (b[2] - b[0]) * (b[3] - b[1]) - x*y)
    return x*y / union if union > 1e-9 else 0.


def _distance(a, b):
    """横、纵位移分别用框宽、框高归一化，避免并排站立时串轨。"""
    return math.hypot(*_offset(a, b))


def _contained(a, b):
    """半身框几乎被全身框包含时，两框 IoU 仍可能很低。"""
    w = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return w*h > .80 * (a[2]-a[0]) * (a[3]-a[1])


def same_box(a, b):
    return (iou(a, b) > .55 or _distance(a, b) < .22
            or _contained(a, b) or _contained(b, a))


def _offset(a, b):
    """以平均框宽、高为单位，保留相对位移的方向。"""
    return ((a[0]+a[2]-b[0]-b[2]) / max(1e-6, a[2]-a[0]+b[2]-b[0]),
            (a[1]+a[3]-b[1]-b[3]) / max(1e-6, a[3]-a[1]+b[3]-b[1]))


def _aligned_fragment(a, b, overlap):
    """同一身体的偏移小框。依据较短边的覆盖率，避免统一降低人群的 IoU 门限。"""
    if overlap < .38 or min(a[4], b[4]) > .55:
        return False
    w, h = a[2]-a[0], a[3]-a[1]
    u, v = b[2]-b[0], b[3]-b[1]
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    # 俯视时排队的人常同宽且上下重叠，不能仅凭纵向偏移判为弯腰的局部框。
    return ((overlap >= .40 and dx >= .94*min(w, u) and dy >= .75*min(h, v)
             and min(w, u) < .90*max(w, u) and min(w*h, u*v) <= .70*max(w*h, u*v))
            or (min(a[4], b[4]) < .35 and max(a[4], b[4]) >= .40
                and abs(a[1]+a[3]-b[1]-b[3]) < .16*(h+v)
                and min(h, v) > .75*max(h, v) and min(w, u) > .80*max(w, u))
            or (overlap >= .48 and min(a[3], b[3]) >= .98 and dx >= .90*min(w, u)))


def _perspective_pair(a, b):
    """斜俯视下，远处人的框较小且头顶超出近处人，包含率高也可能是两人。"""
    if min(a[4], b[4]) < .40:
        return False
    h, k = a[3]-a[1], b[3]-b[1]
    if h > k:
        a, b, h, k = b, a, k, h
    return (.45*k <= h < .65*k and h*(a[2]-a[0]) < .30*k*(b[2]-b[0])
            and a[1] < b[1] - .03*h and abs(_offset(a, b)[0]) >= .20)


def frame_duplicate(a, b):
    """明确重复才删。相近尺寸、高分且中心不同的框可能是相互遮挡的两人。"""
    overlap = iou(a, b)
    if overlap >= .85:
        return True
    if _aligned_fragment(a, b, overlap):
        return True
    if not same_box(a, b) or _perspective_pair(a, b):
        return False
    if min(a[4], b[4]) >= .60 and _distance(a, b) >= .12:
        w, h = a[2]-a[0], a[3]-a[1]
        u, v = b[2]-b[0], b[3]-b[1]
        if .80*u <= w <= 1.25*u and .80*v <= h <= 1.25*v:
            return False
    return True


def frame_nms_indices(rows):
    """返回幸存框的原行号，不修改坐标或置信度。"""
    order = [i for i, b in enumerate(rows) if b[2] > b[0] and b[3] > b[1]
             and all(map(math.isfinite, b[:5]))]
    order.sort(key=lambda i: -float(rows[i][4]))

    def priority(i):
        # 分数接近且头顶或脚底对齐时，局部框分数短暂反超不应切到头部或腿。
        # 只调整已判为重复的一对的排序，弱全身猜测不能覆盖可靠局部实测。
        a = rows[i]
        h = a[3]-a[1]
        if a[4] >= .30:
            for j in order:
                b = rows[j]
                if b[4] <= a[4]:
                    break
                if (b[4] <= a[4]+.40 and .35*h < b[3]-b[1] < .72*h
                        and (abs(a[3]-b[3]) < .12*h or abs(a[1]-b[1]) < .08*h)
                        and _contained(b, a) and frame_duplicate(a, b)):
                    return (-float(b[4]), 0, -float(a[4]))
        return (-float(a[4]), 1, 0)

    kept = []
    for i in sorted(order, key=priority):
        box = rows[i]
        if not any(frame_duplicate(box, rows[j]) for j in kept):
            kept.append(i)
    return sorted(kept)
