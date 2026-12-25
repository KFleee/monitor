"""从训练过程的 loss.csv 重绘损失曲线，可在每个 epoch 后直接调用。"""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator


def plot_loss(run: Path) -> None:
    with (run / "loss.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return

    epochs = [int(r["epoch"]) for r in rows]
    stage2 = next((e for e, r in zip(epochs, rows) if r["stage"] == "stage2"), None)
    font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    zh = font.is_file()
    face = FontProperties(fname=font) if zh else FontProperties()
    fig = Figure(figsize=(10, 5.5), dpi=140, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([.08, .16, .89, .60])
    ink, muted = "#162839", "#50647A"
    title = "YOLO26s   人体检测损失" if zh else "YOLO26s   Person detection loss"
    fig.text(.08, .906, title, color=ink, fontproperties=face, fontsize=17)
    status = f"第 {epochs[-1]} 轮" if zh else f"Epoch {epochs[-1]}"
    frozen = rows[-1]["stage"] == "stage1"
    phase = ("冻结前 10 层" if frozen else "全量微调") if zh else ("Frozen 0–9" if frozen else "Unfrozen")
    fig.text(.97, .912, f"{status}   ·   {phase}", ha="right", fontproperties=face,
             fontsize=11, color=muted)

    series = (("train_loss", "训练集" if zh else "Training", "#245FC7", "o"),
              ("val_loss", "验证集" if zh else "Validation", "#00806F", "s"),
              ("test_loss", "测试集" if zh else "Test", "#C55517", "^"))
    for key, label, color, marker in series:
        values = [float(r[key]) for r in rows]
        ax.plot(epochs, values, color=color, marker=marker, linewidth=1.65,
                markersize=4 if len(rows) > 1 else 7, label=f"{label}   {values[-1]:.4f}")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), borderaxespad=0, ncol=3,
              frameon=False, prop=face, labelcolor=ink)

    ax.set_xlim(epochs[0] - .5, epochs[-1] + .5)
    step = max(1, (len(epochs) + 10) // 11)
    ax.set_xticks([e for e in epochs if e in (epochs[0], epochs[-1]) or e % step == 0])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.margins(y=.12)
    ax.grid(axis="y", color="#E0E7EE", linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=muted, labelsize=9)
    ax.set_xlabel("全局轮次" if zh else "Epoch", color=muted, labelpad=10,
                  fontproperties=face)
    if stage2 is not None:
        ax.axvspan(stage2 - .5, epochs[-1] + .5, color="#F1F6FC", zorder=-1)
        ax.axvline(stage2 - .5, color="#8090A3", linestyle="--", linewidth=1)
        note = f"第 {stage2} 轮起全量解冻" if zh else f"Unfrozen from epoch {stage2}"
        fig.text(.97, .047, note, ha="right", color=muted, fontsize=9, fontproperties=face)

    with NamedTemporaryFile(dir=run, suffix=".png", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        canvas.print_png(path)
        path.replace(run / "loss.png")
    finally:
        path.unlink(missing_ok=True)
        fig.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    plot_loss(parser.parse_args().run)
