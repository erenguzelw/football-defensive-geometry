"""MP4 sequences (1920x1080, H.264, 25 fps) for the two example possessions.

Timeline per scene
  1. 3.0 s of real tracking before the reception, played at true speed (10 Hz; each tracking frame is shown for
     2-3 video frames, nothing is interpolated). Short trails show the last second of movement.
  2. Freeze at the reception frame t0. The model inputs appear one at a time.
  3. The model score.
  4. "What happened next": real tracking from t0 to 1.5 s after the pass, labelled as not used by the model.

Run from this folder:  python make_animations.py   (needs ffmpeg on PATH)
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

import scenes as SC
import tactical as T

OUT = Path(__file__).resolve().parents[1] / "animations"
FPS = 25
W_IN = 9.25                       # pitch panel on the right, full height
X_IN = T.SLIDE_W - W_IN - 0.3
Y_IN = 0.35
COL = 0.5 / T.SLIDE_W             # left text column (x in figure fraction)
WRAP_HEAD, WRAP_TEXT = 19, 27


LAYER_STEPS = [  # (layer, caption) - every caption names a model input
    ("carrier", "Ball received. Positions are read from this frame and the second before it."),
    ("height", "Model input: height of the last line - {line_height:.0f} m from goal"),
    ("gap", "Model input: space between the two deepest lines - {line_gap:.0f} m"),
    ("lines", None),
    ("lanes", "Model input: open passing lanes behind the second line - {open_lanes}"),
    ("shift", "Model input: how far the block moved in the last second - {shift:.1f} m"),
]


def _frame_png(sc, layers, frame, header, caption, sub, trail=0, outcome_frame=None, score=None):
    fig = T.new_slide_canvas()
    ax = T.pitch_axes(fig, sc.L, sc.W, x=X_IN, y=Y_IN, w=W_IN)
    T.scene_axes(ax, sc, layers, frame=frame, trail=trail, outcome_frame=outcome_frame)
    import textwrap
    top = lambda inch: 1 - inch / T.SLIDE_H  # noqa: E731
    fig.text(COL, top(0.55), textwrap.fill(header, WRAP_HEAD), fontsize=25, fontfamily=T.HEAD, color=T.TEXT,
             va="top", linespacing=1.15)
    fig.text(COL, top(1.75), textwrap.fill(sub, 34), fontsize=12, fontfamily=T.BODY, color=T.TEXT2, va="top",
             linespacing=1.35)
    if score is not None:
        fig.text(COL, top(3.45), "MODEL SCORE", fontsize=13, fontfamily=T.HEAD, color=T.TEXT2, va="top")
        fig.text(COL, top(3.75), f"{score:.0f}", fontsize=64, fontfamily=T.HEAD, color=T.GEOM, va="top")
        fig.text(COL, top(4.9), "out of 100 - a ranking score,\nnot a calibrated probability", fontsize=12,
                 fontfamily=T.BODY, color=T.TEXT2, va="top", linespacing=1.35)
    if caption:
        fig.text(COL, 0.55 / T.SLIDE_H, textwrap.fill(caption, WRAP_TEXT), fontsize=17, fontfamily=T.BODY,
                 color=T.TEXT, va="bottom", linespacing=1.3)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    T.plt.close(fig)
    assert buf.shape == (1080, 1920, 3), buf.shape
    return buf


def render(sc, name):
    g = sc.geometry
    fmt = {"line_height": g["line_height"], "line_gap": g["line_gap"], "open_lanes": len(g["open_lanes"]),
           "shift": g["shift"]}
    sub = f"{sc.attack_team} attacking, {sc.defend_team} defending. Real SkillCorner tracking, 10 Hz, A-League 2024/25. Filled dot = seen by the camera; hollow = position estimated by SkillCorner."
    hold = lambda s: int(round(s * FPS))  # noqa: E731
    seq = []  # (n_video_frames, kwargs)
    # 1. play-in at true speed: tracking frame k shown from time k/10 s
    pre = list(range(sc.t0 - SC.PRE_FRAMES, sc.t0 + 1))
    for i, f in enumerate(pre[:-1]):
        n = int(round((i + 1) * FPS / 10)) - int(round(i * FPS / 10))
        t = (f - sc.t0) / 10
        seq.append((n, dict(layers={}, frame=f, header=f"{abs(t):.1f} s before the ball is received", caption=None, trail=10)))
    # 2. freeze and reveal
    layers = {}
    for key, cap in LAYER_STEPS:
        layers = {**layers, key: 1.0}
        if cap is None:
            continue
        steps = 6
        for k in range(1, steps + 1):  # 0.24 s fade
            seq.append((1, dict(layers={**layers, key: k / steps} | ({"lines": k / steps} if key == "gap" else {}),
                                frame=sc.t0, header="Freeze at the reception", caption=cap.format(**fmt))))
        seq.append((hold(2.2), dict(layers=dict(layers), frame=sc.t0, header="Freeze at the reception",
                                    caption=cap.format(**fmt))))
    seq.append((hold(3.0), dict(layers=dict(layers), frame=sc.t0, header="Freeze at the reception",
                                caption="One number per moment. High score = watch this one first.", score=100 * sc.score)))
    # 3. what happened next (not used by the model)
    after = list(range(sc.t0, sc.frame_end + SC.POST_FRAMES + 1))
    res = (f"Attempt: the pass broke the {'second-last' if sc.broken_line == 'second_last' else 'last'} line"
           if sc.attempt else "No attempt to break the last or second-last line")
    res += ". Not used by the model."
    for i, f in enumerate(after):
        n = int(round((i + 1) * FPS / 10)) - int(round(i * FPS / 10))
        seq.append((n, dict(layers={}, frame=f, header="What happened next",
                            caption=res if f >= sc.frame_end else f"{(f - sc.t0) / 10:.1f} s after the reception. Not used by the model.",
                            trail=10, score=100 * sc.score)))
    seq.append((hold(2.0), dict(layers={}, frame=after[-1], header="What happened next",
                                caption=res, trail=10, score=100 * sc.score)))

    ffmpeg = shutil.which("ffmpeg")
    out = OUT / f"{name}.mp4"
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = 0
    stills = {}
    for n, kw in seq:
        img = _frame_png(sc, sub=sub, **kw)
        for _ in range(n):
            proc.stdin.write(img.tobytes())
        total += n
        stills[kw["header"][:6] + str(len(kw["layers"])) + str(kw.get("score") is not None)] = img
    proc.stdin.close()
    proc.wait()
    # key still frames (fallback if video embedding fails)
    from PIL import Image
    for i, img in enumerate(list(stills.values())[-4:]):
        Image.fromarray(img).save(OUT / f"{name}_still_{i + 1}.png")
    return out, total / FPS


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = SC.load()
    for key, name in (("high", "scene_high_score"), ("low", "scene_low_score")):
        out, secs = render(data["scenes"][key], name)
        print(out.name, f"{secs:.1f} s")


if __name__ == "__main__":
    main()
