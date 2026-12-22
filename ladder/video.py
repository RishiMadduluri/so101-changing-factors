"""Demo video from recorded rollouts, Blender frames and results/summary.json.   python -m ladder.video <storyboard.json> <out.mp4> [every nth frame, for a quick look]

Storyboard: {"clips": "motion.npz", "scenes": [{"axis", "line", "panels": [{"run", "rung", "frames"}]}]}. Also {"card": ...} text slides and {"film": folder} full-screen Blender shots. Every outcome badge is read from the recorded rollout, every number from the results."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ladder.axes import AXIS
from ladder.figures import LOOK
from ladder.labels import label
ROOT = Path(__file__).resolve().parent.parent; W, H, FPS = 1920, 1080, 30
INK, SOFT, LINE, OK, BAD = "#16181d", "#6b7280", "#e6e8ec", "#0f9d58", "#d93025"
font = lambda s, b=0: ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", s, index=1 if b else 0)                                   # noqa: E731
ease = lambda t: (t := min(max(t, 0), 1)) * t * (3 - 2 * t)                                                                                     # noqa: E731


def rounded(im, r=26):
    m = Image.new("L", (im.width * 2, im.height * 2), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, *m.size), r * 2, fill=255); im.putalpha(m.resize(im.size, Image.LANCZOS)); return im


def curve(size, axis, S, upto, mark):
    """Success curves for one axis, drawn from the left up to rung `upto` (a float); 3x oversampled."""
    k = 3; w, h = size; im = Image.new("RGB", (w * k, h * k), "white"); d = ImageDraw.Draw(im, "RGBA"); X = lambda j: (70 + j * (w - 110) / 6) * k; Y = lambda v: (16 + (h - 62) * (1 - v)) * k                        # noqa: E731
    for v in (0, .5, 1): d.line((X(0), Y(v), X(6), Y(v)), fill=LINE, width=k); d.text((X(0) - 14 * k, Y(v)), f"{100 * v:.0f}%", font=font(18 * k), fill=SOFT, anchor="rm")
    for j, x in enumerate(AXIS[axis].rungs): d.text((X(j), (h - 24) * k), label(axis, x, short=True), font=font(19 * k, j in mark), fill=INK if j in mark else SOFT, anchor="mm")
    for p in [p for p in LOOK if p in S and p != "dp_aug"][::-1]:
        c = S[p]["axes"][axis]["cells"]; col = LOOK[p][1]; g = np.arange(0, upto + 1e-6, .05); f = lambda key: np.interp(g, range(7), [v[key] for v in c]); xs = [X(v) for v in g]; rgb = tuple(int(col[i:i + 2], 16) for i in (1, 3, 5))    # noqa: E731
        if len(g) > 1: d.polygon([*zip(xs, map(Y, f("hi"))), *list(zip(xs, map(Y, f("lo"))))[::-1]], fill=(*rgb, 34)); d.line([*zip(xs, map(Y, f("rate")))], fill=col, width=4 * k, joint="curve")
        for j in range(int(upto + 1e-6) + 1): r = 7 * k; y = Y(c[j]["rate"]); d.ellipse((X(j) - r, y - r, X(j) + r, y + r), fill=col, outline="white", width=2 * k)
    return im.resize(size, Image.LANCZOS)


def scene(sc, S, D, n=150):
    """Three rollouts of the same start side by side, at 3x speed, over the curve they belong to."""
    a = sc["axis"]; P = sc["panels"]; pw, gap = 580, 30; x0 = (W - 3 * pw - 2 * gap) // 2; ph = 520; info = [D["runs"][p["run"]].split("|") for p in P]
    for t in range(n + 24):
        f = min(t, n - 1); im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im); d.text((x0, 62), sc["line"], font=font(54, 1), fill=INK, anchor="lm")
        for j, p in enumerate(P):
            x = x0 + j * (pw + gap); s = rounded(Image.open(ROOT / p["frames"] / f"{f:04d}.jpg").resize((pw, ph), Image.LANCZOS).convert("RGB")); im.paste(s, (x, 118), s)
            e = rounded(Image.fromarray(D[f"eye{p['run']}"][f]).resize((172, 129), Image.LANCZOS), 12); im.paste(e, (x + 14, 118 + ph - 143), e); d.text((x + 6, 672), (p["who"] + ", " if "who" in p else "") + label(a, AXIS[a].rungs[p["rung"]]), font=font(30, 1), fill=INK, anchor="lm")
            if t >= n - 1: good = info[j][1] == "True"; d.text((x + pw - 6, 672), "in the bowl" if good else info[j][2], font=font(28, 1), fill=OK if good else BAD, anchor="rm")
        im.paste(curve((3 * pw + 2 * gap, 320), a, S, 6 * ease(t / (n * .8)), [p["rung"] for p in P]), (x0, 712)); lx = x0 + 64
        for p in [p for p in LOOK if p in S and p != "dp_aug"]: d.ellipse((lx, 1047, lx + 14, 1061), fill=LOOK[p][1]); d.text((lx + 22, 1054), LOOK[p][0], font=font(20), fill=SOFT, anchor="lm"); lx += 52 + d.textlength(LOOK[p][0], font=font(20))
        d.text((W - x0, 1054), f"Simulation, 3x speed. {'' if 'who' in P[0] else 'Clips show ACT. '}Inset: what the front camera sees.", font=font(20), fill=SOFT, anchor="rm"); yield im


def card(lines, n, image=None):
    for t in range(n):
        im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im); al = ease(t / 10)
        if image: g = Image.open(ROOT / image).convert("RGB"); g.thumbnail((1800, 930)); im.paste(g, ((W - g.width) // 2, 130 if lines else (H - g.height) // 2))
        for i, (txt, size, b, y) in enumerate(lines): c = tuple(int(255 + (v - 255) * al) for v in ((22, 24, 29) if b else (107, 114, 128))); d.text((W // 2, y), txt, font=font(size, b), fill=c, anchor="mm")
        yield im


def film(sc):
    """A folder of full-size Blender frames with captions that fade in: [text, size, bold, x, y, first frame, last frame]."""
    F = sorted((ROOT / sc["film"]).glob("*.jpg"))
    for t in range(len(F) + sc.get("hold", 0)):
        im = Image.open(F[min(t, len(F) - 1)]).convert("RGB").resize((W, H), Image.LANCZOS); top = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(top)
        for txt, size, b, x, y, a, z in sc.get("text", []):
            if a <= t <= z: o = int(255 * min(ease((t - a) / 10), ease((z - t) / 8) if z < len(F) else 1)); d.text((x, y), txt, font=font(size, b), fill=(22, 24, 29, o), anchor="lm")
        im.paste(top, (0, 0), top); yield im


def main(board, out, skip=1):
    B = json.loads((ROOT / board).read_text()); S = json.loads((ROOT / B.get("summary", "results/summary.json")).read_text()); D = np.load(ROOT / B["clips"], allow_pickle=False); D = {k: D[k] for k in D.files if k == "runs" or k.startswith("eye")}
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS / skip), "-i", "-", "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(ROOT / out)], stdin=subprocess.PIPE); k = 0
    for sc in B["scenes"]:
        for im in (card([tuple(v) for v in sc["card"]], sc["n"], sc.get("image")) if "card" in sc else film(sc) if "film" in sc else scene(sc, S, D)):
            if k % skip == 0: ff.stdin.write(im.tobytes())
            k += 1
    ff.stdin.close(); ff.wait(); print(out, f"{k / FPS:.1f} s")


if __name__ == "__main__": main(*sys.argv[1:3], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
