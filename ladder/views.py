"""What the front camera sees at every rung of every shift, as one picture: figures/camera_views.jpg      python -m ladder.views [trial]"""
import sys
from PIL import Image, ImageDraw
from ladder.axes import AXES
from ladder.labels import label
from ladder.video import INK, SOFT, font
from ladder.world import ROOT, World
if __name__ == "__main__":
    i = int(sys.argv[1]) if len(sys.argv) > 1 else 3; w = World(); tw, th, left = 240, 180, 250; im = Image.new("RGB", (left + 7 * (tw + 10), 8 * (th + 44) + 10), "white"); d = ImageDraw.Draw(im)
    for r, a in enumerate(AXES):
        y = 10 + r * (th + 44); d.text((14, y + th / 2), a.name, font=font(27, 1), fill=INK, anchor="lm")
        for k, x in enumerate(a.rungs): w.reset(i, a.key, x); im.paste(Image.fromarray(w.images()[0]).resize((tw, th), Image.LANCZOS), (left + k * (tw + 10), y)); d.text((left + k * (tw + 10) + tw / 2, y + th + 18), label(a.key, x, short=True), font=font(21), fill=SOFT, anchor="mm")
    im.save(ROOT / "figures/camera_views.jpg", quality=88)
