"""What the front camera sees at every rung, for the page's slider: site/img/<axis>_<rung>.jpg      python -m ladder.views [trial]"""
import sys
import cv2
from ladder.axes import AXES
from ladder.world import ROOT, World
if __name__ == "__main__":
    i = int(sys.argv[1]) if len(sys.argv) > 1 else 3; w = World(); out = ROOT / "site/img"; out.mkdir(parents=True, exist_ok=True)
    for a in AXES:
        for k, x in enumerate(a.rungs): w.reset(i, a.key, x); cv2.imwrite(str(out / f"{a.key}_{k}.jpg"), w.images()[0][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
