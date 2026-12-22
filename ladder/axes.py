"""The shift axes: what is pushed, in which unit, and how far. Every rung changes ONE factor; rung 0 is the unshifted twin."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Axis:
    key: str
    name: str
    family: str      # geometry | appearance | physics | embodiment
    unit: str        # unit of the setting
    rungs: tuple     # settings, rung 0 = unshifted
    note: str


AXES = [
    Axis("position", "Brick position", "geometry", "cm", (0, .5, 1, 1.5, 2, 3, 5), "brick moved away from every demo placement"),
    Axis("rotation", "Brick rotation", "geometry", "deg", (0, 8, 15, 22, 30, 38, 45), "brick yawed in place; 45 is the most a square brick can turn"),
    Axis("camera", "Camera angle", "geometry", "deg", (0, 3, 6, 12, 18, 25, 35), "front camera orbits the scene, still aimed at the same spot"),
    Axis("light", "Lighting", "appearance", "x", (1, .85, .7, .6, .5, .35, .2), "all lights scaled together, fixed camera exposure"),
    Axis("colour", "Light colour", "appearance", "K", (6500, 5000, 4000, 3200, 2600, 2100, 1700), "lights tinted along the blackbody curve (the image also darkens by up to a quarter at the warm end)"),
    Axis("payload", "Added payload", "physics", "g", (0, 200, 400, 550, 700, 850, 1000), "hidden mass inside an identical-looking 18 g brick"),
    Axis("calibration", "Calibration error", "embodiment", "deg", (0, 2, 4, 6, 9, 12, 16), "shoulder-lift encoder offset, in readings and commands"),
    Axis("start", "Start pose", "embodiment", "deg", (0, 3, 6, 10, 15, 20, 30), "arm starts away from the usual pose, typical offset per joint"),
]
AXIS = {a.key: a for a in AXES}
