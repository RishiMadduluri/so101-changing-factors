"""The whole ladder in one shot: 8 rows (what changed) x 7 columns (how far), every arm replaying a recorded rollout.
blender -b -P blender/wall.py -- <wall.npz> <out_dir> key=value ...    keys: frames=0:450:3 size=1920x1080 samples=32 cam=wide|low|push scale=1
wall.npz comes from ladder.record.save with 56 runs in row order; tiles turn blue (brick in the bowl) or amber (failed) from the recorded outcome."""
import math, os, sys
import bpy, numpy as np
from mathutils import Quaternion, Vector
a = sys.argv[sys.argv.index("--") + 1:]; D = np.load(a[0]); OUT = a[1]; K = dict(frames="0:450:3", size="1920x1080", samples="32", cam="wide", total="150"); K |= dict(x.split("=") for x in a[2:]); os.makedirs(OUT, exist_ok=True)
ROWS = ["Brick position", "Brick rotation", "Camera angle", "Lighting", "Light color", "Added payload", "Calibration error", "Start pose"]; LIGHT = (1, .85, .7, .6, .5, .35, .2); KELVIN = (6500, 5000, 4000, 3200, 2600, 2100, 1700); PX, PY = .60, .60
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; W, H = map(int, K["size"].split("x")); S.render.resolution_x, S.render.resolution_y = W, H
for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try: S.render.engine = e; break
    except TypeError: pass
S.eevee.taa_render_samples = int(K["samples"])
for k, v in dict(use_raytracing=False, use_shadows=True, shadow_ray_count=1, shadow_step_count=4).items():
    if hasattr(S.eevee, k): setattr(S.eevee, k, v)
S.view_settings.view_transform = "AgX"; S.view_settings.look = "AgX - Medium High Contrast"

def mat(name, col, rough, coat=0., spec=.5):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    for k, v in (("Base Color", (*col, 1)), ("Roughness", rough), ("Coat Weight", coat), ("Coat Roughness", .06), ("Specular IOR Level", spec)): b.inputs[k].default_value = v
    return m
M = dict(plastic=mat("plastic", (.022, .023, .027), .38), servo=mat("servo", (.008, .008, .010), .25), red=mat("red", (.62, .010, .012), .14, 1.), green=mat("green", (.004, .30, .125), .22, .5), floor=mat("floor", (.62, .635, .66), .55, 0, .3), ink=mat("ink", (.02, .022, .028), .6))
T = float(D["table"]); ME = []
for i, (n, mt) in enumerate(zip(D["names"], D["mats"])):
    n = str(n); me = bpy.data.meshes.new(n); me.from_pydata(D[f"v{i}"].tolist(), [], D[f"f{i}"].tolist()); me.validate(); me.materials.append(M["red" if mt == "red" else "green" if mt == "green" else "servo" if "sts3215" in n else "plastic"]); o = bpy.data.objects.new(n, me); S.collection.objects.link(o)
    if len(me.polygons) > 3000: m = o.modifiers.new("d", "DECIMATE"); m.ratio = max(.12, 2500 / len(me.polygons)); g = bpy.context.evaluated_depsgraph_get(); new = bpy.data.meshes.new_from_object(o.evaluated_get(g)); o.modifiers.clear(); o.data = new; me = new          # small on screen: fewer polygons, shared by all arms
    bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.shade_auto_smooth(angle=math.radians(30)); o.select_set(False); ME.append((o.data, [m for m in o.modifiers])); bpy.data.objects.remove(o)

def kelvin(k):
    t = k / 100; c = np.clip([255 if t <= 66 else 329.7 * (t - 60) ** -.1332, 99.47 * math.log(t) - 161.12, 255 if t >= 65 else 138.52 * math.log(t - 10) - 305.04 if t > 19 else 0], 0, 255) / 255; return c ** 2.2 / (c ** 2.2 @ [.2126, .7152, .0722])
def tile(x, y, col):
    n, r, h = 10, .035, .272; P = [(sx * (h - r) + r * math.cos(t), sy * (h - r) + r * math.sin(t)) for q, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))) for t in np.linspace(q * math.pi / 2, (q + 1) * math.pi / 2, n)]
    me = bpy.data.meshes.new("tile"); me.from_pydata([(u, v, 0) for u, v in P], [], [tuple(range(len(P)))]); m = mat("tile", col, .5, 0, .3); me.materials.append(m); o = bpy.data.objects.new("tile", me); S.collection.objects.link(o); o.location = (x, y, T + .0012); return m.node_tree.nodes["Principled BSDF"].inputs["Base Color"]
def text(s, x, y, size, rot=0., al="RIGHT"):
    c = bpy.data.curves.new("t", "FONT"); c.body = s; c.size = size; c.align_x = al; c.align_y = "CENTER"; c.materials.append(M["ink"]); o = bpy.data.objects.new("t", c); S.collection.objects.link(o); o.location = (x, y, T + .002); o.rotation_euler = (0, 0, rot)
    try: c.font = bpy.data.fonts.load("/System/Library/Fonts/Supplemental/Arial Bold.ttf", check_existing=True)
    except RuntimeError: pass

N = len(D["runs"]); CX, CY = .155, -.085; cells = []                                 # centre of one arm's work area in its own frame
for j in range(56):
    r, c = divmod(j, 7); run = j if N >= 56 else j % N; ox, oy = c * PX, -r * PY; base = np.array([.80, .815, .84])
    if ROWS[r] == "Lighting": base = base * LIGHT[c]
    if ROWS[r] == "Light color": base = np.clip(base * kelvin(KELVIN[c]), 0, 1)
    objs = []
    for me, _ in ME: o = bpy.data.objects.new("p", me); S.collection.objects.link(o); o.rotation_mode = "QUATERNION"; objs.append(o)
    cells.append(dict(o=objs, off=np.array([ox - CX, oy - CY, 0]), pos=D[f"pos{run}"], quat=D[f"quat{run}"], ok=str(D["runs"][run]).split("|")[1] == "True", col=tile(ox, oy, base), base=base))
for r, n in enumerate(ROWS): text(n, -.36, -r * PY, .105)
text("as trained", 0, .42, .115, 0, "CENTER"); text("pushed further  \u2192", 3 * PX, .42, .115, 0, "CENTER"); text("furthest", 6 * PX, .42, .115, 0, "CENTER")
me = bpy.data.meshes.new("fl"); me.from_pydata([(-40, -40, T), (40, -40, T), (40, 40, T), (-40, 40, T)], [], [(0, 1, 2, 3)]); me.materials.append(M["floor"]); S.collection.objects.link(bpy.data.objects.new("fl", me))
w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; B = w.node_tree.nodes["Background"]; B.inputs[0].default_value = (.75, .80, .88, 1); B.inputs[1].default_value = .55
mid = Vector((3 * PX - .25, -3.5 * PY, T))
def sun(rot, e, ang, col): d = bpy.data.lights.new("s", "SUN"); d.energy = e; d.angle = ang; d.color = col; o = bpy.data.objects.new("s", d); S.collection.objects.link(o); o.rotation_euler = rot
sun((math.radians(38), math.radians(-18), 0), 2.6, .12, (1, .965, .91)); sun((math.radians(-40), math.radians(35), 0), .5, .5, (.80, .89, 1))
c = bpy.data.cameras.new("c"); cam = bpy.data.objects.new("c", c); S.collection.objects.link(cam); S.camera = cam; c.sensor_width = 36
ease = lambda t: (t := min(max(t, 0), 1)) * t * (3 - 2 * t)                          # noqa: E731
def camera(u):
    """u in 0..1 over the shot. push: starts close on the first arms, then pulls back to show all 56."""
    far, look, lens = Vector((1.50, -8.2, 7.6)), mid + Vector((-.02, -.10, 0)), 44
    if K["cam"] == "push": e = ease(u * 1.35); p = Vector((.55, -.95 , .62)).lerp(far, e); l = Vector((.10, -.02, .09)).lerp(look, e); ln = 42 + (lens - 42) * e
    else: p, l, ln = far, look, lens
    cam.location = p; cam.rotation_euler = (l - p).to_track_quat("-Z", "Y").to_euler(); c.lens = ln
S.render.image_settings.file_format = "JPEG"; S.render.image_settings.quality = 95
lo, hi, st = map(int, K["frames"].split(":")); GOOD, BAD = np.array([.10, .36, .78]), np.array([.92, .50, .06])
for f in range(lo, hi, st):
    p = f"{OUT}/{(f - lo) // st:04d}.jpg"; g = min(f, 449)
    if os.path.exists(p): continue
    for q in cells:
        e = ease((f - 438) / 30); q["col"].default_value = (*(q["base"] * (1 - e) + (GOOD if q["ok"] else BAD) * e), 1)
        for i, o in enumerate(q["o"]): o.location = q["pos"][g, i] + q["off"]; o.rotation_quaternion = Quaternion(q["quat"][g, i])
    camera(f / 449); S.render.filepath = p; bpy.ops.render.render(write_still=True)
