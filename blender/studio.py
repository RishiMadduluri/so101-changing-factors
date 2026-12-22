"""Studio renders of recorded rollouts.  blender -b -P blender/studio.py -- <motion.npz> <out_dir> key=value ...
keys: run=0  shot=three|low|top  frames=0:450:3  size=640x640  samples=32  engine=eevee|cycles  light=1  kelvin=6500  dark=0"""
import math, os, sys
import bpy, numpy as np
from mathutils import Quaternion, Vector
a = sys.argv[sys.argv.index("--") + 1:]; D = np.load(a[0]); OUT = a[1]; K = dict(run="0", shot="three", frames="0:450:3", size="640x640", samples="32", engine="eevee", light="1", kelvin="6500", dark="0"); K |= dict(x.split("=") for x in a[2:]); os.makedirs(OUT, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; W, H = map(int, K["size"].split("x")); S.render.resolution_x, S.render.resolution_y = W, H; dark = K["dark"] == "1"
if K["engine"] == "cycles":
    S.render.engine = "CYCLES"; C = S.cycles; C.samples = int(K["samples"]); C.use_denoising = True; C.adaptive_threshold = .02; C.max_bounces = 6; P = bpy.context.preferences.addons["cycles"].preferences; P.compute_device_type = "METAL"; P.get_devices(); C.device = "GPU"
    for d in P.devices: d.use = d.type == "METAL"
else:
    for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try: S.render.engine = e; break
        except TypeError: pass
    E = S.eevee; E.taa_render_samples = int(K["samples"])
    for k, v in dict(use_raytracing=True, use_shadows=True, shadow_ray_count=2, shadow_step_count=6).items():
        if hasattr(E, k): setattr(E, k, v)
S.view_settings.view_transform = "AgX"; S.view_settings.look = "AgX - Medium High Contrast"; S.render.film_transparent = False

def mat(name, col, rough, coat=0., spec=.5):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    for k, v in (("Base Color", (*col, 1)), ("Roughness", rough), ("Coat Weight", coat), ("Coat Roughness", .06), ("Specular IOR Level", spec)): b.inputs[k].default_value = v
    return m
bg = (.018, .020, .026) if dark else (.80, .815, .84)
M = dict(plastic=mat("plastic", (.022, .023, .027), .38), servo=mat("servo", (.008, .008, .010), .25), red=mat("red", (.62, .010, .012), .14, 1.), green=mat("green", (.004, .30, .125), .22, .5), floor=mat("floor", bg, .55 if dark else .5, 0, .35))
j = K["run"]; pos, quat = D[f"pos{j}"], D[f"quat{j}"]; lo, hi, st = map(int, K["frames"].split(":")); F = list(range(lo, min(hi, len(pos)), st)); O = []
for i, (n, mt) in enumerate(zip(D["names"], D["mats"])):
    n = str(n); me = bpy.data.meshes.new(n); me.from_pydata(D[f"v{i}"].tolist(), [], D[f"f{i}"].tolist()); me.validate(); o = bpy.data.objects.new(n, me); S.collection.objects.link(o); o.rotation_mode = "QUATERNION"
    me.materials.append(M["red" if mt == "red" else "green" if mt == "green" else "servo" if "sts3215" in n else "plastic"]); bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.shade_auto_smooth(angle=math.radians(30)); o.select_set(False); O.append(o)
T = float(D["table"])
# seamless backdrop: a floor that curves up behind the arm
n = 24; R = .9; prof = [(-6, 0.)] + [(1.5 + R * math.sin(t), R * (1 - math.cos(t))) for t in np.linspace(0, math.pi / 2, n)] + [(1.5 + R, 7.)]
V = [(x, y, z + T) for y, z in prof for x in (-9, 9)]; me = bpy.data.meshes.new("cyc"); me.from_pydata(V, [], [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(prof) - 1)]); [setattr(p, "use_smooth", True) for p in me.polygons]; cyc = bpy.data.objects.new("cyc", me); me.materials.append(M["floor"]); S.collection.objects.link(cyc)
t = float(K["kelvin"]) / 100
rgb = np.clip([255 if t <= 66 else 329.7 * (t - 60) ** -.1332, 99.47 * math.log(t) - 161.12 if t <= 66 else 288.12 * (t - 60) ** -.0755, 255 if t >= 66 else 0 if t <= 19 else 138.52 * math.log(t - 10) - 305.04], 0, 255) / 255; rgb = (rgb ** 2.2) if K["kelvin"] != "6500" else np.ones(3); rgb = rgb / (rgb @ [.2126, .7152, .0722]); L = float(K["light"])
w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; B = w.node_tree.nodes["Background"]; B.inputs[0].default_value = (*(np.array([.04, .05, .07] if dark else [.75, .80, .88]) * rgb), 1); B.inputs[1].default_value = (.6 if dark else .30) * L
tgt = Vector((.17, -.10, .06))
def area(loc, size, power, col=(1, 1, 1), sy=None):
    d = bpy.data.lights.new("a", "AREA"); d.energy = power * L; d.color = [c * r for c, r in zip(col, rgb)]; d.shape = "RECTANGLE"; d.size = size; d.size_y = sy or size; o = bpy.data.objects.new("a", d); S.collection.objects.link(o); o.location = loc; o.rotation_euler = (tgt - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); o.visible_camera = False
area((-.45, -.75, 1.15), .35, 24, (1, .96, .90)); area((1.1, -.6, .8), 1.0, 7, (.80, .89, 1.)); area((.1, .95, .9), .5, 20, (1, .97, .92), 1.4)
c = bpy.data.cameras.new("c"); cam = bpy.data.objects.new("c", c); S.collection.objects.link(cam); S.camera = cam; c.sensor_width = 36; c.sensor_fit = "HORIZONTAL" if W >= H else "VERTICAL"
loc, look, lens = dict(three=((.70, -.84, .56), (.165, -.080, .070), 62), wide=((.70, -.84, .56), (.150, -.085, .085), 50), low=((.60, -.80, .17), (.155, -.07, .095), 60), side=((.35, -.98, .34), (.155, -.07, .085), 58), front=((.86, -.36, .36), (.15, -.09, .085), 58), top=((.32, -.30, 1.05), (.19, -.09, 0.), 55))[K["shot"]]
cam.location = loc; cam.rotation_euler = (Vector(look) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); c.lens = lens; c.dof.use_dof = K["shot"] != "top"; c.dof.focus_distance = (Vector((.24, -.09, .03)) - Vector(loc)).length; c.dof.aperture_fstop = 7
S.render.image_settings.file_format = "JPEG"; S.render.image_settings.quality = 95
for k, f in enumerate(F):
    p = f"{OUT}/{k:04d}.jpg"
    if os.path.exists(p): continue
    for i, o in enumerate(O): o.location = pos[f, i]; o.rotation_quaternion = Quaternion(quat[f, i])
    S.render.filepath = p; bpy.ops.render.render(write_still=True)
