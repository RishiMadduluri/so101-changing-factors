"""Path-traced beauty render. blender -b -P blender/render.py -- <motion.npz> <out_prefix> <shot> <start> <end> <step> [samples] [percent]"""
import sys, math
import bpy, numpy as np
from mathutils import Matrix, Quaternion, Vector
a = sys.argv[sys.argv.index("--") + 1:]; D = np.load(a[0]); out, shot = a[1], a[2]; lo, hi, step = map(int, a[3:6]); spp = int(a[6]) if len(a) > 6 else 96; pct = int(a[7]) if len(a) > 7 else 100
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; S.render.engine = "CYCLES"; C = S.cycles; C.samples = spp; C.use_denoising = True; C.adaptive_threshold = .02; C.max_bounces = 8; C.caustics_reflective = C.caustics_refractive = False
pr = bpy.context.preferences.addons["cycles"].preferences
for t in ("OPTIX", "CUDA", "METAL"):
    try: pr.compute_device_type = t; pr.get_devices(); on = [x for x in pr.devices if x.type == t]
    except TypeError: continue
    if on:
        for x in pr.devices: x.use = x.type == t
        C.device = "GPU"; print("GPU", t); break
S.render.resolution_x, S.render.resolution_y, S.render.resolution_percentage = 1920, 1080, pct; S.render.fps = 30; S.view_settings.view_transform = "AgX"; S.view_settings.look = "AgX - Medium High Contrast"; S.render.use_motion_blur = True; S.render.motion_blur_shutter = .4

def mat(name, col, rough, metal=0., coat=0., bump=None, spec=.5):
    m = bpy.data.materials.new(name); m.use_nodes = True; n, l = m.node_tree.nodes, m.node_tree.links; b = n["Principled BSDF"]; b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal; b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = .05; b.inputs["Specular IOR Level"].default_value = spec
    if bump == "layers":                                                             # faint 3D-print layer lines
        tc, w, bp = n.new("ShaderNodeTexCoord"), n.new("ShaderNodeTexWave"), n.new("ShaderNodeBump"); w.bands_direction = "Z"; w.inputs["Scale"].default_value = 800; w.inputs["Distortion"].default_value = .3; bp.inputs["Strength"].default_value = .07; bp.inputs["Distance"].default_value = .0002; l.new(tc.outputs["Object"], w.inputs["Vector"]); l.new(w.outputs["Fac"], bp.inputs["Height"]); l.new(bp.outputs["Normal"], b.inputs["Normal"])
    if bump == "wood":
        tc, mp, no, rp, bp = (n.new("ShaderNode" + x) for x in ("TexCoord", "Mapping", "TexNoise", "ValToRGB", "Bump")); mp.inputs["Scale"].default_value = (3, 170, 1); no.inputs["Scale"].default_value = 3.; no.inputs["Detail"].default_value = 9; no.inputs["Roughness"].default_value = .62; rp.color_ramp.elements[0].position, rp.color_ramp.elements[1].position = .36, .68; rp.color_ramp.elements[0].color = (.0035, .003, .0028, 1); rp.color_ramp.elements[1].color = (.030, .026, .023, 1); bp.inputs["Strength"].default_value = .35; bp.inputs["Distance"].default_value = .0006
        l.new(tc.outputs["Object"], mp.inputs["Vector"]); l.new(mp.outputs["Vector"], no.inputs["Vector"]); l.new(no.outputs["Fac"], rp.inputs["Fac"]); l.new(rp.outputs["Color"], b.inputs["Base Color"]); l.new(no.outputs["Fac"], bp.inputs["Height"]); l.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m
M = dict(plastic=mat("plastic", (.018, .018, .020), .42, bump="layers"), servo=mat("servo", (.010, .010, .011), .28), red=mat("red", (.60, .008, .010), .12, coat=1.), green=mat("green", (.004, .27, .115), .22, coat=.4), wood=mat("wood", (.02, .02, .02), .33, bump="wood", spec=.55), side=mat("side", (.16, .165, .18), .4))
objs = []
for i, (nm, mt) in enumerate(zip(D["names"], D["mats"])):
    me = bpy.data.meshes.new(str(nm)); me.from_pydata(D[f"v{i}"].tolist(), [], D[f"f{i}"].tolist()); me.validate(); o = bpy.data.objects.new(str(nm), me); S.collection.objects.link(o); o.rotation_mode = "QUATERNION"
    me.materials.append(M["red" if mt == "red" else "green" if mt == "green" else "servo" if "sts3215" in str(nm) else "plastic"]); bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.shade_auto_smooth(angle=math.radians(32 if mt != "green" else 25)); o.select_set(False)
    if mt == "green" or "sts" not in str(nm): b = o.modifiers.new("b", "BEVEL"); b.width = .0004; b.segments = 2; b.limit_method = "ANGLE"; b.angle_limit = math.radians(50); b.harden_normals = False
    objs.append(o)
n = len(D["pos"]); frames = range(max(lo - 1, 0), min(hi + 2, n))
for t in frames:
    for i, o in enumerate(objs):
        o.location = D["pos"][t, i]; q = Quaternion(D["quat"][t, i]); 
        if t > frames[0] and q.dot(o.rotation_quaternion) < 0: q.negate()
        o.rotation_quaternion = q; o.keyframe_insert("location", frame=t); o.keyframe_insert("rotation_quaternion", frame=t)
tb = float(D["table"]); c, e, inn = (Vector((*D[k], 0)) for k in ("corner", "edge", "inward")); ang = math.atan2(e.y, e.x)
def box(name, size, centre, z, m, bev=.0015): bpy.ops.mesh.primitive_cube_add(size=1, location=(centre.x, centre.y, z), rotation=(0, 0, ang)); o = bpy.context.object; o.name = name; o.scale = size; bpy.ops.object.transform_apply(location=False, rotation=False, scale=True); b = o.modifiers.new("b", "BEVEL"); b.width = bev; b.segments = 3; o.data.materials.append(m); return o
box("table", (1.5, .9, .034), c + e * .75 + inn * .45, tb - .017, M["wood"], .0012)
bpy.ops.mesh.primitive_plane_add(size=300, location=(0, 0, tb - .72)); fl = bpy.context.object; fl.data.materials.append(mat("floor", (.012, .012, .014), .6))
W = bpy.data.worlds.new("w"); S.world = W; W.use_nodes = True; W.node_tree.nodes["Background"].inputs[0].default_value = (.012, .014, .019, 1); W.node_tree.nodes["Background"].inputs[1].default_value = 1.
def area(loc, look, size, power, col, sy=None): d = bpy.data.lights.new("a", "AREA"); d.energy = power; d.color = col; d.shape = "RECTANGLE"; d.size = size; d.size_y = sy or size; o = bpy.data.objects.new("a", d); S.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(look) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); o.visible_camera = False
tgt = (.17, -.09, .08)
area((.75, .55, .95), tgt, .55, 17, (1, .90, .78)); area((-.45, -.75, .75), tgt, .9, 15, (.62, .76, 1.), .35); area((-.55, .55, .55), tgt, .3, 34, (1, .74, .48), 1.1); area((.1, .75, .35), (.05, 0, .15), .25, 16, (.55, .72, 1.), .9); area((.3, -.1, 1.5), tgt, 1.3, 9, (1, 1, 1))
cd = bpy.data.cameras.new("c"); cam = bpy.data.objects.new("c", cd); S.collection.objects.link(cam); S.camera = cam; cd.sensor_width = 36
def aim(f, loc, look, lens, focus=None, fs=4.): cam.location = loc; cam.rotation_mode = "QUATERNION"; cam.rotation_quaternion = (Vector(look) - Vector(loc)).to_track_quat("-Z", "Y"); cd.lens = lens; cd.dof.use_dof = True; cd.dof.aperture_fstop = fs; cd.dof.focus_distance = (Vector(focus or look) - Vector(loc)).length; [cam.keyframe_insert(k, frame=f) for k in ("location", "rotation_quaternion")]; cd.keyframe_insert("lens", frame=f); cd.dof.keyframe_insert("focus_distance", frame=f)
brick = [i for i, x in enumerate(D["mats"]) if x == "green"][0]
for t in frames:
    u = t / max(n - 1, 1); b = D["pos"][t, brick]
    if shot == "orbit": th = math.radians(-72 + 48 * u); r = .86 - .08 * math.sin(math.pi * u); aim(t, (.13 + r * math.cos(th), -.09 + r * math.sin(th), .27 + .05 * math.sin(math.pi * u)), (.14, -.095, .092), 44, fs=5.6)
    elif shot == "macro": th = math.radians(-38 + 22 * u); s0 = Vector((.235, -.09, .05)); foc = Vector(b.tolist()); L = s0.lerp(foc, .55); aim(t, L + Vector((.40 * math.cos(th), .40 * math.sin(th), .13)), L, 50, foc, 2.8)
    else:                                                                            # "front": exactly the calibrated real camera
        rv = Vector(D["camrv"].tolist()); R = Matrix.Rotation(rv.length, 3, rv.normalized()).transposed() @ Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1))); cam.matrix_world = Matrix.Translation(Vector(D["cam"].tolist())) @ R.to_4x4(); cd.sensor_fit = "VERTICAL"; cd.angle_y = math.radians(float(D["fovy"])); cd.dof.use_dof = False; S.render.resolution_x, S.render.resolution_y = 1440, 1080
S.frame_start, S.frame_end, S.frame_step = lo, min(hi, n - 1), step; S.render.image_settings.file_format = "PNG"; S.render.filepath = out + "_"; S.render.use_overwrite = False; S.render.use_placeholder = False
bpy.ops.render.render(animation=True)
