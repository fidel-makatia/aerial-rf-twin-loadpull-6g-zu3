# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""
Stage 6A (`aerial-rf-twin-loadpull-6g-zu3`) — Photorealistic 60.0-Second
(1,440-Frame @ 24 fps) Native 1920x1080 Blender 5.2 Cycles OptiX 3D Showcase Film:
`Aerial-RF-Twin`: Scan-Impedance Load-Pull Differentiable Phased-Array RF Digital Twin
& `< 22 us` Self-Healing Zynq UltraScale+ FPGA Dual-Wave Cardiff-DVR24 Linearizer.

Strictly NVIDIA GeForce RTX 4070 `OPTIX` GPU-only (`CPU` disabled, `memory_cache_limit = 512`):
  - Act I   (0-10s) : Macro CAD reveal of the solved Ansys HFSS 2025 R2 8-Port `7.81 GHz`
                      Rogers `RO4350B` Phased Array (`17.0 mm` pitch, gold stitching vias).
  - Act II  (10-20s): Electronic beam steering (`0 -> +55 deg`) across the FR3 sector &
                      `torch.autograd` load-pull-aware precoder optimization.
  - Act III (20-30s): Radome ice accumulation (`VSWR = 2.96`) & reflected active-impedance
                      standing waves (`b_refl = S * a_fwd`) stressing conventional 50-Ohm DPD.
  - Act IV  (30-40s): Macro inside the 8-Channel CNC Billet GaN PA & 20-dB Bidirectional
                      Coupler Tray sensing `Gamma_act` (`-61.7%` PA DC power saved!).
  - Act V   (40-50s): Live Real Digital `AUP-ZU3` (`XCZU3EG @ 187.5 MHz`) FPGA macro &
                      `< 22 us` Dual-Wave Cardiff-DVR24 self-healing transition.
  - Act VI  (50-60s): Crane pull-back connecting the Self-Healing 8-Port Phased-Array O-RU,
                      Optical Fronthaul, & NVIDIA `Sionna` / `Aerial` (`cuPHY`) GPU Server Rack.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import bpy
import mathutils

BLENDER_WORLD_DIR = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\5.2\datafiles\studiolights\world")


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=1440)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--single", type=int, default=0)
    return ap.parse_args(argv)


def configure_optix_gpu_only(samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    prefs = bpy.context.preferences
    prefs.system.memory_cache_limit = 512
    cprefs = prefs.addons["cycles"].preferences
    cprefs.compute_device_type = "OPTIX"
    cprefs.get_devices()

    gpu_ok = False
    for dev in cprefs.devices:
        if dev.type == "OPTIX" and ("NVIDIA" in dev.name.upper() or "RTX" in dev.name.upper()):
            dev.use = True
            gpu_ok = True
            print(f"[Cycles-OptiX-60s] ENABLED GPU ONLY: {dev.name}", flush=True)
        else:
            dev.use = False
    if not gpu_ok:
        raise RuntimeError("NVIDIA OptiX GPU not detected — refusing CPU fallback.")

    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.04
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 3
    scene.cycles.transparent_max_bounces = 2
    scene.cycles.use_auto_tile = False

    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    scene.render.use_persistent_data = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.05


def make_mat(
    name: str,
    color: tuple[float, float, float, float],
    *,
    roughness: float = 0.30,
    metallic: float = 0.0,
    coat: float = 0.0,
    transmission: float = 0.0,
    emission: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if transmission > 0.0 and "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    if coat > 0.0 and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = emission
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def setup_hdri_world() -> None:
    world = bpy.data.worlds.new("RFTwinFilmWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    lp = nt.nodes.new("ShaderNodeLightPath")

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (0.014, 0.020, 0.032, 1.0)
    bg_cam.inputs["Strength"].default_value = 0.90

    bg_refl = nt.nodes.new("ShaderNodeBackground")
    bg_refl.inputs["Strength"].default_value = 1.45

    exr = BLENDER_WORLD_DIR / "studio.exr"
    if exr.exists():
        et = nt.nodes.new("ShaderNodeTexEnvironment")
        et.image = bpy.data.images.load(str(exr))
        nt.links.new(et.outputs["Color"], bg_refl.inputs["Color"])

    nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bg_refl.outputs["Background"], mix_sh.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    for nm, loc, en, sz, col in [
        ("KeyL", (-3.0, -3.5, 2.8), 340.0, 2.8, (1.0, 0.97, 0.92)),
        ("KeyR", ( 3.2, -3.2, 2.5), 320.0, 2.6, (0.88, 0.95, 1.0)),
        ("RimT", ( 0.0,  2.2, 3.5), 360.0, 3.0, (0.82, 0.93, 1.0)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=loc)
        lt = bpy.context.active_object
        lt.name = nm
        lt.data.energy = en
        lt.data.size = sz
        lt.data.color = col
        dv = mathutils.Vector((0.0, 0.2, 0.7)) - mathutils.Vector(loc)
        lt.rotation_euler = dv.to_track_quat("-Z", "Y").to_euler()


def add_box(name, loc, dims, mat, *, parent=None, bevel=0.003):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = dims
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    if bevel > 0.0:
        b = o.modifiers.new(name="Bevel", type="BEVEL")
        b.width = bevel
        b.segments = 2
        b.limit_method = "ANGLE"
    if parent is not None:
        o.parent = parent
    return o


def add_cyl(name, loc, r, d, mat, *, rot=(0.0, 0.0, 0.0), parent=None, verts=28):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=d, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    for p in o.data.polygons:
        p.use_smooth = True
    if parent is not None:
        o.parent = parent
    return o


def instance_obj(proto, name, loc, *, parent=None):
    inst = bpy.data.objects.new(name, proto.data)
    inst.location = loc
    inst.rotation_euler = proto.rotation_euler.copy()
    bpy.context.collection.objects.link(inst)
    if parent is not None:
        inst.parent = parent
    return inst


def smoothstep(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return x * x * (3.0 - 2.0 * x)


def build_animated_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 1440
    setup_hdri_world()

    m_bench   = make_mat("Bench", (0.018, 0.022, 0.030, 1.0), roughness=0.24, metallic=0.85)
    m_diecast = make_mat("DieCast", (0.24, 0.27, 0.31, 1.0), roughness=0.34, metallic=0.88)
    m_cnc     = make_mat("CNCAlu", (0.70, 0.74, 0.78, 1.0), roughness=0.19, metallic=0.96)
    m_steel   = make_mat("Steel", (0.82, 0.84, 0.87, 1.0), roughness=0.16, metallic=0.98)
    m_copper  = make_mat("Copper", (0.90, 0.46, 0.19, 1.0), roughness=0.18, metallic=0.98)
    m_gold    = make_mat("Gold", (0.99, 0.77, 0.19, 1.0), roughness=0.13, metallic=0.99)
    m_rogers  = make_mat("RO4350B", (0.84, 0.82, 0.75, 1.0), roughness=0.32)
    m_pcb_zu3 = make_mat("ZU3PCB", (0.015, 0.095, 0.22, 1.0), roughness=0.24, coat=0.40)
    m_ihs     = make_mat("IHS", (0.68, 0.71, 0.75, 1.0), roughness=0.18, metallic=0.96)
    m_epoxy   = make_mat("Epoxy", (0.035, 0.038, 0.043, 1.0), roughness=0.36)
    m_alumina = make_mat("Alumina", (0.90, 0.89, 0.86, 1.0), roughness=0.24)
    m_mlcc    = make_mat("MLCC", (0.50, 0.32, 0.16, 1.0), roughness=0.32)
    m_ice     = make_mat("IceRadome", (0.80, 0.91, 0.99, 1.0), roughness=0.14, transmission=0.82, coat=0.35)
    m_rack    = make_mat("AerialRack", (0.06, 0.08, 0.11, 1.0), roughness=0.28, metallic=0.78)
    m_nv_grn  = make_mat("NVGreen", (0.46, 0.73, 0.0, 1.0), roughness=0.20, emission=(0.46, 0.73, 0.0, 1.0), emission_strength=4.5)

    # Dynamic animated materials (Wavefront rings, Coupler reflected wave, Self-Healing FPGA status LEDs)
    m_beam = make_mat("SteeredBeam", (0.10, 0.88, 0.56, 1.0), roughness=0.10, transmission=0.88, emission=(0.10, 0.88, 0.56, 1.0), emission_strength=1.15)
    m_refl = make_mat("ReflectedVSWRWave", (1.0, 0.18, 0.14, 1.0), roughness=0.18, emission=(1.0, 0.18, 0.14, 1.0), emission_strength=0.1)
    m_led  = make_mat("DynamicStatusLED", (0.10, 0.95, 0.42, 1.0), roughness=0.15, emission=(0.10, 0.95, 0.42, 1.0), emission_strength=5.0)
    m_fbr  = make_mat("OpticalFronthaul", (0.15, 0.78, 1.0, 1.0), roughness=0.15, emission=(0.15, 0.78, 1.0, 1.0), emission_strength=3.0)

    add_box("OpticalBench", (0.0, 0.4, -0.04), (16.0, 14.0, 0.08), m_bench, bevel=0.0)

    # Optical bench coordinate grid rails
    for gx in range(-5, 6):
        add_box(f"BenchRailX_{gx}", (gx * 0.85, 0.5, 0.002), (0.006, 8.0, 0.003), m_diecast, bevel=0.0)

    p_via  = add_cyl("P_Via",  (0.0, 0.0, -5.0), 0.0042, 0.018, m_gold, rot=(math.radians(90.0), 0.0, 0.0), verts=12)
    p_mlcc = add_box("P_MLCC", (0.2, 0.0, -5.0), (0.012, 0.007, 0.007), m_mlcc, bevel=0.001)

    # Root of the 4-layer Self-Healing 8-Port Phased-Array Radio Unit
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, 0.30, 0.82), rotation=(math.radians(10.0), 0.0, 0.0))
    root = bpy.context.active_object
    root.name = "RFTwin_Animated_Root"

    layers = {
        "chassis": ( 0.56,  0.42),
        "fpga":    ( 0.18,  0.14),
        "rf_pa":   (-0.20, -0.14),
        "array":   (-0.58, -0.42),
    }

    for px in (-0.62, 0.62):
        add_cyl(f"BenchPillar_{px}", (px, 0.56, -0.22), 0.046, 1.18, m_diecast, parent=root)
        add_cyl(f"BenchFoot_{px}",   (px, 0.56, -0.79), 0.12,  0.025, m_cnc, parent=root)

    # Layer 4: Finned Die-Cast Chassis
    yc, zc = layers["chassis"]
    add_box("Chassis", (0.0, yc, zc), (1.88, 0.11, 0.58), m_diecast, parent=root, bevel=0.016)
    add_box("Flange",  (0.0, yc - 0.058, zc), (1.84, 0.016, 0.54), m_cnc, parent=root, bevel=0.005)
    for fi in range(-22, 23):
        add_box(f"Fin_{fi}", (fi * 0.039, yc + 0.11, zc), (0.011, 0.11, 0.54), m_cnc if fi % 2 == 0 else m_diecast, parent=root, bevel=0.002)

    # Layer 3: Real Digital AUP-ZU3 (`XCZU3EG @ 187.5 MHz`) FPGA Board
    yf, zf = layers["fpga"]
    add_box("ZU3_Frame", (0.0, yf + 0.012, zf), (1.76, 0.014, 0.50), m_cnc, parent=root, bevel=0.004)
    add_box("ZU3_PCB",   (0.0, yf, zf), (1.72, 0.016, 0.46), m_pcb_zu3, parent=root, bevel=0.003)
    add_box("ZU3_IHS",   (0.0, yf - 0.018, zf), (0.19, 0.012, 0.19), m_ihs, parent=root, bevel=0.003)
    add_box("CuBase",    (0.0, yf - 0.026, zf + 0.05), (0.20, 0.006, 0.09), m_copper, parent=root, bevel=0.001)
    for cfi in range(-9, 10):
        add_box(f"CuFin_{cfi}", (cfi * 0.010, yf - 0.042, zf + 0.05), (0.003, 0.028, 0.086), m_copper, parent=root, bevel=0.0005)
    for di, (dx, dz_o) in enumerate([(-0.24, 0.08), (-0.24, -0.07), (0.24, 0.08), (0.24, -0.07)]):
        add_box(f"DRAM_{di}", (dx, yf - 0.014, zf + dz_o), (0.09, 0.010, 0.11), m_epoxy, parent=root, bevel=0.0015)
    for ci_ic, cx in enumerate([-0.68, -0.51, -0.37, 0.37, 0.51, 0.68]):
        add_box(f"TOR_IC_{ci_ic}", (cx, yf - 0.014, zf + 0.02), (0.085, 0.010, 0.085), m_epoxy, parent=root, bevel=0.0015)
        add_box(f"Choke_{ci_ic}",  (cx, yf - 0.020, zf - 0.12), (0.052, 0.024, 0.048), m_diecast, parent=root, bevel=0.002)
    for li in range(6):
        add_box(f"ZU3_LED_{li}", (-0.78 + li * 0.034, yf - 0.013, zf + 0.18), (0.018, 0.010, 0.018), m_led, parent=root, bevel=0.001)

    rng = random.Random(2026)
    for ci in range(96):
        cx = rng.uniform(-0.80, 0.80)
        cz = zf + rng.uniform(-0.18, 0.18)
        if abs(cx) > 0.16 or abs(cz - zf) > 0.13:
            instance_obj(p_mlcc, f"Cap_{ci}", (cx, yf - 0.010, cz), parent=root)

    # Layer 2: 8-Channel CNC Billet GaN PA & 20-dB Bidirectional Load-Pull Coupler Tray
    yr, zr = layers["rf_pa"]
    add_box("RF_Billet", (0.0, yr, zr), (1.76, 0.028, 0.48), m_cnc, parent=root, bevel=0.005)
    add_box("RF_Sub",    (0.0, yr - 0.017, zr), (1.70, 0.008, 0.42), m_rogers, parent=root, bevel=0.002)

    elem_xs = [(m - 3.5) * 0.205 for m in range(8)]
    refl_rings = []
    for m, ex in enumerate(elem_xs):
        add_box(f"CavL_{m}", (ex - 0.088, yr - 0.028, zr), (0.012, 0.020, 0.35), m_cnc, parent=root, bevel=0.0015)
        add_box(f"CavR_{m}", (ex + 0.088, yr - 0.028, zr), (0.012, 0.020, 0.35), m_cnc, parent=root, bevel=0.0015)
        add_box(f"GaN_Flange_{m}", (ex, yr - 0.024, zr - 0.045), (0.115, 0.008, 0.062), m_copper, parent=root, bevel=0.0015)
        add_box(f"GaN_Lid_{m}",    (ex, yr - 0.032, zr - 0.045), (0.074, 0.010, 0.054), m_alumina, parent=root, bevel=0.002)
        add_box(f"MainLine_{m}",   (ex, yr - 0.022, zr + 0.065), (0.016, 0.0025, 0.13), m_gold, parent=root, bevel=0.0003)
        add_box(f"FwdArm_{m}",     (ex - 0.022, yr - 0.022, zr + 0.065), (0.006, 0.0025, 0.095), m_gold, parent=root, bevel=0.0003)
        add_box(f"ReflArm_{m}",    (ex + 0.022, yr - 0.022, zr + 0.065), (0.006, 0.0025, 0.095), m_gold, parent=root, bevel=0.0003)
        add_cyl(f"SMP_{m}",        (ex, yr - 0.054, zr + 0.11), 0.014, 0.064, m_gold, rot=(math.radians(90.0), 0.0, 0.0), parent=root)
        # Animated reflected load-pull wave indicator pulse on directional coupler
        rw = add_box(f"ReflWave_{m}", (ex + 0.022, yr - 0.026, zr + 0.065), (0.012, 0.006, 0.088), m_refl, parent=root, bevel=0.001)
        refl_rings.append(rw)

    # Layer 1: 8-Element `7.81 GHz` Rogers RO4350B Phased Array + Animated Ice-Glazed Radome Hood
    ya, za = layers["array"]
    add_box("Arr_Frame",   (0.0, ya + 0.012, za), (1.76, 0.014, 0.48), m_cnc, parent=root, bevel=0.005)
    add_box("Arr_RO4350B", (0.0, ya, za), (1.70, 0.016, 0.42), m_rogers, parent=root, bevel=0.0025)
    vid = 0
    for vx in [round(-0.80 + i * 0.050, 4) for i in range(33)]:
        for vz in (za - 0.195, za + 0.195):
            instance_obj(p_via, f"Via_{vid}", (vx, ya, vz), parent=root)
            vid += 1
    for m, ex in enumerate(elem_xs):
        add_box(f"Patch_{m}", (ex, ya - 0.010, za + 0.01), (0.135, 0.004, 0.165), m_copper, parent=root, bevel=0.001)
        add_cyl(f"Feed_{m}",  (ex + 0.036, ya - 0.012, za + 0.01), 0.009, 0.008, m_gold, rot=(math.radians(90.0), 0.0, 0.0), parent=root)

    ice_hood = add_box("AnimatedIceRadome", (1.60, ya - 0.048, za), (1.68, 0.016, 0.43), m_ice, parent=root, bevel=0.008)

    # 3D Steered Electromagnetic Phased-Array Wavefront Rings (Non-occluding concentric RF phase fronts!)
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, ya - 0.03, za + 0.01))
    beam_piv = bpy.context.active_object
    beam_piv.name = "BeamSteeringPivot"
    beam_piv.parent = root

    for wi in range(6):
        dist = 0.22 + wi * 0.24
        rad_maj = 0.10 + wi * 0.068
        bpy.ops.mesh.primitive_torus_add(
            major_radius=rad_maj,
            minor_radius=0.0065,
            major_segments=48,
            minor_segments=14,
            location=(0.0, -dist, 0.0),
            rotation=(math.radians(90.0), 0.0, 0.0),
        )
        wf = bpy.context.active_object
        wf.name = f"WavefrontRing_{wi}"
        wf.scale = (1.35, 1.0, 0.55)
        wf.data.materials.append(m_beam)
        for p in wf.data.polygons:
            p.use_smooth = True
        wf.parent = beam_piv
    add_cyl("BeamAxisRay", (0.0, -0.82, 0.0), 0.005, 1.55, m_beam, rot=(math.radians(90.0), 0.0, 0.0), parent=beam_piv, verts=16)

    # Right-Side Detailed 42U NVIDIA Sionna + Aerial (`cuPHY`) GPU Server Rack + Optical Fronthaul Link
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(2.42, 0.75, 0.0), rotation=(0.0, 0.0, math.radians(-16.0)))
    rack = bpy.context.active_object
    rack.name = "NVIDIA_Aerial_GPU_Rack"
    add_box("RackFrame", (0.0, 0.0, 0.84), (0.90, 0.94, 1.68), m_rack, parent=rack, bevel=0.012)
    add_box("RackCavity", (0.0, -0.44, 0.84), (0.80, 0.06, 1.56), m_bench, parent=rack, bevel=0.004)
    for post_x in (-0.42, 0.42):
        add_box(f"RackPost_{post_x}", (post_x, -0.46, 0.84), (0.045, 0.04, 1.64), m_diecast, parent=rack, bevel=0.004)
    for srv_i in range(5):
        sz_y = 0.24 + srv_i * 0.28
        add_box(f"HGX_Chassis_{srv_i}", (0.0, -0.43, sz_y), (0.76, 0.12, 0.21), m_diecast, parent=rack, bevel=0.005)
        add_box(f"HGX_Face_{srv_i}",    (0.0, -0.485, sz_y), (0.74, 0.016, 0.19), m_epoxy, parent=rack, bevel=0.003)
        for bay in range(-4, 5):
            add_box(f"NVMeBay_{srv_i}_{bay}", (bay * 0.074, -0.495, sz_y - 0.02), (0.058, 0.008, 0.11), m_diecast, parent=rack, bevel=0.0015)
        for hx in (-0.36, 0.36):
            add_box(f"RackEar_{srv_i}_{hx}", (hx, -0.50, sz_y), (0.022, 0.030, 0.18), m_cnc, parent=rack, bevel=0.002)
        add_box(f"NV_LEDStrip_{srv_i}", (0.0, -0.496, sz_y + 0.068), (0.68, 0.008, 0.014), m_nv_grn, parent=rack, bevel=0.001)
    add_cyl("OpticalLink", (1.22, 0.58, 0.36), 0.012, 2.35, m_fbr, rot=(0.0, math.radians(82.0), math.radians(10.0)))

    # Animated Camera + Target + Shader/Geometry Keyframes across 1,440 Frames (60.0s @ 24 fps)
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, -0.1, 0.55))
    aim = bpy.context.active_object
    aim.name = "CamTarget"

    bpy.ops.object.camera_add(location=(-0.3, -2.6, 0.85))
    cam = bpy.context.active_object
    cam.name = "ShowcaseCam"
    scene.camera = cam
    cam.data.lens = 40.0
    trk = cam.constraints.new(type="TRACK_TO")
    trk.target = aim
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"

    bsdf_beam = m_beam.node_tree.nodes.get("Principled BSDF")
    bsdf_refl = m_refl.node_tree.nodes.get("Principled BSDF")
    bsdf_led  = m_led.node_tree.nodes.get("Principled BSDF")

    # Keyframe every 12 frames (0.5s) for smooth fluid 60-second cinematography
    for fr in range(1, 1441, 12):
        if fr > 1440:
            fr = 1440

        # Act I (1..240): Macro sweep across the 8-port 7.81 GHz RO4350B Phased Array
        if fr <= 240:
            u = smoothstep((fr - 1) / 239.0)
            cam.location = (-0.95 + 1.85 * u, -2.15 - 0.35 * u, 0.52 + 0.14 * u)
            aim.location = (-0.45 + 0.90 * u, -0.25, 0.42)
            steer_deg = 0.0
            ice_x = 1.85  # retracted off-side
            beam_col, beam_em = (0.10, 0.90, 0.56, 1.0), 1.05
            refl_em = 0.05
            led_col = (0.10, 0.95, 0.42, 1.0)
        # Act II (241..480): Electronic beam steering 0 -> +55 deg across FR3 sector
        elif fr <= 480:
            u = smoothstep((fr - 241) / 239.0)
            cam.location = (0.90 - 1.55 * u, -3.35 - 0.35 * u, 0.95 + 0.22 * u)
            aim.location = (-0.15, -0.35, 0.55)
            steer_deg = 55.0 * math.sin(u * math.pi * 0.5)
            ice_x = 1.85
            beam_col, beam_em = (0.12, 0.84, 0.98, 1.0), 1.35
            refl_em = 0.25 + 1.2 * u
            led_col = (0.10, 0.95, 0.42, 1.0)
        # Act III (481..720): Radome Ice slides over array (VSWR 2.96!) -> Crimson load-pull reflection & static-DPD collapse!
        elif fr <= 720:
            u = smoothstep((fr - 481) / 239.0)
            cam.location = (-0.65 + 0.45 * u, -2.85 + 0.35 * u, 0.82 + 0.10 * u)
            aim.location = (0.05, -0.15, 0.56)
            steer_deg = 55.0
            ice_x = 1.85 * (1.0 - u)  # slides smoothly over all 8 patches!
            beam_col, beam_em = (1.0, 0.18, 0.12, 1.0), 1.55
            refl_em = 7.5
            led_col = (1.0, 0.32, 0.08, 1.0)
        # Act IV (721..960): Macro dive into 8-Channel GaN PA & 20-dB Bidirectional Couplers sensing `Gamma_act`
        elif fr <= 960:
            u = smoothstep((fr - 721) / 239.0)
            cam.location = (-0.75 + 1.50 * u, -1.78, 0.82)
            aim.location = (-0.45 + 0.90 * u, 0.08, 0.68)
            steer_deg = 55.0
            ice_x = 0.0
            # Mid-Act IV: Dual-Wave Self-Healing engages!
            heal_u = smoothstep((fr - 820) / 90.0)
            beam_col = (
                1.0 * (1.0 - heal_u) + 0.12 * heal_u,
                0.24 * (1.0 - heal_u) + 0.95 * heal_u,
                0.16 * (1.0 - heal_u) + 0.52 * heal_u,
                1.0,
            )
            beam_em = 1.40
            refl_em = 7.5 * (1.0 - 0.65 * heal_u)
            led_col = (
                1.0 * (1.0 - heal_u) + 0.08 * heal_u,
                0.32 * (1.0 - heal_u) + 0.96 * heal_u,
                0.08 * (1.0 - heal_u) + 0.42 * heal_u,
                1.0,
            )
        # Act V (961..1200): Macro close-up of Live Real Digital AUP-ZU3 (`XCZU3EG @ 187.5 MHz`) FPGA Board
        elif fr <= 1200:
            u = smoothstep((fr - 961) / 239.0)
            cam.location = (0.55 - 1.10 * u, -1.62 - 0.18 * u, 1.18 - 0.06 * u)
            aim.location = (0.15 - 0.30 * u, 0.45, 0.96)
            steer_deg = 55.0 - 20.0 * math.sin(u * math.pi)
            ice_x = 0.0
            beam_col, beam_em = (0.10, 0.96, 0.52, 1.0), 3.0
            refl_em = 2.0
            led_col = (0.08, 0.96, 0.42, 1.0)
        # Act VI (1201..1440): Grand crane pull-back uniting Self-Healing 8-Port Phased Array + NVIDIA Aerial GPU Rack
        else:
            u = smoothstep((fr - 1201) / 239.0)
            cam.location = (-0.55 + 1.45 * u, -2.60 - 2.35 * u, 1.12 + 0.65 * u)
            aim.location = (0.0 + 0.95 * u, 0.25 + 0.25 * u, 0.78)
            steer_deg = 45.0 * math.cos(u * math.pi * 0.6)
            ice_x = 0.35 * u
            beam_col, beam_em = (0.10, 0.92, 0.54, 1.0), 1.25
            refl_em = 1.6
            led_col = (0.08, 0.96, 0.42, 1.0)

        cam.keyframe_insert(data_path="location", frame=fr)
        aim.keyframe_insert(data_path="location", frame=fr)

        beam_piv.rotation_euler = (0.0, 0.0, math.radians(-steer_deg))
        beam_piv.keyframe_insert(data_path="rotation_euler", frame=fr)

        ice_hood.location.x = ice_x
        ice_hood.keyframe_insert(data_path="location", frame=fr)

        bsdf_beam.inputs["Base Color"].default_value = beam_col
        bsdf_beam.inputs["Emission Color"].default_value = beam_col
        bsdf_beam.inputs["Emission Strength"].default_value = beam_em
        bsdf_beam.inputs["Base Color"].keyframe_insert(data_path="default_value", frame=fr)
        bsdf_beam.inputs["Emission Color"].keyframe_insert(data_path="default_value", frame=fr)
        bsdf_beam.inputs["Emission Strength"].keyframe_insert(data_path="default_value", frame=fr)

        bsdf_refl.inputs["Emission Strength"].default_value = refl_em
        bsdf_refl.inputs["Emission Strength"].keyframe_insert(data_path="default_value", frame=fr)

        bsdf_led.inputs["Base Color"].default_value = led_col
        bsdf_led.inputs["Emission Color"].default_value = led_col
        bsdf_led.inputs["Base Color"].keyframe_insert(data_path="default_value", frame=fr)
        bsdf_led.inputs["Emission Color"].keyframe_insert(data_path="default_value", frame=fr)


def main() -> None:
    args = parse_args()
    build_animated_scene()
    configure_optix_gpu_only(args.samples)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene

    if args.single > 0:
        scene.frame_set(args.single)
        scene.render.filepath = str(out_dir / f"diag_frame_{args.single:04d}.png")
        bpy.ops.render.render(write_still=True)
        return

    for fr in range(args.start, args.end + 1):
        out_p = out_dir / f"frame_{fr:04d}.png"
        if out_p.exists():
            continue
        scene.frame_set(fr)
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
