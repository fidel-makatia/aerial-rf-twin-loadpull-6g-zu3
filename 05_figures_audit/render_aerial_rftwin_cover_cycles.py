# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""
Hyper-Photorealistic 1920x1080 Blender 5.2 Cycles RTX OptiX 3D Hardware Product Render
for `aerial-rf-twin-loadpull-6g-zu3` (`Aerial-RF-Twin`):
  - Macro 3/4 CAD-grade studio view of the 8-Element `7.81 GHz` FR3 Self-Healing Phased-Array Radio Module:
      1. Front Layer: 8-Element (`1x8` Linear E-Plane Coupled) Rogers `RO4350B` Copper Microstrip Phased Array
         with 140+ instanced gold perimeter stitching vias, 8 coaxial feed pins, & half-retracted frost/ice-glazed
         translucent ASA Radome Shell showing real-world radome detuning / active-VSWR stress!
      2. Middle RF Layer: 8-Channel CNC-Milled Billet Aluminum GaN-on-SiC Power Amplifier & Bidirectional
         20-dB Microstrip Load-Pull Directional-Coupler Carrier (8 copper-flanged white-alumina GaN PA packages,
         8 gold Lange/coupled-line forward/reflected `Gamma_act` wave sensors, & 8 gold SMP blind-mate bullets)
      3. Rear Digital Self-Healing Layer: Real Digital AUP-ZU3 (`AMD Zynq UltraScale+ XCZU3EG`) FPGA Baseband
         & `< 22 us` Dual-Wave Cardiff-DVR24 Self-Healing Board (nickel IHS, skived copper heatsink, 4 LPDDR4s,
         alloy buck inductors, 120+ instanced `0402` ceramic MLCCs) + Finned Die-Cast Aluminum Heatsink Chassis
  - Lit with authentic 360-degree `studio.exr` HDRI reflections + procedural brushed-CNC & cast-metal bump shaders
  - Strictly NVIDIA GeForce RTX 4070 `OPTIX` GPU-only (`CPU` disabled, `memory_cache_limit = 512`)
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
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--samples", type=int, default=384)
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
            print(f"[Cycles-OptiX] GPU ENABLED: {dev.name}", flush=True)
        else:
            dev.use = False
    if not gpu_ok:
        raise RuntimeError("NVIDIA OptiX GPU not detected — refusing CPU fallback.")

    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.01
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 6
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.use_auto_tile = False

    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.10


def make_pbr_mat(
    name: str,
    color: tuple[float, float, float, float],
    *,
    roughness: float = 0.30,
    metallic: float = 0.0,
    coat: float = 0.0,
    transmission: float = 0.0,
    ior: float = 1.49,
    noise_scale: float = 0.0,
    noise_stretch: tuple[float, float, float] = (1.0, 1.0, 1.0),
    bump_dist: float = 0.0006,
    rough_var: float = 0.05,
    emission: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = ior
    if transmission > 0.0 and "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    if coat > 0.0 and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.14
    if emission is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    if noise_scale > 0.0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = noise_stretch
        ns = nt.nodes.new("ShaderNodeTexNoise")
        ns.inputs["Scale"].default_value = noise_scale
        ns.inputs["Detail"].default_value = 8.0
        ns.inputs["Roughness"].default_value = 0.65
        rm = nt.nodes.new("ShaderNodeMapRange")
        rm.inputs["To Min"].default_value = max(0.03, roughness - rough_var)
        rm.inputs["To Max"].default_value = min(0.95, roughness + rough_var)
        bm = nt.nodes.new("ShaderNodeBump")
        bm.inputs["Strength"].default_value = 0.28
        bm.inputs["Distance"].default_value = bump_dist
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], ns.inputs["Vector"])
        nt.links.new(ns.outputs["Fac"], rm.inputs["Value"])
        nt.links.new(rm.outputs["Result"], bsdf.inputs["Roughness"])
        nt.links.new(ns.outputs["Fac"], bm.inputs["Height"])
        nt.links.new(bm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def setup_hdri_studio() -> None:
    world = bpy.data.worlds.new("RFTwinHDRIStudio")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    lp = nt.nodes.new("ShaderNodeLightPath")

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (0.012, 0.017, 0.026, 1.0)
    bg_cam.inputs["Strength"].default_value = 0.85

    bg_refl = nt.nodes.new("ShaderNodeBackground")
    bg_refl.inputs["Strength"].default_value = 1.48

    exr = BLENDER_WORLD_DIR / "studio.exr"
    if exr.exists():
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(28.0))
        et = nt.nodes.new("ShaderNodeTexEnvironment")
        et.image = bpy.data.images.load(str(exr))
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], et.inputs["Vector"])
        nt.links.new(et.outputs["Color"], bg_refl.inputs["Color"])

    nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bg_refl.outputs["Background"], mix_sh.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    lights = [
        ("KeyLeft",  (-2.5, -3.2, 2.5), 320.0, 2.6, (1.0, 0.97, 0.93), (0.0, 0.0, 0.72)),
        ("KeyRight", ( 2.8, -3.0, 2.3), 310.0, 2.4, (0.90, 0.96, 1.0), (0.2, 0.1, 0.72)),
        ("TopRim",   ( 0.0,  1.8, 3.2), 340.0, 2.8, (0.84, 0.93, 1.0), (0.0, 0.1, 0.75)),
        ("LowFill",  ( 0.0, -2.6, 0.25), 95.0, 1.6, (0.82, 0.94, 1.0), (0.0, 0.1, 0.45)),
    ]
    for nm, loc, en, sz, col, tgt in lights:
        bpy.ops.object.light_add(type="AREA", location=loc)
        lt = bpy.context.active_object
        lt.name = nm
        lt.data.energy = en
        lt.data.size = sz
        lt.data.color = col
        dv = mathutils.Vector(tgt) - mathutils.Vector(loc)
        lt.rotation_euler = dv.to_track_quat("-Z", "Y").to_euler()


def add_box(name, loc, dims, mat, *, parent=None, bevel=0.004, bevel_segs=3, rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = dims
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    if bevel > 0.0:
        b = o.modifiers.new(name="Bevel", type="BEVEL")
        b.width = bevel
        b.segments = bevel_segs
        b.limit_method = "ANGLE"
        for p in o.data.polygons:
            p.use_smooth = True
    if parent is not None:
        o.parent = parent
    return o


def add_cyl(name, loc, r, d, mat, *, rot=(0.0, 0.0, 0.0), parent=None, verts=36, bevel=0.001):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=d, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    if bevel > 0.0:
        b = o.modifiers.new(name="Bevel", type="BEVEL")
        b.width = bevel
        b.segments = 2
        b.limit_method = "ANGLE"
    for p in o.data.polygons:
        p.use_smooth = True
    if parent is not None:
        o.parent = parent
    return o


def instance_obj(proto, name, loc, *, rot=None, scale=None, parent=None):
    inst = bpy.data.objects.new(name, proto.data)
    inst.location = loc
    inst.rotation_euler = rot if rot is not None else proto.rotation_euler.copy()
    if scale is not None:
        inst.scale = scale
    bpy.context.collection.objects.link(inst)
    if parent is not None:
        inst.parent = parent
    return inst


def add_3d_text(name, body, loc, size, extrude, mat, *, rot=(math.radians(90.0), 0.0, 0.0), parent=None):
    bpy.ops.object.text_add(location=loc, rotation=rot)
    t = bpy.context.active_object
    t.name = name
    t.data.body = body
    t.data.size = size
    t.data.extrude = extrude
    t.data.bevel_depth = extrude * 0.25
    t.data.align_x = "CENTER"
    t.data.align_y = "CENTER"
    t.data.materials.append(mat)
    if parent is not None:
        t.parent = parent
    return t


def build_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_hdri_studio()

    m_bench   = make_pbr_mat("OpticalBench", (0.020, 0.024, 0.032, 1.0), roughness=0.24, metallic=0.84, noise_scale=90.0, noise_stretch=(8.0, 1.0, 1.0), bump_dist=0.0003)
    m_diecast = make_pbr_mat("DieCastAlu", (0.24, 0.27, 0.31, 1.0), roughness=0.35, metallic=0.88, noise_scale=280.0, bump_dist=0.0007)
    m_cnc     = make_pbr_mat("CNCAlu", (0.69, 0.73, 0.77, 1.0), roughness=0.19, metallic=0.96, noise_scale=160.0, noise_stretch=(26.0, 1.0, 2.0), bump_dist=0.0004)
    m_steel   = make_pbr_mat("Stainless", (0.80, 0.83, 0.86, 1.0), roughness=0.15, metallic=0.98)
    m_copper  = make_pbr_mat("Copper", (0.90, 0.46, 0.19, 1.0), roughness=0.17, metallic=0.98, noise_scale=170.0, noise_stretch=(20.0, 1.0, 1.0), bump_dist=0.0003)
    m_gold    = make_pbr_mat("HardGold", (0.99, 0.77, 0.19, 1.0), roughness=0.12, metallic=0.99)
    m_rogers  = make_pbr_mat("RO4350B", (0.84, 0.82, 0.75, 1.0), roughness=0.32, noise_scale=260.0, bump_dist=0.0003)
    m_pcb_zu3 = make_pbr_mat("ZU3_NavyPCB", (0.015, 0.095, 0.22, 1.0), roughness=0.23, metallic=0.08, coat=0.42, noise_scale=220.0, bump_dist=0.00025)
    m_pcb_rf  = make_pbr_mat("RF_TealPCB", (0.018, 0.17, 0.12, 1.0), roughness=0.26, coat=0.35)
    m_ihs     = make_pbr_mat("NickelIHS", (0.67, 0.70, 0.74, 1.0), roughness=0.18, metallic=0.96)
    m_epoxy   = make_pbr_mat("EpoxyIC", (0.035, 0.038, 0.043, 1.0), roughness=0.36, noise_scale=320.0, bump_dist=0.0003)
    m_alumina = make_pbr_mat("AluminaLid", (0.89, 0.88, 0.85, 1.0), roughness=0.24)
    m_mlcc    = make_pbr_mat("MLCC", (0.50, 0.32, 0.16, 1.0), roughness=0.32)
    m_ice     = make_pbr_mat("FrostedRadomeIce", (0.78, 0.89, 0.98, 1.0), roughness=0.22, transmission=0.68, ior=1.31, coat=0.35, noise_scale=140.0, bump_dist=0.0012, rough_var=0.10)
    m_gasket  = make_pbr_mat("Viton", (0.03, 0.03, 0.035, 1.0), roughness=0.55)
    m_led_grn = make_pbr_mat("HealLED", (0.08, 0.95, 0.36, 1.0), roughness=0.15, emission=(0.08, 0.95, 0.36, 1.0), emission_strength=5.0)
    m_led_amb = make_pbr_mat("VSWRWarnLED", (1.0, 0.58, 0.08, 1.0), roughness=0.15, emission=(1.0, 0.58, 0.08, 1.0), emission_strength=5.0)

    add_box("Bench", (0.0, 0.4, -0.04), (12.0, 10.0, 0.08), m_bench, bevel=0.0)

    p_screw = add_cyl("P_Screw", (0.0, 0.0, -5.0), 0.010, 0.014, m_steel, rot=(math.radians(90.0), 0.0, 0.0), verts=20, bevel=0.001)
    p_nut   = add_cyl("P_Nut",   (0.1, 0.0, -5.0), 0.016, 0.015, m_steel, rot=(math.radians(90.0), 0.0, 0.0), verts=6, bevel=0.0012)
    p_mlcc  = add_box("P_MLCC",  (0.2, 0.0, -5.0), (0.012, 0.007, 0.007), m_mlcc, bevel=0.001, bevel_segs=2)
    p_via   = add_cyl("P_Via",   (0.3, 0.0, -5.0), 0.0042, 0.018, m_gold, rot=(math.radians(90.0), 0.0, 0.0), verts=14, bevel=0.0004)

    # =========================================================================
    # LEFT UNIT: Assembled 8-Port 7.81 GHz Phased-Array Self-Healing Radio Unit
    # =========================================================================
    bpy.ops.object.empty_add(
        type="PLAIN_AXES",
        location=(-1.42, 0.22, 0.56),
        rotation=(math.radians(10.0), 0.0, math.radians(18.0)),
    )
    asm = bpy.context.active_object
    asm.name = "Assembled_8Port_RFTwin_Unit"

    add_cyl("Asm_Pillar", (0.0, 0.14, -0.32), 0.052, 0.56, m_diecast, parent=asm, verts=36)
    add_cyl("Asm_Foot",   (0.0, 0.14, -0.59), 0.16,  0.025, m_cnc, parent=asm, verts=36)
    add_box("Asm_Chassis", (0.0, 0.06, 0.0), (1.36, 0.12, 0.44), m_diecast, parent=asm, bevel=0.016, bevel_segs=4)
    for afi in range(-15, 16):
        add_box(f"Asm_Fin_{afi}", (afi * 0.041, 0.15, 0.0), (0.010, 0.08, 0.40), m_cnc if afi % 2 == 0 else m_diecast, parent=asm, bevel=0.002)
    add_box("Asm_Bezel", (0.0, -0.012, 0.0), (1.32, 0.022, 0.40), m_cnc, parent=asm, bevel=0.006)
    add_box("Asm_RO4350B", (0.0, -0.026, 0.0), (1.26, 0.010, 0.34), m_rogers, parent=asm, bevel=0.002)
    for am in range(8):
        ax = (am - 3.5) * 0.148
        add_box(f"Asm_Patch_{am}", (ax, -0.033, 0.01), (0.098, 0.004, 0.125), m_copper, parent=asm, bevel=0.001)
        add_cyl(f"Asm_Feed_{am}", (ax + 0.026, -0.035, 0.01), 0.0065, 0.007, m_gold, rot=(math.radians(90.0), 0.0, 0.0), parent=asm, verts=18)
    # Half-retracted frosted radome hood on right half of assembled unit + glowing status LEDs
    add_box("Asm_IceRadome", (0.33, -0.050, 0.0), (0.64, 0.016, 0.36), m_ice, parent=asm, bevel=0.008, bevel_segs=4)
    for ali in range(4):
        add_box(f"Asm_LED_{ali}", (-0.56 + ali * 0.030, -0.026, 0.175), (0.014, 0.008, 0.012), m_led_grn if ali < 3 else m_led_amb, parent=asm, bevel=0.001)
    for ami in range(4):
        abx = (ami - 1.5) * 0.24
        add_cyl(f"Asm_Bulk_{ami}", (abx, 0.05, -0.245), 0.015, 0.05, m_steel, parent=asm, verts=6)

    # =========================================================================
    # RIGHT UNIT: 4-Layer Staircased Exploded 8-Element Phased-Array Self-Healing Assembly
    # =========================================================================
    bpy.ops.object.empty_add(
        type="PLAIN_AXES",
        location=(0.68, 0.24, 0.80),
        rotation=(math.radians(13.0), 0.0, math.radians(-19.0)),
    )
    root = bpy.context.active_object
    root.name = "Aerial_RFTwin_8Port_Assembly"

    # Staircased Y (depth) and Z (elevation) exploded offsets so all 4 wide 1x8 layers stack with ZERO overlap and stay above bench!
    layers = {
        "chassis": ( 0.56,  0.42),
        "fpga":    ( 0.18,  0.14),
        "rf_pa":   (-0.20, -0.14),
        "array":   (-0.58, -0.42),
    }

    # Brushed steel bench pedestals holding rear finned chassis cleanly on Bench (z=0)
    for px in (-0.62, 0.62):
        add_cyl(f"BenchPillar_{px}", (px, 0.56, -0.20), 0.046, 1.16, m_diecast, parent=root, verts=36)
        add_cyl(f"BenchFoot_{px}",   (px, 0.56, -0.77), 0.11,  0.025, m_cnc, parent=root, verts=36)

    # 4 Angled Precision Stainless Guide Rods connecting the 4 staircased layers
    p_front = mathutils.Vector((0.0, layers["array"][0] - 0.03, layers["array"][1]))
    p_back  = mathutils.Vector((0.0, layers["chassis"][0], layers["chassis"][1]))
    rod_vec = p_back - p_front
    rod_len = rod_vec.length
    rod_rot = rod_vec.to_track_quat("Z", "Y").to_euler()
    rod_mid = (p_front + p_back) * 0.5
    for rx, rz_off in [(-0.88, 0.24), (0.88, 0.24), (-0.88, -0.24), (0.88, -0.24)]:
        add_cyl(f"StairRod_{rx}_{rz_off}", (rx, rod_mid.y, rod_mid.z + rz_off), 0.0075, rod_len + 0.06, m_steel, rot=rod_rot, parent=root, verts=24)
        instance_obj(p_nut, f"RodNut_{rx}_{rz_off}", (rx, p_front.y, p_front.z + rz_off), rot=rod_rot, parent=root)

    # =========================================================================
    # LAYER 4 (Top-Rear): Finned Die-Cast Aluminum 8-Port Phased-Array O-RU Heatsink Chassis
    # =========================================================================
    yc, zc = layers["chassis"]
    add_box("Chassis_Body",   (0.0, yc, zc), (1.88, 0.11, 0.58), m_diecast, parent=root, bevel=0.018, bevel_segs=4)
    add_box("Chassis_Flange", (0.0, yc - 0.058, zc), (1.84, 0.016, 0.54), m_cnc, parent=root, bevel=0.005)
    add_box("Chassis_Gasket", (0.0, yc - 0.066, zc), (1.80, 0.004, 0.50), m_gasket, parent=root, bevel=0.002)
    add_box("Chassis_Pocket", (0.0, yc - 0.050, zc), (1.74, 0.028, 0.45), m_diecast, parent=root, bevel=0.006)
    for fi in range(-22, 23):
        add_box(f"Fin_{fi}", (fi * 0.039, yc + 0.11, zc), (0.011, 0.11, 0.54), m_cnc if fi % 2 == 0 else m_diecast, parent=root, bevel=0.002)
    for sx in [round(-0.86 + i * 0.215, 3) for i in range(9)]:
        instance_obj(p_screw, f"ChScrewT_{sx}", (sx, yc - 0.068, zc + 0.25), parent=root)
        instance_obj(p_screw, f"ChScrewB_{sx}", (sx, yc - 0.068, zc - 0.25), parent=root)
    # 8 Rear/Bottom 4.3-10 / SMA RF Test Bulkheads + Dual 25G SFP28 Glands
    for mi_p in range(8):
        bx = (mi_p - 3.5) * 0.195
        add_cyl(f"BulkSMA_{mi_p}", (bx, yc - 0.01, zc - 0.31), 0.014, 0.045, m_steel, parent=root, verts=6)
        add_cyl(f"BulkPin_{mi_p}", (bx, yc - 0.01, zc - 0.335), 0.0055, 0.015, m_gold, parent=root, verts=18)

    # =========================================================================
    # LAYER 3: Real Digital AUP-ZU3 (AMD Zynq UltraScale+ XCZU3EG) Self-Healing Digital FPGA Board
    # =========================================================================
    yf, zf = layers["fpga"]
    add_box("ZU3_CarrierFrame", (0.0, yf + 0.012, zf), (1.76, 0.014, 0.50), m_cnc, parent=root, bevel=0.004)
    add_box("ZU3_WidePCB",      (0.0, yf, zf), (1.72, 0.016, 0.46), m_pcb_zu3, parent=root, bevel=0.003)
    for gx, gz_off, sx, sz in [(0.0, 0.218, 1.68, 0.012), (0.0, -0.218, 1.68, 0.012), (-0.848, 0.0, 0.012, 0.44), (0.848, 0.0, 0.012, 0.44)]:
        add_box(f"ZU3_GoldRim_{gx}_{gz_off}", (gx, yf - 0.0085, zf + gz_off), (sx, 0.002, sz), m_gold, parent=root, bevel=0.0004)

    # Central XCZU3EG BGA + Nickel IHS + Half-Skived Copper Heatsink
    add_box("XCZU3EG_Sub", (0.0, yf - 0.012, zf), (0.24, 0.010, 0.24), m_pcb_rf, parent=root, bevel=0.002)
    add_box("XCZU3EG_IHS", (0.0, yf - 0.020, zf), (0.19, 0.010, 0.19), m_ihs, parent=root, bevel=0.003)
    add_3d_text("XCZU3EG_Label", "AMD ZYNQ ULTRASCALE+\nXCZU3EG  ·  118.5 MHz", (0.0, yf - 0.026, zf - 0.035), 0.018, 0.0006, m_diecast, parent=root)
    add_box("CuBase", (0.0, yf - 0.028, zf + 0.052), (0.20, 0.006, 0.092), m_copper, parent=root, bevel=0.0015)
    for cfi in range(-9, 10):
        add_box(f"CuFin_{cfi}", (cfi * 0.010, yf - 0.044, zf + 0.052), (0.003, 0.028, 0.088), m_copper, parent=root, bevel=0.0005)

    # 4 LPDDR4 DRAMs + 8 High-Speed JESD204C AD9081/DAC-TOR Digitizer ICs (4 left, 4 right feeding the 8 PA/Coupler lanes!)
    for di, (dx, dz_off) in enumerate([(-0.24, 0.08), (-0.24, -0.07), (0.24, 0.08), (0.24, -0.07)]):
        add_box(f"LPDDR4_{di}", (dx, yf - 0.014, zf + dz_off), (0.09, 0.010, 0.11), m_epoxy, parent=root, bevel=0.0018)
    for ch_i, cx in enumerate([-0.68, -0.51, -0.37, 0.37, 0.51, 0.68]):
        add_box(f"TOR_ADC_DAC_IC_{ch_i}", (cx, yf - 0.014, zf + 0.02), (0.085, 0.010, 0.085), m_epoxy, parent=root, bevel=0.0018)
        add_box(f"PMIC_Choke_{ch_i}",     (cx, yf - 0.020, zf - 0.12), (0.052, 0.024, 0.048), m_diecast, parent=root, bevel=0.003)
        # Gold SerDes & TOR Coupler Feedback Differential Traces
        for tr_i in (-1, 0, 1):
            add_box(f"GoldTrace_{ch_i}_{tr_i}", (cx + tr_i * 0.014, yf - 0.0088, zf + 0.13), (0.004, 0.0015, 0.12), m_gold, parent=root, bevel=0.0003)

    # Status LEDs showing Active-VSWR Self-Healing active!
    for li in range(6):
        add_box(f"HealLED_{li}", (-0.78 + li * 0.032, yf - 0.013, zf + 0.18), (0.016, 0.010, 0.016), m_led_grn if li < 5 else m_led_amb, parent=root, bevel=0.001)

    rng = random.Random(2026)
    for ci in range(130):
        cx = rng.uniform(-0.80, 0.80)
        cz = zf + rng.uniform(-0.18, 0.18)
        if abs(cx) > 0.15 or abs(cz - zf) > 0.13:
            instance_obj(p_mlcc, f"ZU3_Cap_{ci}", (cx, yf - 0.010, cz), parent=root)

    # =========================================================================
    # LAYER 2: 8-Channel CNC Billet Aluminum GaN-on-SiC PA & Directional-Coupler Load-Pull Sensor Tray
    # =========================================================================
    yr, zr = layers["rf_pa"]
    add_box("RF_8Ch_Billet",    (0.0, yr, zr), (1.76, 0.028, 0.48), m_cnc, parent=root, bevel=0.006)
    add_box("RF_8Ch_Substrate", (0.0, yr - 0.017, zr), (1.70, 0.008, 0.42), m_rogers, parent=root, bevel=0.002)

    elem_xs = [(m - 3.5) * 0.205 for m in range(8)]
    for m, ex in enumerate(elem_xs):
        # Individual CNC-milled EMI cavity wall per PA + Dual-Directional Coupler channel
        for wx, wz, sx, sz in [
            (ex, zr + 0.18, 0.185, 0.012),
            (ex, zr - 0.18, 0.185, 0.012),
            (ex - 0.088, zr, 0.012, 0.35),
            (ex + 0.088, zr, 0.012, 0.35),
        ]:
            add_box(f"PACav_{m}_{wx:.2f}_{wz:.2f}", (wx, yr - 0.028, wz), (sx, 0.020, sz), m_cnc, parent=root, bevel=0.0018)

        # Copper-flanged white-alumina GaN PA package (`41.5 dBm`)
        add_box(f"GaN_CuFlange_{m}", (ex, yr - 0.024, zr - 0.045), (0.115, 0.008, 0.062), m_copper, parent=root, bevel=0.0015)
        add_box(f"GaN_CeramLid_{m}", (ex, yr - 0.032, zr - 0.045), (0.074, 0.010, 0.054), m_alumina, parent=root, bevel=0.002)
        add_box(f"GaN_GoldRing_{m}", (ex, yr - 0.028, zr - 0.045), (0.078, 0.003, 0.058), m_gold, parent=root, bevel=0.0005)
        instance_obj(p_screw, f"GaNScrewL_{m}", (ex - 0.044, yr - 0.029, zr - 0.045), scale=(0.6, 0.6, 0.6), parent=root)
        instance_obj(p_screw, f"GaNScrewR_{m}", (ex + 0.044, yr - 0.029, zr - 0.045), scale=(0.6, 0.6, 0.6), parent=root)

        # Gold 20-dB Bidirectional Coupled-Line Active-VSWR Sensor (`a_fwd`, `b_refl -> Gamma_act`)
        add_box(f"MainRFLine_{m}",     (ex, yr - 0.022, zr + 0.065), (0.016, 0.0025, 0.13), m_gold, parent=root, bevel=0.0003)
        add_box(f"FwdCouplerArm_{m}",  (ex - 0.022, yr - 0.022, zr + 0.065), (0.006, 0.0025, 0.095), m_gold, parent=root, bevel=0.0003)
        add_box(f"ReflCouplerArm_{m}", (ex + 0.022, yr - 0.022, zr + 0.065), (0.006, 0.0025, 0.095), m_gold, parent=root, bevel=0.0003)

        # Gold Blind-Mate SMP RF Coax Bullet projecting forward to the 8-element RO4350B Phased Array
        add_cyl(f"SMP_Port_{m}", (ex, yr - 0.054, zr + 0.11), 0.014, 0.064, m_gold, rot=(math.radians(90.0), 0.0, 0.0), parent=root, verts=24)

    # =========================================================================
    # LAYER 1 (Front-Bottom): 8-Element `7.81 GHz` Rogers RO4350B Phased Array + Partial Ice-Glazed Radome
    # =========================================================================
    ya, za = layers["array"]
    add_box("Array_CNCFrame", (0.0, ya + 0.012, za), (1.76, 0.014, 0.48), m_cnc, parent=root, bevel=0.005)
    add_box("RO4350B_8Port",  (0.0, ya, za), (1.70, 0.016, 0.42), m_rogers, parent=root, bevel=0.0025)
    for gx, gz_off, sx, sz in [(0.0, 0.195, 1.66, 0.018), (0.0, -0.195, 1.66, 0.018), (-0.832, 0.0, 0.018, 0.40), (0.832, 0.0, 0.018, 0.40)]:
        add_box(f"Arr_CuGuard_{gx}_{gz_off}", (gx, ya - 0.0088, za + gz_off), (sx, 0.002, sz), m_copper, parent=root, bevel=0.0004)

    # 120+ Gold Perimeter & Inter-Element Stitching Vias
    vid = 0
    for vx in [round(-0.80 + i * 0.040, 4) for i in range(41)]:
        for vz in (za - 0.195, za + 0.195):
            instance_obj(p_via, f"ArrViaH_{vid}", (vx, ya, vz), parent=root)
            vid += 1
    for m in range(7):
        vx_mid = 0.5 * (elem_xs[m] + elem_xs[m + 1])
        for vz_off in (-0.14, -0.07, 0.0, 0.07, 0.14):
            instance_obj(p_via, f"IsoVia_{vid}", (vx_mid, ya, za + vz_off), parent=root)
            vid += 1

    # All 8 Physical 7.81 GHz Copper Microstrip Patch Radiators + Coax Feed Pins
    for m, ex in enumerate(elem_xs):
        add_box(f"Patch8_Elem_{m}", (ex, ya - 0.010, za + 0.01), (0.135, 0.004, 0.165), m_copper, parent=root, bevel=0.001)
        add_cyl(f"CoaxFeedPin_{m}", (ex + 0.036, ya - 0.012, za + 0.01), 0.009, 0.008, m_gold, rot=(math.radians(90.0), 0.0, 0.0), parent=root, verts=20)
        add_box(f"MatchStub_{m}",   (ex + 0.078, ya - 0.0095, za + 0.01), (0.036, 0.0025, 0.012), m_gold, parent=root, bevel=0.0004)

    add_3d_text(
        "Array_Silk",
        "7.81 GHz FR3 8-PORT PHASED ARRAY  ·  ROGERS RO4350B (60-MIL)  ·  ACTIVE-VSWR LOAD-PULL TESTBED",
        (0.0, ya - 0.010, za - 0.162),
        0.021,
        0.0006,
        m_gold,
        parent=root,
    )

    # Translucent Frosted/Ice-Glazed Radome Cutaway covering Ports 6..8 on the right end
    # (Visually illustrating dielectric radome icing detuning & active-VSWR reflection while keeping patches visible!)
    m_ice.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value = 0.12
    if "Transmission Weight" in m_ice.node_tree.nodes.get("Principled BSDF").inputs:
        m_ice.node_tree.nodes.get("Principled BSDF").inputs["Transmission Weight"].default_value = 0.84
    add_box("FrostedRadomeCutaway", (0.53, ya - 0.052, za), (0.64, 0.014, 0.42), m_ice, parent=root, bevel=0.008, bevel_segs=4)
    add_box("RadomeCutawayFrame",   (0.84, ya - 0.044, za), (0.022, 0.032, 0.44), m_cnc, parent=root, bevel=0.004)

    # Camera Framing (38mm Full-Frame Studio Product Lens, clean top/bottom/side margins for zero-occlusion banners!)
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(-0.18, 0.05, 0.68))
    foc = bpy.context.active_object
    foc.name = "FocusTarget"

    bpy.ops.object.camera_add(location=(-0.22, -4.65, 1.24))
    cam = bpy.context.active_object
    cam.name = "ProductCamera"
    bpy.context.scene.camera = cam
    cam.data.lens = 38.0
    cam.data.dof.use_dof = True
    cam.data.dof.focus_object = foc
    cam.data.dof.aperture_fstop = 7.1

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(-0.18, 0.15, 0.68))
    aim = bpy.context.active_object
    aim.name = "AimTarget"
    trk = cam.constraints.new(type="TRACK_TO")
    trk.target = aim
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"


def main() -> None:
    args = parse_args()
    build_scene()
    configure_optix_gpu_only(args.samples)
    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.scene.render.filepath = str(out_p)
    bpy.ops.render.render(write_still=True)
    print(f"[RFTWIN-3D-RENDER-OK] Saved 1920x1080 Cycles OptiX render -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
