#!/usr/bin/env python3
"""Import a Dobot X-Trainer STEP assembly into canonical MuJoCo STL assets.

Converts a SolidWorks/STEP assembly of the dual-arm Dobot X-Trainer workstation
into color-grouped binary STL files and extracted canonical geometry metadata for
``uni_robot_agent/integrations/dobot_xtrainer/sim/scene.py``.

Usage:
    uv run --no-project --with cascadio --with trimesh --with fast-simplification \\
      python3 scripts/dobot_xtrainer/import_xtrainer_step.py \\
      --step /path/to/xtrainer.step
"""
from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSETS_DIR = REPO_ROOT / "uni_robot_agent" / "integrations" / "dobot_xtrainer" / "sim" / "assets"
DEFAULT_MESH_OUT_DIR = DEFAULT_ASSETS_DIR / "meshes" / "xtrainer"
DEFAULT_GEOM_JSON = DEFAULT_ASSETS_DIR / "xtrainer_cad_geometry.json"


def _parse_nauo_names(step_path: Path) -> dict[str, dict[str, str]]:
    """Extract STEP NAUOxxx -> {parent, child} product names (GB18030/UTF-8 safe)."""
    raw = step_path.read_bytes()
    text = raw.decode("gb18030", errors="replace")
    prod_name = {
        int(m.group(1)): m.group(2)
        for m in re.finditer(r"#(\d+)\s*=\s*PRODUCT\s*\(\s*'([^']*)'", text)
    }
    pdf_to_prod = {
        int(m.group(1)): int(m.group(2))
        for m in re.finditer(
            r"#(\d+)\s*=\s*PRODUCT_DEFINITION_FORMATION(?:_WITH_SPECIFIED_SOURCE)?\s*\([^#]*#(\d+)",
            text,
        )
    }
    pd_to_prod = {
        int(m.group(1)): pdf_to_prod[int(m.group(2))]
        for m in re.finditer(r"#(\d+)\s*=\s*PRODUCT_DEFINITION\s*\([^#]*#(\d+)", text)
        if int(m.group(2)) in pdf_to_prod
    }
    nauo_map: dict[str, dict[str, str]] = {}
    pattern = re.compile(
        r"#(\d+)\s*=\s*NEXT_ASSEMBLY_USAGE_OCCURRENCE\s*\(\s*'([^']*)'\s*,\s*'([^']*)'\s*,\s*'([^']*)'\s*,\s*#(\d+)\s*,\s*#(\d+)"
    )
    for m in pattern.finditer(text):
        nauo_id = m.group(2)
        p_pd = int(m.group(5))
        c_pd = int(m.group(6))
        nauo_map[nauo_id] = {
            "parent": prod_name.get(pd_to_prod.get(p_pd, -1), ""),
            "child": prod_name.get(pd_to_prod.get(c_pd, -1), ""),
        }
    return nauo_map


def _transform_mesh(mesh: Any, mat: np.ndarray) -> Any:
    copied = mesh.copy()
    copied.apply_transform(mat)
    return copied


def _decimate_if_needed(mesh: Any, target_faces: int | None) -> Any:
    if target_faces is None or len(mesh.faces) <= target_faces:
        return mesh
    try:
        # Weld duplicated vertices from CAD triangle soups before quadric decimation
        # so connected surfaces simplify smoothly without tearing holes.
        welded = mesh.copy()
        welded.merge_vertices(merge_tex=True, merge_norm=True)
        welded.update_faces(welded.nondegenerate_faces())
        simplified = welded.simplify_quadric_decimation(face_count=int(target_faces))
        if len(simplified.faces) > 0:
            return simplified
    except Exception:
        pass
    return mesh


def _merge_meshes(meshes: list[Any], *, trimesh_mod: Any, max_faces: int | None = None) -> Any:
    if not meshes:
        raise ValueError("Cannot export empty mesh group")
    if max_faces is not None:
        total = sum(len(m.faces) for m in meshes)
        if total > max_faces:
            ratio = float(max_faces) / float(total)
            meshes = [
                _decimate_if_needed(m, max(12, int(len(m.faces) * ratio))) if len(m.faces) > 800 else m
                for m in meshes
            ]
    combined = trimesh_mod.util.concatenate(meshes)
    if max_faces is not None and len(combined.faces) > max_faces:
        combined = _decimate_if_needed(combined, max_faces)
    return combined


def _collect_glb_leaves(scene: Any, nauo_map: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    leaves: list[dict[str, Any]] = []

    def walk(node: str, ancestors: list[tuple[str, str]]) -> None:
        children = scene.graph.transforms.children.get(node, [])
        t_world, geom_name = scene.graph.get(node)
        part_name = nauo_map.get(node, {}).get("child", node)
        cur = [*ancestors, (node, part_name)]
        if geom_name and geom_name in scene.geometry:
            geom = scene.geometry[geom_name]
            leaves.append(
                {
                    "node": node,
                    "name": part_name,
                    "ancestors": cur,
                    "T_raw": np.asarray(t_world, dtype=np.float64),
                    "geom": geom,
                }
            )
        for child in children:
            walk(child, cur)

    walk("world", [])
    return leaves


def _find_eva_transform(leaves: list[dict[str, Any]], trimesh_mod: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Find right-handed canonical transform:
    +Z = Up (EVA top surface at z=0), +X = Forward, +Y = Left (zuo.stp side).
    """
    eva_leaf = next((l for l in leaves if "EVA缓冲垫" in l["name"]), None)
    if eva_leaf is None:
        raise RuntimeError("Could not find 'EVA缓冲垫' in STEP assembly")
    pts_eva = trimesh_mod.transform_points(eva_leaf["geom"].vertices, eva_leaf["T_raw"])
    eva_min = pts_eva.min(axis=0)
    eva_max = pts_eva.max(axis=0)

    # Identify camera Z vs EVA Z to determine which direction is Up in raw STEP coordinates.
    cam_leaf = next(
        (l for l in leaves if "相机安装支架" in " ".join(n for _, n in l["ancestors"]) and "D405" in l["name"]),
        None,
    )
    z_flip = -1.0
    if cam_leaf is not None:
        pts_cam = trimesh_mod.transform_points(cam_leaf["geom"].vertices, cam_leaf["T_raw"])
        cam_z = float(pts_cam[:, 2].mean())
        eva_mid_z = 0.5 * float(eva_min[2] + eva_max[2])
        # If camera is at smaller Z than table, +Z_raw points down -> flip Z.
        z_flip = -1.0 if cam_z < eva_mid_z else 1.0

    # Determine forward vs left using zuo.stp (Left) and you.stp (Right) relative to EVA mat.
    zuo_pts = [
        trimesh_mod.transform_points(l["geom"].vertices, l["T_raw"])
        for l in leaves
        if any("zuo.stp" in n for _, n in l["ancestors"])
    ]
    you_pts = [
        trimesh_mod.transform_points(l["geom"].vertices, l["T_raw"])
        for l in leaves
        if any("you.stp" in n for _, n in l["ancestors"])
    ]
    eva_cx = 0.5 * float(eva_min[0] + eva_max[0])
    eva_cy = 0.5 * float(eva_min[1] + eva_max[1])
    eva_top_z_raw = float(eva_min[2]) if z_flip < 0 else float(eva_max[2])

    # Check axis separating zuo and you; canonical +Y points toward zuo (left).
    rot = np.eye(3, dtype=np.float64)
    if zuo_pts and you_pts:
        z_mean = np.vstack(zuo_pts).mean(axis=0)
        y_mean = np.vstack(you_pts).mean(axis=0)
        diff = z_mean - y_mean
        left_axis = int(np.argmax(np.abs(diff[:2])))
        left_sign = 1.0 if diff[left_axis] >= 0.0 else -1.0
        y_world_in_raw = np.zeros(3, dtype=np.float64)
        y_world_in_raw[left_axis] = left_sign
        z_world_in_raw = np.array([0.0, 0.0, z_flip], dtype=np.float64)
        x_world_in_raw = np.cross(y_world_in_raw, z_world_in_raw)
        rot = np.vstack([x_world_in_raw, y_world_in_raw, z_world_in_raw])
    else:
        rot = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, z_flip]], dtype=np.float64)

    origin_raw = np.array([eva_cx, eva_cy, eva_top_z_raw], dtype=np.float64)
    t_can = np.eye(4, dtype=np.float64)
    t_can[:3, :3] = rot
    t_can[:3, 3] = -(rot @ origin_raw)

    pts_can = trimesh_mod.transform_points(pts_eva, t_can)
    eva_info = {
        "min_xyz": np.round(pts_can.min(axis=0), 5).tolist(),
        "max_xyz": np.round(pts_can.max(axis=0), 5).tolist(),
    }
    return t_can, eva_info


def _build_arm_transforms(
    leaves: list[dict[str, Any]],
    t_can: np.ndarray,
    trimesh_mod: Any,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Extract canonical mount plates, left/right arm mounts, and gripper->Link6 transform."""
    plate_leaves = [l for l in leaves if "机械臂安装板Z" in l["name"]]
    mounts: dict[str, list[float]] = {}
    plate_top_z = -0.040
    for l in plate_leaves:
        pts = trimesh_mod.transform_points(l["geom"].vertices, t_can @ l["T_raw"])
        bmin, bmax = pts.min(axis=0), pts.max(axis=0)
        cx, cy = 0.5 * float(bmin[0] + bmax[0]), 0.5 * float(bmin[1] + bmax[1])
        plate_top_z = float(bmax[2])
        side = "left" if cy > 0.0 else "right"
        mounts[side] = [round(cx, 5), round(cy, 5), round(plate_top_z, 5)]

    # Pick Right slave gripper (NAUO16 arm if present) to extract flange-relative parts cleanly.
    grp_leaves = [
        l
        for l in leaves
        if any("从手夹爪组件" in n for _, n in l["ancestors"])
        and any("Nova 2-机械臂" == n for _, n in l["ancestors"])
    ]
    if not grp_leaves:
        grp_leaves = [l for l in leaves if any("从手夹爪组件" in n for _, n in l["ancestors"])]

    grp_ancestor_node = None
    for _, n_name in grp_leaves[0]["ancestors"]:
        pass
    return mounts, plate_top_z, grp_leaves


def export_xtrainer_step(
    *,
    step_path: Path,
    mesh_out_dir: Path,
    geom_json_path: Path,
    tol_linear: float = 0.45,
    tol_angular: float = 0.45,
) -> dict[str, Any]:
    import cascadio
    import trimesh

    nauo_map = _parse_nauo_names(step_path)
    with tempfile.TemporaryDirectory(prefix="xtrainer_step_") as tmpdir:
        glb_path = Path(tmpdir) / "xtrainer.glb"
        rc = cascadio.step_to_glb(
            str(step_path),
            str(glb_path),
            tol_linear=float(tol_linear),
            tol_angular=float(tol_angular),
            merge_primitives=True,
            include_materials=True,
        )
        if rc != 0:
            raise RuntimeError(f"cascadio.step_to_glb failed with exit code {rc}")
        scene = trimesh.load(str(glb_path))

    leaves = _collect_glb_leaves(scene, nauo_map)
    t_can, eva_info = _find_eva_transform(leaves, trimesh)
    mounts, _, _ = _build_arm_transforms(leaves, t_can, trimesh)

    # Static mesh buckets (world coordinates, z=0 at EVA mat top surface).
    buckets: dict[str, list[Any]] = {
        "frame_silver": [],
        "plates_dark": [],
        "eva_mat": [],
        "control_box": [],
        "master_arms": [],
        "accents": [],
    }

    gantry_colliders: list[dict[str, Any]] = []
    top_d405_world_t: np.ndarray | None = None
    top_d405_centroid: np.ndarray | None = None

    # First locate gripper root transform for Nova 2-机械臂 (non -1 arm)
    grp_root_node = None
    for l in leaves:
        anc = l["ancestors"]
        if len(anc) >= 4 and anc[2][1] == "Nova 2-机械臂" and anc[3][1] == "从手夹爪组件":
            grp_root_node = anc[3][0]
            break
    if grp_root_node is None:
        raise RuntimeError("Could not locate 从手夹爪组件 under Nova 2-机械臂")

    t_grp_raw, _ = scene.graph.get(grp_root_node)
    t_grp_world = t_can @ np.asarray(t_grp_raw, dtype=np.float64)
    t_grp_inv = np.linalg.inv(t_grp_world)

    # Transform from gripper local frame -> Link6 flange frame (+Z along tool, +X finger axis).
    # Wait: flange face in gripper local frame sits at loc_x = -0.017 m (3202010760 max x).
    grp_flange_leaf = next(
        l
        for l in leaves
        if any(a[0] == grp_root_node for a in l["ancestors"]) and "3202010760" in l["name"]
    )
    pts_flange = trimesh.transform_points(
        grp_flange_leaf["geom"].vertices, t_grp_inv @ t_can @ grp_flange_leaf["T_raw"]
    )
    flange_x_in_grp = float(pts_flange[:, 0].max())
    t_l6_from_grp = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, flange_x_in_grp],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    gripper_body_meshes: list[Any] = []
    finger_a_meshes: list[Any] = []
    finger_b_meshes: list[Any] = []
    wrist_d405_t_l6: np.ndarray | None = None
    jaw_a_l6_bounds: list[np.ndarray] = []
    jaw_b_l6_bounds: list[np.ndarray] = []

    for l in leaves:
        name = l["name"]
        anc_names = " / ".join(n for _, n in l["ancestors"])
        anc_nodes = {nid for nid, _ in l["ancestors"]}
        tw = t_can @ l["T_raw"]

        # Skip slave Nova 2 link meshes (official MIT Nova 2 STL kinematics are used instead).
        if len(l["ancestors"]) >= 3 and l["ancestors"][2][1].startswith("Nova 2-机械臂"):
            if grp_root_node not in anc_nodes:
                continue
            # Exclude hidden M2/M3 internal fasteners for clean, compact gripper STL.
            if any(tag in name for tag in ("M2_GB", "M3_GB", "M3X6_", "M3X10_", "M3X14_")):
                continue
            tl6 = t_l6_from_grp @ t_grp_inv @ tw
            m_l6 = _transform_mesh(l["geom"], tl6)
            pts_l6 = m_l6.vertices
            # Split moving finger parts vs rigid gripper body:
            is_finger_part = any(
                tag in name for tag in ("3202010759", "3202010755", "_500^", "3201005225")
            )
            if is_finger_part:
                cx_l6 = float(pts_l6[:, 0].mean())
                if cx_l6 >= 0.0:
                    finger_a_meshes.append(m_l6)
                    if "3202010759" in name:
                        jaw_a_l6_bounds.append(pts_l6)
                else:
                    finger_b_meshes.append(m_l6)
                    if "3202010759" in name:
                        jaw_b_l6_bounds.append(pts_l6)
            else:
                gripper_body_meshes.append(m_l6)
                if "D405_SOLID_SLDPRT_2" in name:
                    wrist_d405_t_l6 = tl6.copy()
            continue

        # Static workstation components:
        if "EVA缓冲垫" in name:
            buckets["eva_mat"].append(_transform_mesh(l["geom"], tw))
        elif "电控箱总装" in anc_names:
            # Skip hidden internal PCB and tiny text/silk-screen decals so box sheet-metal stays solid.
            if any(skip in name for skip in ("电控板A", "YJ-LOGO", "24V0V", "电箱丝印", "总急停", "从手急停")):
                continue
            buckets["control_box"].append(_transform_mesh(l["geom"], tw))
        elif "zuo.stp" in anc_names or "you.stp" in anc_names:
            buckets["master_arms"].append(_transform_mesh(l["geom"], tw))
        elif "82-急停按钮盒" in name or "K30.stp" in name:
            buckets["accents"].append(_transform_mesh(l["geom"], tw))
        elif "相机安装支架" in anc_names and "D405_SOLID_SLDPRT_2" in name:
            buckets["accents"].append(_transform_mesh(l["geom"], tw))
            top_d405_world_t = tw.copy()
            top_d405_centroid = trimesh.transform_points(np.array([l["geom"].centroid]), tw)[0]
        elif any(
            tag in name
            for tag in (
                "底板_默认",
                "型材底板连接板",
                "底部型材",
                "立向型材",
                "横向型材",
                "角马",
                "XAF61",
            )
        ):
            buckets["frame_silver"].append(_transform_mesh(l["geom"], tw))
            if any(tag in name for tag in ("立向型材", "横向型材", "底部型材")):
                pts_w = trimesh.transform_points(l["geom"].vertices, tw)
                bmin, bmax = pts_w.min(axis=0), pts_w.max(axis=0)
                gantry_colliders.append(
                    {
                        "name": name.split("_")[0],
                        "pos": np.round(0.5 * (bmin + bmax), 4).tolist(),
                        "half_size": np.round(np.maximum(0.5 * (bmax - bmin), 0.015), 4).tolist(),
                    }
                )
        else:
            buckets["plates_dark"].append(_transform_mesh(l["geom"], tw))

    if not jaw_a_l6_bounds or not jaw_b_l6_bounds:
        raise RuntimeError("Could not identify moving finger jaws (3202010759) in 从手夹爪组件")

    ja_pts = np.vstack(jaw_a_l6_bounds)
    jb_pts = np.vstack(jaw_b_l6_bounds)
    cad_inner_a = float(ja_pts[:, 0].min())
    cad_outer_a = float(ja_pts[:, 0].max())
    cad_inner_b = float(jb_pts[:, 0].max())
    cad_outer_b = float(jb_pts[:, 0].min())
    cad_tip_z = float(ja_pts[:, 2].max())
    jaw_y_half = float(max(abs(ja_pts[:, 1].min()), abs(ja_pts[:, 1].max())))

    # Translate finger A/B meshes into each MuJoCo slide body frame where slide=0.0 places inner face at x=0.
    shift_a = np.eye(4, dtype=np.float64)
    shift_a[0, 3] = -cad_inner_a
    shift_b = np.eye(4, dtype=np.float64)
    shift_b[0, 3] = -cad_inner_b
    finger_a_meshes = [_transform_mesh(m, shift_a) for m in finger_a_meshes]
    finger_b_meshes = [_transform_mesh(m, shift_b) for m in finger_b_meshes]

    mesh_out_dir.mkdir(parents=True, exist_ok=True)

    face_budgets = {
        "frame_silver": 24000,
        "plates_dark": 16000,
        "eva_mat": None,
        "control_box": 12000,
        "master_arms": 28000,
        "accents": 12000,
    }
    exported_files: dict[str, dict[str, Any]] = {}
    for key, mesh_list in buckets.items():
        merged = _merge_meshes(mesh_list, trimesh_mod=trimesh, max_faces=face_budgets[key])
        out_file = mesh_out_dir / f"{key}.stl"
        merged.export(out_file)
        exported_files[key] = {
            "file": f"xtrainer/{key}.stl",
            "faces": int(len(merged.faces)),
            "bytes": int(out_file.stat().st_size),
        }

    for key, mesh_list, budget in (
        ("gripper_body", gripper_body_meshes, 16000),
        ("gripper_finger_a", finger_a_meshes, 6000),
        ("gripper_finger_b", finger_b_meshes, 6000),
    ):
        merged = _merge_meshes(mesh_list, trimesh_mod=trimesh, max_faces=budget)
        out_file = mesh_out_dir / f"{key}.stl"
        merged.export(out_file)
        exported_files[key] = {
            "file": f"xtrainer/{key}.stl",
            "faces": int(len(merged.faces)),
            "bytes": int(out_file.stat().st_size),
        }

    # Camera poses from CAD D405 optical axis (+Z in D405_SOLID_SLDPRT_2 local coords).
    top_cam: dict[str, Any] = {}
    if top_d405_world_t is not None and top_d405_centroid is not None:
        forward_w = top_d405_world_t[:3, :3] @ np.array([0.0, 0.0, 1.0])
        forward_w /= np.linalg.norm(forward_w)
        # Look point where optical ray intersects z=0 (or projected 0.9m ahead)
        t_hit = -float(top_d405_world_t[2, 3]) / float(forward_w[2])
        target_w = top_d405_world_t[:3, 3] + t_hit * forward_w
        top_cam = {
            "pos": np.round(top_d405_world_t[:3, 3], 5).tolist(),
            "forward": np.round(forward_w, 5).tolist(),
            "up": np.round(top_d405_world_t[:3, :3] @ np.array([0.0, -1.0, 0.0]), 5).tolist(),
            "optical_target_z0": np.round(target_w, 5).tolist(),
        }

    wrist_cam: dict[str, Any] = {}
    if wrist_d405_t_l6 is not None:
        fwd_l6 = wrist_d405_t_l6[:3, :3] @ np.array([0.0, 0.0, 1.0])
        fwd_l6 /= np.linalg.norm(fwd_l6)
        up_l6 = wrist_d405_t_l6[:3, :3] @ np.array([0.0, -1.0, 0.0])
        up_l6 /= np.linalg.norm(up_l6)
        wrist_cam = {
            "pos_in_link6": np.round(wrist_d405_t_l6[:3, 3], 5).tolist(),
            "forward_in_link6": np.round(fwd_l6, 5).tolist(),
            "up_in_link6": np.round(up_l6, 5).tolist(),
        }

    # Add solid control box collider as well.
    ctrl_mesh = _merge_meshes(buckets["control_box"], trimesh_mod=trimesh)
    cmin, cmax = ctrl_mesh.bounds
    gantry_colliders.append(
        {
            "name": "control_box",
            "pos": np.round(0.5 * (cmin + cmax), 4).tolist(),
            "half_size": np.round(0.5 * (cmax - cmin), 4).tolist(),
        }
    )

    summary = {
        "source_assembly": "轻量版人形机器人项目平台Z-5.28",
        "eva_mat": eva_info,
        "mounts": mounts,
        "gripper": {
            "flange_to_tip_m": round(cad_tip_z, 5),
            "nominal_tcp_offset_m": round(cad_tip_z - 0.015, 5),
            "cad_open_half_stroke_m": round(0.5 * (cad_inner_a - cad_inner_b), 5),
            "jaw_thickness_m": round(cad_outer_a - cad_inner_a, 5),
            "jaw_y_half_m": round(jaw_y_half, 5),
        },
        "top_camera": top_cam,
        "wrist_camera": wrist_cam,
        "static_colliders": gantry_colliders,
        "exported_meshes": exported_files,
        "total_bytes": sum(v["bytes"] for v in exported_files.values()),
    }
    geom_json_path.parent.mkdir(parents=True, exist_ok=True)
    geom_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=Path, required=True, help="Path to X-Trainer .step file")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_MESH_OUT_DIR)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_GEOM_JSON)
    parser.add_argument("--tol-linear", type=float, default=0.45)
    parser.add_argument("--tol-angular", type=float, default=0.45)
    args = parser.parse_args()

    summary = export_xtrainer_step(
        step_path=args.step,
        mesh_out_dir=args.out_dir,
        geom_json_path=args.summary_json,
        tol_linear=args.tol_linear,
        tol_angular=args.tol_angular,
    )
    print(f"Exported {len(summary['exported_meshes'])} STLs ({summary['total_bytes'] / (1024 * 1024):.2f} MB total)")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
