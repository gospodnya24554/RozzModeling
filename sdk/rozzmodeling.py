"""Stdlib client for the explicitly selected local RozzModeling executable."""
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

PathLikeStr = str | os.PathLike[str]


class EngineError(RuntimeError):
    def __init__(self, returncode: int, detail: dict[str, Any]):
        self.returncode = returncode
        self.detail = detail
        super().__init__(str(detail.get("message", "RozzModeling failed")))


def _fmt_vec3(v: Sequence[float]) -> str:
    if len(v) != 3:
        raise ValueError("expected a 3-element numeric vector")
    return f"{float(v[0]):g},{float(v[1]):g},{float(v[2]):g}"


def _input_args(
    scene: PathLikeStr | None = None,
    preset: str | None = None,
    commands: PathLikeStr | None = None,
    script: PathLikeStr | None = None,
) -> list[str]:
    args: list[str] = []
    if scene is not None and preset is not None:
        raise ValueError("specify at most one of scene or preset")
    if commands is not None and script is not None:
        raise ValueError("specify at most one of commands or script")
    if scene is not None:
        args.extend(["--scene", os.fspath(scene)])
    elif preset is not None:
        args.extend(["--preset", preset])
    if commands is not None:
        args.extend(["--commands", os.fspath(commands)])
    elif script is not None:
        args.extend(["--script", os.fspath(script)])
    return args


class Engine:
    """Runs argv-based CLI commands; the live-editor listener is explicitly opt-in."""

    def __init__(self, executable: PathLikeStr, timeout: float = 180.0):
        self.executable = Path(executable).expanduser().resolve(strict=True)
        if not self.executable.is_file():
            raise ValueError("engine executable must be a file")
        self.timeout = timeout

    def _run_raw(self, *args: PathLikeStr) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(self.executable), *(os.fspath(s) for s in args)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout,
            check=False,
        )

    def _parse_error(self, completed: subprocess.CompletedProcess[str]) -> EngineError:
        detail: dict[str, Any] = {"message": completed.stderr.strip() or "RozzModeling failed"}
        for line in reversed(completed.stderr.splitlines()):
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict) and isinstance(value.get("error"), dict):
                detail = value["error"]
                break
        return EngineError(completed.returncode, detail)

    def _call(self, *args: PathLikeStr) -> dict[str, Any]:
        completed = self._run_raw(*args)
        if completed.returncode:
            raise self._parse_error(completed)
        try:
            value = json.loads(completed.stdout)
        except ValueError as exc:
            raise EngineError(0, {"message": f"invalid JSON response: {exc}"}) from exc
        if not isinstance(value, dict) or value.get("ok") is not True:
            raise EngineError(0, {"message": "invalid success envelope"})
        return value

    # --- Core & inspection ---

    def version(self) -> str:
        completed = self._run_raw("--version")
        if completed.returncode:
            raise self._parse_error(completed)
        return completed.stdout.strip()

    def inspect(
        self,
        scene: PathLikeStr | None = None,
        *,
        preset: str | None = None,
        commands: PathLikeStr | None = None,
        script: PathLikeStr | None = None,
    ) -> dict[str, Any]:
        return self._call("inspect", *_input_args(scene, preset, commands, script))

    def inspect_rig(
        self,
        *,
        scene: PathLikeStr | None = None,
        preset: str | None = None,
        actor: str | None = None,
    ) -> dict[str, Any]:
        args: list[str] = ["inspect-rig", *_input_args(scene, preset)]
        if actor is not None:
            args.extend(["--actor", actor])
        return self._call(*args)

    def pick_rig_surface(
        self,
        origin: Sequence[float],
        direction: Sequence[float],
        *,
        scene: PathLikeStr | None = None,
        preset: str | None = None,
        actor: str | None = None,
    ) -> dict[str, Any]:
        args: list[str] = ["pick-rig-surface", *_input_args(scene, preset)]
        if actor is not None:
            args.extend(["--actor", actor])
        args.extend(["--origin", _fmt_vec3(origin), "--direction", _fmt_vec3(direction)])
        return self._call(*args)

    def demo(self, out: PathLikeStr, preset: str = "island") -> dict[str, Any]:
        return self._call("demo", "--preset", preset, "--out", out)

    def apply(
        self,
        scene: PathLikeStr,
        commands: PathLikeStr,
        out: PathLikeStr,
        *,
        script: bool = False,
    ) -> dict[str, Any]:
        return self._call(
            "apply",
            "--scene",
            scene,
            "--script" if script else "--commands",
            commands,
            "--out",
            out,
        )

    def compile_script(self, script: PathLikeStr, out: PathLikeStr) -> dict[str, Any]:
        return self._call("compile", "--script", script, "--out", out)

    def quality(
        self,
        scene: PathLikeStr | None = None,
        *,
        preset: str | None = None,
        commands: PathLikeStr | None = None,
        script: PathLikeStr | None = None,
    ) -> dict[str, Any]:
        return self._call("quality", *_input_args(scene, preset, commands, script))

    def compare_images(self, reference: PathLikeStr, candidate: PathLikeStr) -> dict[str, Any]:
        return self._call("quality", "--reference", reference, "--candidate", candidate)

    def bench(
        self,
        scene: PathLikeStr | None = None,
        *,
        preset: str | None = None,
        width: int = 1280,
        height: int = 720,
        frames: int | None = None,
        warmup: int | None = None,
        uncached_shadows: bool = False,
        phase_timings: bool = False,
    ) -> dict[str, Any]:
        args: list[str] = [
            "bench",
            *_input_args(scene, preset),
            "--width",
            str(width),
            "--height",
            str(height),
        ]
        if frames is not None:
            args.extend(["--frames", str(frames)])
        if warmup is not None:
            args.extend(["--warmup", str(warmup)])
        if uncached_shadows:
            args.append("--uncached-shadows")
        if phase_timings:
            args.append("--phase-timings")
        return self._call(*args)

    # --- Rendering & path tracing ---

    def render(
        self,
        scene: PathLikeStr,
        out: PathLikeStr,
        *,
        width: int = 960,
        height: int = 540,
        backend: str = "cpu",
        clip: str | None = None,
        time: float | None = None,
        actor: str | None = None,
        shadow_angle: float | None = None,
        height_atlas: PathLikeStr | None = None,
        saved_joint_pose: bool = False,
        custom_joint_pose: str | None = None,
        custom_wave_key: int | None = None,
        wave_arm_mode: str | None = None,
        pose_joint: str | None = None,
        pose_axis: Sequence[float] | None = None,
        pose_angle_deg: float | None = None,
    ) -> dict[str, Any]:
        args: list[str | os.PathLike[str]] = [
            "render",
            "--scene",
            scene,
            "--out",
            out,
            "--backend",
            backend,
            "--width",
            str(width),
            "--height",
            str(height),
        ]
        if clip is not None:
            args.extend(["--clip", clip])
        if time is not None:
            args.extend(["--time", str(time)])
        if actor is not None:
            args.extend(["--actor", actor])
        if shadow_angle is not None:
            args.extend(["--shadow-angle", str(shadow_angle)])
        if height_atlas is not None:
            args.extend(["--height-atlas", height_atlas])
        if saved_joint_pose:
            args.append("--saved-joint-pose")
        if custom_joint_pose is not None:
            args.extend(["--custom-joint-pose", custom_joint_pose])
        if custom_wave_key is not None:
            args.extend(["--custom-wave-key", str(custom_wave_key)])
        if wave_arm_mode is not None:
            args.extend(["--wave-arm-mode", wave_arm_mode])
        if pose_joint is not None:
            args.extend(["--pose-joint", pose_joint])
        if pose_axis is not None:
            args.extend(["--pose-axis", _fmt_vec3(pose_axis)])
        if pose_angle_deg is not None:
            args.extend(["--pose-angle-deg", str(pose_angle_deg)])
        return self._call(*args)

    def render_multiview(
        self,
        scene: PathLikeStr,
        out_dir: PathLikeStr,
        *,
        angles_deg: Sequence[float] = (0.0, 90.0, 180.0, 270.0),
        width: int = 640,
        height: int = 360,
        backend: str = "cpu",
        prefix: str = "view",
    ) -> list[dict[str, Any]]:
        """Render non-destructive orbit views around the scene camera target."""
        scene_path = Path(scene)
        scene_data = json.loads(scene_path.read_text(encoding="utf-8"))
        camera = scene_data.get("camera")
        if not isinstance(camera, dict) or "eye" not in camera or "target" not in camera:
            raise ValueError("scene JSON must contain camera.eye and camera.target")
        eye = [float(c) for c in camera["eye"]]
        target = [float(c) for c in camera["target"]]
        fov_y_deg = float(camera.get("fov_y_deg", 45.0))
        dx = eye[0] - target[0]
        dy = eye[1] - target[1]
        dz = eye[2] - target[2]

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        results: list[dict[str, Any]] = []

        with tempfile.TemporaryDirectory(prefix="rozz_multiview_") as tmp:
            tmp_dir = Path(tmp)
            for idx, angle in enumerate(angles_deg):
                rad = math.radians(float(angle))
                cos_a = math.cos(rad)
                sin_a = math.sin(rad)
                rot_eye = [
                    round(target[0] + dx * cos_a - dz * sin_a, 6),
                    round(target[1] + dy, 6),
                    round(target[2] + dx * sin_a + dz * cos_a, 6),
                ]
                out_png = out_path / f"{prefix}_{idx:02d}_{int(round(float(angle)))}deg.png"
                if abs(float(angle)) < 1e-9:
                    envelope = self.render(
                        scene_path, out_png, width=width, height=height, backend=backend
                    )
                else:
                    cmd_path = tmp_dir / f"cam_{idx}.commands.json"
                    view_scene = tmp_dir / f"view_{idx}.scene.json"
                    cmd_path.write_text(
                        json.dumps(
                            {
                                "version": 1,
                                "commands": [
                                    {
                                        "op": "set_camera",
                                        "camera": {
                                            "eye": rot_eye,
                                            "target": target,
                                            "fov_y_deg": fov_y_deg,
                                        },
                                    }
                                ],
                            }
                        ),
                        encoding="utf-8",
                    )
                    self.apply(scene_path, cmd_path, view_scene)
                    envelope = self.render(
                        view_scene, out_png, width=width, height=height, backend=backend
                    )
                results.append(
                    {
                        "angle_deg": float(angle),
                        "eye": rot_eye,
                        "path": str(out_png),
                        "envelope": envelope,
                    }
                )
        return results

    def trace(
        self,
        scene: PathLikeStr,
        out: PathLikeStr,
        *,
        width: int = 960,
        height: int = 540,
        samples: int = 48,
        seed: int = 0,
        denoise: bool = False,
        hdr: bool = False,
        exr: bool = False,
        adaptive_error: float | None = None,
        lens_radius: float | None = None,
        focus_distance: float | None = None,
        exposure: float | None = None,
        sun_angle: float | None = None,
        sky_strength: float | None = None,
        water_optics: str | None = None,
        shore_foam: str | None = None,
        clip: str | None = None,
        time: float | None = None,
        actor: str | None = None,
    ) -> dict[str, Any]:
        if hdr and exr:
            raise ValueError("hdr and exr are mutually exclusive")
        args: list[str | os.PathLike[str]] = [
            "trace",
            "--scene",
            scene,
            "--out",
            out,
            "--samples",
            str(samples),
            "--seed",
            str(seed),
            "--width",
            str(width),
            "--height",
            str(height),
        ]
        if denoise:
            args.append("--denoise")
        if hdr:
            args.append("--hdr")
        if exr:
            args.append("--exr")
        if adaptive_error is not None:
            args.extend(["--adaptive-error", str(adaptive_error)])
        if lens_radius is not None:
            args.extend(["--lens-radius", str(lens_radius)])
        if focus_distance is not None:
            args.extend(["--focus-distance", str(focus_distance)])
        if exposure is not None:
            args.extend(["--exposure", str(exposure)])
        if sun_angle is not None:
            args.extend(["--sun-angle", str(sun_angle)])
        if sky_strength is not None:
            args.extend(["--sky-strength", str(sky_strength)])
        if water_optics is not None:
            args.extend(["--water-optics", water_optics])
        if shore_foam is not None:
            args.extend(["--shore-foam", shore_foam])
        if clip is not None:
            args.extend(["--clip", clip])
        if time is not None:
            args.extend(["--time", str(time)])
        if actor is not None:
            args.extend(["--actor", actor])
        return self._call(*args)

    def trace_progressive(
        self,
        scene: PathLikeStr,
        out: PathLikeStr,
        *,
        width: int = 320,
        height: int = 180,
        seed: int = 0,
        preview_dir: PathLikeStr | None = None,
        opaque_base_color: bool = False,
    ) -> dict[str, Any]:
        args: list[str | os.PathLike[str]] = [
            "trace-progressive",
            "--scene",
            scene,
            "--out",
            out,
            "--width",
            str(width),
            "--height",
            str(height),
            "--seed",
            str(seed),
        ]
        if preview_dir is not None:
            args.extend(["--preview-dir", preview_dir])
        if opaque_base_color:
            args.append("--opaque-base-color")
        return self._call(*args)

    # --- Import / export / animation ---

    def import_asset(
        self,
        asset: PathLikeStr,
        out: PathLikeStr,
        *,
        scene: PathLikeStr | None = None,
        preserve_vertex_colors: bool = False,
        preserve_double_sided: bool = False,
        bake_base_color_uv_transform: bool = False,
    ) -> dict[str, Any]:
        args: list[str | os.PathLike[str]] = ["import", "--asset", asset]
        if scene is not None:
            args.extend(["--scene", scene])
        if preserve_vertex_colors:
            args.append("--preserve-vertex-colors")
        if preserve_double_sided:
            args.append("--preserve-double-sided")
        if bake_base_color_uv_transform:
            args.append("--bake-base-color-uv-transform")
        args.extend(["--out", out])
        return self._call(*args)

    def export(
        self,
        scene: PathLikeStr,
        out: PathLikeStr,
        *,
        preserve_usda_materials: bool = False,
        bake_point_bend: str | None = None,
        actor: str | None = None,
    ) -> dict[str, Any]:
        args: list[str | os.PathLike[str]] = ["export", "--scene", scene]
        if preserve_usda_materials:
            args.append("--preserve-usda-materials")
        if actor is not None:
            args.extend(["--actor", actor])
        if bake_point_bend is not None:
            args.extend(["--bake-point-bend", bake_point_bend])
        args.extend(["--out", out])
        return self._call(*args)

    def export_glb(self, scene: PathLikeStr, out: PathLikeStr) -> dict[str, Any]:
        return self._call("export", "--scene", scene, "--out", out)

    def export_ply_pieces(self, scene: PathLikeStr, out: PathLikeStr) -> dict[str, Any]:
        return self._call("export-ply-pieces", "--scene", scene, "--out", out)

    def export_animation(
        self,
        out: PathLikeStr,
        *,
        scene: PathLikeStr | None = None,
        preset: str | None = None,
        actor: str | None = None,
        clip: str | None = None,
        fps: int | None = None,
        saved_joint_pose: bool = False,
        custom_joint_pose: str | None = None,
        custom_wave_export: str | None = None,
        stock_athletic_top: bool = False,
        stock_top_textured: bool = False,
        wave_arm_mode: str | None = None,
        bake_point_bend: str | None = None,
    ) -> dict[str, Any]:
        args: list[str | os.PathLike[str]] = ["export-animation", *_input_args(scene, preset)]
        if actor is not None:
            args.extend(["--actor", actor])
        if clip is not None:
            args.extend(["--clip", clip])
        if fps is not None:
            args.extend(["--fps", str(fps)])
        if saved_joint_pose:
            args.append("--saved-joint-pose")
        if custom_joint_pose is not None:
            args.extend(["--custom-joint-pose", custom_joint_pose])
        if custom_wave_export is not None:
            args.extend(["--custom-wave-export", custom_wave_export])
        if stock_athletic_top:
            args.append("--stock-athletic-top")
        if stock_top_textured:
            args.append("--stock-top-textured")
        if wave_arm_mode is not None:
            args.extend(["--wave-arm-mode", wave_arm_mode])
        if bake_point_bend is not None:
            args.extend(["--bake-point-bend", bake_point_bend])
        args.extend(["--out", out])
        return self._call(*args)

    def import_stock_animation(
        self,
        asset: PathLikeStr,
        out: PathLikeStr,
        *,
        stock_top_textured: bool = False,
    ) -> dict[str, Any]:
        args: list[str | os.PathLike[str]] = ["import-stock-animation", "--asset", asset, "--out", out]
        if stock_top_textured:
            args.append("--stock-top-textured")
        return self._call(*args)

    def import_skeletal_snapshot(
        self,
        asset: PathLikeStr,
        key: int,
        out: PathLikeStr,
        *,
        blend_two_weights: bool = False,
    ) -> dict[str, Any]:
        args: list[str | os.PathLike[str]] = ["import-skeletal-snapshot"]
        if blend_two_weights:
            args.append("--blend-two-weights")
        args.extend(["--asset", asset, "--key", str(key), "--out", out])
        return self._call(*args)

    def import_external_rig(
        self,
        asset: PathLikeStr,
        out: PathLikeStr,
        *,
        blend_four_weights: bool = False,
    ) -> dict[str, Any]:
        args: list[str | os.PathLike[str]] = ["import-external-rig", "--asset", asset]
        if blend_four_weights:
            args.append("--blend-four-weights")
        args.extend(["--out", out])
        return self._call(*args)

    def sample_external_rig(
        self,
        scene: PathLikeStr,
        out: PathLikeStr,
        *,
        clip: str | None = None,
        key: int | None = None,
        time: float | None = None,
    ) -> dict[str, Any]:
        if (key is None) == (time is None):
            raise ValueError("specify exactly one of key or time")
        args: list[str | os.PathLike[str]] = ["sample-external-rig", "--scene", scene]
        if clip is not None:
            args.extend(["--clip", clip])
        if key is not None:
            args.extend(["--key", str(key)])
        else:
            args.extend(["--time", str(time)])
        args.extend(["--out", out])
        return self._call(*args)

    def export_external_rig(self, scene: PathLikeStr, out: PathLikeStr) -> dict[str, Any]:
        return self._call("export-external-rig", "--scene", scene, "--out", out)

    def play_external_rig(
        self,
        out: PathLikeStr,
        *,
        scene: PathLikeStr | None = None,
        asset: PathLikeStr | None = None,
        clip: str | None = None,
        fps: int = 24,
        width: int = 320,
        height: int = 180,
    ) -> dict[str, Any]:
        if (scene is None) == (asset is None):
            raise ValueError("specify exactly one of scene or asset")
        args: list[str | os.PathLike[str]] = ["play-external-rig"]
        if scene is not None:
            args.extend(["--scene", scene])
        else:
            args.extend(["--asset", asset])  # type: ignore[list-item]
        if clip is not None:
            args.extend(["--clip", clip])
        args.extend([
            "--fps", str(fps),
            "--width", str(width),
            "--height", str(height),
            "--out", out,
        ])
        return self._call(*args)

    def window_gpu(
        self, scene: PathLikeStr, *, width: int | None = None,
        height: int | None = None, frames: int | None = None,
        warmup: int | None = None,
    ) -> dict[str, Any]:
        """Run the native GPU viewport; without frames, wait for window close."""
        if warmup is not None and frames is None:
            raise ValueError("warmup requires frames")
        args: list[PathLikeStr] = ["window-gpu", "--scene", scene]
        for flag, value in (("--width", width), ("--height", height),
                            ("--frames", frames), ("--warmup", warmup)):
            if value is not None:
                args.extend((flag, str(value)))
        return self._call(*args)

    def project_planar_uv0(
        self, scene: PathLikeStr, object_id: str, out: PathLikeStr,
    ) -> dict[str, Any]:
        """Project UV0 for an eligible mesh into a new native scene."""
        return self._call(
            "project-planar-uv0", "--scene", scene, "--object", object_id, "--out", out,
        )

    def auto_uv0(
        self, scene: PathLikeStr, object_id: str, out: PathLikeStr,
    ) -> dict[str, Any]:
        """Generate a basic automatic UV0 atlas for an eligible non-planar mesh."""
        return self._call(
            "auto-uv0", "--scene", scene, "--object", object_id, "--out", out,
        )

    # --- Textures, terrain placement, indexed tiles ---

    def texture_convert(
        self, asset: PathLikeStr, out: PathLikeStr, *, mip: int | None = None
    ) -> dict[str, Any]:
        args: list[str | os.PathLike[str]] = ["texture-convert", "--asset", asset, "--out", out]
        if mip is not None:
            args.extend(["--mip", str(mip)])
        return self._call(*args)

    def stock_top_texture(
        self, scene: PathLikeStr, png: PathLikeStr, out: PathLikeStr
    ) -> dict[str, Any]:
        return self._call("stock-top-texture", "--scene", scene, "--png", png, "--out", out)

    def texture_base_color(
        self, scene: PathLikeStr, object_id: str, png: PathLikeStr, out: PathLikeStr
    ) -> dict[str, Any]:
        return self._call(
            "texture-base-color", "--scene", scene, "--object", object_id, "--png", png, "--out", out
        )

    def texture_metallic_roughness(
        self, scene: PathLikeStr, object_id: str, png: PathLikeStr, out: PathLikeStr
    ) -> dict[str, Any]:
        return self._call(
            "texture-metallic-roughness",
            "--scene",
            scene,
            "--object",
            object_id,
            "--png",
            png,
            "--out",
            out,
        )

    def texture_normal(
        self, scene: PathLikeStr, object_id: str, png: PathLikeStr, out: PathLikeStr
    ) -> dict[str, Any]:
        return self._call(
            "texture-normal", "--scene", scene, "--object", object_id, "--png", png, "--out", out
        )

    def place_on_terrain(
        self,
        scene: PathLikeStr,
        terrain_id: str,
        object_id: str,
        x: float,
        z: float,
        out: PathLikeStr,
        *,
        clearance: float | None = None,
    ) -> dict[str, Any]:
        args: list[str | os.PathLike[str]] = [
            "place-on-terrain",
            "--scene",
            scene,
            "--terrain",
            terrain_id,
            "--object",
            object_id,
            "--x",
            str(x),
            "--z",
            str(z),
        ]
        if clearance is not None:
            args.extend(["--clearance", str(clearance)])
        args.extend(["--out", out])
        return self._call(*args)

    def pack_indexed(
        self,
        scene: PathLikeStr,
        out: PathLikeStr,
        *,
        height_atlas: PathLikeStr | None = None,
    ) -> dict[str, Any]:
        args: list[str | os.PathLike[str]] = ["pack-indexed", "--scene", scene]
        if height_atlas is not None:
            args.extend(["--height-atlas", height_atlas])
        args.extend(["--out", out])
        return self._call(*args)

    def render_indexed(
        self,
        atlas: PathLikeStr,
        route: PathLikeStr,
        out: PathLikeStr,
        *,
        prefetch: bool = False,
        cancel_file: PathLikeStr | None = None,
        context: PathLikeStr | None = None,
    ) -> dict[str, Any]:
        args: list[str | os.PathLike[str]] = [
            "render-indexed",
            "--atlas",
            atlas,
            "--route",
            route,
            "--out",
            out,
        ]
        if prefetch:
            args.append("--prefetch")
        if cancel_file is not None:
            args.extend(["--cancel-file", cancel_file])
        if context is not None:
            args.extend(["--context", context])
        return self._call(*args)

    def extract_indexed(
        self, atlas: PathLikeStr, route: PathLikeStr, visit: int, out: PathLikeStr
    ) -> dict[str, Any]:
        return self._call(
            "extract-indexed", "--atlas", atlas, "--route", route, "--visit", str(visit), "--out", out
        )

    def live_editor_bridge(
        self, scene: PathLikeStr, *, loopback: bool = False, timeout: float | None = None,
        project_copy: str | None = None, asset_page: int | None = None,
    ):
        """Open a local editor with atomic commands; optionally grant one sibling checkpoint."""
        from .editor_bridge import LiveEditorClient

        return LiveEditorClient(
            self.executable, scene=scene, loopback=loopback, project_copy=project_copy, asset_page=asset_page,
            timeout=5.0 if timeout is None else timeout,
        )

    def mcp_client(
        self,
        *,
        scene: PathLikeStr | None = None,
        preset: str | None = None,
        timeout: float | None = None,
    ):
        from .mcp_client import McpClient

        return McpClient(
            self.executable,
            scene=scene,
            preset=preset,
            timeout=self.timeout if timeout is None else timeout,
        )
