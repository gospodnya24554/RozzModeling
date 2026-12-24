"""Autonomous visual self-inspection & iterative refinement loop (§12).

Implements the bounded 8-step feedback cycle:
1. Start from an immutable input scene (never modified in place).
2. Render multiview PNGs of the current best scene.
3. Run deterministic geometry/quality inspection (`rozzmodeling quality`).
4. Detect objective geometry defects + optionally invoke an external multimodal reviewer.
5. Propose a bounded version-1 command batch (`commands.schema.json`).
6. Apply the batch to a candidate scene and re-render + re-inspect it.
7. Accept the candidate only if its score strictly improves without new defects;
   otherwise reject and retain the previous best scene.
8. Atomically save the best scene and a secret-free JSON audit report.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sdk.openai_adapter import (  # noqa: E402
    BudgetExceededError,
    OpenAICompatibleAdapter,
    ProviderBudget,
    ProviderError,
)
from sdk.rozzmodeling import Engine, EngineError  # noqa: E402

ReviewerFn = Callable[[dict[str, Any]], dict[str, Any]]

SYSTEM_PROMPT = (
    "You are a 3D geometry and visual QA inspector for RozzModeling. "
    "Inspect the rendered multiview PNGs and objective quality JSON. "
    "Return a JSON object with keys: "
    "'defects' (list of short strings), "
    "'visual_score' (float 0..100), "
    "'stop' (bool, true if acceptable), and "
    "'commands_batch' (optional valid RozzModeling v1 command batch object "
    "with {'version': 1, 'commands': [...]} to fix defects)."
)


@dataclass
class LoopConfig:
    max_iterations: int = 4
    angles_deg: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)
    width: int = 320
    height: int = 180
    backend: str = "cpu"
    min_score_gain: float = 1e-6


@dataclass
class Evaluation:
    scene_path: Path
    views: list[dict[str, Any]]
    quality_envelope: dict[str, Any]
    geometry_score: float
    objective_defects: list[str]
    visual_score: float | None = None
    reviewer_defects: list[str] = field(default_factory=list)
    proposed_batch: dict[str, Any] | None = None
    stop_requested: bool = False

    @property
    def combined_score(self) -> float:
        if self.visual_score is None:
            return self.geometry_score
        return 0.5 * self.geometry_score + 0.5 * self.visual_score


def extract_objective_metrics(quality_envelope: dict[str, Any]) -> tuple[float, list[str]]:
    """Extract deterministic geometry score (0..100) and defect list from `quality` output."""
    assessment = quality_envelope.get("assessment", quality_envelope)
    if not isinstance(assessment, dict):
        return 0.0, ["missing quality assessment"]

    defects: list[str] = []
    score: float | None = None

    # Current Rust quality output keeps the score and defect counters in
    # typed subobjects. Do not silently score a missing percentage as 100.
    rating = assessment.get("rating")
    summary = assessment.get("summary")
    if isinstance(rating, dict) and isinstance(summary, dict):
        fields = (
            ("invalid_meshes", "invalid meshes"),
            ("degenerate_faces", "degenerate triangles"),
            ("sliver_faces", "sliver faces"),
            ("duplicate_welded_faces", "duplicate faces"),
            ("welded_nonmanifold_edges", "non-manifold edges"),
            ("welded_inconsistent_winding_edges", "inconsistent winding edges"),
            ("welded_split_vertex_fans", "split vertex fans"),
        )
        for key, label in fields:
            count = summary.get(key)
            if type(count) is int and count > 0:
                defects.append(f"{label}: {count}")
        bad_normals = sum(mesh.get("bad_normals", 0) for mesh in assessment.get("meshes", [])
                          if isinstance(mesh, dict) and type(mesh.get("bad_normals")) is int)
        if bad_normals:
            defects.append(f"invalid normals: {bad_normals}")
        percent = rating.get("percent")
        if type(percent) not in (int, float):
            return 0.0, ["no rated triangles", *defects]
        return max(0.0, min(100.0, round(float(percent), 4))), defects

    for key in ("score", "rating", "pass_rate_pct", "overall_score"):
        val = assessment.get(key)
        if isinstance(val, (int, float)):
            score = float(val)
            if score <= 1.0 and key == "rating":
                score *= 100.0
            break

    # Check common defect counters produced by src/quality.rs
    defect_fields = (
        ("degenerate_triangles", "degenerate triangles"),
        ("degenerate_faces", "degenerate faces"),
        ("invalid_normals", "invalid normals"),
        ("inverted_normals", "inverted normals"),
        ("boundary_edges", "open boundary edges / mesh holes"),
        ("open_edges", "open edges"),
        ("non_manifold_edges", "non-manifold edges"),
        ("invalid_uvs", "invalid UVs"),
        ("self_intersections", "geometry intersections"),
    )
    penalty = 0.0
    for field_name, label in defect_fields:
        count = assessment.get(field_name)
        if isinstance(count, int) and count > 0:
            defects.append(f"{label}: {count}")
            penalty += min(25.0, float(count) * 5.0)

    issues = assessment.get("issues") or assessment.get("warnings")
    if isinstance(issues, list):
        for item in issues:
            text = item.get("message", str(item)) if isinstance(item, dict) else str(item)
            if text and text not in defects:
                defects.append(text)
                penalty += 5.0

    if score is None:
        faces = assessment.get("triangles") or assessment.get("faces") or 0
        passed = assessment.get("passed_faces")
        if isinstance(faces, int) and faces > 0 and isinstance(passed, int):
            score = 100.0 * (passed / faces)
        else:
            score = max(0.0, 100.0 - penalty)

    return max(0.0, min(100.0, round(score, 4))), defects


def _validate_batch_shape(batch: Any) -> dict[str, Any] | None:
    if not isinstance(batch, dict):
        return None
    if batch.get("version") != 1:
        return None
    cmds = batch.get("commands")
    if not isinstance(cmds, list) or not (1 <= len(cmds) <= 64):
        return None
    if not all(isinstance(c, dict) and isinstance(c.get("op"), str) for c in cmds):
        return None
    return batch


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".rozz_best_", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copyfile(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _same_path(a: Path, b: Path) -> bool:
    if a.resolve() == b.resolve():
        return True
    try:
        return a.samefile(b)
    except FileNotFoundError:
        return False


def make_openai_reviewer(adapter: OpenAICompatibleAdapter) -> ReviewerFn:
    """Wrap an OpenAICompatibleAdapter into the ReviewerFn protocol."""

    def _review(context: dict[str, Any]) -> dict[str, Any]:
        user_prompt = json.dumps(
            {
                "iteration": context["iteration"],
                "geometry_score": context["geometry_score"],
                "objective_defects": context["objective_defects"],
                "quality_assessment": context["quality_envelope"].get("assessment", {}),
                "view_angles_deg": [v["angle_deg"] for v in context["views"]],
            },
            ensure_ascii=False,
        )
        png_paths = [v["path"] for v in context["views"]]
        resp = adapter.review_multiview_json(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            png_images=png_paths,
        )
        return resp["review"]

    return _review


def run_visual_loop(
    engine: Engine,
    scene: str | os.PathLike[str],
    out_scene: str | os.PathLike[str],
    *,
    config: LoopConfig | None = None,
    reviewer: ReviewerFn | None = None,
    adapter: OpenAICompatibleAdapter | None = None,
    report_out: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Run the bounded autonomous visual self-inspection & refinement loop."""
    if reviewer is not None and adapter is not None:
        raise ValueError("specify at most one of reviewer or adapter")
    cfg = config if config is not None else LoopConfig()
    if cfg.max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")

    active_reviewer = reviewer if reviewer is not None else (
        make_openai_reviewer(adapter) if adapter is not None else None
    )

    src_scene = Path(scene).resolve(strict=True)
    dst_scene = Path(out_scene)
    report_path = Path(report_out) if report_out is not None else None
    if _same_path(src_scene, dst_scene) or (report_path is not None and (
        _same_path(src_scene, report_path) or _same_path(dst_scene, report_path)
    )):
        raise ValueError("input scene, output scene and report must be different files")
    history: list[dict[str, Any]] = []
    stop_reason = "max_iterations_reached"

    with tempfile.TemporaryDirectory(prefix="rozz_visual_loop_") as tmp:
        work = Path(tmp)
        best_path = work / "best.scene.json"
        shutil.copyfile(src_scene, best_path)

        def evaluate(candidate_path: Path, step_label: str, iteration: int) -> Evaluation:
            view_dir = work / f"views_{step_label}"
            views = engine.render_multiview(
                candidate_path,
                view_dir,
                angles_deg=cfg.angles_deg,
                width=cfg.width,
                height=cfg.height,
                backend=cfg.backend,
            )
            q_env = engine.quality(candidate_path)
            g_score, obj_defects = extract_objective_metrics(q_env)
            ev = Evaluation(
                scene_path=candidate_path,
                views=views,
                quality_envelope=q_env,
                geometry_score=g_score,
                objective_defects=obj_defects,
            )
            if active_reviewer is not None:
                verdict = active_reviewer(
                    {
                        "iteration": iteration,
                        "scene_path": str(candidate_path),
                        "views": views,
                        "quality_envelope": q_env,
                        "geometry_score": g_score,
                        "objective_defects": obj_defects,
                    }
                )
                if isinstance(verdict, dict):
                    vs = verdict.get("visual_score")
                    if isinstance(vs, (int, float)):
                        ev.visual_score = max(0.0, min(100.0, float(vs)))
                    r_def = verdict.get("defects")
                    if isinstance(r_def, list):
                        ev.reviewer_defects = [str(d) for d in r_def]
                    ev.stop_requested = bool(verdict.get("stop", False))
                    ev.proposed_batch = _validate_batch_shape(verdict.get("commands_batch"))
            return ev

        try:
            best_eval = evaluate(best_path, "iter_0_baseline", 0)
        except BudgetExceededError as exc:
            stop_reason = f"budget_exceeded: {exc}"
            best_eval = Evaluation(
                scene_path=best_path,
                views=[],
                quality_envelope=engine.quality(best_path),
                geometry_score=0.0,
                objective_defects=[],
            )
            best_eval.geometry_score, best_eval.objective_defects = extract_objective_metrics(
                best_eval.quality_envelope
            )

        history.append(
            {
                "iteration": 0,
                "status": "baseline",
                "geometry_score": best_eval.geometry_score,
                "visual_score": best_eval.visual_score,
                "combined_score": round(best_eval.combined_score, 4),
                "objective_defects": best_eval.objective_defects,
                "reviewer_defects": best_eval.reviewer_defects,
            }
        )

        if best_eval.stop_requested:
            stop_reason = "reviewer_accepted_baseline"
        elif active_reviewer is None:
            stop_reason = "inspection_only_no_reviewer"
        else:
            pending_batch = best_eval.proposed_batch
            for it in range(1, cfg.max_iterations + 1):
                if pending_batch is None:
                    stop_reason = "no_patch_proposed"
                    break

                cmd_file = work / f"iter_{it}.commands.json"
                cand_file = work / f"iter_{it}.candidate.scene.json"
                cmd_file.write_text(json.dumps(pending_batch, indent=2), encoding="utf-8")

                try:
                    engine.apply(best_path, cmd_file, cand_file)
                except EngineError as exc:
                    history.append(
                        {
                            "iteration": it,
                            "status": "rejected_apply_error",
                            "error": exc.detail,
                        }
                    )
                    stop_reason = "patch_apply_failed"
                    break

                try:
                    cand_eval = evaluate(cand_file, f"iter_{it}", it)
                except BudgetExceededError as exc:
                    history.append(
                        {
                            "iteration": it,
                            "status": "stopped_budget_exceeded",
                            "error": str(exc),
                        }
                    )
                    stop_reason = f"budget_exceeded: {exc}"
                    break
                except ProviderError as exc:
                    history.append(
                        {
                            "iteration": it,
                            "status": "rejected_provider_error",
                            "error": str(exc),
                        }
                    )
                    stop_reason = "provider_error"
                    break

                improved = (
                    cand_eval.combined_score >= best_eval.combined_score + cfg.min_score_gain
                    and len(cand_eval.objective_defects) <= len(best_eval.objective_defects)
                )
                entry = {
                    "iteration": it,
                    "status": "accepted" if improved else "rejected_regression",
                    "geometry_score": cand_eval.geometry_score,
                    "visual_score": cand_eval.visual_score,
                    "combined_score": round(cand_eval.combined_score, 4),
                    "objective_defects": cand_eval.objective_defects,
                    "reviewer_defects": cand_eval.reviewer_defects,
                    "commands_count": len(pending_batch["commands"]),
                }
                history.append(entry)

                if improved:
                    shutil.copyfile(cand_file, best_path)
                    best_eval = cand_eval
                    pending_batch = cand_eval.proposed_batch
                    if cand_eval.stop_requested:
                        stop_reason = "reviewer_accepted"
                        break
                else:
                    pending_batch = cand_eval.proposed_batch
                    if cand_eval.stop_requested:
                        stop_reason = "reviewer_stopped_after_regression"
                        break

        _atomic_copy(best_path, dst_scene)

    report: dict[str, Any] = {
        "ok": True,
        "input_scene": str(src_scene),
        "output_scene": str(dst_scene),
        "stop_reason": stop_reason,
        "iterations_completed": len(history) - 1,
        "best_geometry_score": best_eval.geometry_score,
        "best_visual_score": best_eval.visual_score,
        "best_combined_score": round(best_eval.combined_score, 4),
        "best_objective_defects": best_eval.objective_defects,
        "history": history,
    }
    if adapter is not None:
        report["budget"] = adapter.budget.snapshot()

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", help="Path to rozzmodeling binary")
    parser.add_argument("--scene", required=True, help="Input scene JSON (read-only)")
    parser.add_argument("--out", required=True, help="Output path for the best scene JSON")
    parser.add_argument("--report", help="Optional path for the JSON audit report")
    parser.add_argument("--max-iterations", type=int, default=4)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=180)
    parser.add_argument("--backend", default="cpu", choices=("cpu", "gpu"))
    parser.add_argument("--provider-model", help="Optional OpenAI-compatible multimodal model")
    parser.add_argument("--provider-base-url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--max-requests", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=32000)
    parser.add_argument("--max-usd", type=float, default=1.0)
    args = parser.parse_args(argv)

    engine = Engine(args.executable)
    adapter = None
    if args.provider_model:
        adapter = OpenAICompatibleAdapter(
            model=args.provider_model,
            base_url=args.provider_base_url,
            api_key_env=args.api_key_env,
            budget=ProviderBudget(
                max_requests=args.max_requests,
                max_total_tokens=args.max_tokens,
                max_estimated_usd=args.max_usd,
            ),
        )
    report = run_visual_loop(
        engine,
        args.scene,
        args.out,
        config=LoopConfig(
            max_iterations=args.max_iterations,
            width=args.width,
            height=args.height,
            backend=args.backend,
        ),
        adapter=adapter,
        report_out=args.report,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
