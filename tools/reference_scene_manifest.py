"""Fixed local inputs and CPU modes for the seven-scene PNG smoke suite.

Scene paths are relative to the repository. The runner owns dimensions, the
output path, and any private copy for a camera override. These rows neither
replace the prior visual proof recipes nor define a performance benchmark.
"""

from dataclasses import dataclass
from typing import Final, Literal


@dataclass(frozen=True, slots=True)
class CameraOverride:
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    fov_y_deg: float

    def as_dict(self) -> dict[str, list[float] | float]:
        """Return a fresh JSON camera object, without aliases to the manifest."""
        return {
            "eye": list(self.eye),
            "target": list(self.target),
            "fov_y_deg": self.fov_y_deg,
        }


@dataclass(frozen=True, slots=True)
class ReferenceScene:
    id: str
    label: str
    scene_source: str
    camera_override: CameraOverride | None
    operation: Literal["render", "trace"]
    flags: tuple[str, ...]
    scope: str


_HUMAN = "examples/human.scene.json"
_CPU_RASTER = ("--backend", "cpu")

REFERENCE_SCENES: Final[tuple[ReferenceScene, ...]] = (
    ReferenceScene(
        id="portrait",
        label="Matte mannequin portrait",
        scene_source=_HUMAN,
        # Same camera as verify_matte_face_form.py, not its light/EXR proof.
        camera_override=CameraOverride((0.0, 1.63, 0.67), (0.0, 1.63, -0.03), 28.0),
        operation="render",
        flags=_CPU_RASTER,
        scope="Face and shoulders of the existing mannequin; camera override only.",
    ),
    ReferenceScene(
        id="full_body",
        label="Full-body mannequin",
        scene_source=_HUMAN,
        camera_override=None,
        operation="render",
        flags=_CPU_RASTER,
        scope="The same static mannequin at its authored full-body camera.",
    ),
    ReferenceScene(
        id="island",
        label="Island",
        scene_source="examples/island.scene.json",
        camera_override=None,
        operation="render",
        flags=_CPU_RASTER,
        scope="Finite procedural island and water as seen by the CPU rasterizer.",
    ),
    ReferenceScene(
        id="forest",
        label="Dense forest",
        scene_source="examples/dense-forest.scene.json",
        camera_override=None,
        operation="render",
        flags=_CPU_RASTER,
        scope="Authored low-poly forest; no vegetation simulation or world streaming.",
    ),
    ReferenceScene(
        id="creature",
        label="Amberback",
        scene_source="examples/amberback.scene.json",
        camera_override=None,
        operation="render",
        flags=_CPU_RASTER,
        scope="One authored creature in a fixed pose, not a generator or animation.",
    ),
    ReferenceScene(
        id="interior",
        label="Daylight Bindery",
        scene_source="examples/daylight-bindery.scene.json",
        camera_override=None,
        operation="trace",
        # Authored lighting settings; the separate proof uses more samples.
        flags=(
            "--samples", "8", "--denoise", "--seed", "641", "--sun-angle", "0.35",
            "--sky-strength", "1.15", "--exposure", "1.05",
        ),
        scope="Authored daylight interior; reduced-sample CPU trace with denoising.",
    ),
    ReferenceScene(
        id="ocean",
        label="Open Sea Dawn",
        scene_source="examples/open-sea-dawn.scene.json",
        camera_override=None,
        operation="trace",
        flags=(
            "--water-optics", "open-sea", "--samples", "8", "--seed", "641",
            "--sun-angle", "1.2", "--sky-strength", "0.83", "--exposure", "0.28",
        ),
        scope="Finite wave surface; reduced-sample above-water CPU optical trace.",
    ),
)
