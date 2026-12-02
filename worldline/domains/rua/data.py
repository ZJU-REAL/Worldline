"""RUA source policy and authored reach-task generation, without simulator imports."""

from __future__ import annotations

import math
from urllib.parse import urlparse

from worldline.data_factory.contracts import TaskGenerator


SOURCE_KINDS = ("official-task", "official-demo", "internet-demo", "authored")


def validate_source(source):
    if source.kind not in SOURCE_KINDS:
        raise ValueError(f"unsupported RUA source kind: {source.kind}")
    if source.kind == "official-demo" and not source.episode_id:
        raise ValueError("official-demo sources require a recorded episode_id")
    if source.kind == "internet-demo" and urlparse(source.uri).scheme not in {"http", "https"}:
        raise ValueError("internet-demo sources require the public source URL")


def _parameters(parameters):
    if set(parameters) - {"target", "threshold_m", "frame_skip", "render", "render_backend"}:
        raise ValueError("unknown rua.reach generation parameter")
    target = parameters.get("target", [0.4, 0.25])
    if (
        not isinstance(target, list)
        or len(target) != 2
        or any(type(value) not in {int, float} or not math.isfinite(value) for value in target)
        or not 0.15 <= math.hypot(*target) <= 0.65
    ):
        raise ValueError("target must be in the reach fixture's reachable annulus [0.15, 0.65] m")
    threshold = parameters.get("threshold_m", 0.025)
    if type(threshold) not in {int, float} or not 0 < threshold <= 0.05:
        raise ValueError("threshold_m must be in (0, 0.05]")
    frame_skip = parameters.get("frame_skip", 50)
    if type(frame_skip) is not int or not 1 <= frame_skip <= 500:
        raise ValueError("frame_skip must be an integer in [1, 500]")
    if type(parameters.get("render", False)) is not bool:
        raise ValueError("render must be a boolean")
    if parameters.get("render_backend", "egl") not in {"egl", "osmesa", "glfw"}:
        raise ValueError("render_backend must be egl, osmesa or glfw")
    return {"target": target, "threshold_m": threshold, "frame_skip": frame_skip, **parameters}


def _inputs(parameters, base):
    from worldline.domains.rua.mujoco_reach import MujocoReach

    _parameters(parameters)
    return {"environment_version": MujocoReach.version()}


def _build(request, output):
    from worldline.data_factory.generators import write_task

    if request.source.kind != "authored" or request.initialization["mode"] != "seed-reset":
        raise ValueError("rua.reach generates authored seed-reset fixtures, not benchmark/demo reconstructions")
    parameters = _parameters(request.parameters)
    x, y = parameters["target"]
    instruction = (
        f"Move the two-link arm tip to world XY ({x}, {y}) meters. "
        f"Finish within {parameters['threshold_m']} meters with joint speed at most 0.2 rad/s, "
        "after at least one action. Use the environment's joint-target interface; "
        "the final physical state determines success.\n"
    )
    write_task(
        request,
        output,
        {
            "task": {"domain": "rua", "environment": "rua.mujoco-reach"},
            "environment": parameters,
            "metadata": {"purpose": "integration_fixture", "resources": {"gpu_required": False, "min_cpus": 1}},
        },
        instruction,
    )


def reach_generator():
    return TaskGenerator("rua.reach", "rua", "rua.reach-generator/0.1", _build, _inputs, ("authored",))
