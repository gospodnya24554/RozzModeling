#!/usr/bin/env python3
"""Real one-tile async RZIMT1 vs issued synchronous route and ordinary CPU."""
import argparse
import json
from pathlib import Path

from verify_indexed_tiles import (
    SENTINEL, VISITS, VIEWS, LIGHT, call, checked, crc, digest, prepare, rgba, write_json,
)

TRANSITIONS = [(0, 1, 2), (1, 2, 3)]
RANGES = [[0, 64], [64, 512], [576, 720], [1296, 14976], [16272, 16128], [32400, 21504]]


def expect_error(result, code, out, held):
    assert result.returncode != 0 and not result.stdout, (result.returncode, result.stdout, result.stderr)
    problem = json.loads(result.stderr)["error"]
    assert problem["code"] == code, problem
    assert (out.read_bytes() == SENTINEL) if held else not out.exists()
    assert not list(out.parent.glob(".rozz-*.tmp"))
    return problem


def indexed(engine, fixture, route, out, *rest):
    return call(engine, "render-indexed", "--atlas", fixture, "--route", route,
                "--out", out, *rest)


def red(engine, atlas, route, root):
    for held in (False, True):
        out = root / f"r63-red-{held}.png"
        if held:
            out.write_bytes(SENTINEL)
        error = expect_error(indexed(engine, atlas, route, out, "--prefetch"),
                             "unsupported_indexed", out, held)
        assert error["path"] == "--prefetch", error
    assert not list(root.glob(".rozz-*.tmp"))


def comparison(sync, actual, expected_overlap=False):
    assert actual["profile"] == "RZIMT1_prefetch", actual
    for k in ("atlas", "frames", "width", "height", "backend", "format", "route_positioned_read_calls"):
        assert actual[k] == sync[k], (k, actual[k], sync[k])
    got = actual["atlas"]
    assert got["read_ranges"] == RANGES and got["logical_bytes"] == got["positioned_bytes"] == 53_904
    assert got["logical_reads"] == got["positioned_read_calls"] == 6
    info = actual["prefetch"]
    assert info["worker_count"] == 1 and info["stage_capacity_bytes"] == got["staging_capacity_bytes"] == 21_504
    events = info["transitions"]
    assert [(e["from_visit"], e["to_visit"], e["tile"]) for e in events] == TRANSITIONS, events
    for e in events:
        ca, cb = e["cpu_ns"]
        ia, ib = e["read_validate_ns"]
        assert 0 <= ca < cb and 0 <= ia < ib, e
        assert e["overlap_ns"] == max(0, min(cb, ib) - max(ca, ia)), e
    if expected_overlap:
        assert all(e["overlap_ns"] > 0 for e in events), events
    return events


def verify(engine, baseline, pre_indexed, terrain, ffmpeg, root, only_red=False):
    fixture = root / "fixture"
    fixture.mkdir()
    authored = prepare(pre_indexed, terrain, ffmpeg, fixture)
    atlas = fixture / "eight-tiles.rzim"
    route = fixture / "three-visits.json"
    red(baseline, atlas, route, root)
    if only_red:
        # This is a meaningful TDD RED: the exact released sync binary must
        # fail the success endpoint rather than any fixture/JSON validation.
        withheld = root / "future-success.png"
        result = indexed(engine, atlas, route, withheld, "--prefetch")
        if result.returncode:
            assert not withheld.exists()
        checked(result)
        raise AssertionError("the supposed R63 RED already implements the new mode")
    control_png = root / "sync.png"
    control = checked(indexed(baseline, atlas, route, control_png))
    current_png = root / "new-sync.png"
    current = checked(indexed(engine, atlas, route, current_png))
    current.pop("out")
    assert current == {k: v for k, v in control.items() if k != "out"}
    assert current_png.read_bytes() == control_png.read_bytes()
    sampled = []
    # Repeated real runs are allowed to find scheduler-dependent positive
    # intervals. No waits/barriers on either side of positive timings.
    for attempt in range(8):
        out = root / f"prefetch-{attempt}.png"
        actual = checked(indexed(engine, atlas, route, out, "--prefetch"))
        events = comparison(control, actual)
        assert out.read_bytes() == control_png.read_bytes()
        assert rgba(ffmpeg, out) == rgba(ffmpeg, control_png)
        sampled.append(events)
        if all(e["overlap_ns"] > 0 for e in events):
            break
    else:
        raise AssertionError(f"real overlap was not observed for both transitions: {sampled}")
    for i, ids in enumerate(VISITS):
        direct = fixture / f"direct-{i}.png"
        expected = rgba(ffmpeg, direct)
        assert actual["frames"][i]["rgba_crc32"] == crc(expected) == control["frames"][i]["rgba_crc32"]
        one_route = root / f"one-{i}.json"
        one_out = root / f"one-{i}.png"
        write_json(one_route, {"version":1, "light":LIGHT, "visits":[{"camera":VIEWS[i],"tiles":ids}]})
        one = checked(indexed(engine, atlas, one_route, one_out, "--prefetch"))
        assert not one["prefetch"]["transitions"] and one["prefetch"]["worker_count"] == 0
        assert one_out.read_bytes() == direct.read_bytes() and rgba(ffmpeg, one_out) == expected
    # A hot successor must not trigger reads; a first successor miss can
    # evict a later successor tile, which must be read synchronously in order.
    cache_controls = [
        ("all-hot", [[0,1],[0,1]], [0,1], []),
        ("next-hit-evicted", [[2,3],[1,2]], [2,3,1,2], [1]),
    ]
    for name, visits, misses, staged in cache_controls:
        special = root / f"{name}.json"
        write_json(special, {"version":1,"light":LIGHT,"visits":[{"camera":c,"tiles":t}
                   for c,t in zip(VIEWS,visits)]})
        sync_path, async_path = root / f"{name}-sync.png", root / f"{name}-async.png"
        sync = checked(indexed(baseline, atlas, special, sync_path))
        async_result = checked(indexed(engine, atlas, special, async_path, "--prefetch"))
        assert sync["atlas"] == async_result["atlas"] and sync["frames"] == async_result["frames"]
        assert async_result["atlas"]["tile_misses"] == misses
        assert [event["tile"] for event in async_result["prefetch"]["transitions"]] == staged
        assert sync_path.read_bytes() == async_path.read_bytes()

    failures = {
        "payload-crc-active":"indexed_checksum",
        "index-out-of-range-valid-crcs":"indexed_geometry",
        "zero-normal-valid-crcs":"indexed_geometry",
    }
    for stem, reason in failures.items():
        for held in (False, True):
            out = root / f"{stem}-{held}.png"
            if held:
                out.write_bytes(SENTINEL)
            bad = fixture / "variants" / f"{stem}.rzim"
            expect_error(indexed(engine, bad, route, out, "--prefetch"), reason, out, held)
    out = root / "cold-not-demanded.png"
    corrupt = fixture / "variants/unselected-payload-crc.rzim"
    no_cold = checked(indexed(engine, corrupt, route, out, "--prefetch"))
    comparison(control, no_cold)
    assert out.read_bytes() == control_png.read_bytes()
    flag = root / "CANCEL"
    flag.touch()
    for held in (False, True):
        out = root / f"cancel-{held}.png"
        if held:
            out.write_bytes(SENTINEL)
        expect_error(indexed(engine, atlas, route, out, "--prefetch", "--cancel-file", flag),
                     "indexed_cancelled", out, held)
    print(json.dumps({
        "async_transitions": sampled[-1],
        "attempts_to_observe_both": len(sampled),
        "positioned_bytes": actual["atlas"]["positioned_bytes"],
        "tile_misses": actual["atlas"]["tile_misses"],
        "tile_hits": actual["atlas"]["tile_hits"],
        "raw_cache_peak_bytes": actual["atlas"]["peak_raw_cache_bytes"],
        "positions": actual["atlas"]["read_ranges"],
        "fixture_sha256": authored["archive_sha256"],
        "png_sha256": digest(control_png.read_bytes()),
        "rgba_sha256": digest(rgba(ffmpeg, control_png)),
        "profile":actual["profile"],
        "no_speed_comparison": True,
    }, indent=2, sort_keys=True))


def path(s):
    return Path(s).resolve()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine", type=path)
    cli.add_argument("--baseline", type=path, required=True, help="issued R63 synchronous engine")
    cli.add_argument("--pre-indexed", type=path, required=True, help="old R57 direct CPU engine")
    cli.add_argument("--terrain", type=path, default=Path(__file__).resolve().parents[1]/"examples/terrain.scene.json")
    cli.add_argument("--ffmpeg", default="ffmpeg")
    cli.add_argument("--out", type=path, required=True)
    cli.add_argument("--only-red", action="store_true")
    opts = cli.parse_args()
    opts.out.mkdir(parents=True, exist_ok=False)
    verify(opts.engine, opts.baseline, opts.pre_indexed, opts.terrain, opts.ffmpeg,
           opts.out, opts.only_red)
