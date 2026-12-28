#!/usr/bin/env python3
"""Independent contracts, literal child JSON and filesystem witnesses."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from capture_cli_process import Child
import capture_weak_pc_pair as pair


def fifo(**updates):
    return {
        "ok": True, "command": "window-gpu", "backend": "wgpu_surface",
        "width": 128, "height": 72, "warmup_presents": 2, "successful_presents": 9,
        "geometry": {"meshes": 0, "vertices": 0, "triangles": 0},
        "present_mode": "Fifo", "window_backend": "win32", "surface_format": "Bgra8UnormSrgb",
        "adapter": "TOY device", "adapter_is_software": False,
        "logical_renderer_gpu_bytes": 4096,
        "process_rss_bytes": {"startup": 777, "uploaded": 778, "after_warmup":779,"after_run": 780},
        "monitor_refresh_hz": None, "physical_scanout_measured": False, "capture_readback": False,
        "swapchain_and_driver_memory_included": False,
        "metrics": {"measurement": "native FIFO queue-present return intervals; not compositor scanout",
                    "measured_presents": 7, "sample_intervals": 6, "elapsed_seconds": .12,
                    "present_queue_fps": 50.,
                    **{k: {"p50": 10., "p95": 20., "p99": 30., "max": 31.}
                       for k in ("frame_gap_ms","acquire_ms","submit_and_present_call_ms")}},
        **updates,
    }


def bindery():
    return Path(os.environ.get(
        "ROZZ_TEST_BINDERY",
        Path(__file__).resolve().parents[1]/"examples"/"daylight-bindery.scene.json",
    )).resolve()


def cpu_reply(cased, size):
    counts=dict(zip(pair.GEOMETRY_KEYS,pair.COUNTS[cased]))
    return {"ok":True,"command":"bench","backend":"software","width":128,"height":72,
            "frames":7,"warmup":2,"geometry":counts,"debug_assertions":False,"executable_bytes":size,
            "uncached_shadows":False,"generation_ms":2.,"warmup_ms":3.,"p50_ms":4.,"p95_ms":5.,
            "min_ms":2.,"max_ms":6.,"mean_ms":4.,"elapsed_ms":28.,
            "renderer_bytes":64,"renderer_bytes_after_warmup":63,
            "rss_bytes":101,"rss_bytes_after_warmup":100,
            "phase_timings":{"version":1,"scene_input_ms":.1}}


class CaptureContracts(unittest.TestCase):
    def test_fifo_projection_does_not_convert_queue_rate_to_display_speed(self):
        r=pair.checked_fifo(json.dumps(fifo()).encode(), cased="empty", width=128,height=72,warmup=2,frames=7)
        self.assertEqual(r["queue_present_intervals"]["queue_present_rate_per_second"],50.)
        self.assertEqual(r["logical_gpu_renderer_bytes_not_residency"],4096)
        self.assertEqual(r["process_resident_snapshots_bytes"]["after_warmup"],779)
        self.assertNotIn("fps", r)
        for obj in [fifo(physical_scanout_measured=True), fifo(width=True), fifo(capture_readback=True),
                    fifo(metrics={**fifo()["metrics"],"present_queue_fps": 74.}),
                    fifo(process_rss_bytes={"startup":-123})]:
            with self.assertRaises(pair.Problem):
                pair.checked_fifo(json.dumps(obj).encode(),cased="empty",width=128,height=72,warmup=2,frames=7)

    def test_typed_missing_window_cannot_hide_metrics_or_output(self):
        rec = {"ok":False,"error":{"code":"gpu_surface_window","path":"window-gpu","message":"no display"}}
        self.assertEqual(pair.fifo_unavailable(7,b"",json.dumps(rec).encode()),rec["error"])
        for code,stdout,payload in [(0,b"",rec),(1,b"{}",rec),(1,b"",{**rec,"fps":111.}),
                                    (1,b"", {"ok":False,"error":{**rec["error"],"code":"independent_io_error"}})]:
            with self.assertRaises(pair.Problem):
                pair.fifo_unavailable(code,stdout,json.dumps(payload).encode())
        with self.assertRaises(pair.Problem):
            pair.fifo_unavailable(1,b"",b'{"ok":false,"ok":true,"error":{}}')

    def test_system_memory_is_nullable_top_level_view_not_process_or_gpu_accounting(self):
        snap=pair.linux_memory("SwapTotal: 644 kB\nMemTotal: 16384 kB\nMemAvailable: 8192 kB\n")
        self.assertEqual(snap,{"total_physical_bytes":16777216,"available_physical_bytes":8388608})
        self.assertIsNone(pair.linux_memory("MemTotal: 100 kB\nMemAvailable: 101 kB\n"))
        self.assertIsNone(pair.linux_memory("MemTotal: 100 kB\nMemFree: 101 kB\n"))
        self.assertIsNone(pair.linux_memory("MemTotal: 100 kB\nMemTotal: 100 kB\nMemAvailable: 64 kB\n"))

    def test_windows_memory_layout_with_mocked_api_not_a_windows_measurement(self):
        class Api:
            def __call__(self, pointer):
                obj=pointer._obj
                self.size=ctypes.sizeof(obj)
                self.input_length=obj.length
                self.total_offset=type(obj).total_phys.offset
                obj.total_phys=67_108_864
                obj.avail_phys=18_427_904
                return 1
        query=Api()
        class Kernel:
            GlobalMemoryStatusEx=query
        with patch.object(ctypes,"WinDLL",return_value=Kernel(),create=True):
            basis,read=pair.system_reader("Windows")
            self.assertIn("GlobalMemoryStatusEx",basis)
            self.assertEqual(read(),{"total_physical_bytes":67_108_864,"available_physical_bytes":18_427_904})
        self.assertEqual((query.size,query.input_length,query.total_offset),(64,64,8))

    def test_capture_interval_samples_are_separate_from_child_report(self):
        sample={"total_physical_bytes":1234,"available_physical_bytes":1111}
        with tempfile.TemporaryDirectory() as td:
            reply,mem=pair.observed_child([sys.executable,"-B","-c","import time; time.sleep(.48)"],
                                          cwd=td,timeout=4,reader=lambda:sample.copy())
        self.assertEqual((reply.returncode,reply.stdout),(0,b""))
        self.assertEqual(mem["before_spawn"],sample)
        self.assertEqual(mem["after_exit"],sample)
        self.assertTrue(mem["sampler_finished"])
        self.assertTrue(1<=len(mem["capture_interval_samples"])<=pair.SYSTEM_POLL_LIMIT)
        self.assertTrue(all(x["total_physical_bytes"]==sample["total_physical_bytes"]
                            for x in mem["capture_interval_samples"]))

    def test_root_pair_order_alternates_and_remains_bounded(self):
        self.assertEqual(pair.pair_order(1), ("empty","bindery"))
        self.assertEqual(pair.pair_order(2), ("bindery","empty"))
        self.assertEqual(pair.pair_order(3), ("empty","bindery"))
        self.assertEqual(pair.BASELINE, (640,360,8,60))
        self.assertEqual(pair.EMPTY_DIGEST,"14b07df68936154df47519b30f3ed0cf61dadb833645d18639398b709fa692d6")
        self.assertRaises(pair.Problem, pair.checked_geometry, {"meshes":0,"vertices":0,"triangles":1}, "empty")
        self.assertRaises(pair.Problem, pair.checked_geometry, {"meshes":20,"vertices":738,"triangles":631}, "bindery")

    def test_atomic_publication_preserves_a_racing_writer_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/"candidate.json"
            def concurrent_writer():
                out.write_bytes(b"other writer")
            with self.assertRaises(pair.Problem) as ex:
                pair.publish(out, {"r":"candidate"}, concurrent_writer)
            self.assertEqual(ex.exception.code, "output_conflict")
            self.assertEqual(out.read_bytes(),b"other writer")
            self.assertEqual(list(Path(td).iterdir()),[out])
            out.unlink()
            with self.assertRaises(pair.Problem):
                pair.publish(out, {"r":"candidate"}, lambda: (_ for _ in ()).throw(pair.Problem("source_changed","late")))
            self.assertFalse(out.exists())
            self.assertEqual(list(Path(td).iterdir()),[])


    def test_partial_optional_fifo_pair_is_discarded_not_presented_as_complete(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/"probe.json"
            exe=Path(td)/("fake-local-program.exe" if os.name=="nt" else "fake-local-program")
            exe.write_bytes(b"synthetic only")
            opt=argparse.Namespace(profile="probe",fifo=True,pairs=2,timeout=1,bindery=bindery(),
                                   out=out,exe=exe,exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest())

            def fake(argv,**kwargs):
                if argv[1]=="bench":
                    row=cpu_reply("empty" if "--preset" in argv else "bindery",exe.stat().st_size)
                    return Child(0,json.dumps(row).encode(),b"",42),None
                if Path(argv[argv.index("--scene")+1]).name=="empty.scene.json":
                    return Child(0,json.dumps(fifo()).encode(),b"",42),None
                stop={"ok":False,"error":{"code":"gpu_surface_window","path":"window-gpu","message":"toy"}}
                return Child(1,b"",json.dumps(stop).encode(),42),None

            with patch.object(pair,"observed_child",side_effect=fake):
                reply=pair.run(opt)
            r=json.loads(out.read_bytes())
            self.assertEqual(reply["fifo_status"],"unavailable")
            self.assertEqual(len(r["cpu_offscreen"]["pairs"]),2)
            self.assertEqual(r["fifo_native_queue"]["pairs"],[])
            self.assertEqual(r["fifo_native_queue"]["failed_case"],"bindery")
            self.assertFalse(r["physical_weak_pc_verified"])
            self.assertIsNone(r["measured_monitor_fps"])
            self.assertIsNone(r["measured_dedicated_vram_bytes"])

    @unittest.skipIf(os.name=="nt","POSIX shebang for the toy child")
    def test_actual_subprocess_debug_toy_has_no_memory_or_timing_output_fields(self):
        with tempfile.TemporaryDirectory(prefix="Rozz debug toy ") as td:
            td=Path(td)
            out=td/"function-only.json"
            exe=td/"toy-cli"
            exe.write_text("#!"+sys.executable+"\n"+"""import json,sys
args=sys.argv[1:]
def get(k):
    return int(args[args.index(k)+1])
n=(0,0,0) if "--preset" in args else (20,738,632)
print(json.dumps(dict(ok=True, command="bench", backend="software",
                      width=get("--width"),height=get("--height"),frames=get("--frames"),
                      warmup=get("--warmup"),debug_assertions=True,
                      phase_timings=dict(version=1,scene_input_ms=.1),
                      p50_ms=1,p95_ms=2,generation_ms=.4,warmup_ms=.6,
                      rss_bytes=7,rss_bytes_after_warmup=9,
                      geometry=dict(zip(("meshes","vertices","triangles"),n)))))
""",encoding="utf-8")
            exe.chmod(0o700)
            base=[sys.executable,"-B",str(Path(pair.__file__).resolve()),
                  "--exe",str(exe),"--bindery",str(bindery()),"--profile","smoke"]
            valid=hashlib.sha256(exe.read_bytes()).hexdigest()
            q=subprocess.run([*base,"--exe-sha256",valid,"--out",str(out)],capture_output=True,timeout=8)
            self.assertEqual(q.returncode,0,q.stderr)
            row=json.loads(out.read_bytes())
            self.assertEqual(row["purpose"],"function_only_no_timing_or_memory")
            for r in row["cpu_offscreen"]["pairs"]:
                self.assertEqual(set(r["cases"]["empty"]),{"geometry","debug_assertions"})
                self.assertEqual(set(r["cases"]["bindery"]),{"geometry","debug_assertions"})
            self.assertIsNone(row["host"]["system_memory_counter_basis"])
            self.assertFalse(row["physical_weak_pc_verified"])
            old=out.read_bytes()
            q=subprocess.run([*base,"--exe-sha256",valid,"--out",str(out)],capture_output=True,timeout=8)
            self.assertNotEqual(q.returncode,0)
            self.assertEqual(json.loads(q.stderr)["error"]["code"],"output_conflict")
            self.assertEqual(old,out.read_bytes())
            second=td/"invalid-pin.json"
            q=subprocess.run([*base,"--exe-sha256","0"*64,"--out",str(second)],capture_output=True,timeout=8)
            self.assertNotEqual(q.returncode,0)
            self.assertEqual(json.loads(q.stderr)["error"]["code"],"input_pin")
            self.assertFalse(second.exists())


if __name__=="__main__":
    unittest.main()
