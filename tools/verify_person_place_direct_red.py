#!/usr/bin/env python3
"""Frozen NEW-entry check on the supplied R2 travel asset; not a composed oracle."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

BASE="c2cc2e62b024e6853d07c98165c10f03b0607aea6bdd8a0eabb838ccf2635801"
TRAVEL="c2d46d21d4b8659b3991f595e4b3a7777389ec4124b957a5a84ffc00fbf8a9cf"
ROUTE="render-person-place"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def red(engine,asset,scene,atlas,room):
    assert sha(engine)==BASE and sha(asset)==TRAVEL
    room.mkdir()
    cmd=[engine,ROUTE,"--asset",asset,"--scene",scene,"--height-atlas",atlas,"--out"]
    results=[]
    for path,sentinel in [(room/"missing.png",None),(room/"exists.png",b"old R130 data")]:
        if sentinel is not None:
            path.write_bytes(sentinel)
        proc=subprocess.run([*cmd,path],capture_output=True,timeout=10)
        fault=json.loads(proc.stderr)
        assert proc.returncode==1 and not proc.stdout and not fault["ok"],proc
        assert (fault["error"]["code"],fault["error"]["path"])==("usage",ROUTE),fault
        assert path.read_bytes()==sentinel if sentinel is not None else not path.exists()
        results.append({"existing_sentinel":sentinel is not None,"refusal":fault["error"]})
    out=room/"new-route-red.json"
    out.write_text(json.dumps({"frozen_r130_sha256":BASE,"travel_asset_sha256":TRAVEL,
        "scene_sha256":sha(scene),"atlas_sha256":sha(atlas),"proofs":results,
        "scope":"new route absence only; separate from independent composition"},indent=2)+"\n")
    print(sha(out),out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('engine','asset','scene','atlas','new_room'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    red(a.engine.resolve(strict=True),a.asset.resolve(strict=True),a.scene.resolve(strict=True),
        a.atlas.resolve(strict=True),a.new_room.resolve())
