"""Check real Wave-arm GLBs and historical routes using an independent NumPy skin evaluator."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from verify_jaw_clip import attrs, read

ROOT = Path(__file__).resolve().parents[1]
MODES = (("forearm", "WaveForearm", "lowerarm02.R"), ("wrist", "WaveWrist", "wrist.R"))
CPU_KEYS = (0, 39, 52, 78, 104, 117, 156)
HOOK_KEY_POSITIONS = (*CPU_KEYS, 38.49, 51.49, 52.49, 64.49, 91.49, 103.49, 104.49, 117.49)
ORIGIN = (1.25, 0.375, -0.625)


def cli(exe, *arguments, error=None):
    out = subprocess.run([exe, *map(str, arguments)], capture_output=True, timeout=20)
    if error is not None:
        assert out.returncode == 1 and not out.stdout, (arguments, out)
        data = json.loads(out.stderr)["error"]
        assert data["code"] == error, (arguments, data)
        return data
    assert out.returncode == 0 and not out.stderr, (arguments, out)
    return json.loads(out.stdout)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def max_error(v):
    return float(np.linalg.norm(v, axis=-1).max())


def multiply(a, b):
    ax, aw = a[..., :3], a[..., 3:4]
    bx, bw = b[..., :3], b[..., 3:4]
    return np.concatenate((aw*bx + bw*ax + np.cross(ax, bx),
                           aw*bw - np.sum(ax*bx, axis=-1, keepdims=True)), axis=-1)


def matrix(q):
    x,y,z,w = unit(q)
    return np.array(((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)),
                     (2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)),
                     (2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y))))


class Wave:
    def __init__(self, path):
        self.doc, blob = read(path)
        assert len(self.doc["meshes"]) == len(self.doc["skins"]) == len(self.doc["animations"]) == 1
        self.nodes = self.doc["nodes"]
        mesh = self.doc["meshes"][0]["primitives"][0]
        self.skin = self.doc["skins"][0]
        self.joints = self.skin["joints"]
        self.ids = {self.nodes[i]["name"]: i for i in self.joints}
        assert len(self.ids) == len(self.joints) == 163
        bits = mesh["attributes"]
        access = lambda index, dtype=np.float64: np.array(attrs(self.doc, blob, index), dtype=dtype)
        self.geometry = {k:access(bits[k], np.uint16 if k == "JOINTS_0" else np.float32)
                         for k in ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0")}
        self.geometry["indices"] = access(mesh["indices"], np.uint32)
        self.geometry["inverse"] = access(self.skin["inverseBindMatrices"], np.float32)
        assert self.geometry["POSITION"].shape == (13380,3)
        assert self.geometry["indices"].shape == (26756*3,1)
        self.inverse = self.geometry["inverse"].reshape(-1,4,4).transpose(0,2,1)
        self.p4 = np.c_[self.geometry["POSITION"],np.ones(13380)]
        self.n4 = np.c_[self.geometry["NORMAL"],np.zeros(13380)]
        self.action = self.doc["animations"][0]
        self.tracks = {}
        times = None
        for c in self.action["channels"]:
            name = self.nodes[c["target"]["node"]]["name"]
            key = name, c["target"]["path"]
            sampler = self.action["samplers"][c["sampler"]]
            assert sampler["interpolation"] == "LINEAR" and key not in self.tracks
            clock = access(sampler["input"]).ravel()
            if times is not None:
                assert np.array_equal(times, clock)
            times = clock
            self.tracks[key] = access(sampler["output"], np.float32)
        self.times = times
        assert len(times) == 157 and np.all(np.diff(times)>0)
        assert times[0] == 0. and abs(times[-1]-2.6)<1e-6

    def sample(self, node, kind, frame):
        v = self.tracks.get((self.nodes[node]["name"], kind))
        if v is None:
            return np.asarray(self.nodes[node][kind])
        i = int(frame)
        f = frame - i
        a = v[i].astype(np.float64)
        if not f:
            return a
        b = v[i+1].astype(np.float64)
        if kind == "rotation":
            d = float(a@b)
            if d < 0:
                b, d = -b, -d
            if d < .9995:
                theta = np.arccos(np.clip(d,-1,1))
                return (np.sin((1-f)*theta)*a+np.sin(f*theta)*b)/np.sin(theta)
        return a+f*(b-a)

    def vertices(self, frame):
        globals_ = {}
        stack = [(self.skin["skeleton"], np.eye(4))]
        for i,parent in stack:
            a = np.eye(4)
            a[:3,:3] = matrix(self.sample(i,"rotation",frame))
            a[:3,3] = self.sample(i,"translation",frame)
            globals_[i] = parent@a
            stack.extend((c,globals_[i]) for c in self.nodes[i].get("children", ()))
        joints = self.geometry["JOINTS_0"]
        weights = self.geometry["WEIGHTS_0"]
        palette = np.asarray([globals_[i]@b for i,b in zip(self.joints,self.inverse)])[joints]
        p = np.einsum("vfij,vj,vf->vi",palette,self.p4,weights)[:,:3]
        n = unit(np.einsum("vfij,vj,vf->vi",palette,self.n4,weights)[:,:3])
        return p,n,globals_

    def support(self, name):
        chain = [self.ids[name]]
        for i in chain:
            chain.extend(self.nodes[i].get("children",()))
        return np.any((self.geometry["WEIGHTS_0"]>0) & np.isin(self.geometry["JOINTS_0"],
                       [self.joints.index(i) for i in chain]), axis=1)


def verify_mode(stock, candidate, case, axis, cpu=None):
    mode,clip,joint = case
    assert candidate.action["name"] == clip
    for k in ("nodes","scenes","skins","meshes","materials"):
        assert candidate.doc[k] == stock.doc[k], k
    for k,v in stock.geometry.items():
        assert candidate.geometry[k].tobytes() == v.tobytes(), k
    key = joint,"rotation"
    assert set(candidate.tracks) == set(stock.tracks)|{key}
    for k,v in stock.tracks.items():
        if k != key:
            assert candidate.tracks[k].tobytes() == v.tobytes(), k
    assert np.array_equal(candidate.times,stock.times)
    before = np.array([stock.sample(stock.ids[joint],"rotation",k) for k in range(157)])
    q = candidate.tracks[key].astype(np.float64)
    u = stock.times/stock.times[-1]
    half = np.deg2rad(10.*8/(3*np.sqrt(3))*np.sin(2*np.pi*u)*np.sin(np.pi*u)**2)/2
    expected = unit(multiply(before, np.c_[np.outer(np.sin(half),axis),np.cos(half)]))
    errs = np.minimum(np.linalg.norm(q-expected,axis=1),np.linalg.norm(q+expected,axis=1))
    assert errs.max()<4e-7 and np.array_equal(q[0],q[-1]) and np.array_equal(q[0],before[0]), errs.max()
    assert abs(np.linalg.norm(q[52]-before[52])-2*np.sin(np.deg2rad(2.5)))<2e-7
    assert abs(np.linalg.norm(q[104]-before[104])-2*np.sin(np.deg2rad(2.5)))<2e-7
    fore = stock.support("lowerarm02.R")
    wrist = stock.support("wrist.R")
    only = fore&~wrist
    assert (fore.sum(),wrist.sum(),only.sum()) == (1769,1685,84)
    mask = fore if mode=="forearm" else wrist
    target = stock.ids[joint]
    pivots = [stock.ids[x] for x in ("lowerarm01.R","lowerarm02.R","wrist.R")]
    tris = stock.geometry["indices"].reshape(-1,3)
    affected = tris[np.any(mask[tris],axis=1)]
    def normals(v):
        a,b,c = v[affected].transpose(1,0,2)
        return np.cross(b-a,c-a)
    cpu_error = [0.,0.]
    centre_error = axis_error = exclusive = movement = 0.
    for k in HOOK_KEY_POSITIONS:
        p0,n0,w0 = stock.vertices(k)
        p,n,w = candidate.vertices(k)
        assert np.array_equal(p[~mask],p0[~mask]) and np.array_equal(n[~mask],n0[~mask])
        a,b = normals(p0),normals(p)
        assert np.all(np.einsum("ij,ij->i",a,b)>0)
        assert np.all(np.linalg.norm(b,axis=1)>0.01*np.linalg.norm(a,axis=1))
        exclusive = max(exclusive,max_error(p[only]-p0[only]))
        movement = max(movement,max_error(p-p0))
        centre_error = max(centre_error,*[max_error(w[i][:3,3]-w0[i][:3,3]) for i in pivots])
        axis_error = max(axis_error,max_error(w[target][:3,:3]@axis-w0[target][:3,:3]@axis))
        if cpu is not None and k in CPU_KEYS:
            raw = cpu[CPU_KEYS.index(k)]
            for i,e in enumerate((p-raw[:,:3],n-raw[:,3:])):
                cpu_error[i] = max(cpu_error[i],max_error(e))
    assert centre_error < 3e-8 and axis_error < 3e-7, (centre_error,axis_error)
    assert movement > .012 and ((exclusive>.0027) if mode=="forearm" else exclusive==0.), exclusive
    assert max(cpu_error) < 2e-6, cpu_error
    print(f"{clip}: 157 keys, no changed bind bytes or unrelated local tracks; "
          f"max pivot {centre_error:.3g} m, axis {axis_error:.3g}, "
          f"exclusive motion {exclusive*1000:.5g} mm")
    if cpu is not None:
        print(f"{clip}: 7 x 13,380 actual CPU versus CLI GLB vertices/normals; errors {cpu_error}")


def verify(exe, old, work, cpu):
    scene = json.loads((ROOT/"examples"/"human.scene.json").read_text())
    scene["objects"][0]["position"] = ORIGIN
    inp = work/"translated.scene.json"
    inp.write_text(json.dumps(scene))
    actor = ["--scene", inp, "--actor", "adult_manikin"]
    # Independent prior binary references bind axes and legacy routes.
    r = cli(old,"inspect-rig",*actor)["rig"]
    joints = {x["name"]:x for x in r["joints"]}
    for clip in ("idle","walk","run","wave","jaw"):
        args = ["export-animation",*actor,"--clip",clip,"--fps","60","--out"]
        a,b = work/f"old-{clip}.glb",work/f"new-{clip}.glb"
        cli(old,*args,a)
        cli(exe,*args,b)
        assert a.read_bytes()==b.read_bytes(),clip
    cfg = ROOT/"examples"/"human-nose.commands.json"
    bent = work/"bent.scene.json"
    cli(old,"apply","--scene",inp,"--commands",cfg,"--out",bent)
    saved = work/"saved.scene.json"
    cmd = work/"saved.commands.json"
    cmd.write_text(json.dumps({"version":1,"commands":[{"op":"set_joint_pose","id":"adult_manikin",
                   "pose":{"joint":"lowerarm01.R","axis":[0,0,1],"angle_deg":15,
                           "base_clip":"wave","base_seconds":0.48749998}}]}))
    cli(old,"apply","--scene",inp,"--commands",cmd,"--out",saved)
    for key,file,opts in (("named-wave",bent,["--clip","wave","--bake-point-bend","nose"]),
                          ("named-jaw",bent,["--clip","jaw","--bake-point-bend","nose"]),
                          ("saved",saved,["--saved-joint-pose"])):
        args = ["export-animation","--scene",file,"--actor","adult_manikin",*opts,"--out"]
        a,b = work/f"old-{key}.glb",work/f"new-{key}.glb"
        x,y = cli(old,*args,a),cli(exe,*args,b)
        assert a.read_bytes()==b.read_bytes(),key
        assert x.get("point_bend_bake")==y.get("point_bend_bake")
    ref = Wave(work/"old-wave.glb")
    fore = unit(np.array(ref.nodes[ref.ids["wrist.R"]]["translation"]))
    wrist = joints["wrist.R"]
    palm = unit(np.subtract(wrist["bind_tail_object_m"],wrist["bind_head_object_m"]))
    for ix, (case, axis) in enumerate(zip(MODES,(fore,palm))):
        mode,_,joint = case
        out = work/f"{mode}.glb"
        result = cli(exe,"export-animation",*actor,"--clip","wave","--fps","60","--wave-arm-mode",mode,
                     "--out",out)
        assert len(result["wave_arm"]["axis"])==3
        assert max_error(result["wave_arm"]["axis"]-axis)<2e-7 and result["wave_arm"]["joint"]==joint
        verify_mode(ref,Wave(out),case,axis,None if cpu is None else cpu[ix])
    print("All five stock clips, both named bind bakes and old saved-joint pose exact against incumbent.")


def main():
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("--binary",required=True,type=Path)
    parse.add_argument("--old",required=True,type=Path)
    parse.add_argument("--cpu",type=Path,help="optional f32 full-vertex dump from the dedicated Rust test")
    parse.add_argument("--work",type=Path,help="optional new directory to retain outputs")
    args=parse.parse_args()
    binary,old=args.binary.resolve(strict=True),args.old.resolve(strict=True)
    print("Incumbent SHA256",hashlib.sha256(old.read_bytes()).hexdigest())
    cpu=None if args.cpu is None else np.fromfile(args.cpu,dtype="<f4").reshape(2,len(CPU_KEYS),13380,6)
    if args.work is None:
        with tempfile.TemporaryDirectory(prefix="rozz-wave-arm-") as d:
            verify(binary,old,Path(d),cpu)
    else:
        args.work.mkdir(mode=0o700)
        verify(binary,old,args.work.resolve(),cpu)


if __name__ == "__main__":
    main()
