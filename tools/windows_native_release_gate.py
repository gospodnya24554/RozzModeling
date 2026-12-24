#!/usr/bin/env python3
"""Build, bind, and smoke a fresh native MSVC package on an approved Windows x64 runner."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import zipfile

if __package__:
    from . import reference_scene_png as png
    from . import windows_release_receipt as receipt
else:
    # -I drops the script directory as well as environment/user imports.
    # Admit precisely these trusted checkout tools, not cwd or the package.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import reference_scene_png as png
    import windows_release_receipt as receipt

ROOT = Path(__file__).resolve().parents[1]
TARGET = 'x86_64-pc-windows-msvc'
GATE_SCHEMA = 'rozz-windows-native-gate-v1'
BINDERY = 'examples/daylight-bindery.scene.json'
RESULT = 'WindowsNativeGate.json'
MIB = 1024 * 1024
SMOKE_LIMIT = 256 * 1024
BUILD_LIMIT = 16 * MIB
SIZE = (320, 180)
BOX_SCRIPT = 'box "rozz-native-gate" { size: [1m, 1m, 1m] position: [0, 0.5m, 0] }\n'
BOX_GEOMETRY = {'meshes': 1, 'vertices': 24, 'triangles': 12}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def check_machines(pointer_size, process, native):
    need((pointer_size, process, native) == (8, 0, 0x8664), 'native Windows AMD64 required (no WOW64 or ARM64 emulation)')


def require_windows():
    need(sys.platform == 'win32', 'native Windows AMD64 required; no link or smoke attempted')
    # Microsoft IsWow64Process2: query only our own current process. The
    # native machine is distinct from the architecture of an emulated EXE.
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    get_process = k32.GetCurrentProcess
    get_process.argtypes = []
    get_process.restype = ctypes.c_void_p
    query = k32.IsWow64Process2
    query.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ushort), ctypes.POINTER(ctypes.c_ushort)]
    query.restype = ctypes.c_int
    process, native = ctypes.c_ushort(), ctypes.c_ushort()
    if not query(get_process(), ctypes.byref(process), ctypes.byref(native)):
        raise ctypes.WinError(ctypes.get_last_error())
    check_machines(struct.calcsize('P'), process.value, native.value)
    version = sys.getwindowsversion()
    return {'native_machine': 'AMD64', 'process_machine': 'native',
            'windows_version': [version.major, version.minor, version.build],
            'python_version': '.'.join(map(str, sys.version_info[:3]))}


def file_bytes(path, limit):
    before = receipt._checked_stat(path, False)
    need(0 < before.st_size <= limit, f'{path.name}: expected a nonempty file within {limit} bytes')
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        fd = os.fstat(stream.fileno())
        need(receipt._same_open_file(before, fd), f'{path.name}: changed before reading')
        data = stream.read(limit + 1)
        need(receipt._stat_stamp(fd) == receipt._stat_stamp(os.fstat(stream.fileno())), f'{path.name}: changed while reading')
    after = receipt._checked_stat(path, False)
    need(len(data) == before.st_size and receipt._stat_stamp(before) == receipt._stat_stamp(after),
         f'{path.name}: changed while reading')
    return data


def file_pin(path, limit):
    data = file_bytes(path, limit)
    return {'bytes': len(data), 'sha256': sha_bytes(data)}


def json_object(raw):
    def unique(pairs):
        obj = dict(pairs)
        need(len(obj) == len(pairs), 'duplicate JSON key')
        return obj

    def no_constant(name):
        raise ValueError(f'not a finite JSON constant: {name}')

    obj = json.loads(raw.decode('utf-8'), object_pairs_hook=unique, parse_constant=no_constant)
    need(isinstance(obj, dict), 'expected one UTF-8 JSON object')
    return obj


def run_step(label, argv, cwd, *, env=None, timeout=40, limit=SMOKE_LIMIT, clean=False):
    # Stdlib temporary files avoid unbounded pipes in the parent and keep raw
    # bytes; output is bounded before parsing. No shell is ever used here.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        p = subprocess.run([os.fspath(arg) for arg in argv], cwd=cwd, env=env,
                           stdin=subprocess.DEVNULL, stdout=out, stderr=err, timeout=timeout, shell=False)
        need(out.tell() <= limit and err.tell() <= limit, f'{label}: capture exceeds {limit} bytes')
        out.seek(0)
        err.seek(0)
        stderr = err.read(limit)
        if p.returncode != 0 or (clean and stderr):
            raise ValueError(f'{label}: exit {p.returncode}; ' + stderr[:512].decode('utf-8', errors='replace').strip())
        return out.read(limit)


def check_toolchain_host(raw):
    hosts = [line.partition(': ')[2] for line in raw.decode('utf-8').splitlines() if line.startswith('host: ')]
    need(hosts == [TARGET], 'rustc host must be x86_64-pc-windows-msvc')
    return hosts[0]


def msvc_environment(env):
    deny = {'RUSTC', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER', 'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS',
            'CARGO_BUILD_RUSTC', 'CARGO_BUILD_RUSTC_WRAPPER', 'CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER',
            'CARGO_BUILD_RUSTFLAGS', 'CARGO_BUILD_TARGET', 'CL', '_CL_', 'LINK', '_LINK_'}
    for key, value in env.items():
        key = key.upper()
        need(not value or (key not in deny and not key.startswith(('CARGO_TARGET_', 'CARGO_PROFILE_RELEASE_'))),
             f'unsupported build override: {key}')
    tools = Path(env.get('VCToolsInstallDir', ''))
    sdk = Path(env.get('WindowsSdkDir', ''))
    version = env.get('WindowsSDKVersion', '').rstrip('\\/')
    need(tools.is_absolute() and sdk.is_absolute() and re.fullmatch(r'\d+(?:\.\d+){2,3}', version),
         'use the x64 Visual Studio Native Tools environment (VC toolset and Windows SDK required)')
    link = (tools / 'bin' / 'Hostx64' / 'x64' / 'link.exe').resolve(strict=True)
    winlib = sdk / 'Lib' / version / 'um' / 'x64' / 'kernel32.lib'
    profile = {'vc_toolset': tools.name, 'windows_sdk': version,
               'linker': file_pin(link, 32 * MIB), 'sdk_kernel32_library': file_pin(winlib, 32 * MIB)}
    return dict(env, CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=str(link)), link, winlib, profile


def check_cargo_artifact(raw, expected, package_id, features):
    matches, finished = [], []
    for line in raw.splitlines():
        if not line.startswith(b'{'):
            continue  # Cargo can interleave ordinary tool output; it is not evidence.
        row = json_object(line)
        if row.get('reason') == 'build-finished':
            finished.append(row.get('success'))
        elif row.get('reason') == 'compiler-artifact' and row.get('package_id') == package_id:
            if row.get('target', {}).get('name') == 'rozzmodeling' and row['target'].get('kind') == ['bin']:
                matches.append(row)
    need(len(matches) == 1 and len(finished) == 1 and finished[0] is True, 'missing, ambiguous or failed Cargo bin link record')
    row = matches[0]
    profile = row.get('profile', {})
    exe = row.get('executable')
    need(row.get('fresh') is False and profile.get('opt_level') == '3' and profile.get('test') is False
         and profile.get('debug_assertions') is False and set(row.get('features', ())) == features
         and isinstance(exe, str) and Path(exe).is_absolute(),
         'Cargo artifact does not prove a fresh matching optimized executable')
    try:
        matched = Path(exe).resolve(strict=True) == expected.resolve(strict=True)
    except OSError as e:
        raise ValueError('Cargo artifact executable path is not a real matching file') from e
    need(matched, 'Cargo artifact is not the selected MSVC target executable')
    return {'path': f'{TARGET}/release/rozzmodeling.exe', 'fresh': False, 'opt_level': '3',
            'debug_assertions': False, 'features': sorted(features), 'cargo_stdout_sha256': sha_bytes(raw)}


def check_pe64(raw):
    need(len(raw) >= 64 and raw[:2] == b'MZ', 'missing x64 PE header')
    pe = struct.unpack_from('<I', raw, 60)[0]
    need(64 <= pe <= len(raw)-26 and raw[pe:pe+6] == b'PE\x00\x00\x64\x86', 'expected AMD64 Windows executable')
    characteristics = struct.unpack_from('<H', raw, pe+22)[0]
    opt = struct.unpack_from('<H', raw, pe+24)[0]
    need(opt == 0x20b and characteristics & 2 and not characteristics & 0x2000, 'expected a linked PE32+ application, not a DLL')


def extract_bound_package(path, expected, build_receipt, destination):
    package = file_bytes(path, receipt.MAX_PACKAGE)
    need(sha_bytes(package) == expected, 'package SHA-256 mismatch before extraction')
    # Verify with existing canonical ZIP/name/member/receipt checks first. The
    # already hashed in-memory bytes, never a later open, are extracted.
    verified = receipt.verify_package(path, expected)
    need(verified['receipt'] == build_receipt, 'package BuildReceipt differs from staged native link')
    destination.mkdir()
    with zipfile.ZipFile(io.BytesIO(package)) as archive:
        archive.extractall(destination)
    return destination / 'RozzModeling'


def smoke_env(env, temporary):
    upper = {k.upper(): v for k,v in env.items()}
    root = PureWindowsPath(upper.get('SYSTEMROOT', ''))
    need(root.is_absolute(), 'native smoke requires an absolute SystemRoot')
    return {'SystemRoot': str(root), 'WINDIR': str(root), 'PATH': str(root/'System32')+';'+str(root),
            'TEMP': str(temporary), 'TMP': str(temporary), 'SYSTEMDRIVE': root.drive,
            'PYTHONUTF8': '1', 'PYTHONNOUSERSITE': '1'}


def check_glb(raw, *, walk):
    need(len(raw) >= 28 and struct.unpack_from('<4sII',raw) == (b'glTF',2,len(raw)), 'invalid smoke GLB header')
    length, kind = struct.unpack_from('<I4s',raw,12)
    at = 20 + length
    need(kind == b'JSON' and 0 < length <= MIB and length % 4 == 0 and at+8 <= len(raw), 'invalid smoke GLB JSON chunk')
    doc = json_object(raw[20:at])
    n, tag = struct.unpack_from('<I4s',raw,at)
    buffers = doc.get('buffers')
    need(tag == b'BIN\x00' and n > 0 and n%4 == 0 and at+8+n == len(raw)
         and isinstance(buffers,list) and len(buffers)==1 and 'uri' not in buffers[0]
         and type(buffers[0].get('byteLength')) is int and n-3<=buffers[0]['byteLength']<=n,
         'invalid smoke GLB embedded binary chunk')
    meshes = doc.get('meshes')
    need(doc.get('asset',{}).get('version')=='2.0' and isinstance(meshes,list) and len(meshes)>0, 'smoke GLB has no glTF 2.0 mesh')
    result={'sha256':sha_bytes(raw),'bytes':len(raw),'meshes':len(meshes)}
    if walk:
        skins, anims, nodes = (doc.get(k) for k in ('skins','animations','nodes'))
        need(isinstance(skins,list) and len(skins)==1 and isinstance(anims,list) and len(anims)==1 and isinstance(nodes,list),
             'expected one canonical skin and Walk animation')
        joints=skins[0].get('joints')
        need(isinstance(joints,list) and len(joints)==163 and all(type(i) is int and 0<=i<len(nodes) for i in joints)
             and len(set(joints))==163 and anims[0].get('name')=='Walk' and anims[0].get('channels'),
             'invalid Walk animation or canonical joint table')
        result.update(clip='Walk',joints=163)
    else:
        need(len(meshes)==1 and not doc.get('animations') and not doc.get('skins'), 'expected scripted single static box export')
    return result


def sdk_probe(exe, batch_path):
    # Isolated Python worker started on a timeout; import only from the
    # trusted source tree. No provider, credentials, or network transport.
    sys.path.insert(0,str(ROOT))
    from sdk.mcp_client import McpClient, McpError
    with McpClient(exe,preset='empty',protocol_version=McpClient.MODERN_PROTOCOL_VERSION,timeout=10) as client:
        state=client.scene_open()
        sid=state['scene_id']
        before=client.scene_inspect(sid,full=True)
        need(state['revision']==0 and before['scene']['objects']==[], 'SDK did not open an empty revision zero')
        batch=json_object(file_bytes(batch_path,SMOKE_LIMIT))
        bad={'version':1,'commands':[*batch['commands'],{'op':'delete_object','id':'absent-rozz-native-gate'}]}
        try:
            client.scene_apply(sid,0,bad)
        except McpError as e:
            need(isinstance(e.detail,dict) and e.detail.get('code')=='unknown_id', 'wrong local SDK rollback diagnostic')
        else:
            raise ValueError('SDK applied an invalid batch')
        need(client.scene_inspect(sid,full=True)==before, 'SDK scene/revision changed after rollback')
        applied=client.scene_apply(sid,0,batch)
        after=client.scene_inspect(sid,full=True)
        need(applied['revision']==after['revision']==1 and [o['id'] for o in after['scene']['objects']]==['rozz-native-gate'],
             'SDK did not commit exactly the expected local object')
        need(client.scene_close(sid).get('closed') is True, 'SDK did not close the temporary scene')
    return {'protocol':McpClient.MODERN_PROTOCOL_VERSION,'revision':1,'rollback_checked':True,'objects':1,'local_stdio_only':True}


def smoke(exe, installed, scratch, version):
    scratch.mkdir()
    return _smoke_workload(exe, installed, scratch, version, smoke_env(os.environ,scratch))


def _smoke_workload(exe, installed, scratch, version, env):
    """Functional CLI workload and decoders only; this cannot publish a native receipt."""
    artifacts={}

    def invoke(command,*args):
        raw=run_step(command,[exe,command,*args],scratch,env=env,clean=True)
        if command=='--version':
            need(raw.decode('utf-8').strip()==f'rozzmodeling {version}', 'unexpected installed binary version')
            return
        value=json_object(raw)
        need(value.get('ok') is True and value.get('command')==command,f'unexpected {command} reply')
        return value

    def capsule(name,*opts):
        file=scratch/f'{name} кадр.png'
        row=invoke('render',*opts,'--backend','cpu','--width',str(SIZE[0]),'--height',str(SIZE[1]),'--out',file)
        pin,samples,_=png.decoded_reference_rgb(file_bytes(file,2*MIB),*SIZE)
        g=row.get('geometry',{})
        need((row.get('backend'),row.get('width'),row.get('height'))==('software',*SIZE)
             and len(samples)==SIZE[0]*SIZE[1]*3 and pin['channels']==3 and row.get('output_bytes')==pin['png_bytes']
             and all(type(g.get(k)) is int and (g[k]==0 if name=='empty' else g[k]>0) for k in BOX_GEOMETRY),
             f'wrong {name} CPU PNG, backend or geometry')
        artifacts[name]={'png':pin,'counts':{k:g[k] for k in BOX_GEOMETRY}}
        if name=='bindery':
            need(pin['nonuniform'], 'Bindery smoke frame has no visible variation')

    invoke('--version')
    capsule('empty','--preset','empty')
    capsule('bindery','--scene',installed/BINDERY)
    script=scratch/'проба сцены.rozz'
    script.write_bytes(BOX_SCRIPT.encode('ascii'))
    batch,scene,mesh,walk=(scratch/n for n in ('сборка команд.json','готовая сцена.json','коробка.glb','ходьба.glb'))
    compile_report=invoke('compile','--script',script,'--out',batch)
    raw_batch=file_bytes(batch,SMOKE_LIMIT)
    b=json_object(raw_batch)
    cmds=b.get('commands')
    need(type(b.get('version')) is int and b['version']==1 and isinstance(cmds,list) and len(cmds)==1
         and cmds[0].get('op')=='create_object' and cmds[0].get('object',{}).get('id')=='rozz-native-gate'
         and compile_report.get('output_bytes')==len(raw_batch),'unexpected compiled smoke batch')
    invoke('apply','--preset','empty','--commands',batch,'--out',scene)
    inspected=invoke('inspect','--scene',scene)
    shape=inspected.get('geometry',{})
    native=json_object(file_bytes(scene,SMOKE_LIMIT))
    need(all(shape.get(k)==v for k,v in BOX_GEOMETRY.items())
         and [o.get('id') for o in native.get('objects',[]) if isinstance(o,dict)]==['rozz-native-gate']
         and inspected.get('scene')==native,'scripted saved project does not reopen with the expected box')
    static_row=invoke('export','--scene',scene,'--out',mesh)
    walk_row=invoke('export-animation','--preset','human','--clip','walk','--out',walk)
    artifacts['scripted_box']={'batch_sha256':sha_bytes(raw_batch),'native':file_pin(scene,SMOKE_LIMIT),
                              'glb':check_glb(file_bytes(mesh,8*MIB),walk=False)}
    artifacts['human_walk']=check_glb(file_bytes(walk,8*MIB),walk=True)
    need(static_row.get('output_bytes')==artifacts['scripted_box']['glb']['bytes'] and walk_row.get('joints')==163
         and walk_row.get('clip')=='Walk' and walk_row.get('output_bytes')==artifacts['human_walk']['bytes'],
         'reported exports do not match the saved GLBs')
    rpc=run_step('local SDK stdio',[sys.executable,'-I','-B',Path(__file__).resolve(),'_sdk-probe',exe,batch],
                 scratch,env=env,clean=True)
    artifacts['sdk']=json_object(rpc)
    need(artifacts['sdk']=={'protocol':'2026-07-28','revision':1,'rollback_checked':True,'objects':1,'local_stdio_only':True},
         'unexpected portable SDK smoke reply')
    return artifacts


@contextmanager
def deliver_to(out):
    # Only the native gate calls the success path: Windows rename cannot
    # replace an existing target. Failures remove private staging only.
    need(not os.path.lexists(out), 'choose a new output directory; nothing is overwritten')
    staged = Path(tempfile.mkdtemp(prefix='Rozz verified private ', dir=out.parent))
    try:
        yield staged
        need(not os.path.lexists(out), 'output directory appeared during the gate')
        os.rename(staged, out)
    finally:
        shutil.rmtree(staged, ignore_errors=True)


def gate(out, expected, commit):
    host=require_windows()
    need(receipt.SHA256.fullmatch(expected) is not None, 'expected canonical source SHA-256 must be lowercase hex')
    out=out.expanduser().absolute()
    need(not os.path.lexists(out), 'choose a new output directory; nothing is overwritten')
    receipt._checked_stat(out.parent, True)
    need(out != ROOT and not out.resolve().is_relative_to(ROOT), 'output must be outside the pinned source tree')
    need(receipt.source_sha256(ROOT)==expected,'source tree SHA-256 mismatch before build')
    if commit is not None:
        need(re.fullmatch(r'[0-9a-f]{40}',commit) is not None,'expected Git commit must be 40 lowercase hex digits')
        observed=run_step('git source',['git','rev-parse','--verify','HEAD'],ROOT,clean=True).decode('ascii').strip()
        need(observed==commit,'checkout does not match the expected Git commit')
    lock=file_pin(ROOT/'Cargo.lock',4*MIB)
    env,link,winlib,msvc=msvc_environment(os.environ)
    compiler=run_step('rustc host',['rustc','-vV'],ROOT,env=env,clean=True)
    check_toolchain_host(compiler)
    cargo=run_step('cargo version',['cargo','-V'],ROOT,env=env,clean=True).decode('utf-8').strip()
    # Inner work/target cleanup must finish before the outer delivery commit.
    with deliver_to(out) as result, tempfile.TemporaryDirectory(prefix='Rozz MSVC candidate ',dir=out.parent) as tmp:
        room=Path(tmp)
        target=room/'fresh target'
        raw_meta=run_step('target-filtered Cargo metadata',['cargo','metadata','--locked','--format-version','1','--all-features',
                            '--filter-platform',TARGET],ROOT,env=env,timeout=900,limit=BUILD_LIMIT)
        meta=json_object(raw_meta)
        pkg_id=meta['resolve']['root']
        local,=([pkg for pkg in meta['packages'] if pkg['id']==pkg_id])
        features=set(local['features'])
        version=local['version']
        need(local['name']=='rozzmodeling' and Path(local['manifest_path']).resolve(strict=True)==ROOT/'Cargo.toml'
             and re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+',version) and {'default','desktop','gpu'}<=features,
             'unexpected Cargo root package, version or release features')
        (room/'metadata.json').write_bytes(raw_meta)
        bin=target/TARGET/'release'/'rozzmodeling.exe'
        build_argv=['cargo','build','--locked','--release','--all-features','--target',TARGET,
                    '--target-dir',target,'--message-format=json']
        need(not target.exists(),'target directory must be fresh')
        raw_build=run_step('native MSVC Cargo link',build_argv,ROOT,env=env,timeout=1800,limit=BUILD_LIMIT)
        link_record=check_cargo_artifact(raw_build,bin,pkg_id,features)
        exe_blob=file_bytes(bin,receipt.MAX_PACKAGE)
        check_pe64(exe_blob)
        exe_sha=sha_bytes(exe_blob)
        need(receipt.source_sha256(ROOT)==expected and file_pin(ROOT/'Cargo.lock',4*MIB)==lock,
             'pinned source or Cargo.lock changed after link')
        built_cert=run_step('provisional BuildReceipt',[sys.executable,'-B',ROOT/'tools/windows_release_receipt.py',
                            'create','--exe',bin,'--target',TARGET,'--expected-source-tree-sha256',expected],ROOT,clean=True)
        build_receipt=json_object(built_cert)
        need(build_receipt=={'schema':receipt.SCHEMA,'target':TARGET,'executable_sha256':exe_sha,'source_tree_sha256':expected},
             'BuildReceipt does not bind the newly linked PE and exact source tree')
        (room/'build.json').write_bytes(built_cert)
        package=result/f'RozzModeling-{version}-Windows-x64.zip'
        run_step('verified package',[sys.executable,'-B',ROOT/'tools/package_windows.py',bin,room/'metadata.json',package,
                                     '--verified-build-receipt',room/'build.json'],ROOT,timeout=300,limit=BUILD_LIMIT,clean=True)
        zip_pin=file_pin(package,receipt.MAX_PACKAGE)
        installed=extract_bound_package(package,zip_pin['sha256'],build_receipt,room/'Проверка с пробелами')
        proof=receipt.verify_install(package,zip_pin['sha256'],installed,ROOT)
        need(proof['receipt']==build_receipt and proof['installed_files']['RozzModeling.exe']['sha256']==exe_sha
             and proof['runtime_checked'] is False,'unexpected offline install binding')
        installed_exe=installed/'RozzModeling.exe'
        observed=smoke(installed_exe,installed,room/'Кадры и команды')
        need(receipt.verify_install(package,zip_pin['sha256'],installed,ROOT)==proof and file_pin(package,receipt.MAX_PACKAGE)==zip_pin
             and file_pin(link,32*MIB)==msvc['linker'] and file_pin(winlib,32*MIB)==msvc['sdk_kernel32_library']
             and file_pin(bin,receipt.MAX_PACKAGE)['sha256']==exe_sha and file_pin(ROOT/'Cargo.lock',4*MIB)==lock
             and receipt.source_sha256(ROOT)==expected,'source, executable, linker, SDK or installed package changed during the gate')
        summary={'schema':GATE_SCHEMA,'scope':'authorized_native_windows_x64_cli_smoke', 'native_runner':host,
                 'link_completed':True,'installed_cli_smoke_completed':True,'target':TARGET,
                 'checked_git_commit':commit,'source_tree_sha256':expected,'cargo_lock':lock,
                 'rustc_verbose':compiler.decode('utf-8').strip(),'cargo_version':cargo,'msvc':msvc,
                 'cargo_metadata_sha256':sha_bytes(raw_meta),'link_record':link_record,
                 'packaged_build_receipt':build_receipt,'package':{'filename':package.name,**zip_pin},
                 'offline_install_snapshot':proof['installed_files'],'verified_smoke':observed,
                 'not_checked':['desktop_window','physical_gpu','physical_weak_pc','performance','ue5','digital_signature']}
        sidecar=json.dumps(summary,sort_keys=True,allow_nan=False,indent=2)+'\n'
        (result/RESULT).write_text(sidecar,encoding='utf-8',newline='\n')
    return {'package':str(out/package.name),'sha256':zip_pin['sha256'],'receipt':str(out/RESULT)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expected-source-tree-sha256',required=True)
    p.add_argument('--expected-commit')
    p.add_argument('--out-dir',type=Path,required=True)
    try:
        if sys.argv[1:2]==['_sdk-probe'] and len(sys.argv)==4:
            print(json.dumps(sdk_probe(*map(Path,sys.argv[2:])),sort_keys=True))
            return
        a=p.parse_args()
        print(json.dumps(gate(a.out_dir,a.expected_source_tree_sha256,a.expected_commit),sort_keys=True))
    except (ValueError,OSError,RuntimeError,AttributeError,KeyError,TypeError,OverflowError,zipfile.BadZipFile,subprocess.TimeoutExpired) as e:
        p.error(str(e))


if __name__=='__main__':
    main()
