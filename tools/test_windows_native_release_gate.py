"""Local contracts; fixtures cannot stand in for a Windows run or receipt."""
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = 'windows_native_release_gate.py'
WORKFLOW = '.github/workflows/windows-native-release.yml'


class WirePolicy(unittest.TestCase):
    def test_isolated_sdk_worker_can_import_only_trusted_tools(self):
        run = subprocess.run([sys.executable, '-I', '-B', str(ROOT/'tools'/NAME), '--help'],
                             capture_output=True, timeout=5)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn(b'--expected-source-tree-sha256', run.stdout)

    @unittest.skipIf(sys.platform == 'win32', 'the off-platform test must not start a build')
    def test_actual_cli_rejects_non_native_before_any_file(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / 'future verified artifact'
            p = subprocess.run([sys.executable, '-B', str(ROOT/'tools'/NAME),
                                '--expected-source-tree-sha256', 'a'*64, '--out-dir', str(out)],
                               capture_output=True, timeout=5)
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertEqual(p.stdout, b'')
            self.assertIn(b'native Windows AMD64 required', p.stderr)
            self.assertFalse(out.exists())

    def test_manual_readonly_job_never_uploads_on_failure(self):
        s = (ROOT/WORKFLOW).read_text(encoding='utf-8')
        header=s.split('\npermissions:',1)[0]
        self.assertIn('  workflow_dispatch:',header)
        for forbidden in ('push:', 'pull_request:', 'pull_request_target:', 'workflow_run:', 'schedule:'):
            self.assertNotIn(forbidden,header)
        self.assertIn('contents: read',s)
        self.assertNotIn('contents: write',s)
        self.assertNotIn('secrets.',s)
        self.assertIn('persist-credentials: false',s)
        self.assertIn('python-version: "3.10"',s)
        self.assertIn('if: ${{ success() }}',s)
        self.assertIn('if-no-files-found: error',s)
        self.assertNotIn('continue-on-error',s)
        self.assertNotIn('always()',s)
        self.assertNotIn('gh release',s)


def api():
    # Deliberately lazy so baseline errors identify the actual missing CLI/workflow first.
    if __package__:
        from . import windows_native_release_gate as gate
    else:
        import windows_native_release_gate as gate
    return gate


def cargo_stream(exe, **changes):
    row = {'reason':'compiler-artifact','target':{'name':'rozzmodeling','kind':['bin']},
           'package_id':'path+example#rozzmodeling@1.1.0','profile':{'opt_level':'3',
           'debug_assertions':False,'test':False},'features':['default','desktop','gpu'],
           'executable':str(exe),'fresh':False,**changes}
    return '\n'.join(map(json.dumps,[row,{'reason':'build-finished','success':True}])).encode()


def glb_fixture(*,joints=163,name='Walk',bin_body=b'\0'*4):
    j = {'asset':{'version':'2.0'},'buffers':[{'byteLength':len(bin_body)}], 'nodes':[{} for _ in range(164)],
         'meshes':[{'primitives':[{'attributes':{'POSITION':0}}]}],
         'skins':[{'joints':list(range(joints)),'inverseBindMatrices':1}],
         'animations':[{'name':name,'channels':[{'sampler':0,'target':{'node':1,'path':'rotation'}}],
                         'samplers':[{'input':2,'output':3}]}]}
    raw=json.dumps(j).encode(); raw+=b' '*(-len(raw)%4)
    return struct.pack('<4sIII4s',b'glTF',2,28+len(raw)+len(bin_body),len(raw),b'JSON')+raw+struct.pack('<I4s',len(bin_body),b'BIN\0')+bin_body


class OfflineHelpers(unittest.TestCase):
    def setUp(self):
        room=tempfile.TemporaryDirectory(prefix='win fixture not native ')
        self.addCleanup(room.cleanup)
        self.root=Path(room.name)
        self.g=api()
        self.target=self.root/'запуск с пробелами'/'x86_64-pc-windows-msvc'/'release'/'rozzmodeling.exe'
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b'Not run; not a linked executable')

    def test_fresh_release_json_path_profile_and_msvc_host(self):
        good=cargo_stream(self.target)
        result=self.g.check_cargo_artifact(good,self.target,'path+example#rozzmodeling@1.1.0',{'default','desktop','gpu'})
        self.assertIs(result['fresh'],False)
        bad=[cargo_stream(self.target,fresh=True),cargo_stream(self.target,features=['desktop']),
             cargo_stream(self.target,profile={'opt_level':'0','debug_assertions':False,'test':False}),
             cargo_stream(self.target,profile={'opt_level':'3','debug_assertions':True,'test':False}),
             cargo_stream(self.target,executable=str(self.root/'alternate.exe')),good.splitlines()[0],
             good.replace(b'"success": true',b'"success": false'),good+b'\n'+good]
        for raw in bad:
            with self.subTest(raw=raw[-100:]),self.assertRaises(ValueError):
                self.g.check_cargo_artifact(raw,self.target,'path+example#rozzmodeling@1.1.0',{'default','desktop','gpu'})
        self.assertEqual(self.g.check_toolchain_host(b'rustc 1.90.0\nhost: x86_64-pc-windows-msvc\n'), 'x86_64-pc-windows-msvc')
        for triple in ('x86_64-unknown-linux-gnu','x86_64-pc-windows-gnu','aarch64-pc-windows-msvc'):
            with self.assertRaises(ValueError): self.g.check_toolchain_host(f'host: {triple}\n'.encode())

    def test_host_gate_has_no_emulation_acceptance(self):
        self.g.check_machines(8,0,0x8664)
        for tup in ((4,0,0x8664),(8,0,0xaa64),(8,0x14c,0x8664)):
            with self.assertRaises(ValueError): self.g.check_machines(*tup)

    def test_sdk_and_smoke_env_excludes_credentials_proxy_and_cargo(self):
        got=self.g.smoke_env({'SystemRoot':r'C:\Windows','OPENAI_API_KEY':'unit-value',
                             'GITHUB_TOKEN':'unit-value','HTTPS_PROXY':'unit-value','PATH':'untrusted','CARGO_HOME':'build'},self.root)
        self.assertNotIn('GITHUB_TOKEN',got)
        self.assertNotIn('OPENAI_API_KEY',got)
        self.assertNotIn('HTTPS_PROXY',got)
        self.assertNotIn('CARGO_HOME',got)
        self.assertEqual(got['SystemRoot'],r'C:\Windows')
        self.assertIn('System32',got['PATH'])
        self.assertEqual(got['TEMP'],str(self.root))

    def test_check_glb_requires_walk_and_exact_unique_joints(self):
        result=self.g.check_glb(glb_fixture(),walk=True)
        self.assertEqual((result['joints'],result['clip']),(163,'Walk'))
        for data in (glb_fixture(joints=162),glb_fixture(name='Run'),glb_fixture()+b'\0',glb_fixture()[:-1]):
            with self.assertRaises(ValueError): self.g.check_glb(data,walk=True)

    def test_packaged_bytes_verified_before_extract_and_origin_change_refused(self):
        from windows_release_receipt import SCHEMA
        source={'schema':SCHEMA,'target':'x86_64-pc-windows-msvc','source_tree_sha256':'b'*64,'executable_sha256':'c'*64}
        p=self.root/'fixture package.zip';p.write_bytes(b'not a ZIP')
        install=self.root/'stage'
        with self.assertRaises(ValueError): self.g.extract_bound_package(p,'d'*64,source,install)
        self.assertFalse(install.exists())
        with self.assertRaises((ValueError,zipfile.BadZipFile)): self.g.extract_bound_package(p,self.g.file_pin(p,1024)['sha256'],source,install)
        self.assertFalse(install.exists())

    def test_exact_offline_fixture_extracts_into_unicode_and_never_uses_wrong_install(self):
        # Deliberately non-executable bytes. This tests only the old ZIP binding
        # plus safe copy; no native gate, runner receipt, or subprocess is used.
        payload = b'unit-only inert file, never launched'
        source = {'.gitignore': b'/target\n', 'Cargo.toml': b'manifest\n', 'Cargo.lock': b'lock\n',
                  'examples/check.json': b'{}\n'}
        h = hashlib.sha256(b'rozz-source-tree-v1\0')
        for name,value in sorted(source.items()):
            name=name.encode(); h.update(struct.pack('<I',len(name))+name+hashlib.sha256(value).digest())
        api=self.g.receipt
        build={'schema':api.SCHEMA,'target':self.g.TARGET,'source_tree_sha256':h.hexdigest(),
               'executable_sha256':hashlib.sha256(payload).hexdigest()}
        inner=io.BytesIO()
        with zipfile.ZipFile(inner,'w') as z:
            for name,value in source.items(): z.writestr(api.SOURCE_PREFIX+name,value)
        package=self.root/'Единичная проверка.zip'
        with zipfile.ZipFile(package,'w') as z:
            for name,value in {'Source.zip': inner.getvalue(),'RozzModeling.exe':payload,
                               'BuildReceipt.json':json.dumps(build).encode()}.items():
                z.writestr(api.PACKAGE_PREFIX+name,value)
        dig=hashlib.sha256(package.read_bytes()).hexdigest()
        existing=self.root/'Уже распакованные файлы'
        existing.mkdir(); sentinel=existing/'keep.txt';sentinel.write_text('leave me alone',encoding='utf-8')
        with self.assertRaises(FileExistsError): self.g.extract_bound_package(package,dig,build,existing)
        self.assertEqual(list(existing.iterdir()),[sentinel])
        self.assertEqual(sentinel.read_text(encoding='utf-8'),'leave me alone')
        extracted=self.g.extract_bound_package(package,dig,build,self.root/'Точные файлы с пробелами')
        self.assertEqual((extracted/'RozzModeling.exe').read_bytes(),payload)
        self.assertEqual(api.verify_package(package,dig)['receipt'],build)

    def test_failed_or_interrupted_staging_never_publishes_any_receipt(self):
        out=self.root/'verified output'
        for problem in (ValueError('bad smoke'),KeyboardInterrupt()):
            with self.assertRaises(type(problem)), self.g.deliver_to(out) as staged:
                (staged/self.g.RESULT).write_text('unit-only private provisional data',encoding='utf-8')
                self.assertFalse(out.exists())
                raise problem
            self.assertFalse(out.exists())
            self.assertFalse(staged.exists())
        with self.assertRaisesRegex(ValueError,'appeared during the gate'),self.g.deliver_to(out) as staged:
            (staged/self.g.RESULT).write_text('not delivered during a race',encoding='utf-8')
            out.mkdir()
            (out/'sentinel').write_text('owner',encoding='utf-8')
        self.assertEqual([x.name for x in out.iterdir()],['sentinel'])

    def test_explicit_amd64_pe32plus_application_header(self):
        raw=bytearray(112);raw[:2]=b'MZ';struct.pack_into('<I',raw,60,64)
        raw[64:70]=b'PE\x00\x00\x64\x86'; struct.pack_into('<HH',raw,86,2,0x20b)
        self.g.check_pe64(raw)  # architecture fixture, not a linked program
        for offset, word in ((68,0xaa64),(86,0x2002),(88,0x10b)):
            varied=bytearray(raw);struct.pack_into('<H',varied,offset,word)
            with self.assertRaises(ValueError):self.g.check_pe64(varied)


if __name__ == '__main__': unittest.main()
