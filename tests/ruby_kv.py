"""Run with python3 -B tests/ruby_kv.py. Never contact a real inference service."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


class TestKV(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve() / 'standalone'
        self.cli = self.home / 'scripts/ruby_kv.py'
        self.cli.parent.mkdir(parents=True)
        shutil.copy(ROOT / 'scripts/ruby_kv.py', self.cli)
        self.registry = self.home / 'profiles'
        shutil.copytree(ROOT / 'profiles', self.registry)
        self.specdir = self.registry / 'image-analysis'
        self.data = self.home / 'data'
        mount = next(x for x in self.home.parents if x.is_mount())
        self.env = dict(RUBY_KV_MOUNT=str(mount), RUBY_KV_ROOT=str(self.data))
        self.kv = runpy.run_path(str(self.cli))

    def cli_run(self, *args, ok=True, **env):
        p = subprocess.run([sys.executable, '-IB', self.cli, *args], cwd=self.home,
                           capture_output=True, text=True, env={**self.env, **env})
        self.assertEqual(p.returncode == 0, ok, p.stderr)
        return p.stdout

    def test_standalone(self):
        args = self.cli_run('--docker-args')
        self.assertIn('dst=/ruby-profiles/image-analysis,readonly', args)
        self.assertIn('G9_IMAGE_CACHE_DIR=/ruby-cache', args)
        self.assertIn('composition-pose-batch missing', self.cli_run('--list'))
        self.cli_run('--docker-args', ok=False, RUBY_KV_MOUNT=str(self.home))
        shutil.rmtree(self.registry)
        self.assertNotIn('/ruby-profiles', self.cli_run('--docker-args'))
        self.cli_run('--update', ok=False)
        self.cli_run('--sync-from', ROOT / 'profiles/image-analysis')
        for p in self.specdir.glob('*.json'):
            self.assertEqual(p.read_bytes(), (ROOT/'profiles/image-analysis'/p.name).read_bytes())

    def test_launch_without_siblings(self):
        # Redirect the deployment's hardware paths in this disposable checkout.
        script = (ROOT / 'scripts/start-enpitsu-ja.sh').read_text()
        script = script.replace('volume=/run/media/t-saka/ボリューム', 'volume="$PWD/volume"')
        script = script.replace('mi50=$(readlink -e /dev/dri/by-path/pci-0000:03:00.0-render)', 'mi50=/dev/test')
        script = script.replace('mountpoint -q "$volume"', 'test -d "$volume"')
        start = self.home / 'scripts/start.sh'
        start.write_text(script)
        for line in script.splitlines():
            if line.startswith(('base=', 'target=', 'ple=', 'shared=', 'mtp=', 'vision=')):
                key, value = line.split('=', 1)
                self.env[key] = value.replace('$base', self.env.get('base','')).replace('$shared',self.env.get('shared',''))
        for key in ('target','ple','mtp','vision'):
            f = self.home/'volume/AI/share/llm_models'/self.env[key]
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text('fixture')
        binary = self.home / 'build/bin/g9-server'
        binary.parent.mkdir(parents=True)
        binary.touch(mode=0o755)
        docker = self.home / 'docker'
        docker.write_text('#!/bin/sh\necho "$@"\n')
        docker.chmod(0o755)
        def launch(**overrides):
            env = dict(self.env, G9_IMAGE='fixture', PATH=str(self.home)+':/usr/bin:/bin')
            env.update(overrides)
            return subprocess.run(['/bin/bash',start], env=env, capture_output=True,
                                  text=True, check=True).stdout
        self.assertIn('/ruby-profiles/image-analysis,readonly', launch())
        shutil.rmtree(self.registry)
        args = launch()
        self.assertNotIn('/ruby-profiles', args)
        self.assertIn('/models:ro', args)
        self.assertIn('--slots 4', args)
        self.assertNotIn('/ruby-cache', launch(RUBY_KV_MOUNT=str(self.home)))

    def test_registry(self):
        ext = dict(RUBY_KV_PROFILES=str(self.home / 'external'))
        path = self.specdir/'kv-cache.json'
        self.cli_run('--register', path, **ext)
        self.assertNotIn('composition-pose-batch', self.cli_run('--list', **ext))
        spec = json.loads(path.read_bytes())
        spec['profile'] = '../bad'
        path.write_text(json.dumps(spec))
        self.cli_run('--register', path, ok=False, **ext)
        self.cli_run('--list', '--profile', '../bad', ok=False)
        self.data.symlink_to(self.registry)
        self.cli_run('--docker-args', ok=False, **ext)

    def test_snapshot(self):
        key = 'b' * 64
        p = self.data / 'image-analysis/composition-pose' / (key + '.kv')
        p.parent.mkdir(parents=True)
        data = b'test state'
        p.write_bytes(data + hashlib.sha256(key.encode()+data).hexdigest().encode())
        args = ('--verify', '--profile', 'composition-pose')
        self.assertIn(' valid ', self.cli_run(*args))
        p.write_bytes(p.read_bytes()[:-1]+b'!')
        self.assertIn(' corrupt ', self.cli_run(*args, ok=False))
        p.unlink()
        p.symlink_to(self.cli)
        self.assertIn(' invalid ', self.cli_run(*args, ok=False))

    def test_opencode_modes(self):
        folder = self.data / 'chat/opencode'
        folder.mkdir(parents=True)
        for mode in ('', 'high.', 'low.', 'xhigh.', 'off.'):
            path = folder / ('anima-image.' + mode + 'c'*64 + '.kv')
            payload = ('a'*64 + 'fixture').encode()
            path.write_bytes(payload + hashlib.sha256(payload).hexdigest().encode())
        for action in ('--verify', '--list'):
            out = self.cli_run(action, '--opencode')
            for mode in ('legacy', 'high', 'low', 'xhigh', 'off'):
                self.assertIn(f'opencode/anima-image mode={mode} count=1', out)
            self.assertIn('chat/opencode count=5', out)
        path.write_bytes(b'broken')
        out = self.cli_run('--verify', '--opencode', ok=False)
        self.assertIn('mode=off invalid', out)
        self.assertIn('mode=high valid', out)

    def test_prepare(self):
        jobs = {}
        with patch.dict(os.environ, self.env, clear=True):
            specs = self.kv['definitions']()
        for name, spec in specs.items():
            text = spec['starts_with'] + 'fixture' + spec['boundary'] + '{}'
            parts = [dict(type='text', text=text),
                     dict(type='image_url', image_url=dict(url='data:image/png;base64,AA=='))]
            jobs[name] = dict(model='fixture', stream=True, tools=[],
                              messages=[dict(role='system', content='test'),
                                        dict(role='user', content=parts)])
        def send(req, timeout):
            headers = {k.lower():v for k,v in req.header_items()}
            name = headers['x-ruby-cache-profile']
            self.assertEqual(headers['x-ruby-skill'], 'image-analysis')
            self.assertEqual(headers['x-ruby-stage'], 'main')
            self.assertEqual(headers['x-ruby-cache-prepare'], '1')
            self.assertEqual(json.loads(req.data), dict(jobs[name], stream=False))
            return io.BytesIO(b'{"choices":[{"message":{"content":"Prepared image-analysis prefix"}}]}')
        with patch.object(urllib.request.OpenerDirector, 'open', side_effect=send) as mock, \
             patch.object(sys, 'argv', ['cli','--update','--input','-']), \
             patch.object(sys, 'stdin', io.StringIO(json.dumps(jobs))), \
             patch.dict(os.environ, self.env, clear=True), contextlib.redirect_stdout(io.StringIO()):
            self.kv['main']()
            self.assertEqual(mock.call_count, 2)
            with self.assertRaises(ValueError):
                self.kv['prepare']({}, {}, 'https://example.org/v1/chat/completions')
        self.cli_run('--update', ok=False)

if __name__ == '__main__':
    unittest.main()
