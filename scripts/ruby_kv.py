"""Manage Ruby disk prefixes. No client runtime or third-party Python packages."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from urllib import request
from urllib.parse import urlsplit

# Wire compatibility with tools/g9-image-prefix.h. Never derive paths from headers.
FILES = {'composition-pose': 'kv-cache.json', 'composition-pose-batch': 'kv-cache-batch.json'}
SKILL = 'image-analysis'
DEFAULT = Path(__file__).resolve().parents[1] / 'profiles'


def registry():
    path = Path(os.environ.get('RUBY_KV_PROFILES') or DEFAULT)
    if not path.is_absolute():
        raise ValueError('Use an absolute registry path')
    return path


def cache(writable=False):
    mount = Path(os.environ.get('RUBY_KV_MOUNT', '/run/media/t-saka/ボリューム'))
    root = Path(os.environ.get('RUBY_KV_ROOT', mount / 'AI/share/kv_cache/ruby'))
    if not mount.is_absolute() or not mount.is_mount() or mount.resolve() != mount:
        raise ValueError(f'Expected mounted volume at {mount}')
    if root.resolve() != root or mount not in root.parents or root == mount:
        raise ValueError('Expected dedicated cache directory under the mount without symlinks')
    if writable and os.statvfs(mount).f_flag & os.ST_RDONLY:
        raise ValueError('Read-only cache volume')
    return root


def validate(spec):
    if not isinstance(spec, dict) or not isinstance(spec.get('profile'), str) or spec['profile'] not in FILES:
        raise ValueError('Unsupported Ruby profile')
    # These fields are also checked by the deployed server before tokenization.
    expected = dict(skill=SKILL, stage='main', source='analyze_folder.staged_prompt',
                    starts_with='[image-analysis:composition+pose]\n', boundary='\nHints:\n')
    if any(spec.get(k) != v for k, v in expected.items()):
        raise ValueError('Incompatible Ruby v2 profile')
    return spec['profile']


def folder():
    path = registry() / SKILL
    if path.resolve() != path:
        raise ValueError('Invalid registry path')
    return path


def definitions():
    result = {}
    for name, filename in FILES.items():
        path = folder() / filename
        if path.is_symlink():
            raise ValueError(f'Symlinked definition: {path}')
        if path.exists():
            spec = json.loads(path.read_bytes())
            if validate(spec) != name:
                raise ValueError(f'Wrong definition: {path}')
            result[name] = spec
    return result


def register(path):
    # Only update an explicitly selected, dedicated data directory.
    if not os.environ.get('RUBY_KV_PROFILES') or registry() == DEFAULT:
        raise ValueError('Set RUBY_KV_PROFILES to a private registry for registration')
    return install(Path(path).read_bytes(), folder())


def install(raw, directory):
    dest = directory / FILES[validate(json.loads(raw))]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        raise ValueError('Symlinked definition')
    if dest.exists() and dest.read_bytes() == raw:
        return dest
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        try:
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, dest)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return dest


def sync(source):
    # Refresh tracked distribution files only on explicit maintainer request.
    data = {}
    for name, filename in FILES.items():
        raw = (Path(source) / filename).read_bytes()
        if validate(json.loads(raw)) != name:
            raise ValueError(f'Wrong profile in {filename}')
        data[filename] = raw
    for filename, raw in data.items():
        print(hashlib.sha256(raw).hexdigest(), install(raw, DEFAULT / SKILL))


def mounts():
    specs = definitions()
    root = cache(True)
    if any(c in str(root) + str(folder()) for c in ',\r\n'):
        raise ValueError('Invalid Docker mount path')
    if root in folder().parents or folder() in root.parents or root == folder():
        raise ValueError('Keep registry and cache separate')
    root.mkdir(parents=True, exist_ok=True)
    args = ['--mount', f'type=bind,src={root},dst=/ruby-cache', '-e', 'G9_IMAGE_CACHE_DIR=/ruby-cache']
    if specs:
        args += ['--mount', f'type=bind,src={folder()},dst=/ruby-profiles/{SKILL},readonly']
    return args


def verify_snapshot(path, keyed=False):
    key = path.stem.split(".")[-1] if keyed else path.stem
    if not re.fullmatch('[0-9a-f]{64}', key) or path.suffix != '.kv' or path.is_symlink():
        return 'invalid'
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as src:
        st = os.fstat(src.fileno())
        raw = src.read(64) if keyed else key.encode()
        if not re.fullmatch(b'[0-9a-f]{64}', raw):
            return 'invalid'
        digest = hashlib.sha256(raw)
        remaining = st.st_size - (128 if keyed else 64)
        if not stat.S_ISREG(st.st_mode) or not 0 < remaining <= 768 << 20:
            return 'invalid'
        while remaining:
            chunk = src.read(min(4 << 20, remaining))
            if not chunk:
                return 'invalid'
            remaining -= len(chunk)
            digest.update(chunk)
        return 'valid' if digest.hexdigest().encode() == src.read(65) else 'corrupt'


def inventory(root, names, chat):
    entries = [(SKILL, 'main', name) for name in names]
    if chat:
        entries.append(('chat', '-', 'system-tools'))
    for skill, stage, profile in entries:
        directory = root / skill / profile
        if directory.resolve() != directory:
            raise ValueError('Symlinked cache directory')
        paths = sorted(directory.glob('*.kv'))
        if not paths:
            yield skill, stage, profile, 'missing', directory
        for path in paths:
            state = verify_snapshot(path)
            if skill == SKILL and state == 'valid':
                if (folder() / FILES[profile]).stat().st_mtime_ns > path.stat().st_mtime_ns:
                    state = 'check-update'
            yield skill, stage, profile, state, path


def opencode_inventory(root, verify):
    directory = root / 'chat/opencode'
    if directory.resolve() != directory:
        raise ValueError('Symlinked OpenCode directory')
    summary = {}
    failed = False
    if directory.exists():
        with contextlib.ExitStack() as stack:
            fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            for path in sorted(directory.glob('*.kv')):
                m = re.fullmatch(r'([a-z][a-z0-9-]{0,47})\.(?:(off|low|high|xhigh)\.)?([0-9a-f]{64})\.kv', path.name)
                if not m:
                    continue
                st = path.lstat()
                if st.st_nlink != 1 or not stat.S_ISREG(st.st_mode):
                    continue
                name = m.group(1) + " mode=" + (m.group(2) or "legacy")
                count, size = summary.get(name, (0, 0))
                summary[name] = count + 1, size + st.st_size
                if verify:
                    state = verify_snapshot(path, keyed=True)
                    print('opencode', name, state, path)
                    failed |= state != 'valid'
    for name, (count, size) in summary.items():
        print(f'opencode/{name} count={count} bytes={size}')
    print('chat/opencode', 'count=' + str(sum(c for c, _ in summary.values())),
          'bytes=' + str(sum(s for _, s in summary.values())), directory)
    return failed


class LocalOnly(request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def prepared_body(spec, body):
    if not isinstance(body, dict) or not isinstance(body.get('messages'), list) or not body['messages']:
        raise ValueError('Expected a prepared chat request')
    *prior, last = body['messages']
    if any(m['role'] not in ('system', 'developer') for m in prior) or last['role'] != 'user':
        raise ValueError('Expected a fresh user turn')
    parts = last['content']
    if not isinstance(parts, list) or sorted(p['type'] for p in parts) != ['image_url', 'text']:
        raise ValueError('Supply text and one placeholder image')
    text = next(p['text'] for p in parts if p['type'] == 'text')
    url = next(p['image_url']['url'] for p in parts if p['type'] == 'image_url')
    if not url.startswith('data:image/') or not text.startswith(spec['starts_with']) or spec['boundary'] not in text:
        raise ValueError('Invalid placeholder or prefix boundary')
    return dict(body, stream=False)


def prepare(spec, body, endpoint):
    url = urlsplit(endpoint)
    if url.scheme != 'http' or url.hostname not in ('localhost', '127.0.0.1', '::1') or url.username is not None or url.path != '/v1/chat/completions' or url.query or url.fragment:
        raise ValueError('Use the local Ruby chat endpoint')
    headers = {'Content-Type': 'application/json', 'X-Ruby-Skill': spec['skill'],
               'X-Ruby-Stage': spec['stage'], 'X-Ruby-Cache-Profile': spec['profile'],
               'X-Ruby-Cache-Prepare': '1'}
    req = request.Request(endpoint, json.dumps(body).encode(), headers)
    client = request.build_opener(request.ProxyHandler({}), LocalOnly())
    with client.open(req, timeout=420) as response:
        result = json.load(response)
    if result['choices'][0]['message']['content'] != 'Prepared image-analysis prefix':
        raise ValueError('Missing prepare-only acknowledgement')
    info = result.get('timings', {})
    print(spec['profile'], 'prepared', 'prompt_n', info.get('prompt_n'), 'cache_n', info.get('cache_n'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--sync-from', metavar='SOURCE_DIRECTORY')
    action.add_argument('--register', metavar='DEFINITION')
    action.add_argument('--docker-args', action='store_true')
    action.add_argument('--list', action='store_true')
    action.add_argument('--verify', action='store_true')
    action.add_argument('--update', action='store_true')
    action.add_argument('--skill', choices=[SKILL])
    parser.add_argument('--opencode', action='store_true', help='Only list or verify chat/opencode')
    parser.add_argument('--profile', choices=FILES)
    parser.add_argument('--input', help='Prepared request JSON, profile map or - for stdin')
    parser.add_argument('--endpoint', default='http://127.0.0.1:18081/v1/chat/completions')
    args = parser.parse_args()
    if args.opencode:
        if args.profile or not (args.list or args.verify):
            parser.error('--opencode requires --list or --verify without --profile')
        return int(opencode_inventory(cache(), args.verify))
    if args.sync_from:
        sync(args.sync_from)
        return
    if args.register:
        print(register(args.register))
        return
    if args.docker_args:
        print(*mounts(), sep='\n')
        return
    specs = definitions()
    names = [args.profile] if args.profile else list(specs)
    if args.profile and args.profile not in specs:
        parser.error('Profile not registered')
    if args.list or args.verify:
        failed = False
        for row in inventory(cache(), names, not args.profile):
            print(*row)
            failed |= row[3] in ('invalid', 'corrupt') or (row[3] == 'missing' and row[0] == SKILL)
        if not args.profile:
            failed |= opencode_inventory(cache(), args.verify)
        return int(args.verify and failed)
    if not names or not args.input:
        parser.error('Provide registered profiles and --input')
    data = json.load(sys.stdin) if args.input == '-' else json.loads(Path(args.input).read_bytes())
    if args.profile and 'messages' in data:
        data = {args.profile: data}
    jobs = [(specs[n], prepared_body(specs[n], data[n])) for n in names]
    for spec, body in jobs:
        prepare(spec, body, args.endpoint)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        sys.exit(f'Ruby KV: {exc}')
