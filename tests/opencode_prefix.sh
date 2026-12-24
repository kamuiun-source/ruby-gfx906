#!/usr/bin/env bash
# Isolated CPU test. No service, GPU, real profiles or production cache.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ ! -f scripts/local.env ]] || source scripts/local.env
: "${G9_IMAGE:?Set G9_IMAGE to the pinned Ruby image}"
out=$(mktemp -d)
echo "Test output: $out"
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD:/src:ro" -v "$out:/output" -w /src "$G9_IMAGE" sh -ec '
  export PATH=/opt/rocm/llvm/bin:$PATH
  vendor=third_party/llama.cpp/vendor
  clang -I$vendor/hash -c $vendor/hash/sha256/sha256.c -o /tmp/sha.o
  for test in prefix_disk_fixture opencode_prefix; do
      clang++ -std=c++17 -I$vendor tests/$test.cpp /tmp/sha.o -o /tmp/$test
  done
  /tmp/prefix_disk_fixture /output/legacy
  /tmp/opencode_prefix /output/test first
  /tmp/opencode_prefix /output/test restart' 2>&1 | tee "$out/log"
export RUBY_KV_ROOT="$out/test"
RUBY_KV_MOUNT=$(findmnt -n -o TARGET -T "$out")
export RUBY_KV_MOUNT
python3 -B scripts/ruby_kv.py --verify --opencode | tee "$out/list"
grep -q 'chat/opencode count=8 ' "$out/list"
for role in main anima-image; do
    for mode in off low high; do
        grep -q "^opencode/$role mode=$mode count=1 " "$out/list"
    done
done
