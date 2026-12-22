#!/bin/bash
# prove the quick gate: v1.1.8 must pass; v1.1.7 (no tune tables), v1.1.6 and v1.1.5 (Inkling end markers) must fail
cd "$(dirname "$0")/.."
for v in 1.1.8 1.1.7 1.1.6 1.1.5; do
  [ $v = 1.1.8 ] && unset G9_SKIP_BUILD || export G9_SKIP_BUILD=1
  timeout 2400 tests/release.sh ghcr.io/g0ldd1/ruby-gfx906:$v --quick --out tests/out/proof-$v > /dev/null 2>&1; echo "$v exit $?"
done
