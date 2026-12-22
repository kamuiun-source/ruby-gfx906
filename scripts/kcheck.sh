#!/bin/bash
# scripts/kcheck.sh MODEL.gguf [--mtp-file HEAD.gguf]: compatibility pre-flight for a GGUF (a fine-tune, a new quant).
# Qwen3.8 files run on a slice of the model (G9_LAYERS=auto: the fewest layers that together hold every tensor kind
# of the file, plus the output and MTP heads), so a 27B check needs a few GB of VRAM, reads only those layers and
# takes minutes. Every step runs Ruby's own code paths on the file's real weights:
#   info    the architecture and tensors are supported (g9-info)
#   mv1     every (type, shape) matvec, 1 column, against ggml's CPU dequant in fp64 (g9-mvtest)
#   mv4     the same, 4 columns (MTP verify, batched decode)
#   pf      batched prefill vs decode logits at every prompt position (g9-gen --check-pf; KLD, same top-1)
#   Qwen only:
#   n       MTP-verify forward_n vs decode, logits bit for bit (g9-gen --check-n)
#   batch   4 sequences decoded together vs each alone, token for token (g9-gen --batch 4)
#   mtp1/2  greedy MTP at depth 1 and 2 prints the same text as plain greedy decode (SKIP without an MTP head)
# Inkling 2 Mini files load whole (no slicing yet): info, mv1, mv4, pf.
# The model may live anywhere (a NAS path with spaces is fine): its folder is mounted read-only. Logs go to
# kcheck/<file>/ in the repo (or $KCHECK_LOGS). Exit 0 when every step passes; the last line is the verdict.
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd)
[ -f scripts/local.env ] && . scripts/local.env
MNT=${G9_MOUNT:-$(dirname "$ROOT")}
RENDER=$(getent group render | cut -d: -f3)
[ $# -ge 1 ] && [ -f "$1" ] || { echo "usage: scripts/kcheck.sh MODEL.gguf [--mtp-file HEAD.gguf]"; exit 2; }
M=$(realpath "$1"); shift
HEAD=""
if [ "${1:-}" = --mtp-file ]; then [ -f "${2:-}" ] || { echo "kcheck: no file ${2:-}"; exit 2; }; HEAD=$(realpath "$2"); fi
NAME=$(basename "$M" .gguf)
LOGS=${KCHECK_LOGS:-$ROOT/kcheck}/$NAME
mkdir -p "$LOGS"
args=(-v "$MNT:$MNT" -v "$(dirname "$M"):/kc/m:ro" -e "KM=/kc/m/$(basename "$M")" -e "KL=$LOGS" -e "KN=$NAME" -e "KC_BIN=${KC_BIN:-build/bin}")
[ -n "$HEAD" ] && args+=(-v "$(dirname "$HEAD"):/kc/h:ro" -e "KH=/kc/h/$(basename "$HEAD")")

read -r -d '' SCRIPT <<'EOS'
B=${KC_BIN:-build/bin}   # KC_BIN: another build's bin directory (A/B of two builds)
P="The history of the Roman Empire, from the founding of the city to the fall of Constantinople, is long"
LP="The lighthouse stood at the end of a narrow spit of rock, and for forty years the same family had kept its lamp. \
Every evening the keeper climbed the iron stairs, trimmed the wick, polished the lens and wrote the weather into a \
leather book: wind from the south-west, a heavy swell, two fishing boats in before dark. The book was the only thing \
the inspectors ever read. In the winter of the great storm the supply ship did not come for nine weeks, and the \
keeper's daughter, who was twelve, learned to read the barometer, to splice rope and to ration lamp oil by the cupful. \
When the ship finally rounded the point, the captain found the light still burning and every page of the book filled \
in a careful hand. Years later she became the first woman to hold the post, and she kept the old book on a shelf by \
the window, next to a jar of sea glass and a brass telescope that no longer focused. Visitors asked her whether the \
loneliness had been hard. She said the sea was never the same twice, and that a light is a promise kept every night."
res=""; fail=0
rec() { res="$res $1 $2,"; case $2 in PASS|SKIP) ;; *) fail=1 ;; esac; echo "  $1: $2${3:+ ($3)}"; }
run() { local tag=$1; shift; "$@" > "$KL/$tag.log" 2>&1; }
echo "kcheck $KN"
run info $B/g9-info "$KM"
if grep -q "^error" "$KL/info.log" || ! grep -q "arch " "$KL/info.log"; then
  rec info FAIL "$(grep -m1 error "$KL/info.log")"
  echo "KCHECK FAIL $KN:${res%,}"; exit 1
fi
arch=$(grep -m1 -o "arch [a-z0-9_]*" "$KL/info.log" | cut -d" " -f2)
rec info PASS "arch $arch"
for nt in 1 4; do
  run mv$nt $B/g9-mvtest "$KM" --nt $nt
  v=$(grep -o "MVTEST [A-Z]*.*" "$KL/mv$nt.log"); [ -n "$v" ] || v="MVTEST CRASH $(grep -m1 -iE "error|what|abort" "$KL/mv$nt.log")"
  rec mv$nt "$(echo "$v" | cut -d" " -f2)" "$(echo "$v" | cut -d" " -f3-)"
done
if [ "$arch" = qwen35 ]; then export G9_LAYERS=${G9_LAYERS:-auto}; fi
pfv() {   # tag log: PASS / FAIL / CRASH from a g9-gen check line
  local l; l=$(grep -m1 -oE "$2: .*" "$KL/$1.log")
  if [ -z "$l" ]; then rec $1 CRASH "$(grep -m1 -iE "error|what\(\)|abort|g9-gen:" "$KL/$1.log")"
  else rec $1 "$(echo "$l" | grep -oE "(PASS|FAIL)$")" "$(echo "$l" | sed -E 's/ -> (PASS|FAIL)$//')"; fi
}
run pf $B/g9-gen "$KM" -p "$LP" --check-pf
pfv pf check-pf
if [ "$arch" = qwen35 ]; then
  sl=$(grep -m1 -o "G9_LAYERS: .*" "$KL/pf.log"); [ -n "$sl" ] && echo "  slice: ${sl#G9_LAYERS: }"
  H=(); [ -n "${KH:-}" ] && H=(--mtp-file "$KH")
  run n $B/g9-gen "$KM" -p "$P" --check-n --mtp 1 "${H[@]}"
  pfv n check-n
  run batch $B/g9-gen "$KM" -p "$P" --batch 4 -n 32
  l=$(grep -m1 -oE "batch 4: .*" "$KL/batch.log")
  if [ -z "$l" ]; then rec batch CRASH "$(grep -m1 -iE "error|what\(\)|abort|g9-gen:" "$KL/batch.log")"
  elif echo "$l" | grep -q "4 of 4 slots token- and logit-identical"; then rec batch PASS "4 of 4 slots token- and logit-identical"
  else rec batch FAIL "$(echo "$l" | grep -oE "[0-9]+ of 4 slots token- and logit-identical")"; fi
  $B/g9-gen "$KM" -p "$P" -n 48 --temp 0 > "$KL/greedy.txt" 2> "$KL/greedy.log"
  for d in 1 2; do
    $B/g9-gen "$KM" -p "$P" -n 48 --temp 0 --mtp $d "${H[@]}" > "$KL/mtp$d.txt" 2> "$KL/mtp$d.log"
    if grep -q "has no MTP head" "$KL/mtp$d.log"; then rec mtp$d SKIP "no MTP head"
    elif [ ! -s "$KL/greedy.txt" ] || [ ! -s "$KL/mtp$d.txt" ]; then
      rec mtp$d CRASH "$(grep -h -m1 -iE "error|what\(\)|abort|g9-gen:" "$KL/greedy.log" "$KL/mtp$d.log" | head -1)"
    elif cmp -s "$KL/greedy.txt" "$KL/mtp$d.txt"; then rec mtp$d PASS "same 48 tokens as greedy decode"
    else rec mtp$d FAIL "text differs from greedy decode"; fi
  done
fi
[ $fail = 0 ] && v=PASS || v=FAIL
echo "KCHECK $v $KN:${res%,}"
exit $fail
EOS

exec docker run --rm --user "$(id -u):$(id -g)" --device=/dev/kfd --device=/dev/dri --group-add video ${RENDER:+--group-add $RENDER} \
  --ipc=host --security-opt seccomp=unconfined --ulimit core=0 -e HOME=/tmp ${G9_ENV:-} "${args[@]}" -w "$ROOT" \
  "${G9_IMAGE:-mixa3607/rocm-gfx906:7.14-complete}" bash -c "$SCRIPT"
