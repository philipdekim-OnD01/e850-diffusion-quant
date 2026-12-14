#!/usr/bin/env bash
# [Mac] Copy the code, and the model files in e850/files.txt whose size differs on the board, to ~/$E850_DIR on the board.
#   export E850_HOST=<board address> E850_USER=<user>    # optional: E850_PORT (22), E850_SSH_OPTS, E850_DIR, E850_FILES
#   bash e850/deploy.sh                                   # copy only
#   bash e850/deploy.sh --run e850/run_benchmark.sh ...   # copy, then run that script on the board
# The board has no rsync, so this uses tar over ssh. results/ is never sent (the board writes it; fetch it with --fetch).
#   bash e850/deploy.sh --fetch                           # board results/e850 -> local results/e850
set -euo pipefail
cd "$(dirname "$0")/.."
: "${E850_HOST:?set E850_HOST to the board address (and E850_USER)}"
E850_USER=${E850_USER:-$(whoami)}
E850_PORT=${E850_PORT:-22}
E850_DIR=${E850_DIR:-e850-diffusion-quant}
FILES=${E850_FILES:-e850/files.txt}
# shellcheck disable=SC2086  # E850_SSH_OPTS is a list of options
ssh_b() { ssh -p "$E850_PORT" ${E850_SSH_OPTS:-} "$E850_USER@$E850_HOST" "$@"; }

if [ "${1:-}" = --fetch ]; then
  mkdir -p results
  ssh_b "cd $E850_DIR && tar -cf - results/e850" | tar -xf - -C .
  echo "fetched results/e850"
  exit 0
fi

# 1) code: files git tracks or would track, without results/; plus the static probe binaries that were built
{ git ls-files -co --exclude-standard -z | grep -zv '^results/'
  for b in e850/isa_probe/isa_probe e850/microbench/stream e850/microbench/peak; do
    if [ -f "$b" ]; then printf '%s\0' "$b"; fi
  done; } \
  | COPYFILE_DISABLE=1 tar --no-xattrs -czf - --null -T - | ssh_b "mkdir -p $E850_DIR && tar -xzf - -C $E850_DIR"
echo "code -> $E850_HOST:$E850_DIR"

# 2) models: send a file only if the board has no file of the same size at the same path
remote=$(ssh_b "cd $E850_DIR && find models -type f -exec stat -c '%s %n' {} + 2>/dev/null" || true)
need=$(sed '/^ *#/d' "$FILES" | while read -r p; do
  [ -n "$p" ] || continue
  [ -e "$p" ] || { echo "deploy: missing $p (run the PC steps first)" >&2; exit 1; }
  find "$p" -type f
  if [ -f "$p.data" ]; then echo "$p.data"; fi   # ONNX external weights
done | while read -r f; do
  grep -qxF "$(stat -f %z "$f" 2>/dev/null || stat -c %s "$f") $f" <<<"$remote" || echo "$f"
done)
if [ -n "$need" ]; then
  echo "$need" | sed 's/^/  model: /'
  echo "$need" | COPYFILE_DISABLE=1 tar --no-xattrs -cf - -T - | ssh_b "tar -xf - -C $E850_DIR"
fi
echo "models up to date ($FILES)"

if [ "${1:-}" = --run ]; then
  shift
  ssh_b "cd $E850_DIR && ${RUN_ENV:-} bash $(printf '%q ' "$@")"  # RUN_ENV: NAME=value words for the board side
fi
