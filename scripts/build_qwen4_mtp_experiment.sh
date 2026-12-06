#!/usr/bin/env bash
# Explicitly opt in to the two Qwen4 draft-graph backports; never reuse the stock build.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
upstream=https://github.com/ggml-org/llama.cpp.git
base=1579b02545274244eb159d204218d8dfab37baf0
projection=a105b192467c08611c1a00aec4f322bb947275ee
normalization=0a069810e605f3d5486bfea489164dba46647614

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    printf '%s\n' "Usage: bash scripts/build_qwen4_mtp_experiment.sh [build_backend.sh arguments...]"
    printf '%s\n' "Creates an isolated checkout and binary under scratch/llama.cpp-qwen4-mtp.*."
    exit 0
fi

mkdir -p "$root/scratch"
checkout="$(mktemp -d "$root/scratch/llama.cpp-qwen4-mtp.XXXXXX")"
printf 'Isolated Qwen4 MTP checkout: %s\n' "$checkout"
git -C "$checkout" init -q
git -C "$checkout" remote add origin "$upstream"
git -C "$checkout" fetch -q --depth 1 origin "$base"
git -C "$checkout" switch -q --detach "$base"
# Each commit's parent must be present for cherry-pick, but no full history is needed.
git -C "$checkout" fetch -q --depth 2 origin "$projection" "$normalization"
for commit in "$projection" "$normalization"; do
    GIT_COMMITTER_DATE="$(git -C "$checkout" show -s --format=%cI "$commit")" \
        git -C "$checkout" -c user.name='ARGUS Experimental Build' \
        -c user.email=argus@example.invalid -c commit.gpgSign=false \
        cherry-pick -x "$commit"
done
git -C "$checkout" apply --check "$root/integrations/llama.cpp/argus.patch"

# Explicitly ignore a production output override; both paths are experiment-only.
unset ARGUS_BUILD_DIR
ARGUS_LLAMA_CPP_DIR="$checkout" exec bash "$root/scripts/build_backend.sh" "$@"
