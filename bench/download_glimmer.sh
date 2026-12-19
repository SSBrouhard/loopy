#!/usr/bin/env bash
# Download and verify meta-models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
# (15.69 GB, 4-bit weights trained with 8-bit activations) and its DFlash-2 drafter
# dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf (1.88 GB), which `--spec mtp` uses. loopy finds the
# drafter next to the model by its name. LOOPY_GLIMMER_DFLASH=0 skips the drafter.
set -euo pipefail

CACHE_DIR="${LOOPY_MODEL_DIR:-$HOME/.cache/loopy/models}"
mkdir -p "$CACHE_DIR"

# Pinned repository revision, so the sizes and hashes below stay valid.
REVISION="${LOOPY_GLIMMER_REVISION:-916bf4e6737f6e99751310a7d4c569f21da516aa}"
BASE_URL="${LOOPY_GLIMMER_BASE_URL:-https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/$REVISION}"

MODEL_FILE="Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
MODEL_BYTES=15686273440
MODEL_SHA256="ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"
DFLASH_FILE="dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DFLASH_BYTES=1883980192
DFLASH_SHA256="f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2"
MIN_FREE_GB="${LOOPY_GLIMMER_MIN_FREE_GB:-25}"

file_size() {
    stat -f%z "$1" 2>/dev/null || stat -c%s "$1"
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

# fetch <file> <bytes> <sha256> <architecture string in the header>
fetch() {
    local file="$1" bytes="$2" sha="$3" arch="$4"
    local path="$CACHE_DIR/$file"
    local stamp="$path.sha256-ok"
    local have=0
    if [[ -f "$path" ]]; then
        have=$(file_size "$path")
    fi
    if [[ "$have" -gt "$bytes" ]]; then
        echo "Existing $path ($have bytes) is larger than expected; removing before re-download." >&2
        rm -f "$path" "$stamp"
        have=0
    fi
    if [[ "$have" -ne "$bytes" ]]; then
        rm -f "$stamp"
        local free_bytes
        free_bytes=$(python3 -c 'import shutil, sys; print(shutil.disk_usage(sys.argv[1]).free)' "$CACHE_DIR")
        if [[ "$free_bytes" -lt $((bytes - have + 2000000000)) ]]; then
            echo "ERROR: not enough disk space in $CACHE_DIR for $file ($((free_bytes / 1000000000)) GB free)." >&2
            return 1
        fi
        echo "Downloading $BASE_URL/$file -> $path"
        curl -fL -C - --retry 5 --retry-delay 3 --progress-bar -o "$path" "$BASE_URL/$file"
    fi
    have=$(file_size "$path")
    if [[ "$have" -ne "$bytes" ]]; then
        echo "ERROR: size mismatch for $path: got $have bytes, expected $bytes" >&2
        return 1
    fi
    python3 -c '
import struct, sys
path, arch = sys.argv[1], sys.argv[2].encode()
with open(path, "rb") as f:
    magic = f.read(4)
    ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
    assert magic == b"GGUF", f"bad GGUF magic: {magic!r}"
    # general.architecture is among the first keys.
    assert arch in f.read(65536), f"GGUF header does not name the {arch.decode()} architecture"
print(f"Verified {path}: GGUF v{ver}, {n_tensors} tensors, {n_kv} metadata keys")
' "$path" "$arch"
    # Hashing takes a while for the large file, so a passed check is remembered.
    if [[ ! -f "$stamp" ]]; then
        local actual
        actual=$(sha256_of "$path")
        if [[ "$actual" != "$sha" ]]; then
            echo "ERROR: SHA-256 mismatch for $path: got $actual, expected $sha" >&2
            return 1
        fi
        echo "$actual" >"$stamp"
    fi
    echo "$file ready at $path (SHA-256 OK)"
}

free_gb=$(python3 -c 'import shutil, sys; print(shutil.disk_usage(sys.argv[1]).free // 10**9)' "$CACHE_DIR")
if [[ ! -f "$CACHE_DIR/$MODEL_FILE" && "$free_gb" -lt "$MIN_FREE_GB" ]]; then
    echo "ERROR: ${free_gb} GB free in $CACHE_DIR, need at least ${MIN_FREE_GB} GB." >&2
    exit 1
fi

fetch "$MODEL_FILE" "$MODEL_BYTES" "$MODEL_SHA256" "muse-glimmer"
if [[ "${LOOPY_GLIMMER_DFLASH:-1}" != "0" ]]; then
    fetch "$DFLASH_FILE" "$DFLASH_BYTES" "$DFLASH_SHA256" "dflash"
fi
