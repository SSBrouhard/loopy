#!/usr/bin/env bash
# Cost-frugal workflow wrapper for running and benchmarking loopy on an RTX 5090 via instabox.
# Keep --auto-suspend and --delete-after short so idle GPU minutes are not wasted.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BOX="${LOOPY_BOX:-loopy-5090}"
GPU="${LOOPY_GPU:-rtx5090}"
SNAPSHOT="${LOOPY_SNAPSHOT:-}"
TEMPLATE="${LOOPY_TEMPLATE:-gpu-metal}"
AUTO_SUSPEND="${LOOPY_AUTO_SUSPEND:-5m}"
DELETE_AFTER="${LOOPY_DELETE_AFTER:-2h}"
QUEUE_TIMEOUT="${LOOPY_QUEUE_TIMEOUT:-30m}"
REMOTE_REPO="${LOOPY_REMOTE_REPO:-loopy}"
REMOTE_LLAMA_DIR="${LOOPY_REMOTE_LLAMA_DIR:-llama.cpp}"

AUTO_STOP=0
POSITIONAL=()
for arg in "$@"; do
    case "$arg" in
        --auto-stop)
            AUTO_STOP=1
            ;;
        *)
            POSITIONAL+=("$arg")
            ;;
    esac
done
set -- "${POSITIONAL[@]}"

CMD="${1:-help}"
if [[ $# -gt 0 ]]; then
    shift
fi

cleanup_box() {
    if [[ "$AUTO_STOP" -eq 1 ]]; then
        echo "[instabox_5090] Auto-stopping $BOX..." >&2
        instabox stop "$BOX" >/dev/null 2>&1 || true
    fi
}
trap cleanup_box EXIT

require_instabox() {
    if ! command -v instabox >/dev/null 2>&1; then
        echo "ERROR: instabox CLI not found in PATH." >&2
        exit 1
    fi
}

cmd_check() {
    require_instabox
    echo "Checking instabox installation and login state..."
    if instabox whoami; then
        echo "instabox CLI is authenticated."
        instabox ls || true
    else
        echo "instabox is not authenticated or API check failed. Run: instabox login" >&2
        return 1
    fi
}

cmd_up() {
    require_instabox
    if instabox get "$BOX" >/dev/null 2>&1; then
        echo "Box $BOX already exists; starting..."
        instabox start "$BOX" --queue --queue-timeout "$QUEUE_TIMEOUT"
    else
        echo "Creating $BOX (--gpu $GPU --auto-suspend $AUTO_SUSPEND --delete-after $DELETE_AFTER)..."
        local args=(
            create
            --name "$BOX"
            --gpu "$GPU"
            --queue
            --queue-timeout "$QUEUE_TIMEOUT"
            --auto-suspend "$AUTO_SUSPEND"
            --delete-after "$DELETE_AFTER"
        )
        if [[ -n "$SNAPSHOT" ]]; then
            args+=(--snapshot "$SNAPSHOT")
        elif [[ -n "$TEMPLATE" ]]; then
            args+=(--template "$TEMPLATE")
        fi
        instabox "${args[@]}"
    fi
    instabox exec "$BOX" -- nvidia-smi
}

cmd_sync() {
    require_instabox
    local tmp_list tmp_tar
    tmp_list="$(mktemp "${TMPDIR:-/tmp}/loopy-files.XXXXXX")"
    tmp_tar="$(mktemp "${TMPDIR:-/tmp}/loopy-src.XXXXXX.tar.gz")"
    trap 'rm -f "$tmp_list" "$tmp_tar"; cleanup_box' EXIT

    (
        cd "$REPO_ROOT"
        git ls-files -co --exclude-standard | grep -vE '^(target/|bench/results/|bench/__pycache__/|.*\.pyc$|.*\.gguf$|.*\.loopy-pack$)' >"$tmp_list"
        if [[ -f "bench/results/llama_baseline.json" ]]; then
            echo "bench/results/llama_baseline.json" >>"$tmp_list"
        fi
        tar -czf "$tmp_tar" -T "$tmp_list"
    )
    instabox push "$BOX" "$tmp_tar" /tmp/loopy_src.tar.gz
    instabox exec "$BOX" -- bash -lc "mkdir -p \"\$HOME/$REMOTE_REPO\" && tar -xzf /tmp/loopy_src.tar.gz -C \"\$HOME/$REMOTE_REPO\" && rm -f /tmp/loopy_src.tar.gz"
    rm -f "$tmp_list" "$tmp_tar"
    trap cleanup_box EXIT
    echo "Synced repo to $BOX:\$HOME/$REMOTE_REPO"
}

cmd_setup() {
    require_instabox
    local remote_script
    remote_script="$(mktemp "${TMPDIR:-/tmp}/loopy-setup.XXXXXX.sh")"
    cat >"$remote_script" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PATH="\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH"

nvidia-smi
command -v nvcc >/dev/null 2>&1 && nvcc --version || { echo "ERROR: nvcc not found"; exit 1; }

if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
    export PATH="\$HOME/.cargo/bin:\$PATH"
fi
rustc --version
cargo --version

if ! command -v cmake >/dev/null 2>&1; then
    if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
        sudo apt-get update -qq && sudo apt-get install -y -qq cmake ninja-build git curl python3 build-essential pkg-config libssl-dev libcurl4-openssl-dev
    else
        apt-get update -qq && apt-get install -y -qq cmake ninja-build git curl python3 build-essential pkg-config libssl-dev libcurl4-openssl-dev
    fi
fi

LLAMA_DIR="\$HOME/$REMOTE_LLAMA_DIR"
if [[ ! -d "\$LLAMA_DIR" ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "\$LLAMA_DIR"
fi
if [[ ! -x "\$LLAMA_DIR/build/bin/llama-bench" ]] || [[ ! -x "\$LLAMA_DIR/build/bin/llama-server" ]]; then
    cmake -S "\$LLAMA_DIR" -B "\$LLAMA_DIR/build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="120"
    cmake --build "\$LLAMA_DIR/build" --target llama-bench llama-server llama-tokenize -j"\$(nproc)"
fi

cd "\$HOME/$REMOTE_REPO"
LOOPY_SKIP_Q2=1 bash bench/download_models.sh
EOF
    instabox push "$BOX" "$remote_script" /tmp/loopy_setup.sh
    rm -f "$remote_script"
    instabox exec "$BOX" --timeout 600 -- bash -lc "chmod +x /tmp/loopy_setup.sh && /tmp/loopy_setup.sh && rm -f /tmp/loopy_setup.sh"
}

cmd_test() {
    require_instabox
    local extra_flags=()
    local real_suite=0
    for arg in "$@"; do
        if [[ "$arg" == "--real" ]]; then
            real_suite=1
        else
            extra_flags+=("$arg")
        fi
    done

    local extra_quoted=""
    if [[ ${#extra_flags[@]} -gt 0 ]]; then
        printf -v extra_quoted '%q ' "${extra_flags[@]}"
    fi

    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
        cd \"\$HOME/$REMOTE_REPO\"
        cargo test --workspace -- --test-threads=1 ${extra_quoted}
    "
    if [[ "$real_suite" -eq 1 ]]; then
        instabox exec "$BOX" --timeout 600 -- bash -lc "
            set -euo pipefail
            export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
            cd \"\$HOME/$REMOTE_REPO\"
            cargo test --release -p loopy-engine --test cuda_engine_tests -- --ignored --nocapture test_real_gemma4_26b_cuda_5090_suite
        "
    fi
}

cmd_bench() {
    require_instabox
    local extra_quoted=""
    if [[ $# -gt 0 ]]; then
        printf -v extra_quoted '%q ' "$@"
    fi
    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
        export LLAMA_BIN_DIR=\"\$HOME/$REMOTE_LLAMA_DIR/build/bin\"
        cd \"\$HOME/$REMOTE_REPO\"
        cargo build --release -p loopy-cli
        ./target/release/loopy inspect \"\$HOME/.cache/loopy/models/gemma-4-26B_q4_0-it.gguf\"
        python3 bench/compare.py \
            --skip-build \
            --rounds 3 \
            --specs off,suffix,mtp,auto \
            --llama-modes none,ngram-simple,draft-mtp \
            --batch-sizes 8,16 \
            --skip-q2 \
            --out-md bench/results/comparison_5090.md \
            --out-json bench/results/comparison_5090.json \
            ${extra_quoted}
    "
}

cmd_ollama() {
    require_instabox
    local extra_quoted=""
    if [[ $# -gt 0 ]]; then
        printf -v extra_quoted '%q ' "$@"
    fi
    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        export PATH=\"\$HOME/.local/bin:\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
        export LLAMA_BIN_DIR=\"\$HOME/$REMOTE_LLAMA_DIR/build/bin\"
        if ! command -v ollama >/dev/null 2>&1; then
            echo 'Installing ollama...' >&2
            if ! command -v zstd >/dev/null 2>&1; then
                if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
                    sudo apt-get update -qq && sudo apt-get install -y -qq zstd
                else
                    apt-get update -qq && apt-get install -y -qq zstd
                fi
            fi
            if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
                curl -fsSL https://ollama.com/install.sh | sudo sh
            else
                curl -fsSL https://ollama.com/install.sh | sh
            fi
        fi
        ollama --version
        cd \"\$HOME/$REMOTE_REPO\"
        python3 bench/bench_ollama.py \
            --rounds 2 \
            --sections single \
            --out-json bench/results/ollama_5090.json \
            --comparison-json bench/results/comparison_5090.json \
            ${extra_quoted}
    "
}

cmd_setup_qwen4() {
    require_instabox
    local remote_script
    remote_script="$(mktemp "${TMPDIR:-/tmp}/loopy-setup-qwen4.XXXXXX")"
    cat >"$remote_script" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PATH="\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH"

LLAMA_DIR="\$HOME/$REMOTE_LLAMA_DIR"
if ! command -v cmake >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1; then
    if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
        sudo apt-get update -qq && sudo apt-get install -y -qq cmake ninja-build git curl python3 build-essential pkg-config libssl-dev libcurl4-openssl-dev
    else
        apt-get update -qq && apt-get install -y -qq cmake ninja-build git curl python3 build-essential pkg-config libssl-dev libcurl4-openssl-dev
    fi
fi
if [[ ! -d "\$LLAMA_DIR" ]]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "\$LLAMA_DIR"
fi
if [[ ! -f "\$LLAMA_DIR/src/models/qwen4exp.cpp" ]]; then
    echo "Updating llama.cpp to pull qwen4exp support..." >&2
    git -C "\$LLAMA_DIR" fetch --depth 1 origin master
    git -C "\$LLAMA_DIR" reset --hard FETCH_HEAD
    cmake -S "\$LLAMA_DIR" -B "\$LLAMA_DIR/build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="120"
    cmake --build "\$LLAMA_DIR/build" --target llama-bench llama-server llama-tokenize -j"\$(nproc)"
else
    echo "llama.cpp already has qwen4exp.cpp; checking binaries..." >&2
    if [[ ! -x "\$LLAMA_DIR/build/bin/llama-bench" ]] || [[ ! -x "\$LLAMA_DIR/build/bin/llama-server" ]] || [[ ! -x "\$LLAMA_DIR/build/bin/llama-tokenize" ]]; then
        cmake -S "\$LLAMA_DIR" -B "\$LLAMA_DIR/build" -G Ninja \
            -DCMAKE_BUILD_TYPE=Release \
            -DGGML_CUDA=ON \
            -DCMAKE_CUDA_ARCHITECTURES="120"
        cmake --build "\$LLAMA_DIR/build" --target llama-bench llama-server llama-tokenize -j"\$(nproc)"
    fi
fi

df -h "\$HOME" "\$HOME/.cache" || true
cd "\$HOME/$REMOTE_REPO"
bash bench/download_qwen4.sh
EOF
    instabox push "$BOX" "$remote_script" /tmp/loopy_setup_qwen4.sh
    rm -f "$remote_script"
    instabox exec "$BOX" --timeout 600 -- bash -lc "chmod +x /tmp/loopy_setup_qwen4.sh && /tmp/loopy_setup_qwen4.sh && rm -f /tmp/loopy_setup_qwen4.sh"
}

cmd_test_qwen4() {
    require_instabox
    local extra_flags=()
    local real_suite=0
    for arg in "$@"; do
        if [[ "$arg" == "--real" ]]; then
            real_suite=1
        else
            extra_flags+=("$arg")
        fi
    done

    local extra_quoted=""
    if [[ ${#extra_flags[@]} -gt 0 ]]; then
        printf -v extra_quoted '%q ' "${extra_flags[@]}"
    fi

    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
        cd \"\$HOME/$REMOTE_REPO\"
        cargo test --workspace -- --test-threads=1 ${extra_quoted}
    "
    if [[ "$real_suite" -eq 1 ]]; then
        instabox exec "$BOX" --timeout 600 -- bash -lc "
            set -euo pipefail
            export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
            cd \"\$HOME/$REMOTE_REPO\"
            cargo test --release -p loopy-engine --test qwen4_cuda_tests -- --ignored --nocapture test_real_qwen4_35b_cuda_5090_suite
        "
    fi
}

cmd_bench_qwen4() {
    require_instabox
    local extra_quoted=""
    if [[ $# -gt 0 ]]; then
        printf -v extra_quoted '%q ' "$@"
    fi
    # The full comparison runs longer than instabox exec's 600 s cap, so it runs detached on
    # the box and this side polls the log until it finishes.
    local log="/tmp/loopy_bench_qwen4.log"
    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
        cd \"\$HOME/$REMOTE_REPO\"
        cargo build --release -p loopy-cli
        QWEN4_MODEL=\"\$HOME/.cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf\"
        ./target/release/loopy inspect \"\$QWEN4_MODEL\"
        cat >/tmp/loopy_bench_qwen4.sh <<'INNER'
#!/usr/bin/env bash
export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
export LLAMA_BIN_DIR=\"\$HOME/$REMOTE_LLAMA_DIR/build/bin\"
cd \"\$HOME/$REMOTE_REPO\"
# llama.cpp gathers token embeddings from the memory-mapped GGUF on the host. On a 24 GB box
# a cold page cache adds up to 40% run-to-run noise to its prefill, so warm it first.
cat \"\$HOME/.cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf\" >/dev/null
python3 bench/compare.py \\
    --model \"\$HOME/.cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf\" \\
    --prompts-json bench/prompts_qwen4.json \\
    --builtin-mtp --skip-build --rounds 5 \\
    --precision-reference bench/results/qwen4_f32_reference.json \\
    --specs off,suffix,mtp,auto \\
    --llama-modes none,ngram-simple,draft-mtp \\
    --batch-sizes 8,16 --skip-q2 \\
    --out-md bench/results/comparison_qwen4_5090.md \\
    --out-json bench/results/comparison_qwen4_5090.json \\
    ${extra_quoted}
echo \"BENCH_EXIT \$?\"
INNER
        setsid nohup bash /tmp/loopy_bench_qwen4.sh >$log 2>&1 </dev/null &
    "
    echo "Benchmark running on $BOX; log at $log"
    until instabox exec "$BOX" -- bash -lc "grep -q BENCH_EXIT $log" >/dev/null 2>&1; do
        sleep 60
    done
    instabox exec "$BOX" -- bash -lc "tail -n 40 $log"
}

cmd_ollama_qwen4() {
    require_instabox
    local extra_quoted=""
    if [[ $# -gt 0 ]]; then
        printf -v extra_quoted '%q ' "$@"
    fi
    # The full Ollama run (per-prompt suite, prefill, MTP and 8/16 concurrent users, 5 rounds)
    # runs longer than instabox exec's 600 s cap, so it runs detached on the box and this
    # side polls the log until it finishes, like bench-qwen4.
    local log="/tmp/loopy_ollama_qwen4.log"
    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        if ! command -v ollama >/dev/null 2>&1; then
            echo 'Installing ollama...' >&2
            if ! command -v zstd >/dev/null 2>&1; then
                if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
                    sudo apt-get update -qq && sudo apt-get install -y -qq zstd
                else
                    apt-get update -qq && apt-get install -y -qq zstd
                fi
            fi
            if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
                curl -fsSL https://ollama.com/install.sh | sudo sh
            else
                curl -fsSL https://ollama.com/install.sh | sh
            fi
        fi
        # The installer enables a systemd service that would hold the GPU between runs.
        # The bench starts its own private ollama serve, so keep the service off.
        if command -v systemctl >/dev/null 2>&1 && systemctl list-unit-files ollama.service >/dev/null 2>&1; then
            if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
                sudo systemctl disable --now ollama >/dev/null 2>&1 || true
            else
                systemctl disable --now ollama >/dev/null 2>&1 || true
            fi
        fi
        ollama --version
        cat >/tmp/loopy_ollama_qwen4.sh <<'INNER'
#!/usr/bin/env bash
export PATH=\"\$HOME/.local/bin:\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
export LLAMA_BIN_DIR=\"\$HOME/$REMOTE_LLAMA_DIR/build/bin\"
cd \"\$HOME/$REMOTE_REPO\"
python3 bench/bench_ollama.py \\
    --model \"\$HOME/.cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf\" \\
    --model-name loopy-qwen4-35b-q4km \\
    --prompts-json bench/prompts_qwen4.json \\
    --comparison-json bench/results/comparison_qwen4_5090.json \\
    --out-json bench/results/ollama_qwen4_5090.json \\
    --rounds 5 \\
    --sections single,prefill,mtp,batch \\
    --batch-sizes 8,16 \\
    --batch-ctx-size 8192 \\
    --mtp-draft-n 3 \\
    --cleanup-model \\
    ${extra_quoted}
echo \"BENCH_EXIT \$?\"
INNER
        setsid nohup bash /tmp/loopy_ollama_qwen4.sh >$log 2>&1 </dev/null &
    "
    echo "Ollama benchmark running on $BOX; log at $log"
    until instabox exec "$BOX" -- bash -lc "grep -q BENCH_EXIT $log" >/dev/null 2>&1; do
        sleep 60
    done
    instabox exec "$BOX" -- bash -lc "tail -n 60 $log"
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/ollama_qwen4_5090.json" "$REPO_ROOT/bench/results/ollama_qwen4_5090.json"
}

# ---------------------------------------------------------------------------------------------
# Inkling 2 Mini (inkling2_loop). These subcommands never stop, pause or remove the box, and
# they ignore --auto-stop. Create the box with LOOPY_AUTO_SUSPEND=0 so it does not pause between
# steps. See docs/inkling2_mini_spec.md for the run order.
# ---------------------------------------------------------------------------------------------

# llama.cpp gets its own checkout for Inkling so the Qwen4 and Gemma baselines keep their build.
# The pinned commit has the inkling2_loop graph (PR 32694) and the loop-slot scale fix (PR 32704).
REMOTE_LLAMA_INKLING2_DIR="${LOOPY_REMOTE_LLAMA_INKLING2_DIR:-llama.cpp-inkling2}"
INKLING2_LLAMA_COMMIT="${LOOPY_INKLING2_LLAMA_COMMIT:-aa16847d7c49c1094d076dc8e1cdd2413b485a98}"
INKLING2_MODEL_FILE="Inkling-2-Mini-NVFP4.gguf"
INKLING2_DSPARK_FILE="dspark-Inkling-2-Mini-Q8_0.gguf"

inkling2_keep_box() {
    if [[ "$AUTO_STOP" -eq 1 ]]; then
        echo "[instabox_5090] Ignoring --auto-stop for Inkling subcommands; $BOX stays up." >&2
        AUTO_STOP=0
    fi
}

# Polls a detached remote job's log until it prints BENCH_EXIT, then shows the tail.
inkling2_wait_log() {
    local log="$1"
    local lines="${2:-40}"
    until instabox exec "$BOX" -- bash -lc "grep -q BENCH_EXIT $log" >/dev/null 2>&1; do
        sleep 60
    done
    instabox exec "$BOX" -- bash -lc "tail -n $lines $log"
    if ! instabox exec "$BOX" -- bash -lc "grep -q 'BENCH_EXIT 0' $log" >/dev/null 2>&1; then
        echo "ERROR: remote job failed; full log at $BOX:$log" >&2
        return 1
    fi
}

cmd_setup_inkling2() {
    require_instabox
    inkling2_keep_box
    local remote_script
    remote_script="$(mktemp "${TMPDIR:-/tmp}/loopy-setup-inkling2.XXXXXX")"
    cat >"$remote_script" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PATH="\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH"

LLAMA_DIR="\$HOME/$REMOTE_LLAMA_INKLING2_DIR"
LLAMA_COMMIT="$INKLING2_LLAMA_COMMIT"
if ! command -v cmake >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1; then
    if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
        sudo apt-get update -qq && sudo apt-get install -y -qq cmake ninja-build git curl python3 build-essential pkg-config libssl-dev libcurl4-openssl-dev
    else
        apt-get update -qq && apt-get install -y -qq cmake ninja-build git curl python3 build-essential pkg-config libssl-dev libcurl4-openssl-dev
    fi
fi
if [[ ! -d "\$LLAMA_DIR/.git" ]]; then
    git init -q "\$LLAMA_DIR"
    git -C "\$LLAMA_DIR" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
if [[ "\$(git -C "\$LLAMA_DIR" rev-parse HEAD 2>/dev/null || true)" != "\$LLAMA_COMMIT" ]]; then
    echo "Checking out llama.cpp \$LLAMA_COMMIT for inkling2_loop support..." >&2
    git -C "\$LLAMA_DIR" fetch --depth 1 origin "\$LLAMA_COMMIT"
    git -C "\$LLAMA_DIR" reset --hard FETCH_HEAD
    rm -rf "\$LLAMA_DIR/build"
fi
if [[ ! -f "\$LLAMA_DIR/src/models/inkling2-loop.cpp" ]]; then
    echo "ERROR: llama.cpp at \$LLAMA_COMMIT has no src/models/inkling2-loop.cpp" >&2
    exit 1
fi
if [[ ! -x "\$LLAMA_DIR/build/bin/llama-bench" ]] || [[ ! -x "\$LLAMA_DIR/build/bin/llama-server" ]] || [[ ! -x "\$LLAMA_DIR/build/bin/llama-tokenize" ]]; then
    cmake -S "\$LLAMA_DIR" -B "\$LLAMA_DIR/build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="120"
    cmake --build "\$LLAMA_DIR/build" --target llama-bench llama-server llama-tokenize -j"\$(nproc)"
fi

df -h "\$HOME" "\$HOME/.cache" || true
cd "\$HOME/$REMOTE_REPO"
bash bench/download_inkling2.sh
EOF
    # The llama.cpp CUDA build plus the 17.6 GB download can run longer than instabox exec's
    # 600 s cap, so the script runs detached on the box and this side polls its log.
    local log="/tmp/loopy_setup_inkling2.log"
    instabox push "$BOX" "$remote_script" /tmp/loopy_setup_inkling2.sh
    rm -f "$remote_script"
    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        chmod +x /tmp/loopy_setup_inkling2.sh
        cat >/tmp/loopy_setup_inkling2_wrap.sh <<'INNER'
#!/usr/bin/env bash
/tmp/loopy_setup_inkling2.sh
echo \"BENCH_EXIT \$?\"
INNER
        setsid nohup bash /tmp/loopy_setup_inkling2_wrap.sh >$log 2>&1 </dev/null &
    "
    echo "Inkling setup running on $BOX; log at $log"
    inkling2_wait_log "$log" 40
}

cmd_test_inkling2() {
    require_instabox
    inkling2_keep_box
    local extra_flags=()
    local real_suite=0
    for arg in "$@"; do
        if [[ "$arg" == "--real" ]]; then
            real_suite=1
        else
            extra_flags+=("$arg")
        fi
    done

    local extra_quoted=""
    if [[ ${#extra_flags[@]} -gt 0 ]]; then
        printf -v extra_quoted '%q ' "${extra_flags[@]}"
    fi

    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
        cd \"\$HOME/$REMOTE_REPO\"
        cargo test --workspace -- --test-threads=1 ${extra_quoted}
    "
    if [[ "$real_suite" -eq 1 ]]; then
        instabox exec "$BOX" --timeout 600 -- bash -lc "
            set -euo pipefail
            export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
            export LOOPY_INKLING2_GGUF=\"\${LOOPY_INKLING2_GGUF:-\$HOME/.cache/loopy/models/$INKLING2_MODEL_FILE}\"
            cd \"\$HOME/$REMOTE_REPO\"
            cargo test --release -p loopy-engine --test inkling2_cuda_tests -- --ignored --nocapture test_real_inkling2_mini_cuda
            cargo test --release -p loopy-engine --test inkling2_prefill_cuda_tests -- --ignored --nocapture test_real_inkling2_mini_fast_prefill
            cargo test --release -p loopy-engine --test inkling2_batch_cuda_tests -- --ignored --nocapture test_real_inkling2_mini_batch
            export LOOPY_INKLING2_DSPARK_GGUF=\"\${LOOPY_INKLING2_DSPARK_GGUF:-\$HOME/.cache/loopy/models/$INKLING2_DSPARK_FILE}\"
            if [[ -f \"\$LOOPY_INKLING2_DSPARK_GGUF\" ]]; then
                cargo test --release -p loopy-engine --test inkling2_dspark_cuda_tests -- --ignored --nocapture test_real_inkling2_dspark_cuda
            else
                echo \"DSpark drafter not found at \$LOOPY_INKLING2_DSPARK_GGUF; skipping the DSpark real-model test\" >&2
            fi
        "
    fi
}

# Builds bench/results/inkling2_f32_reference.json with `loopy reference` (CPU by default, pass
# `--device gpu` once a GPU reference exists for this architecture). compare.py picks the file
# up for its Ref Parity column. Extra arguments go to `loopy reference`.
cmd_reference_inkling2() {
    require_instabox
    inkling2_keep_box
    local extra_quoted=""
    if [[ $# -gt 0 ]]; then
        printf -v extra_quoted '%q ' "$@"
    fi
    local log="/tmp/loopy_reference_inkling2.log"
    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
        cd \"\$HOME/$REMOTE_REPO\"
        cargo build --release -p loopy-cli
        cat >/tmp/loopy_reference_inkling2.sh <<'INNER'
#!/usr/bin/env bash
export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
cd \"\$HOME/$REMOTE_REPO\"
./target/release/loopy reference \\
    --model \"\$HOME/.cache/loopy/models/$INKLING2_MODEL_FILE\" \\
    --prompts-json bench/prompts_inkling2.json \\
    --out bench/results/inkling2_f32_reference.json \\
    ${extra_quoted}
echo \"BENCH_EXIT \$?\"
INNER
        setsid nohup bash /tmp/loopy_reference_inkling2.sh >$log 2>&1 </dev/null &
    "
    echo "Inkling reference running on $BOX; log at $log"
    inkling2_wait_log "$log" 40
}

cmd_bench_inkling2() {
    require_instabox
    inkling2_keep_box
    local extra_quoted=""
    if [[ $# -gt 0 ]]; then
        printf -v extra_quoted '%q ' "$@"
    fi
    # The full comparison runs longer than instabox exec's 600 s cap, so it runs detached on
    # the box and this side polls the log until it finishes.
    local log="/tmp/loopy_bench_inkling2.log"
    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
        cd \"\$HOME/$REMOTE_REPO\"
        cargo build --release -p loopy-cli
        INKLING2_MODEL=\"\$HOME/.cache/loopy/models/$INKLING2_MODEL_FILE\"
        ./target/release/loopy inspect \"\$INKLING2_MODEL\"
        cat >/tmp/loopy_bench_inkling2.sh <<'INNER'
#!/usr/bin/env bash
export PATH=\"\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
export LLAMA_BIN_DIR=\"\$HOME/$REMOTE_LLAMA_INKLING2_DIR/build/bin\"
cd \"\$HOME/$REMOTE_REPO\"
# llama.cpp gathers token embeddings from the memory-mapped GGUF on the host. A cold page cache
# adds run-to-run noise to its prefill, so warm it first.
cat \"\$HOME/.cache/loopy/models/$INKLING2_MODEL_FILE\" >/dev/null
INKLING2_BATCH_ARG=\"--skip-batch\"
if [[ -n \"${LOOPY_INKLING2_BATCH_SIZES:-8,16,32}\" ]]; then
    INKLING2_BATCH_ARG=\"--batch-sizes ${LOOPY_INKLING2_BATCH_SIZES:-8,16,32}\"
fi
python3 bench/compare.py \\
    --model \"\$HOME/.cache/loopy/models/$INKLING2_MODEL_FILE\" \\
    --prompts-json bench/prompts_inkling2.json \\
    --skip-build --rounds 5 \\
    --precision-reference bench/results/inkling2_f32_reference.json \\
    --specs off,suffix \\
    --llama-modes none,ngram-simple \\
    \$INKLING2_BATCH_ARG --skip-q2 \\
    --out-md bench/results/comparison_inkling2_5090.md \\
    --out-json bench/results/comparison_inkling2_5090.json \\
    ${extra_quoted}
status=\$?
# DSpark leg: loopy --spec mtp with the drafter as --assistant, loopy only, in its own report so
# the plain and suffix tables above keep their shape. LOOPY_INKLING2_DSPARK=0 skips it.
DSPARK_MODEL=\"\$HOME/.cache/loopy/models/$INKLING2_DSPARK_FILE\"
if [[ \"${LOOPY_INKLING2_DSPARK:-1}\" != \"0\" && -f \"\$DSPARK_MODEL\" ]]; then
    python3 bench/compare.py \\
        --model \"\$HOME/.cache/loopy/models/$INKLING2_MODEL_FILE\" \\
        --assistant \"\$DSPARK_MODEL\" \\
        --prompts-json bench/prompts_inkling2.json \\
        --skip-build --rounds 5 \\
        --precision-reference bench/results/inkling2_f32_reference.json \\
        --specs mtp --loopy-only \\
        --skip-batch --skip-q2 \\
        --out-md bench/results/comparison_inkling2_dspark_5090.md \\
        --out-json bench/results/comparison_inkling2_dspark_5090.json \\
        ${extra_quoted}
    dspark_status=\$?
    echo \"DSPARK_EXIT \$dspark_status\"
    if [[ \$status -eq 0 ]]; then status=\$dspark_status; fi
else
    echo \"Skipping the DSpark leg (drafter missing at \$DSPARK_MODEL or LOOPY_INKLING2_DSPARK=0)\"
fi
echo \"BENCH_EXIT \$status\"
INNER
        setsid nohup bash /tmp/loopy_bench_inkling2.sh >$log 2>&1 </dev/null &
    "
    echo "Benchmark running on $BOX; log at $log"
    # compare.py exits 2 when greedy parity fails, so show the tail without failing this side.
    until instabox exec "$BOX" -- bash -lc "grep -q BENCH_EXIT $log" >/dev/null 2>&1; do
        sleep 60
    done
    instabox exec "$BOX" -- bash -lc "tail -n 40 $log"
}

# Ollama leg for Inkling. Off by default because Ollama support for inkling2_loop is unconfirmed.
# Set LOOPY_INKLING2_OLLAMA=1 to run it.
cmd_ollama_inkling2() {
    require_instabox
    inkling2_keep_box
    if [[ "${LOOPY_INKLING2_OLLAMA:-0}" != "1" ]]; then
        echo "Skipping the Ollama leg for Inkling 2 Mini: Ollama support for inkling2_loop is unconfirmed." >&2
        echo "Set LOOPY_INKLING2_OLLAMA=1 to run it anyway." >&2
        return 0
    fi
    local extra_quoted=""
    if [[ $# -gt 0 ]]; then
        printf -v extra_quoted '%q ' "$@"
    fi
    local log="/tmp/loopy_ollama_inkling2.log"
    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        if ! command -v ollama >/dev/null 2>&1; then
            echo 'Installing ollama...' >&2
            if ! command -v zstd >/dev/null 2>&1; then
                if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
                    sudo apt-get update -qq && sudo apt-get install -y -qq zstd
                else
                    apt-get update -qq && apt-get install -y -qq zstd
                fi
            fi
            if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
                curl -fsSL https://ollama.com/install.sh | sudo sh
            else
                curl -fsSL https://ollama.com/install.sh | sh
            fi
        fi
        # The installer enables a systemd service that would hold the GPU between runs.
        # The bench starts its own private ollama serve, so keep the service off.
        if command -v systemctl >/dev/null 2>&1 && systemctl list-unit-files ollama.service >/dev/null 2>&1; then
            if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
                sudo systemctl disable --now ollama >/dev/null 2>&1 || true
            else
                systemctl disable --now ollama >/dev/null 2>&1 || true
            fi
        fi
        ollama --version
        cat >/tmp/loopy_ollama_inkling2.sh <<'INNER'
#!/usr/bin/env bash
export PATH=\"\$HOME/.local/bin:\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"
export LLAMA_BIN_DIR=\"\$HOME/$REMOTE_LLAMA_INKLING2_DIR/build/bin\"
cd \"\$HOME/$REMOTE_REPO\"
python3 bench/bench_ollama.py \\
    --model \"\$HOME/.cache/loopy/models/$INKLING2_MODEL_FILE\" \\
    --model-name loopy-inkling2-mini-nvfp4 \\
    --prompts-json bench/prompts_inkling2.json \\
    --comparison-json bench/results/comparison_inkling2_5090.json \\
    --out-json bench/results/ollama_inkling2_5090.json \\
    --rounds 5 \\
    --sections single,prefill \\
    --cleanup-model \\
    ${extra_quoted}
echo \"BENCH_EXIT \$?\"
INNER
        setsid nohup bash /tmp/loopy_ollama_inkling2.sh >$log 2>&1 </dev/null &
    "
    echo "Ollama benchmark running on $BOX; log at $log"
    until instabox exec "$BOX" -- bash -lc "grep -q BENCH_EXIT $log" >/dev/null 2>&1; do
        sleep 60
    done
    instabox exec "$BOX" -- bash -lc "tail -n 60 $log"
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/ollama_inkling2_5090.json" "$REPO_ROOT/bench/results/ollama_inkling2_5090.json" || true
}

# ---------------------------------------------------------------------------------------------
# Muse Glimmer 1.5 30B (muse-glimmer) with its DFlash-2 drafter. Like the Inkling subcommands,
# these never stop, pause or remove the box and they ignore --auto-stop. Create the box with
# LOOPY_AUTO_SUSPEND=0 and a longer LOOPY_DELETE_AFTER. Run order: setup-glimmer,
# baseline-glimmer, sync, test-glimmer [--real], bench-glimmer, pull.
# ---------------------------------------------------------------------------------------------

# llama.cpp gets its own checkout so the other baselines keep their build. The pinned commit has
# the muse-glimmer graph and the draft-dflash2 speculative type.
REMOTE_LLAMA_GLIMMER_DIR="${LOOPY_REMOTE_LLAMA_GLIMMER_DIR:-llama.cpp-glimmer}"
GLIMMER_LLAMA_COMMIT="${LOOPY_GLIMMER_LLAMA_COMMIT:-e922afc6eaafefa3aafe1ef5a806643171b46841}"
GLIMMER_MODEL_FILE="Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
GLIMMER_DFLASH_FILE="dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

# Pushes a script to the box, runs it detached (instabox exec is capped at 600 s) and polls its
# log until it prints BENCH_EXIT. Arguments: job name, local script path, tail lines.
glimmer_run_detached() {
    local name="$1"
    local script="$2"
    local lines="${3:-40}"
    local remote="/tmp/loopy_${name}.sh"
    local log="/tmp/loopy_${name}.log"
    instabox push "$BOX" "$script" "$remote"
    rm -f "$script"
    instabox exec "$BOX" --timeout 600 -- bash -lc "
        set -euo pipefail
        chmod +x $remote
        cat >/tmp/loopy_${name}_wrap.sh <<'INNER'
#!/usr/bin/env bash
$remote
echo \"BENCH_EXIT \$?\"
INNER
        setsid nohup bash /tmp/loopy_${name}_wrap.sh >$log 2>&1 </dev/null &
    "
    echo "$name running on $BOX; log at $log"
    inkling2_wait_log "$log" "$lines"
}

cmd_setup_glimmer() {
    require_instabox
    inkling2_keep_box
    local remote_script
    remote_script="$(mktemp "${TMPDIR:-/tmp}/loopy-setup-glimmer.XXXXXX")"
    cat >"$remote_script" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PATH="\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH"

nvidia-smi
LLAMA_DIR="\$HOME/$REMOTE_LLAMA_GLIMMER_DIR"
LLAMA_COMMIT="$GLIMMER_LLAMA_COMMIT"
if ! command -v cmake >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1; then
    if [[ \$(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
        sudo apt-get update -qq && sudo apt-get install -y -qq cmake ninja-build git curl python3 build-essential pkg-config libssl-dev libcurl4-openssl-dev
    else
        apt-get update -qq && apt-get install -y -qq cmake ninja-build git curl python3 build-essential pkg-config libssl-dev libcurl4-openssl-dev
    fi
fi
if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
    export PATH="\$HOME/.cargo/bin:\$PATH"
fi
cargo --version
nvcc --version
if [[ ! -d "\$LLAMA_DIR/.git" ]]; then
    git init -q "\$LLAMA_DIR"
    git -C "\$LLAMA_DIR" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
if [[ "\$(git -C "\$LLAMA_DIR" rev-parse HEAD 2>/dev/null || true)" != "\$LLAMA_COMMIT" ]]; then
    echo "Checking out llama.cpp \$LLAMA_COMMIT for muse-glimmer support..." >&2
    git -C "\$LLAMA_DIR" fetch --depth 1 origin "\$LLAMA_COMMIT"
    git -C "\$LLAMA_DIR" reset --hard FETCH_HEAD
    rm -rf "\$LLAMA_DIR/build"
fi
if ! grep -rqs "muse-glimmer" "\$LLAMA_DIR/src"; then
    echo "ERROR: llama.cpp at \$LLAMA_COMMIT has no muse-glimmer architecture" >&2
    exit 1
fi
if ! grep -rqs "draft-dflash2" "\$LLAMA_DIR/common"; then
    echo "ERROR: llama.cpp at \$LLAMA_COMMIT has no draft-dflash2 speculative type" >&2
    exit 1
fi
if [[ ! -x "\$LLAMA_DIR/build/bin/llama-bench" ]] || [[ ! -x "\$LLAMA_DIR/build/bin/llama-server" ]] || [[ ! -x "\$LLAMA_DIR/build/bin/llama-tokenize" ]]; then
    cmake -S "\$LLAMA_DIR" -B "\$LLAMA_DIR/build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="120"
    cmake --build "\$LLAMA_DIR/build" --target llama-bench llama-server llama-tokenize -j"\$(nproc)"
fi

df -h "\$HOME" "\$HOME/.cache" || true
cd "\$HOME/$REMOTE_REPO"
bash bench/download_glimmer.sh
EOF
    glimmer_run_detached setup_glimmer "$remote_script" 40
}

# Stock llama.cpp numbers for the same GGUF: llama-bench prefill and decode, then llama-server
# on the prompt suite, plain and with the DFlash-2 drafter. Extra arguments go to
# bench/bench_glimmer_llama.py.
cmd_baseline_glimmer() {
    require_instabox
    inkling2_keep_box
    local extra_quoted=""
    if [[ $# -gt 0 ]]; then
        printf -v extra_quoted '%q ' "$@"
    fi
    local remote_script
    remote_script="$(mktemp "${TMPDIR:-/tmp}/loopy-baseline-glimmer.XXXXXX")"
    cat >"$remote_script" <<EOF
#!/usr/bin/env bash
set -uo pipefail
export LLAMA_BIN_DIR="\$HOME/$REMOTE_LLAMA_GLIMMER_DIR/build/bin"
cd "\$HOME/$REMOTE_REPO"
mkdir -p bench/results
# llama.cpp reads the GGUF through the page cache; warm it so the first run is not a disk test.
cat "\$HOME/.cache/loopy/models/$GLIMMER_MODEL_FILE" "\$HOME/.cache/loopy/models/$GLIMMER_DFLASH_FILE" >/dev/null
python3 bench/bench_glimmer_llama.py \\
    --model "\$HOME/.cache/loopy/models/$GLIMMER_MODEL_FILE" \\
    --drafter "\$HOME/.cache/loopy/models/$GLIMMER_DFLASH_FILE" \\
    --out bench/results/glimmer_llama_5090.json \\
    ${extra_quoted}
EOF
    glimmer_run_detached baseline_glimmer "$remote_script" 80
}

# GPU tests for the Glimmer engine on synthetic models; --real adds the real-model check that
# speculative output equals plain greedy output. Other arguments go to the test binary.
cmd_test_glimmer() {
    require_instabox
    inkling2_keep_box
    local extra_flags=()
    local real_suite=0
    for arg in "$@"; do
        if [[ "$arg" == "--real" ]]; then
            real_suite=1
        else
            extra_flags+=("$arg")
        fi
    done
    local extra_quoted=""
    if [[ ${#extra_flags[@]} -gt 0 ]]; then
        printf -v extra_quoted '%q ' "${extra_flags[@]}"
    fi
    local remote_script
    remote_script="$(mktemp "${TMPDIR:-/tmp}/loopy-test-glimmer.XXXXXX")"
    cat >"$remote_script" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PATH="\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH"
cd "\$HOME/$REMOTE_REPO"
cargo test --release -p loopy-cuda --lib glimmer_layout
cargo test --release -p loopy-core --test glimmer_tests --test dflash2_tests
cargo test --release -p loopy-engine --test glimmer_cuda_tests -- --test-threads=1 --nocapture ${extra_quoted}
if [[ "$real_suite" -eq 1 ]]; then
    export LOOPY_GLIMMER_GGUF="\${LOOPY_GLIMMER_GGUF:-\$HOME/.cache/loopy/models/$GLIMMER_MODEL_FILE}"
    export LOOPY_GLIMMER_DFLASH_GGUF="\${LOOPY_GLIMMER_DFLASH_GGUF:-\$HOME/.cache/loopy/models/$GLIMMER_DFLASH_FILE}"
    cargo test --release -p loopy-engine --test glimmer_cuda_tests -- --ignored --nocapture --test-threads=1 real_model_speculative_equals_greedy
fi
EOF
    glimmer_run_detached test_glimmer "$remote_script" 80
}

# loopy numbers for the same GGUF and prompt suite. Extra arguments go to `loopy bench`.
# Environment set on the box side (LOOPY_GLIMMER_*, LOOPY_BENCH_REPS) can be passed through
# LOOPY_GLIMMER_BENCH_ENV="NAME=value NAME=value".
cmd_bench_glimmer() {
    require_instabox
    inkling2_keep_box
    local extra_quoted=""
    if [[ $# -gt 0 ]]; then
        printf -v extra_quoted '%q ' "$@"
    fi
    local out="${LOOPY_GLIMMER_BENCH_OUT:-glimmer_loopy_5090.json}"
    local remote_script
    remote_script="$(mktemp "${TMPDIR:-/tmp}/loopy-bench-glimmer.XXXXXX")"
    cat >"$remote_script" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PATH="\$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH"
cd "\$HOME/$REMOTE_REPO"
mkdir -p bench/results
cargo build --release -p loopy-cli
GLIMMER_MODEL="\$HOME/.cache/loopy/models/$GLIMMER_MODEL_FILE"
cat "\$GLIMMER_MODEL" "\$HOME/.cache/loopy/models/$GLIMMER_DFLASH_FILE" >/dev/null
./target/release/loopy inspect "\$GLIMMER_MODEL"
env ${LOOPY_GLIMMER_BENCH_ENV:-} ./target/release/loopy bench -m "\$GLIMMER_MODEL" \\
    --prompts-json bench/prompts_glimmer.json --json ${extra_quoted} >bench/results/$out.tmp
mv bench/results/$out.tmp bench/results/$out
python3 - bench/results/$out <<'PY'
import json, sys
print(json.dumps(json.load(open(sys.argv[1])), indent=2)[:6000])
PY
EOF
    glimmer_run_detached bench_glimmer "$remote_script" 200
}

cmd_pull() {
    require_instabox
    mkdir -p "$REPO_ROOT/bench/results"
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/comparison_5090.md" "$REPO_ROOT/bench/results/comparison_5090.md" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/comparison_5090.json" "$REPO_ROOT/bench/results/comparison_5090.json" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/ollama_5090.json" "$REPO_ROOT/bench/results/ollama_5090.json" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/comparison_qwen4_5090.md" "$REPO_ROOT/bench/results/comparison_qwen4_5090.md" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/comparison_qwen4_5090.json" "$REPO_ROOT/bench/results/comparison_qwen4_5090.json" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/ollama_qwen4_5090.json" "$REPO_ROOT/bench/results/ollama_qwen4_5090.json" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/llama_baseline.json" "$REPO_ROOT/bench/results/llama_baseline.json" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/comparison_inkling2_5090.md" "$REPO_ROOT/bench/results/comparison_inkling2_5090.md" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/comparison_inkling2_5090.json" "$REPO_ROOT/bench/results/comparison_inkling2_5090.json" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/inkling2_f32_reference.json" "$REPO_ROOT/bench/results/inkling2_f32_reference.json" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/ollama_inkling2_5090.json" "$REPO_ROOT/bench/results/ollama_inkling2_5090.json" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/glimmer_llama_5090.json" "$REPO_ROOT/bench/results/glimmer_llama_5090.json" || true
    instabox pull "$BOX" "$REMOTE_REPO/bench/results/glimmer_loopy_5090.json" "$REPO_ROOT/bench/results/glimmer_loopy_5090.json" || true
}

cmd_stop() {
    require_instabox
    instabox stop "$BOX"
}

cmd_rm() {
    require_instabox
    instabox rm "$BOX" --yes
}

cmd_dashboard() {
    exec python3 "$SCRIPT_DIR/dashboard.py" "$@"
}

case "$CMD" in
    check) cmd_check "$@" ;;
    up) cmd_up "$@" ;;
    sync) cmd_sync "$@" ;;
    setup) cmd_setup "$@" ;;
    setup-qwen4) cmd_setup_qwen4 "$@" ;;
    setup-inkling2) cmd_setup_inkling2 "$@" ;;
    setup-glimmer) cmd_setup_glimmer "$@" ;;
    baseline-glimmer) cmd_baseline_glimmer "$@" ;;
    test) cmd_test "$@" ;;
    test-qwen4) cmd_test_qwen4 "$@" ;;
    test-inkling2) cmd_test_inkling2 "$@" ;;
    test-glimmer) cmd_test_glimmer "$@" ;;
    reference-inkling2) cmd_reference_inkling2 "$@" ;;
    bench) cmd_bench "$@" ;;
    bench-qwen4) cmd_bench_qwen4 "$@" ;;
    bench-inkling2) cmd_bench_inkling2 "$@" ;;
    bench-glimmer) cmd_bench_glimmer "$@" ;;
    ollama) cmd_ollama "$@" ;;
    ollama-qwen4) cmd_ollama_qwen4 "$@" ;;
    ollama-inkling2) cmd_ollama_inkling2 "$@" ;;
    pull) cmd_pull "$@" ;;
    stop) cmd_stop "$@" ;;
    rm) cmd_rm "$@" ;;
    dashboard) cmd_dashboard "$@" ;;
    *)
        echo "Usage: $0 [--auto-stop] {check|up|sync|setup|setup-qwen4|setup-inkling2|setup-glimmer|baseline-glimmer|test [--real]|test-qwen4 [--real]|test-inkling2 [--real]|test-glimmer [--real]|reference-inkling2|bench|bench-qwen4|bench-inkling2|bench-glimmer|ollama|ollama-qwen4|ollama-inkling2|pull|stop|rm|dashboard}" >&2
        exit 1
        ;;
esac
