#!/bin/zsh
# Builds the inference engines reproducibly:
#   1. Official llama.cpp + AMD patches  -> vendor/llama.cpp/build-static/bin
#   2. whisper.cpp speech-to-text        -> vendor/whisper.cpp/build-static/bin
#
# Usage:
#   ./scripts/build-engines.sh                  # host architecture
#   ARCH=x86_64 ./scripts/build-engines.sh      # cross-compile (CI on arm64 runners)
#   ARCH=universal ./scripts/build-engines.sh   # x86_64 + arm64 fat binaries (experimental)
#   PARALLEL_ENGINES=1 ./scripts/build-engines.sh  # build engines in parallel (faster CI)
#   FORCE_REBUILD=1 ./scripts/build-engines.sh     # force full rebuild (ignore cache)
set -e
cd "$(dirname "$0")/.."
ROOT="$PWD"

# Build performance tracking
BUILD_START_TIME=$(date +%s)
BUILD_LOG="$ROOT/.build-engines.log"
log_build_time() {
    local engine="$1"
    local start="$2"
    local end=$(date +%s)
    local duration=$((end - start))
    echo "[$engine] Build completed in ${duration}s" | tee -a "$BUILD_LOG"
}

# Clean up temp files on exit (Ctrl-C, error, or normal completion)
TURBO3_TMPFILE=""
cleanup() { rm -f "$TURBO3_TMPFILE"; }
trap cleanup EXIT

# Incremental build support: check if engine needs rebuild
needs_rebuild() {
    local vendor="$1"
    local patches_hash="$2"
    local cache_file="$vendor/.build-cache"
    
    # Force rebuild if requested
    if [ "${FORCE_REBUILD:-0}" = "1" ]; then
        echo "FORCE_REBUILD enabled — rebuilding $vendor"
        return 0
    fi
    
    # Check if cache file exists
    if [ ! -f "$cache_file" ]; then
        echo "No build cache for $vendor — full build"
        return 0
    fi
    
    # Read cached values
    local cached_hash=$(head -1 "$cache_file" 2>/dev/null || echo "")
    local cached_commit=$(sed -n '2p' "$cache_file" 2>/dev/null || echo "")
    
    # Get current values
    local current_commit=$(cd "$vendor" && git rev-parse HEAD 2>/dev/null || echo "")
    
    # Compare
    if [ "$cached_hash" = "$patches_hash" ] && [ "$cached_commit" = "$current_commit" ]; then
        echo "Build cache hit for $vendor (patches and commit unchanged)"
        return 1  # No rebuild needed
    fi
    
    echo "Build cache miss for $vendor (patches or commit changed)"
    return 0  # Rebuild needed
}

# Update build cache after successful build
update_build_cache() {
    local vendor="$1"
    local patches_hash="$2"
    local cache_file="$ROOT/$vendor/.build-cache"

    local current_commit=$(git -C "$ROOT/$vendor" rev-parse HEAD 2>/dev/null || echo "")
    echo "$patches_hash" > "$cache_file"
    echo "$current_commit" >> "$cache_file"
}

# Calculate patches hash for cache key
calculate_patches_hash() {
    local patches=("$@")
    local hash_input=""
    for patch in "${patches[@]}"; do
        if [ -f "$patch" ]; then
            hash_input+="$(cat "$patch")"
        fi
    done
    echo "$hash_input" | shasum -a 256 | cut -d' ' -f1
}

# Parallel engine build support
build_engines_parallel() {
    local pids=() engines=() i

    # Build each engine in a background subshell (each has its own cwd)
    if [ -z "$SKIP_LLAMA" ]; then
        (
            build_engine vendor/llama.cpp "$LLAMA_COMMIT" "$LLAMA_COMMIT" ${(f)"$(patch_series llama)"}
        ) &
        pids+=($!)
        engines+=("llama.cpp")
    fi

    if [ -z "$SKIP_WHISPER" ]; then
        (
            build_whisper_engine
        ) &
        pids+=($!)
        engines+=("whisper.cpp")
    fi

    if [ -z "$SKIP_IMAGE" ]; then
        (
            build_image_engine
        ) &
        pids+=($!)
        engines+=("stable-diffusion.cpp")
    fi

    # Wait for all builds
    local failed=0
    for i in {1..$#pids}; do
        if ! wait "${pids[$i]}"; then
            echo "ERROR: ${engines[$i]} build failed" >&2
            failed=1
        fi
    done

    return $failed
}

LLAMA_COMMIT="${LLAMA_COMMIT:-b1b770d90d94cad9e9ea5b993bdbc383a522fb28}"   # llama.cpp commit validated against the patches
WHISPER_COMMIT="${WHISPER_COMMIT:-371b5a7561823ab2bb32142d2751e35e7534727b}" # whisper.cpp v1.9.3
SD_COMMIT="${SD_COMMIT:-2f88688}"         # stable-diffusion.cpp commit validated for image gen
ARCH="${ARCH:-$(uname -m)}"
DEPLOYMENT_TARGET="14.0"        # same floor as the app (Package.swift)
if [ "$ARCH" = "universal" ]; then
    # Build each slice separately (ggml has per-arch sources) and lipo them.
    for slice in x86_64 arm64; do
        ARCH="$slice" "$0"
        for dir in vendor/llama.cpp vendor/whisper.cpp; do
            [ -d "$dir/build-static/bin" ] || continue
            for tool in llama-server llama-bench llama-perplexity whisper-cli whisper-server; do
                mv "$dir/build-static/bin/$tool" "$dir/build-static/bin/$tool.$slice" 2>/dev/null || true
            done
        done
    done
    for dir in vendor/llama.cpp vendor/whisper.cpp; do
        [ -d "$dir/build-static/bin" ] || continue
        for tool in llama-server llama-bench llama-perplexity whisper-cli whisper-server; do
            if [ -f "$dir/build-static/bin/$tool.x86_64" ] && [ -f "$dir/build-static/bin/$tool.arm64" ]; then
                lipo -create -output "$dir/build-static/bin/$tool" \
                    "$dir/build-static/bin/$tool.x86_64" "$dir/build-static/bin/$tool.arm64"
                rm "$dir/build-static/bin/$tool".{x86_64,arm64}
            fi
        done
    done
    echo "universal engines ready"
    exit 0
fi

# The shaders are always embedded, but compiling them at launch costs tens of seconds, so a
# precompiled default.metallib ships alongside and device.m prefers it on matching GPUs.
# Building it needs the Metal Toolchain from full Xcode, downloaded below if missing.
if [ -z "${DEVELOPER_DIR:-}" ] && [ -d /Applications/Xcode.app ]; then
    export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
fi
if ! xcrun metal -v >/dev/null 2>&1 || ! xcrun -f metallib >/dev/null 2>&1; then
    xcodebuild -downloadComponent MetalToolchain >/dev/null 2>&1 || true
fi
resolve_metal_toolchain() {
    # Resolve the demand-mounted toolchain before each shader build.
    xcrun metal -v >/dev/null 2>&1 || return 1
    METAL_COMPILER="$(xcrun -f metal 2>/dev/null)" || return 1
    METALLIB_COMPILER="$(xcrun -f metallib 2>/dev/null)" || return 1
    [ -x "$METAL_COMPILER" ] && [ -x "$METALLIB_COMPILER" ]
}

# Compile the merged embedded-metal source into default.metallib beside the
# engine binary. On any failure the engine still has the embedded source, so we
# demote METAL_PRECOMPILE for the rest of the run instead of failing the build.
#
# Two failures are kept apart on purpose. The toolchain is demand-mounted and can
# be absent one moment and present the next, so finding it missing skips that one
# build and leaves METAL_PRECOMPILE alone. Only the compiler running and failing
# sets METAL_PRECOMPILE=0 — a failure worth not repeating for every later engine.
# Conflating the two is how a single missing probe at startup used to switch
# precompile off for the whole run.
# Usage: precompile_merged_metallib <engine-label>   (run from the engine root)
precompile_merged_metallib() {
    local label="$1"
    local merged="build-static/ggml/src/ggml-metal/autogenerated/ggml-metal-embed.metal"
    [ "$METAL_PRECOMPILE" = 1 ] && [ -f "$merged" ] || return 0
    if ! resolve_metal_toolchain; then
        echo "Metal toolchain not available for $label — embedded source only" >&2
        return 0
    fi
    if "$METAL_COMPILER" -O3 -mmacosx-version-min=14.0 -std=metal3.1 \
            -DGGML_METAL_EMBED_LIBRARY -DGGML_METAL_HAS_BF16 \
            -I ggml/src -I ggml/src/ggml-metal \
            -c "$merged" -o build-static/bin/ggml-metal.air &&
       "$METALLIB_COMPILER" build-static/bin/ggml-metal.air \
            -o build-static/bin/default.metallib; then
        rm -f build-static/bin/ggml-metal.air
        echo "precompiled default.metallib for $label engine"
    else
        rm -f build-static/bin/ggml-metal.air build-static/bin/default.metallib
        # Embedded source remains available for runtime compilation.
        echo "WARNING: $label metallib precompile failed — using embedded source" >&2
        METAL_PRECOMPILE=0
    fi
}

METAL_PRECOMPILE=1
if resolve_metal_toolchain; then
    echo "Metal compiler available — will precompile default.metallib (fast model load)"
else
    # Not a failure: precompile_merged_metallib resolves the toolchain again for
    # each engine, so a probe that misses here does not decide the run.
    echo "Metal compiler not yet resolved — re-checked before each shader build"
fi

# Stamped into the binaries so a log identifies the ToshLLM build, not just the
# upstream commit (which is unchanged across releases that only touch the patch).
TOSH_VERSION="$(tr -d '[:space:]' < "$(dirname "$0")/../VERSION")"

# CI runners drop DNS or reset a transfer now and then, and a release build should not lose
# minutes of compilation to it, so every networked git operation retries with backoff.
retry_git() {
    local attempt=1
    local max_attempts=4
    local delay

    while ! "$@"; do
        if [ "$attempt" -ge "$max_attempts" ]; then
            echo "ERROR: git operation failed after $max_attempts attempts: $*" >&2
            return 1
        fi
        delay=$((attempt * 10))
        echo "Git network operation failed (attempt $attempt/$max_attempts); retrying in ${delay}s..." >&2
        sleep "$delay"
        attempt=$((attempt + 1))
    done
}

# A build-static left from before a system or Command Line Tools update keeps the old SDK and
# compiler paths in its cache, and cmake never re-detects them: the link then fails with
# "library 'System' not found". Drop such a cache so the next configure starts clean.
reset_stale_cmake_cache() {
    local cache="$1/CMakeCache.txt" key cached
    [ -f "$cache" ] || return 0
    for key in CMAKE_OSX_SYSROOT CMAKE_C_COMPILER CMAKE_CXX_COMPILER; do
        cached=$(sed -n "s/^$key:[A-Z]*=//p" "$cache")
        if [ -n "$cached" ] && [ "${cached#/}" != "$cached" ] && [ ! -e "$cached" ]; then
            echo "stale cmake cache in $1 ($key -> $cached); reconfiguring"
            rm -rf "$cache" "$1/CMakeFiles"
            return 0
        fi
    done
}

CMAKE_FLAGS=(
    -DCMAKE_BUILD_TYPE=Release
    -DBUILD_SHARED_LIBS=OFF
    -DGGML_METAL=ON
    -DGGML_METAL_EMBED_LIBRARY=ON
    # Compile the experimental MoE cache into the bundled engine. It remains
    # inert unless the app explicitly sets TOSH_MOE_MODE at process launch.
    -DTOSH_ENABLE_DYNAMIC_MOE=ON
    -DGGML_NATIVE=OFF
    -DCMAKE_OSX_ARCHITECTURES="$ARCH"
    # cmake defaults it to the build host, so a macos-26 runner emits binaries dyld
    # refuses to start on older systems
    -DCMAKE_OSX_DEPLOYMENT_TARGET="$DEPLOYMENT_TARGET"
    -DCMAKE_CXX_FLAGS="-DTOSH_VERSION=$TOSH_VERSION"
    # The server binds to localhost only; skip OpenSSL so static cross-builds
    # don't pick up host-arch Homebrew libraries on CI runners.
    -DLLAMA_OPENSSL=OFF
)

# pin every ISA flag in both variants: with GGML_NATIVE=OFF ggml's defaults follow the build
# host, an arm64 runner cross-building x86_64 does not count as cross-compiling, and a flag left
# out keeps whatever the previous variant cached in build-static. TOSH_NO_AVX2=1 is the SSE4.2
# baseline for pre-AVX Xeons.
ISA_FLAGS=()
if [ "$ARCH" = "x86_64" ]; then
    if [ -z "${TOSH_NO_AVX2:-}" ]; then
        ISA_FLAGS=(-DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON
                   -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF)
    else
        ISA_FLAGS=(-DGGML_SSE42=ON -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF
                   -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF)
    fi
    CMAKE_FLAGS+=("${ISA_FLAGS[@]}")
fi

build_engine() {
    local vendor="$1" ref="$2" fetch_ref="$3"
    shift 3
    local patches=("$@")
    local engine_start=$(date +%s)
    
    # Calculate patches hash for incremental build
    local patches_hash=$(calculate_patches_hash "${patches[@]}")
    
    # Check if rebuild is needed
    if ! needs_rebuild "$vendor" "$patches_hash"; then
        echo "Skipping $vendor — using cached build"
        cd "$ROOT"
        return 0
    fi
    
    if [ ! -d "$vendor/.git" ]; then
        retry_git git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$vendor"
    fi
    cd "$vendor"
    retry_git git fetch origin "$fetch_ref" 2>/dev/null || retry_git git fetch origin
    git checkout -qf "$ref"
    git checkout -- . 2>/dev/null || true
    # files a patch creates are untracked, so the checkout above leaves them behind
    # and the next apply fails; build dirs are gitignored and survive this
    git clean -qfd 2>/dev/null || true

    for patch in "${patches[@]}"; do
        if ! git apply "$patch" 2>/dev/null; then
            # The turbo3-4mag patch has a known-good inline fallback; other patches are fatal.
            case "$patch" in
                *turbo3-4mag*) apply_turbo3_4mag ;;
                *)      echo "ERROR: failed to apply ${patch#$ROOT/patches/}" >&2; exit 1 ;;
            esac
        else
            echo "applied ${patch#$ROOT/patches/}"
        fi
    done

    reset_stale_cmake_cache build-static
    cmake -B build-static "${CMAKE_FLAGS[@]}"
    cmake --build build-static --config Release -j "$(sysctl -n hw.ncpu)" -t llama-server llama-bench llama-perplexity test-backend-ops

    # One library per kernel source, with the same defines the runtime would use on an Intel/AMD
    # GPU. They cannot be linked into one metallib: the sources share helper names.
    local embed_dir="build-static/ggml/src/ggml-metal/autogenerated"
    if [ "$METAL_PRECOMPILE" = 1 ] && [ -n "$(echo $embed_dir/ggml-metal-embed-*.metal(N))" ]; then
        local kernels="build-static/bin/kernels"
        rm -rf "$kernels"
        mkdir -p "$kernels"
        local ok=1
        if resolve_metal_toolchain; then
            for src in $embed_dir/ggml-metal-embed-*.metal; do
                local name="${${src:t:r}#ggml-metal-embed-}"
                "$METAL_COMPILER" -O3 -mmacosx-version-min=14.0 -std=metal3.1 \
                    -DGGML_METAL_EMBED_LIBRARY -DGGML_METAL_HAS_BF16 \
                    -I ggml/src -I ggml/src/ggml-metal \
                    -c "$src" -o "$kernels/$name.air" &&
                "$METALLIB_COMPILER" "$kernels/$name.air" -o "$kernels/$name.metallib" || { ok=0; break; }
                # the engine loads a library only if its source matches the one embedded in the binary
                echo "$name $(shasum -a 256 "$src" | cut -d' ' -f1)" >> "$kernels/fingerprint"
            done
        else
            ok=0
        fi
        rm -f "$kernels"/*.air
        if [ "$ok" = 1 ]; then
            echo "precompiled $(ls "$kernels" | wc -l | tr -d ' ') metal libraries ($(du -sh "$kernels" | cut -f1))"
        else
            rm -rf "$kernels"
            echo "WARNING: metallib precompile failed — falling back to runtime compile"
            # Avoid repeating a failed optional precompile.
            METAL_PRECOMPILE=0
        fi
    fi
    
    # Update build cache (must be called from ROOT for relative paths)
    cd "$ROOT"
    update_build_cache "$vendor" "$patches_hash"
    
    log_build_time "llama.cpp" "$engine_start"
    echo "engine ready at $PWD/build-static/bin (arch: $ARCH)"
}

# Inject TurboQuant 4-mag auto-select into the patched sources.
# Pre-M5 GPUs (M1/M2/M3/M4) benefit from a 4-entry magnitude LUT (+38-45% decode),
# while M5+ uses the 8-entry full LUT.  The compile-time #if selects at embed time.
apply_turbo3_4mag() {
    local dequant="ggml/src/ggml-metal/kernels/dequantize.h"
    local device="ggml/src/ggml-metal/ggml-metal-device.m"

    # --- dequantize.h: add half-precision LUTs before the function ---
    if [ -f "$dequant" ] && ! grep -q 'turbo_mag_3bit_h' "$dequant"; then
        sed -i '' '/^constant float turbo_centroids_3bit\[8\]/,/^};/{
            /^};/a\
\
// Half-precision 3-bit centroid LUT for vec path (8 entries, full signed)\
constant half turbo_centroids_3bit_h[8] = {\
    -0.190685h, -0.117832h, -0.065717h, -0.021460h,\
     0.021460h,  0.065717h,  0.117832h,  0.190685h\
};\
\
// 4-entry magnitude LUT (positive values only, ascending order)\
// Used with ALU sign application to halve constant cache divergence\
constant half turbo_mag_3bit_h[4] = {\
    0.021460h, 0.065717h, 0.117832h, 0.190685h\
};
        }' "$dequant"

        TURBO3_TMPFILE=$(mktemp /tmp/turbo3_patch.XXXXXX.py)
        cat > "$TURBO3_TMPFILE" << 'PYEOF'
import sys

with open(sys.argv[1], 'r') as f:
    content = f.read()

old_body = """    for (short j = 0; j < 4; j++) {
        uint8_t low2 = (qb >> (j * 2)) & 0x3;
        uint8_t hi1  = (sb >> (so + j)) & 0x1;
        reg[j] = turbo_centroids_3bit[low2 | (hi1 << 2)] * norm;
    }"""

new_body = """    // Auto-selected dequant path based on hardware.
    // TURBO_USE_4MAG=1 (pre-M5): 4-entry magnitude LUT + XOR sign (+38-45% on M2)
    // TURBO_USE_4MAG=0 (M5+): 8-entry full LUT (best on M5, 0.905x q8_0)
#if TURBO_USE_4MAG
    // 4-mag LUT (proven +38-45% on M2)
    const uint8_t s0 = (sb >> (so + 0)) & 1;
    const uint8_t s1 = (sb >> (so + 1)) & 1;
    const uint8_t s2 = (sb >> (so + 2)) & 1;
    const uint8_t s3 = (sb >> (so + 3)) & 1;
    const uint8_t mi0 = (qb      ) & 0x3 ^ (s0 ? 0u : 0x3u);
    const uint8_t mi1 = (qb >> 2) & 0x3 ^ (s1 ? 0u : 0x3u);
    const uint8_t mi2 = (qb >> 4) & 0x3 ^ (s2 ? 0u : 0x3u);
    const uint8_t mi3 = (qb >> 6)        ^ (s3 ? 0u : 0x3u);
    const float v0 = float(turbo_mag_3bit_h[mi0]) * norm;
    const float v1 = float(turbo_mag_3bit_h[mi1]) * norm;
    const float v2 = float(turbo_mag_3bit_h[mi2]) * norm;
    const float v3 = float(turbo_mag_3bit_h[mi3]) * norm;
    reg = type4(float4(
        s0 ? v0 : -v0,
        s1 ? v1 : -v1,
        s2 ? v2 : -v2,
        s3 ? v3 : -v3
    ));
#else
    // 8-entry full LUT: best on M5 Max (0.905x q8_0)
    for (short j = 0; j < 4; j++) {
        uint8_t low2 = (qb >> (j * 2)) & 0x3;
        uint8_t hi1  = (sb >> (so + j)) & 0x1;
        reg[j] = float(turbo_centroids_3bit_h[low2 | (hi1 << 2)]) * norm;
    }
#endif"""

if old_body in content:
    content = content.replace(old_body, new_body, 1)
    with open(sys.argv[1], 'w') as f:
        f.write(content)
else:
    print("ERROR: could not find original function body in dequantize.h", file=sys.stderr)
    sys.exit(1)
PYEOF
        python3 "$TURBO3_TMPFILE" "$dequant"
    fi

    # --- ggml-metal-device.m: add hardware detection for TURBO_USE_4MAG ---
    if [ -f "$device" ] && ! grep -q 'TURBO_USE_4MAG' "$device"; then
        TURBO3_TMPFILE=$(mktemp /tmp/turbo3_patch.XXXXXX.py)
        cat > "$TURBO3_TMPFILE" << 'PYEOF'
import sys

path = sys.argv[1]
with open(path, 'r') as f:
    lines = f.readlines()

insert_idx = None
for i, line in enumerate(lines):
    if 'setObject:' in line and 'forKey:' in line:
        insert_idx = i

if insert_idx is None:
    for i, line in enumerate(lines):
        if 'TOSH_ENABLE_DYNAMIC_MOE' in line:
            insert_idx = i - 1
            break

if insert_idx is None:
    print("ERROR: could not find insertion point in ggml-metal-device.m", file=sys.stderr)
    sys.exit(1)

block = """
                // TurboQuant: auto-select dequant path based on hardware
                // M1/M2/M3/M4 (no tensor API): 4-mag LUT (+38-45% decode at long ctx)
                // M5+ (has tensor API): 8-entry full LUT (best decode speed)
                {
                    const char * force_4mag = getenv("TURBO_FORCE_4MAG");
                    if (!ggml_metal_device_get_props(dev)->has_tensor || (force_4mag && force_4mag[0] == '1')) {
                        [prep setObject:@"1" forKey:@"TURBO_USE_4MAG"];
                        GGML_LOG_INFO("%s: turbo3 using 4-mag LUT%s\\n", __func__,
                            force_4mag ? " (forced)" : " (pre-M5 hardware)");
                    } else {
                        GGML_LOG_INFO("%s: turbo3 using 8-entry full LUT (M5+ hardware)\\n", __func__);
                    }
                }
"""

lines.insert(insert_idx + 1, block)
with open(path, 'w') as f:
    f.writelines(lines)
PYEOF
        python3 "$TURBO3_TMPFILE" "$device"
    fi

    # Post-apply validation: verify both files have the expected markers
    local ok=1
    if ! grep -q 'turbo_mag_3bit_h' "$dequant" 2>/dev/null; then
        echo "ERROR: turbo3-4mag: dequantize.h missing turbo_mag_3bit_h after injection" >&2
        ok=0
    fi
    if ! grep -q 'TURBO_USE_4MAG' "$device" 2>/dev/null; then
        echo "ERROR: turbo3-4mag: ggml-metal-device.m missing TURBO_USE_4MAG after injection" >&2
        ok=0
    fi
    [ "$ok" -eq 1 ] || exit 1
    echo "turbo3-4mag auto-select applied and verified"
}

build_whisper_engine() {
    local vendor="vendor/whisper.cpp"
    local engine_start=$(date +%s)
    
    # Calculate patches hash for incremental build
    local patches=("$ROOT"/patches/shared-metal/0001-*.patch "$ROOT"/patches/whisper/*.patch)
    local patches_hash=$(calculate_patches_hash "${patches[@]}")
    
    # Check if rebuild is needed
    if ! needs_rebuild "$vendor" "$patches_hash"; then
        echo "Skipping whisper.cpp — using cached build"
        return 0
    fi
    
    if [ ! -d "$vendor/.git" ]; then
        retry_git git clone --filter=blob:none https://github.com/ggml-org/whisper.cpp "$vendor"
    fi
    cd "$vendor"
    retry_git git fetch origin "$WHISPER_COMMIT" 2>/dev/null || retry_git git fetch origin
    git checkout -qf "$WHISPER_COMMIT"
    git checkout -- . 2>/dev/null || true
    git clean -qfd 2>/dev/null || true

    # Reuse the shared AMD Metal series before applying Whisper-specific patches. It lives
    # apart from patches/llama because upstream split ggml-metal.metal into kernels/, and this
    # engine is pinned to a commit from before that split.
    for patch in "$ROOT"/patches/shared-metal/0001-*.patch; do
        [ -f "$patch" ] || continue
        git apply --include='ggml/src/ggml-metal/**' "$patch"
        echo "applied ${patch#$ROOT/patches/}"
    done
    for patch in "$ROOT"/patches/whisper/*.patch; do
        [ -f "$patch" ] || continue
        git apply "$patch"
        echo "applied ${patch#$ROOT/patches/}"
    done

    local isa=("${ISA_FLAGS[@]}")
    reset_stale_cmake_cache build-static
    cmake -B build-static \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DWHISPER_BUILD_TESTS=OFF \
        -DWHISPER_BUILD_SERVER=ON \
        -DWHISPER_BUILD_EXAMPLES=ON \
        -DWHISPER_BUILD_IS_DEV=OFF \
        -DGGML_METAL=ON \
        -DGGML_METAL_EMBED_LIBRARY=ON \
        -DGGML_NATIVE=OFF \
        "${isa[@]}" \
        -DCMAKE_OSX_ARCHITECTURES="$ARCH" \
        -DCMAKE_OSX_DEPLOYMENT_TARGET="$DEPLOYMENT_TARGET"
    cmake --build build-static --config Release -j "$(sysctl -n hw.ncpu)" -t whisper-cli whisper-server

    # Precompile Metal shaders for first use.
    precompile_merged_metallib speech
    
    # Update build cache (must be called from ROOT for relative paths)
    cd "$ROOT"
    update_build_cache "$vendor" "$patches_hash"
    
    log_build_time "whisper.cpp" "$engine_start"
    echo "speech-to-text engine ready at $PWD/build-static/bin (arch: $ARCH)"
}

# stable-diffusion.cpp shares the ggml/Metal stack, so it takes the ggml-metal hunks of the
# 0001 series and nothing else; the llama half has no counterpart here.
build_image_engine() {
    local vendor="vendor/stable-diffusion.cpp"
    local engine_start=$(date +%s)
    
    # Calculate patches hash for incremental build
    local patches=("$ROOT"/patches/shared-metal/0001-*.patch "$ROOT"/patches/image/*.patch)
    local patches_hash=$(calculate_patches_hash "${patches[@]}")
    
    # Check if rebuild is needed
    if ! needs_rebuild "$vendor" "$patches_hash"; then
        echo "Skipping stable-diffusion.cpp — using cached build"
        return 0
    fi
    
    # `git clone --recursive` stalls on the ggml submodule fetch on flaky links;
    # clone the main repo, then init the submodule separately, both abort-and-retry
    # on a stalled transfer instead of hanging.
    if [ ! -d "$vendor/.git" ]; then
        retry_git env GIT_HTTP_LOW_SPEED_LIMIT=2000 GIT_HTTP_LOW_SPEED_TIME=30 \
            git clone https://github.com/leejet/stable-diffusion.cpp "$vendor"
    fi
    cd "$vendor"
    retry_git git fetch origin
    # the previous build left the patches in both working trees; a bump that moves the
    # submodule cannot check the new commit out over them, so revert before switching
    git -C ggml checkout -- . 2>/dev/null || true
    git checkout -- . 2>/dev/null || true
    git checkout -qf "$SD_COMMIT"
    git submodule sync --recursive
    retry_git env GIT_HTTP_LOW_SPEED_LIMIT=2000 GIT_HTTP_LOW_SPEED_TIME=30 \
        git submodule update --init --recursive
    git checkout -- . 2>/dev/null || true
    git -C ggml checkout -- . 2>/dev/null || true

    # impl.h needs -C2: this engine's decode N_R0/N_SG block differs from llama.cpp's, so a -U5
    # hunk finds no match. Safe only because every define it edits is unique, asserted below.
    # The 0001-* series in patches/shared-metal is the Metal backend for the engines pinned
    # before upstream split ggml-metal.metal into kernels/, and is applied here **unchanged**.
    # This ggml is older still, and exactly four hunks cannot land on it; they are applied from
    # patches/image/0002 in their adapted form.
    # If that set ever changes, the build stops instead of shipping a backend missing a hunk.
    local expected_rejects="ggml-metal-device.cpp.rej ggml-metal-device.m.rej ggml-metal.cpp.rej ggml-metal.metal.rej"
    for shared in "$ROOT"/patches/shared-metal/0001-*.patch; do
        git apply --reject --exclude='ggml/src/ggml-metal/ggml-metal-impl.h' \
                  --include='ggml/src/ggml-metal/*' -p1 "$shared" >/dev/null 2>&1 || true
    done
    local got_rejects
    got_rejects=$(find ggml/src/ggml-metal -name '*.rej' -exec basename {} \; | sort -u | tr '\n' ' ')
    got_rejects="${got_rejects% }"
    if [ "$got_rejects" != "$expected_rejects" ]; then
        echo "ERROR: the shared Metal series no longer diverges where patches/image/0002 expects." >&2
        echo "  expected rejects: $expected_rejects" >&2
        echo "  got:              $got_rejects" >&2
        echo "  inspect the .rej files, then update patches/image/0002-image-metal-divergent-hunks.patch" >&2
        exit 1
    fi
    find ggml/src/ggml-metal \( -name '*.rej' -o -name '*.orig' \) -delete
    git apply --include='ggml/src/ggml-metal/*' -p1 \
              "$ROOT/patches/image/0002-image-metal-divergent-hunks.patch"
    git apply --include='ggml/src/ggml-metal/ggml-metal-impl.h' -C2 -p1 \
              "$ROOT/patches/shared-metal/0001-7-metal-backend-host.patch"
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0003-image-metal-ncb.patch"
    # sd.cpp core (outside the ggml submodule): per-op CPU fallback for wave64.
    git apply -p1 "$ROOT/patches/image/0004-image-cpu-fallback-sched.patch"
    git apply -p1 "$ROOT/patches/image/0008-image-ext-wave64.patch"
    # after 0008: both edit ggml-metal.metal and ggml-metal-ops.cpp, and 0021 was
    # generated on top of it. Without a Metal im2col_3d, ggml_conv_3d falls back to
    # the direct 3D convolution, slow enough that the Wan VAE trips the watchdog.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0021-image-metal-im2col-3d.patch"
    # UNet head sizes for the AMD flash-attention kernels: SD 1.5 builds a 2.7 GB score
    # matrix at 768 and does not fit at all at 1024 without them. Image-side copy because
    # this engine's .metal spells the wave64 instantiation macro differently.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0047-image-fa-unet-heads.patch"
    # Release diffusion weights before video decoding.
    git apply -p1 "$ROOT/patches/image/0049-image-free-diffusion-before-video-decode.patch"
    # Yield between VAE tiles to keep the desktop responsive.
    git apply -p1 "$ROOT/patches/image/0050-image-vae-tile-yield.patch"
    # Read tensors with pread: stdio refills 4 KiB at a time and the load ran at a tenth
    # of what the disk gives.
    git apply -p1 "$ROOT/patches/image/0051-image-loader-pread.patch"
    # Convert bf16 weights on load when the device has no bfloat: the Metal backend
    # rejects every op that touches them, and a weight already placed in the device
    # buffer aborts the load instead of falling back.
    git apply -p1 "$ROOT/patches/image/0052-image-bf16-promote-without-bfloat.patch"
    # Cast an f16 weight to f32 before adding a LoRA diff: the diff is f32, Metal wants both
    # operands in one type, and a weight in private VRAM cannot fall back to the CPU for the add.
    git apply -p1 "$ROOT/patches/image/0053-image-lora-f16-weight-cast.patch"
    # Report free VRAM from what this backend holds: the AMD driver's own figure counts
    # buffers it has not reclaimed yet, and the engine then refuses work that fits.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0055-image-metal-live-vram-report.patch"
    # Half partials as an opt-in: float stays the default because some models overflow half,
    # and the app sets TOSH_MM_ACC_HALF only for the models checked with it.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0056-image-metal-half-partials.patch"
    # Qwen-Image 2.1 runs its fused gate/up projection through one SwiGLU instead of copying
    # both halves out first; TOSH_QWEN21_SWIGLU_DISABLE restores the split graph.
    git apply -p1 "$ROOT/patches/image/0057-image-qwen21-fused-swiglu.patch"
    # A fully contiguous copy runs as one flat range instead of rebuilding a 4-D index per
    # element; same port as the speech engine's 0028.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0058-image-metal-cpy-contiguous.patch"
    # Qwen-Image 2.1 rotates q and k straight from its cos/sin table in one kernel, with a CPU
    # twin for the fallback; TOSH_QWEN21_ROPE_TABLE_DISABLE restores the generic graph.
    git apply -p1 "$ROOT/patches/image/0059-image-qwen21-rope-table.patch"
    # The cached prefix and the new keys meet in F16, the type flash attention reads.
    git apply -p1 "$ROOT/patches/image/0060-image-qwen21-prefix-f16.patch"
    # The down projection takes its input in F16, which its tile loader rounds to anyway.
    git apply -p1 "$ROOT/patches/image/0061-image-qwen21-down-f16.patch"
    # The q/k/v, output and gate/up projections take F16 inputs too, and the modulation skips
    # a whole-tensor slice copy when there is no cached prefix.
    git apply -p1 "$ROOT/patches/image/0062-image-qwen21-f16-inputs.patch"
    # Flash attention reads Qwen-Image 2.1's F16 values through a permuted view instead of a copy.
    git apply -p1 "$ROOT/patches/image/0063-image-qwen21-v-view.patch"
    # 2D im2col runs one threadgroup per output pixel, like im2col_3d, instead of a few threads
    # per channel, and 3x3 kernels stage their input rows to write each pixel in wide stores;
    # TOSH_IM2COL_PX_DISABLE and TOSH_IM2COL_TILE_DISABLE restore the older dispatches.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0064-image-metal-im2col.patch"
    # A copy that swaps two contiguous blocks of dims (the Wan VAE's channel-first norm) goes
    # through 32x32 tiles; TOSH_CPY_TRANSPOSE_DISABLE restores the generic copy.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0065-image-metal-cpy-transpose.patch"
    # Diffusion attention (f16 K/V, no mask) runs a prefill kernel without the mask paths;
    # TOSH_FA_NOMASK_DISABLE restores pf_amd.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0066-image-metal-fa-nomask.patch"
    # Large matrix products walk their tiles in bands of src1 that stay in the cache;
    # TOSH_MM_BAND_MB=0 restores the plain order.
    git apply --include='ggml/src/ggml-metal/*' -p1 "$ROOT/patches/image/0067-image-metal-mm-band.patch"
    echo "applied ggml-metal hunks of 0001 + 0003 + core fallback 0004 + ext wave64 0008 to stable-diffusion.cpp"

    # This ggml is on a different commit, so an ambiguous hunk can land on the wrong
    # function and still exit 0. Patch context is -U5 to avoid it; assert it anyway.
    local metal="ggml/src/ggml-metal/ggml-metal.metal"
    if ! awk '/^kernel void kernel_cumsum_blk\(/,/\{$/' "$metal" | grep -q 'sgptg\[\[threads_per_simdgroup\]\]'; then
        echo "ERROR: patch 0001 landed wrong in $metal (kernel_cumsum_blk lost its sgptg parameter)" >&2
        exit 1
    fi
    # the reduced-context pass above must still land the fields the AMD kernels read
    local impl="ggml/src/ggml-metal/ggml-metal-impl.h"
    if ! awk '/ggml_metal_kargs_flash_attn_ext_vec;/{exit} {print}' "$impl" | grep -q 'int32_t  has_mask;'; then
        echo "ERROR: patch 0001 landed wrong in $impl (flash_attn_ext_vec lost has_mask)" >&2
        exit 1
    fi

    local isa=("${ISA_FLAGS[@]}")
    reset_stale_cmake_cache build-static
    cmake -B build-static \
        -DCMAKE_BUILD_TYPE=Release \
        -DSD_METAL=ON \
        -DGGML_METAL_EMBED_LIBRARY=ON \
        -DGGML_NATIVE=OFF \
        "${isa[@]}" \
        -DCMAKE_OSX_ARCHITECTURES="$ARCH" \
        -DCMAKE_OSX_DEPLOYMENT_TARGET="$DEPLOYMENT_TARGET"
    cmake --build build-static --config Release -j "$(sysctl -n hw.ncpu)" -t sd-cli

    precompile_merged_metallib image
    
    # Update build cache (must be called from ROOT for relative paths)
    cd "$ROOT"
    update_build_cache "$vendor" "$patches_hash"
    
    log_build_time "stable-diffusion.cpp" "$engine_start"
    echo "image engine ready at $PWD/build-static/bin (arch: $ARCH)"
}

# Patches live in patches/<engine>/<area>/, and the numeric prefix is the apply order across
# every area, so ordering stays global while each area can be regenerated on its own.
patch_series() {
    find "$ROOT/patches/$1" -name '*.patch' -print |
        awk -F/ '{print $NF"\t"$0}' | sort | cut -f2-
}

# Main execution
main() {
    local main_start=$(date +%s)
    
    # Check for parallel build option
    if [ "${PARALLEL_ENGINES:-0}" = "1" ]; then
        echo "Building engines in parallel..."
        build_engines_parallel
    else
        echo "Building engines sequentially..."
        
        # 1. Official engine (skip with SKIP_LLAMA=1 when iterating on the image engine)
        if [ -z "$SKIP_LLAMA" ]; then
            build_engine vendor/llama.cpp "$LLAMA_COMMIT" "$LLAMA_COMMIT" ${(f)"$(patch_series llama)"}
        fi

        # 2. Speech-to-text engine (skip with SKIP_WHISPER=1)
        if [ -z "$SKIP_WHISPER" ]; then
            build_whisper_engine
        fi

        # 3. Image engine (stable-diffusion.cpp; skip with SKIP_IMAGE=1)
        if [ -z "$SKIP_IMAGE" ]; then
            build_image_engine
        fi
    fi
    
    # Summary
    local total_duration=$(($(date +%s) - main_start))
    echo ""
    echo "=== Build Summary ==="
    echo "Total build time: ${total_duration}s"
    echo "Build log: $BUILD_LOG"
    echo "====================="
}

# Run main only when this file is executed. scripts/test-metal-precompile.sh
# sources it to call resolve_metal_toolchain and precompile_merged_metallib
# directly, and sourcing must not start a build.
if [[ "${ZSH_EVAL_CONTEXT:t}" == "toplevel" ]]; then
    main
fi
