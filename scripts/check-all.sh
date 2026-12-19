#!/bin/zsh
# One command that runs every check before a commit or a merge, the way
# Strata's `python tools/check` does: run the whole check, not the folder you
# changed. Each step reports passed / failed / skipped, and the run fails if
# any required step failed. Skipped steps are named at the end so a green run
# never hides what it did not check.
#
# Usage:
#   ./scripts/check-all.sh              # every step
#   ./scripts/check-all.sh --list       # name the steps
#   ./scripts/check-all.sh --only STEP  # run one step (build, test, metal,
#                                       # translations, lint, whitespace)
#
# Environment:
#   SWIFTLINT   path to the swiftlint binary (default: swiftlint on PATH)
#   DEVELOPER_DIR  Xcode developer dir for the test step (default: Xcode.app)
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"

STEP_BUILD=build
STEP_TEST=test
STEP_METAL=metal
STEP_TRANSLATIONS=translations
STEP_LINT=lint
STEP_WHITESPACE=whitespace

ALL_STEPS=($STEP_BUILD $STEP_TEST $STEP_METAL $STEP_TRANSLATIONS $STEP_LINT $STEP_WHITESPACE)

if [ "${1:-}" = "--list" ]; then
    for s in "${ALL_STEPS[@]}"; do echo "$s"; done
    exit 0
fi

RUN_STEPS=("${ALL_STEPS[@]}")
if [ "${1:-}" = "--only" ]; then
    [ -n "${2:-}" ] || { echo "usage: $0 --only STEP (see --list)" >&2; exit 2; }
    RUN_STEPS=("${2}")
fi

RESULTS=()   # "step:passed|failed|skipped:detail"

record() { RESULTS+=("$1:$2:${3:-}"); }

step_build() {
    local out
    out=$(swift build 2>&1)
    if print -r -- "$out" | tail -1 | grep -q 'Build complete!'; then
        record "$STEP_BUILD" passed ""
    else
        record "$STEP_BUILD" failed "$(print -r -- "$out" | tail -2 | tr '\n' ' ')"
    fi
}

step_test() {
    local dev="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
    if [ ! -d "$dev" ]; then
        record "$STEP_TEST" skipped "no Xcode at $dev (CLT lacks XCTest)"
        return
    fi
    local out
    out=$(DEVELOPER_DIR="$dev" swift test 2>&1)
    local summary
    summary=$(print -r -- "$out" | grep -E 'Executed [0-9]+ tests' | tail -1)
    if print -r -- "$out" | grep -q "with 0 failures" && [ -n "$summary" ]; then
        record "$STEP_TEST" passed "$summary"
    else
        record "$STEP_TEST" failed "${summary:-swift test did not run}"
    fi
}

step_metal() {
    local out
    out=$(./scripts/test-metal-precompile.sh 2>&1)
    if print -r -- "$out" | tail -1 | grep -q '0 failed'; then
        record "$STEP_METAL" passed "$(print -r -- "$out" | tail -1)"
    else
        record "$STEP_METAL" failed "$(print -r -- "$out" | tail -1)"
    fi
}

step_translations() {
    local out
    if out=$(python3 scripts/check-translations.py 2>&1); then
        record "$STEP_TRANSLATIONS" passed "$out"
    else
        record "$STEP_TRANSLATIONS" failed "$out"
    fi
}

step_lint() {
    local swiftlint="${SWIFTLINT:-}"
    [ -n "$swiftlint" ] || swiftlint=$(command -v swiftlint || true)
    if [ -z "$swiftlint" ]; then
        record "$STEP_LINT" skipped "swiftlint not found (set SWIFTLINT or install it)"
        return
    fi
    local out
    out=$("$swiftlint" lint --strict 2>&1 | tail -1)
    if print -r -- "$out" | grep -q 'Found 0 violations'; then
        record "$STEP_LINT" passed "$out"
    else
        record "$STEP_LINT" failed "$out"
    fi
}

step_whitespace() {
    # patches/ is excluded from the whitespace check on purpose: a unified diff
    # writes a blank context line as a single space, so every patch file with
    # blank context trips the check - upstream's own patch files do too.
    local problems
    problems=$(git diff --check -- . ':(exclude)patches'; git diff --cached --check -- . ':(exclude)patches')
    local markers
    markers=$(git grep -l '^<<<<<<< \|^>>>>>>> ' -- . 2>/dev/null)
    if [ -z "$problems" ] && [ -z "$markers" ]; then
        record "$STEP_WHITESPACE" passed ""
    else
        local detail=""
        [ -n "$problems" ] && detail="whitespace: $(print -r -- "$problems" | head -3 | tr '\n' ';')"
        [ -n "$markers" ] && detail="$detail conflict markers: $(print -r -- "$markers" | head -3 | tr '\n' ';')"
        record "$STEP_WHITESPACE" failed "$detail"
    fi
}

FAILED=0
for s in "${RUN_STEPS[@]}"; do
    case "$s" in
        $STEP_BUILD)        step_build ;;
        $STEP_TEST)         step_test ;;
        $STEP_METAL)        step_metal ;;
        $STEP_TRANSLATIONS) step_translations ;;
        $STEP_LINT)         step_lint ;;
        $STEP_WHITESPACE)   step_whitespace ;;
        *) echo "unknown step: $s (see --list)" >&2; exit 2 ;;
    esac
done

echo
echo "check-all results"
for r in "${RESULTS[@]}"; do
    step_name="${r%%:*}"
    rest="${r#*:}"
    verdict="${rest%%:*}"
    detail="${rest#*:}"
    [ "$verdict" = failed ] && FAILED=1
    printf '  %-8s %-8s %s\n' "$verdict" "$step_name" "$detail"
done

if [ "$FAILED" -ne 0 ]; then
    echo "check-all: FAILED" >&2
    exit 1
fi
echo "check-all: all required checks passed"
