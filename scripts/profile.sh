#!/usr/bin/env bash
# Profile an optimized benchmark run with Linux perf. Fails clearly when perf
# is not installed instead of silently skipping the profiling validation.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build/release}"
PYTHON="${PYTHON:-python3}"
MPIRUN="${MPIRUN:-$(command -v mpirun || command -v mpiexec || true)}"
PERF="${PERF:-perf}"
PROFILE_DIR="${PROFILE_DIR:-$ROOT/build/profile}"
COLLECTIVE="${COLLECTIVE:-bcast}"
NPROC="${NPROC:-4}"
TIMEOUT="${TIMEOUT:-1}"
ELEMENTS="${ELEMENTS:-262144}"
DTYPE="${DTYPE:-double}"

usage() {
  cat <<'EOF'
Usage: scripts/profile.sh [options]

Options:
  --build-dir DIR    Release build directory (default: build/release)
  --out-dir DIR      Profile output directory (default: build/profile)
  --collective NAME  scatterv, gatherv, allgatherv, or bcast (default: bcast)
  --nproc N          Number of MPI ranks (default: 4)
  --timeout SEC      Benchmark timeout in seconds (default: 1)
  --elements N       Equal elements/rank or bcast elements (default: 262144)
  --dtype TYPE       char, int, or double (default: double)
  --mpirun PATH      MPI launcher (default: mpirun or mpiexec)
  --python PATH      Python interpreter for data.py (default: python3)
  --perf PATH        perf executable (default: perf)
  -h, --help         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --out-dir) PROFILE_DIR="$2"; shift 2 ;;
    --collective) COLLECTIVE="$2"; shift 2 ;;
    --nproc) NPROC="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --elements) ELEMENTS="$2"; shift 2 ;;
    --dtype) DTYPE="$2"; shift 2 ;;
    --mpirun) MPIRUN="$2"; shift 2 ;;
    --python) PYTHON="$2"; shift 2 ;;
    --perf) PERF="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! command -v "$PERF" >/dev/null 2>&1; then
  echo "ERROR: '$PERF' was not found on PATH." >&2
  echo "Install Linux perf (and ensure perf_event_paranoid permits profiling), then rerun." >&2
  exit 127
fi
if [[ -z "$MPIRUN" ]]; then
  echo "ERROR: no MPI launcher found (set MPIRUN or --mpirun)" >&2
  exit 1
fi
case "$COLLECTIVE" in
  scatterv|gatherv|allgatherv|bcast) ;;
  *)
    echo "ERROR: unsupported collective: $COLLECTIVE" >&2
    exit 2
    ;;
esac
if [[ ! -x "$BUILD_DIR/$COLLECTIVE" ]]; then
  echo "ERROR: benchmark binary not found: $BUILD_DIR/$COLLECTIVE" >&2
  exit 1
fi

mkdir -p "$PROFILE_DIR"
tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

if [[ "$COLLECTIVE" == "bcast" ]]; then
  messages="$tmpdir/bcast.txt"
  printf '%s\n' "$ELEMENTS" > "$messages"
else
  "$PYTHON" "$ROOT/test/data.py" equal "$NPROC" "$ELEMENTS" --savedir "$tmpdir" >/dev/null
  messages="$tmpdir/${NPROC}-equal.csv"
fi

perf_data="$PROFILE_DIR/perf-${COLLECTIVE}.data"
perf_report="$PROFILE_DIR/perf-${COLLECTIVE}-report.txt"
latency_csv="$PROFILE_DIR/${COLLECTIVE}-latency.csv"

echo "==> Recording perf profile for $COLLECTIVE"
"$PERF" record -g -o "$perf_data" -- \
  "$MPIRUN" -np "$NPROC" "$BUILD_DIR/$COLLECTIVE" \
  --fmessages "$messages" \
  --foutput "$latency_csv" \
  --timeout "$TIMEOUT" \
  --dtype "$DTYPE" \
  --verbose

echo "==> Writing perf report to $perf_report"
"$PERF" report --stdio -i "$perf_data" > "$perf_report"
echo "Profile data: $perf_data"
echo "Profile report: $perf_report"
echo "Latency CSV: $latency_csv"
