#!/bin/bash
# Correctness checks for the sensor-placement study (run before any timing).
#
#   1. pf_track's default world and output are unchanged by the layout
#      options: the current pf_track and pf_track built from REF_COMMIT
#      (the last commit before --radar-file/--radars-at) give the same CSV
#      row at 1 thread (every column except the timing ones: t_*, cycle_*,
#      deadline_frac), for both --resample modes and --radars 3/6/12, and the
#      same --header.
#   2. The reference layout ref3 passed explicitly (--radars-at and
#      --radar-file) reproduces the default row exactly.
#   3. placement_farm rows are the rows pf_track prints for the same layout
#      and seed (rank 0's in-process worker and remote ranks), and a farm
#      with a dedicated master rank (--master-works 0) gives the same rows.
#   4. Surrogate sanity: the bound falls with radar count (ref3 > ref6 > ref12).
#
# usage: scripts/check_placement.sh [BUILD_DIR]   (needs pf_track + placement_farm there;
#        builds them with make when absent). Env: MPIRUN (default "mpirun
#        --oversubscribe"; on the cluster e.g. "srun --ntasks"), NP_FLAG (-np),
#        REF_COMMIT (default e7c9c11), N (particles, default 20000).
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:-build}
REF_COMMIT=${REF_COMMIT:-e7c9c11}
N=${N:-20000}
MPIRUN=${MPIRUN:-mpirun --oversubscribe}
NP_FLAG=${NP_FLAG:--np}
T=$(mktemp -d "${TMPDIR:-/tmp}/check_placement.XXXXXX")
trap 'rm -rf "$T"' EXIT
[ -x "$B/pf_track" ] && [ -x "$B/placement_farm" ] || make -s build/pf_track build/placement_farm
fail=0
cols() { cut -d, -f1-8,14,18-; }   # drop t_total..t_impact, cycle_*, deadline_frac
cmp_rows() {  # cmp_rows <name> <a> <b>
    if [ -n "$2" ] && [ "$2" = "$3" ]; then echo "  ok    $1"; else echo "  FAIL  $1"; echo "        $2"; echo "        $3"; fail=1; fi
}
ARGS="--particles $N --steps 200 --ensemble 1000"

echo "== 1. default pf_track unchanged vs $REF_COMMIT (1 thread) =="
if git show "$REF_COMMIT:src/pf_track.c" > "$T/pf_track_ref.c" 2>/dev/null; then
    if [ "$(uname -s)" = Darwin ]; then
        L=${LIBOMP:-$(brew --prefix libomp 2>/dev/null || echo /opt/homebrew/opt/libomp)}
        clang -O3 -std=c11 -Xpreprocessor -fopenmp -I"$L/include" "$T/pf_track_ref.c" -L"$L/lib" -lomp -lm -o "$T/pf_ref"
    else
        gcc -O3 ${MARCH_FLAG:--march=native} -fopenmp -std=c11 "$T/pf_track_ref.c" -lm -o "$T/pf_ref"
    fi
    cmp_rows "--header" "$("$T/pf_ref" --header)" "$("$B/pf_track" --header)"
    for m in serial parallel; do
        for R in 3 6 12; do
            a=$(OMP_NUM_THREADS=1 "$T/pf_ref"    $ARGS --seed 11 --radars $R --resample $m 2>/dev/null | cols)
            b=$(OMP_NUM_THREADS=1 "$B/pf_track" $ARGS --seed 11 --radars $R --resample $m 2>/dev/null | cols)
            cmp_rows "resample=$m radars=$R" "$a" "$b"
        done
    done
else
    echo "  UNVERIFIED: commit $REF_COMMIT not in this clone"
fi

echo "== 2. explicit ref3 layout == default =="
python3 scripts/placement_layouts.py grid --u 0 --v 0 --rho 10 --phi 0 > "$T/lay.csv"
P=$(python3 -c "import csv,sys; print([r for r in csv.DictReader(open(sys.argv[1])) if r['layout_id']=='ref3'][0]['positions'])" "$T/lay.csv")
echo "$P" | tr ';' '\n' > "$T/ref3.txt"
d=$(OMP_NUM_THREADS=1 "$B/pf_track" $ARGS --seed 11 2>/dev/null | cols)
cmp_rows "--radars-at ref3" "$d" "$(OMP_NUM_THREADS=1 "$B/pf_track" $ARGS --seed 11 --radars-at "$P" 2>/dev/null | cols)"
cmp_rows "--radar-file ref3" "$d" "$(OMP_NUM_THREADS=1 "$B/pf_track" $ARGS --seed 11 --radar-file "$T/ref3.txt" 2>/dev/null | cols)"

echo "== 3. farm rows == standalone pf_track rows =="
# ref3, ref6, ref12, g0001 x seeds 1-2 = 8 tasks on 3 ranks
FARM_PF="--particles 5000 --ensemble 300"
# farm_check <log> <args...>: run the farm, show its [farm] lines; on failure
# show the launcher's own error instead of dropping it (job 45327)
farm_check() {
    local log=$1; shift
    if OMP_NUM_THREADS=1 $MPIRUN "$@" > "$log" 2>&1; then
        grep '^\[farm\]' "$log" | sed 's/^/  /' || true
    else
        echo "  FAIL  farm launch: $MPIRUN $*"; tail -n 8 "$log" | sed 's/^/    /'; fail=1
    fi
}
touch "$T/farm.csv" "$T/farm0.csv"
farm_check "$T/farm.log" $NP_FLAG 3 "$B/placement_farm" --layouts "$T/lay.csv" --seeds 1-2 \
    --pf-args "$FARM_PF" --out "$T/farm.csv" --surrogate "$T/sur.csv" --label check
farm_check "$T/farm0.log" $NP_FLAG 2 "$B/placement_farm" --layouts "$T/lay.csv" --seeds 1-2 \
    --pf-args "$FARM_PF" --out "$T/farm0.csv" --master-works 0 --label check_master_rank
ntask=$(( $(wc -l < "$T/farm.csv") - 1 ))
[ "$ntask" = 8 ] && echo "  ok    8 rows" || { echo "  FAIL  $ntask rows, want 8"; fail=1; }
python3 - "$T/lay.csv" > "$T/tasks.txt" <<'EOF'
import csv, sys
for r in csv.DictReader(open(sys.argv[1])):
    print(r["layout_id"], r["positions"])
EOF
while read -r id pos; do
    for s in 1 2; do
        a=$(OMP_NUM_THREADS=1 "$B/pf_track" --steps 200 $FARM_PF --seed $s --label "L$id" --radars-at "$pos" 2>/dev/null | cols)
        r=$(awk -F, -v id="$id" -v s="$s" '$2 == id && $3 == s' "$T/farm.csv")
        b=$(echo "$r" | cut -d, -f10- | cols)
        c=$(awk -F, -v id="$id" -v s="$s" '$2 == id && $3 == s' "$T/farm0.csv" | cut -d, -f10- | cols)
        cmp_rows "$id seed $s (farm rank $(echo "$r" | cut -d, -f4))" "$a" "$b"
        cmp_rows "$id seed $s (dedicated master)" "$a" "$c"
    done
done < "$T/tasks.txt"

echo "== 4. surrogate: crlb_rmse_m falls with radar count =="
python3 - "$T/sur.csv" <<'EOF' || fail=1
import csv, sys
v = {r["layout_id"]: float(r["crlb_rmse_m"]) for r in csv.DictReader(open(sys.argv[1]))}
ok = v["ref3"] > v["ref6"] > v["ref12"] > 0
print(f"  {'ok  ' if ok else 'FAIL'}  ref3 {v['ref3']:.1f} > ref6 {v['ref6']:.1f} > ref12 {v['ref12']:.1f} m")
sys.exit(0 if ok else 1)
EOF

echo
[ $fail = 0 ] && echo "CHECK_PLACEMENT: PASS" || echo "CHECK_PLACEMENT: FAIL"
exit $fail
