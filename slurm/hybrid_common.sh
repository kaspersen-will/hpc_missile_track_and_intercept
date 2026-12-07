# Shared helpers for the hybrid MPI + OpenMP job scripts. SOURCE it, do not run it:
#     source slurm/hybrid_common.sh
# Used by slurm/mpi_smoke.sh, hybrid_layouts.sh, hybrid_scaling.sh, hybrid_multinode.sh.
#
# Placement policy (guide 03):
#   * --hint=nomultithread in every job: one OpenMP thread per PHYSICAL core.
#     The student QOS caps a user at 64 CPUs counted as hardware threads, so
#     the budget is 32 physical cores in total, over all nodes.
#   * srun is the launcher (it knows the allocation and the cgroup); every
#     srun passes --ntasks/--ntasks-per-node/--cpus-per-task explicitly,
#     because since Slurm 22.05 srun no longer inherits --cpus-per-task from
#     sbatch.
#   * OMP_NUM_THREADS = threads per rank, OMP_PROC_BIND=close,
#     OMP_PLACES=cores: each rank's threads pack onto that rank's own cores.
#   * The binding is MEASURED, not assumed: scripts/binding_report.sh runs
#     under the exact launcher of each layout and the job checks that every
#     rank owns <threads> distinct physical cores and that no two ranks on a
#     node share a core. Guide 03's "srun --cpu-bind=cores" is tried first.
#     Whether srun steps inherit --hint=nomultithread from sbatch depends on
#     the Slurm version; if they do not, --cpu-bind=cores hands each rank
#     <threads> HARDWARE THREADS = <threads>/2 cores (SMT siblings), which
#     shows up as a ~2x slower run that looks like bad scaling. The check
#     catches that and falls back to "srun --hint=nomultithread" (--hint
#     cannot be combined with --cpu-bind=cores), then to mpirun.
#
# Outside Slurm (no SLURM_JOB_ID) the scripts run in LOCAL mode: mpirun
# --oversubscribe without binding, small sizes, output to results/local_test/
# (git-ignored). That tests the scripts and the CSV format, not performance.

LOCAL=0; [ -n "${SLURM_JOB_ID:-}" ] || LOCAL=1
JOBID=${SLURM_JOB_ID:-local$(date +%Y%m%d%H%M%S)}
if [ "$LOCAL" = 1 ]; then OUTDIR=${OUTDIR:-results/local_test}; else OUTDIR=${OUTDIR:-results}; fi
mkdir -p "$OUTDIR"
NNODES=${SLURM_NNODES:-1}

# Fixed experiment parameters (status doc §3); STEPS can be lowered locally.
STEPS=${STEPS:-200}; ENSEMBLE=${ENSEMBLE:-2000}; SEED=${SEED:-12345}
RESAMPLE=${RESAMPLE:-parallel}
COMM=${COMM:-blocking}            # pf_track_mpi --comm; hybrid_overlap.sh overrides per run
COMMON_ARGS="--steps $STEPS --ensemble $ENSEMBLE --seed $SEED --resample $RESAMPLE"
MPI_ARGS="--comm $COMM"           # pf_track_mpi only (pf_track has no --comm)

export OMP_PROC_BIND=close
export OMP_PLACES=cores

hc_modules() {
    [ "$LOCAL" = 1 ] && return 0
    module purge
    module load OpenMPI/4.1.5-GCC-12.3.0
}

# ---- reproducibility record ------------------------------------------------
hc_record() {
    echo "== Reproducibility record =="
    echo "date:        $(date -Is 2>/dev/null || date)"
    echo "job:         $JOBID  nodes=$NNODES ($(echo "${SLURM_JOB_NODELIST:-$(hostname -s)}"))  ntasks=${SLURM_NTASKS:-n/a}  cpus-per-task=${SLURM_CPUS_PER_TASK:-n/a}"
    echo "batch host:  $(hostname -s)"
    echo "git commit:  $(git rev-parse --short HEAD 2>/dev/null || echo n/a)  $(git status --porcelain --untracked-files=no 2>/dev/null | wc -l | tr -d ' ') uncommitted file(s)"
    echo "compiler:    $( (gcc --version 2>/dev/null || cc --version) | head -1)"
    echo "mpicc:       $(mpicc --showme 2>/dev/null || echo n/a)"
    echo "mpirun:      $(mpirun --version 2>/dev/null | head -1)"
    echo "slurm:       $(srun --version 2>/dev/null || echo 'n/a (LOCAL mode)')"
    echo "MPI layers:  $(ompi_info 2>/dev/null | awk '/MCA (pml|mtl|btl):/ {printf "%s %s  ", $2, $3}')"
    echo "IB devices:  $(ls /sys/class/infiniband 2>/dev/null | tr '\n' ' ' || true)"
    env | grep -E '^(OMPI_MCA|UCX_|SLURM_HINT|SLURM_THREADS_PER_CORE|SLURM_CPU_BIND|OMP_)' | sed 's/^/  env /' || true
    if [ "$LOCAL" = 0 ]; then
        module list 2>&1 | sed 's/^/  /'
        lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA node|L3' | sed 's/^/  /'
        echo "per node (model | gcc -march=native resolves to):"
        srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 --cpus-per-task=1 bash -c \
            'echo "  $(hostname -s): $(lscpu | sed -n "s/^Model name: *//p") | $(gcc -march=native -Q --help=target 2>/dev/null | awk "/^ +-march=/ {print \$2; exit}")"' \
            | sort
    else
        echo "  LOCAL mode: $(uname -sm), $(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
    fi
}

# ---- build on the compute node into a per-job directory ---------------------
# Per-job directory: jobs that run at the same time must not overwrite each
# other's binaries. -march=native must match the node that runs the code; in a
# multi-node job the nodes may differ (julia vs haskell), so if their native
# targets differ we build for MARCH_FALLBACK and say so.
hc_build() {
    if [ "$LOCAL" = 1 ]; then
        make -s all
        BUILD=build
        echo "build:       make (LOCAL), binaries in build/"
        return
    fi
    local march=${MARCH:-native}
    if [ "$NNODES" -gt 1 ] && [ -z "${MARCH:-}" ]; then
        local n
        n=$(srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 --cpus-per-task=1 bash -c \
              'gcc -march=native -Q --help=target 2>/dev/null | awk "/^ +-march=/ {print \$2; exit}"' | sort -u | wc -l)
        if [ "$n" -ne 1 ]; then
            march=${MARCH_FALLBACK:-x86-64-v3}
            echo "WARNING: nodes resolve -march=native differently; building with -march=$march"
        fi
    fi
    CFLAGS="-O3 -march=$march -fopenmp -std=c11 -Wall"
    BUILD=build/job_$JOBID
    mkdir -p "$BUILD"
    echo "CFLAGS:      $CFLAGS   (binaries in $BUILD/)"
    gcc   $CFLAGS src/pf_track.c               -lm -o "$BUILD/pf_track"
    mpicc $CFLAGS src/pf_track_mpi.c           -lm -o "$BUILD/pf_track_mpi"
    mpicc $CFLAGS src/test/test_resample_mpi.c -lm -o "$BUILD/test_resample_mpi"
}

# ---- launching ----------------------------------------------------------------
# launch <nodes> <ranks total> <threads per rank> <cmd...>
LAUNCHER=${LAUNCHER:-}
launch() {
    local nn=$1 np=$2 nt=$3; shift 3
    local rpn=$(( np / nn ))
    case "$LAUNCHER" in
      srun_cores)
        OMP_NUM_THREADS=$nt srun --nodes="$nn" --ntasks="$np" --ntasks-per-node="$rpn" \
            --cpus-per-task="$nt" --cpu-bind=cores "$@" ;;
      srun_hint)
        OMP_NUM_THREADS=$nt srun --nodes="$nn" --ntasks="$np" --ntasks-per-node="$rpn" \
            --cpus-per-task="$nt" --hint=nomultithread "$@" ;;
      mpirun)
        local hosts
        hosts=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n "$nn" | sed "s/\$/:$rpn/" | paste -sd, -)
        OMP_NUM_THREADS=$nt mpirun -np "$np" --host "$hosts" \
            --map-by "ppr:$rpn:node:PE=$nt" --bind-to core -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES "$@" ;;
      local)
        OMP_NUM_THREADS=$nt mpirun --oversubscribe --bind-to none -np "$np" "$@" ;;
      *) echo "launch: LAUNCHER not set" >&2; return 1 ;;
    esac
}

# hc_check_binding <nodes> <ranks> <threads>: prints the per-rank report, then
# "binding <layout>: OK | BAD <why> | UNVERIFIED". Returns 0 unless BAD.
hc_check_binding() {
    local nn=$1 np=$2 nt=$3 rep verdict
    rep=$(launch "$nn" "$np" "$nt" scripts/binding_report.sh 2>&1) || true
    verdict=$(echo "$rep" | awk -v nt="$nt" -v np="$np" '
        /^host=/ { delete f
                   for (i = 1; i <= NF; ++i) { split($i, kv, "="); f[kv[1]] = kv[2] }
                   ++n
                   if (f["ncores"] == "unknown") { unk = 1; next }
                   if (f["ncores"] + 0 != nt)
                       bad = bad sprintf(" rank %s has %s physical cores (%s hw threads), wants %d;", f["rank"], f["ncores"], f["ncpu"], nt)
                   m = split(f["cores"], cs, ";")
                   for (j = 1; j <= m; ++j) { k = f["host"] ":" cs[j]
                       if (k in used) bad = bad sprintf(" core %s shared by ranks %s and %s;", k, used[k], f["rank"])
                       used[k] = f["rank"] } }
        END { if (n != np) bad = bad sprintf(" %d of %d ranks reported;", n, np)
              if (bad != "") print "BAD" bad; else if (unk) print "UNVERIFIED (no /proc here)"; else print "OK" }')
    echo "$rep" | grep '^host=' | sort -t= -k3,3n | sed 's/^/    /'
    echo "  binding ${nn}n x ${np}r x ${nt}t via $LAUNCHER: $verdict"
    case "$verdict" in BAD*) return 1 ;; *) return 0 ;; esac
}

# hc_pick_launcher <nodes> <ranks> <threads>: first launcher whose binding
# check passes for this probe layout.
hc_pick_launcher() {
    echo "== launcher + binding probe (${1}n x ${2}r x ${3}t) =="
    if [ "$LOCAL" = 1 ]; then LAUNCHER=local; hc_check_binding "$@" || true; return; fi
    local L
    for L in ${LAUNCHERS:-srun_cores srun_hint mpirun}; do
        LAUNCHER=$L
        if hc_check_binding "$@"; then echo "  using $LAUNCHER"; return 0; fi
    done
    LAUNCHER=${LAUNCHERS%% *}; LAUNCHER=${LAUNCHER:-srun_cores}
    echo "WARNING: no launcher passed the binding check; continuing with $LAUNCHER. Timings are suspect."
}

# hc_check_layouts <nodes> "<r>x<t> ..." : binding check for every layout used.
hc_check_layouts() {
    local nn=$1 l bad=0; shift
    echo "== binding check, every layout, $nn node(s) =="
    for l in $*; do hc_check_binding "$nn" "${l%x*}" "${l#*x}" || bad=1; done
    [ $bad = 0 ] || echo "WARNING: at least one layout has a BAD binding (see above)."
}

# ---- runs ---------------------------------------------------------------------
# size label: 1000000 -> 1e6; other numbers unchanged
hc_size() { awk -v n="$1" 'BEGIN { e = 0; m = n; while (m >= 10 && m % 10 == 0) { m /= 10; ++e }
                                   if (m == 1 && e > 0) print "1e" e; else print n }'; }

# run_mpi <label> <nodes> <ranks> <threads> <extra args...>  -> one CSV row
run_mpi() {
    local label=$1 nn=$2 np=$3 nt=$4; shift 4
    launch "$nn" "$np" "$nt" "$BUILD/pf_track_mpi" --label "$label" $COMMON_ARGS $MPI_ARGS "$@" >> "$CSV" \
        || echo "RUN FAILED: $label ${nn}n ${np}x${nt} $*"
}

# run_omp <label> <threads> <extra args...>: the OpenMP-only binary (pf_track)
# as a reference, launched as one task on <threads> cores. Its row is padded
# with ranks=1, threads_per_rank=<threads> and empty comm columns (8 up to
# t_compute_imbalance, then comm_mode, t_comm_min, t_comm_weight_min).
run_omp() {
    local label=$1 nt=$2; shift 2
    launch 1 1 "$nt" "$BUILD/pf_track" --label "$label" $COMMON_ARGS "$@" \
        | sed "s/\$/,1,$nt,,,,,,,,,,,/" >> "$CSV" || echo "RUN FAILED: $label omp $nt"
}

# rotate <k> <items...>: the items starting at position k mod n. Each repeat
# runs the configurations in a different order, so slow drift and "first run
# after a pause" effects do not always hit the same configuration.
rotate() {
    local k=$1; shift
    local n=$# a=("$@") i
    for ((i = 0; i < n; ++i)); do printf '%s\n' "${a[$(( (i + k) % n ))]}"; done
}

# hc_pick_tpr <layouts csv>: threads per rank of the fastest MPI layout
# (median t_total at the largest N in that file). Prints nothing on failure.
hc_pick_tpr() {
    [ -r "$1" ] || return 0
    awk -F, 'NR == 1 { for (i = 1; i <= NF; ++i) c[$i] = i; next }
             $c["label"] ~ /^layout_/ { print $c["particles"], $c["ranks"], $c["threads_per_rank"], $c["t_total"] }' "$1" \
      | sort -k1,1nr -k2,2n -k3,3n -k4,4g \
      | awk 'NR == 1 { nmax = $1 } $1 == nmax { k = $2 " " $3; v[k, ++n[k]] = $4 }
             END { for (k in n) { m = n[k]; med = (m % 2) ? v[k, (m + 1) / 2] : (v[k, m / 2] + v[k, m / 2 + 1]) / 2
                                  if (best == "" || med < bm) { best = k; bm = med } }
                   split(best, b, " "); if (best != "") print b[2] }'
}
