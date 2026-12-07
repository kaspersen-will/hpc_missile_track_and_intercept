# Shared helpers for the OpenMP-only profiling jobs (prof_gprof.sh,
# numa_stream.sh, accuracy_seeds.sh). SOURCE it, do not run it:
#     source slurm/omp_common.sh
#
# Same conventions as the other job scripts: build on the compute node with
# -march=native into a per-job directory, log date / node / commit / compiler /
# modules / CPU / flags, --hint=nomultithread (one thread per physical core).
#
# Outside Slurm (no SLURM_JOB_ID) the scripts run in LOCAL mode: `make`
# builds, small sizes, a FAKE two-domain topology if lscpu is missing (macOS),
# output to results/local_test/ (git-ignored). That tests the scripts, the CSV
# format and the plotting, not performance.

LOCAL=0; [ -n "${SLURM_JOB_ID:-}" ] || LOCAL=1
JOBID=${SLURM_JOB_ID:-local$(date +%Y%m%d%H%M%S)}
if [ "$LOCAL" = 1 ]; then OUTDIR=${OUTDIR:-results/local_test}; else OUTDIR=${OUTDIR:-results}; fi
mkdir -p "$OUTDIR"

oc_modules() {
    [ "$LOCAL" = 1 ] && return 0
    module purge
    # Same EESSI 2023a toolchain as every other job (GCC 12.3.0); also brings numactl.
    module load OpenMPI/4.1.5-GCC-12.3.0 || echo "WARNING: module load failed, using system gcc"
}

oc_record() {
    echo "== Reproducibility record =="
    echo "date:        $(date -Is 2>/dev/null || date)"
    echo "node:        $(hostname -s)"
    echo "job:         $JOBID  cpus-per-task=${SLURM_CPUS_PER_TASK:-n/a}  ntasks=${SLURM_NTASKS:-n/a}  distribution=${SLURM_DISTRIBUTION:-default}"
    echo "git commit:  $(git rev-parse --short HEAD 2>/dev/null || echo n/a)  $(git status --porcelain --untracked-files=no 2>/dev/null | wc -l | tr -d ' ') uncommitted file(s)"
    echo "compiler:    $( (gcc --version 2>/dev/null || cc --version) | head -1)"
    env | grep -E '^(SLURM_HINT|SLURM_THREADS_PER_CORE|SLURM_CPU_BIND|SLURM_DISTRIBUTION|OMP_)' | sed 's/^/  env /' || true
    if [ "$LOCAL" = 0 ]; then
        module list 2>&1 | sed 's/^/  /'
        lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA node|L3' | sed 's/^/  /'
        echo "cpuset:      $(awk '/^Cpus_allowed_list/ {print $2}' /proc/self/status)"
        echo "mems:        $(awk '/^Mems_allowed_list/ {print $2}' /proc/self/status)"
        echo "-march=native resolves to: $(gcc -march=native -Q --help=target 2>/dev/null | awk '/^ +-march=/ {print $2; exit}')"
    else
        echo "  LOCAL mode: $(uname -sm), $(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
    fi
}

# oc_build_pf_track: pf_track (OpenMP) into $BUILD, same flags as the
# baseline / optimisation jobs.
oc_build_pf_track() {
    if [ "$LOCAL" = 1 ]; then
        make -s build/pf_track
        BUILD=build
        echo "build:       make build/pf_track (LOCAL)"
        return
    fi
    CFLAGS="-O3 -march=native -fopenmp -std=c11 -Wall"
    BUILD=build/job_$JOBID
    mkdir -p "$BUILD"
    echo "CFLAGS:      $CFLAGS   (binaries in $BUILD/)"
    gcc $CFLAGS src/pf_track.c -lm -o "$BUILD/pf_track"
}

# size label: 1000000 -> 1e6; other numbers unchanged
oc_size() { awk -v n="$1" 'BEGIN { e = 0; m = n; while (m >= 10 && m % 10 == 0) { m /= 10; ++e }
                                   if (m == 1 && e > 0) print "1e" e; else print n }'; }

# rotate <k> <items...>: the items starting at position k mod n (interleaving:
# each repeat runs the configurations in a different order).
rotate() {
    local k=$1; shift
    local n=$# a=("$@") i
    for ((i = 0; i < n; ++i)); do printf '%s\n' "${a[$(( (i + k) % n ))]}"; done
}

# ---- topology of the ALLOCATION ------------------------------------------------
# oc_topology: fills
#   TOPO_FILE   lines "cpu core node" for every allowed hardware thread
#   DOM_A, DOM_B  NUMA node ids (A = the node holding most of our cores)
#   CORES_A[], CORES_B[]  one OpenMP place per physical core, e.g. "{26,282}"
#   ALLOC       "<cores in A>+<cores in B>", e.g. 16+16 or 32+0
oc_topology() {
    TOPO_FILE=$OUTDIR/.topo_$JOBID
    if command -v lscpu >/dev/null 2>&1 && [ -r /proc/self/status ]; then
        local allowed
        allowed=$(awk '/^Cpus_allowed_list/ {print $2}' /proc/self/status)
        lscpu -p=CPU,CORE,NODE | grep -v '^#' | awk -F, -v list="$allowed" '
            BEGIN { n = split(list, r, ",")
                    for (i = 1; i <= n; ++i) { m = split(r[i], ab, "-"); lo = ab[1]; hi = (m > 1) ? ab[2] : ab[1]
                                               for (c = lo; c <= hi; ++c) ok[c] = 1 } }
            ($1 in ok) { print $1, $2, ($3 == "" ? 0 : $3) }' > "$TOPO_FILE"
        TOPO_KIND=lscpu
        if [ "$LOCAL" = 1 ] && [ "$(awk '{print $3}' "$TOPO_FILE" | sort -u | wc -l)" -lt 2 ]; then
            # LOCAL test on a one-domain machine: pretend the upper half of the cores is a 2nd domain
            awk '{ c[NR] = $0; core[NR] = $2; if (!($2 in s)) { s[$2] = 1; ++n } }
                 END { for (i = 1; i <= NR; ++i) { split(c[i], f, " "); print f[1], f[2], (f[2] < n / 2 ? 0 : 1) } }' \
                "$TOPO_FILE" > "$TOPO_FILE.tmp" && mv "$TOPO_FILE.tmp" "$TOPO_FILE"
            TOPO_KIND="lscpu, LOCAL FAKE: one NUMA node split in two halves"
        fi
    else
        # LOCAL fake topology: first half of the logical CPUs = domain 0.
        local n i
        n=$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)
        : > "$TOPO_FILE"
        for ((i = 0; i < n; ++i)); do echo "$i $i $(( i < n / 2 ? 0 : 1 ))" >> "$TOPO_FILE"; done
        TOPO_KIND="FAKE (no lscpu): logical CPUs split in two halves"
    fi
    DOM_A=$(awk '!seen[$2]++ { c[$3]++ } END { for (d in c) print c[d], d }' "$TOPO_FILE" | sort -k1,1nr -k2,2n | awk 'NR==1 {print $2}')
    DOM_B=$(awk -v a="$DOM_A" '$3 != a {print $3}' "$TOPO_FILE" | sort -n | head -1)
    DOM_B=${DOM_B:-none}
    CORES_A=(); CORES_B=()
    local node core cpus
    while read -r node core cpus; do
        if [ "$node" = "$DOM_A" ]; then CORES_A+=("{$cpus}")
        elif [ "$node" = "$DOM_B" ]; then CORES_B+=("{$cpus}"); fi
    done < <(awk '{ k = $3 " " $2; if (!(k in s)) { s[k] = $1; first[k] = $1 } else s[k] = s[k] "," $1 }
                  END { for (k in s) { split(k, nc, " "); print nc[1], nc[2], s[k], first[k] } }' "$TOPO_FILE" \
             | sort -k1,1n -k4,4n | awk '{print $1, $2, $3}')
    ALLOC="${#CORES_A[@]}+${#CORES_B[@]}"
    echo "== allocation topology ($TOPO_KIND) =="
    echo "  NUMA domain A = node $DOM_A: ${#CORES_A[@]} cores: ${CORES_A[*]:-}"
    echo "  NUMA domain B = node $DOM_B: ${#CORES_B[@]} cores: ${CORES_B[*]:-}"
    echo "  allocation (cores in A + B): $ALLOC"
}

# oc_places <kA> <kB>: explicit OMP_PLACES with the first kA cores of domain A
# then the first kB cores of domain B (threads 0..kA-1 on A under
# OMP_PROC_BIND=close, so each thread's static block is first-touched on A).
# Prints nothing (and returns 1) if the allocation does not have that many.
oc_places() {
    local ka=$1 kb=$2 i out=""
    [ "$ka" -le "${#CORES_A[@]}" ] && [ "$kb" -le "${#CORES_B[@]}" ] || return 1
    for ((i = 0; i < ka; ++i)); do out="$out${out:+,}${CORES_A[$i]}"; done
    for ((i = 0; i < kb; ++i)); do out="$out${out:+,}${CORES_B[$i]}"; done
    echo "$out"
}

# oc_measure_affinity <threads> <bind> <places> <binary...>: runs the binary once
# with OMP_DISPLAY_AFFINITY and prints "<threads on A>/<threads on B>" as
# measured from the reported CPU sets (a thread counts for the node of its
# first CPU). Raw lines go to $AFF if set. Prints "unknown" if nothing parsable.
oc_measure_affinity() {
    local nt=$1 bind=$2 places=$3; shift 3
    local raw
    raw=$(OMP_NUM_THREADS=$nt OMP_PROC_BIND=$bind OMP_PLACES=$places OMP_DISPLAY_AFFINITY=TRUE \
          OMP_AFFINITY_FORMAT="host=%H thread=%n/%N cpus=%A" "$@" 2>&1 >/dev/null | grep 'thread=' || true)
    [ -n "${AFF:-}" ] && printf '%s\n' "$raw" >> "$AFF"
    printf '%s\n' "$raw" | awk -v a="$DOM_A" -v topo="$TOPO_FILE" '
        BEGIN { while ((getline l < topo) > 0) { split(l, f, " "); node[f[1]] = f[3] } }
        /thread=/ { t = ""; c = ""
                    for (i = 1; i <= NF; ++i) { if ($i ~ /^thread=/) t = substr($i, 8); if ($i ~ /^cpus=/) c = substr($i, 6) }
                    split(t, tt, "/"); if (tt[1] in seen) next; seen[tt[1]] = 1
                    split(c, cc, "[,-]"); if (!(cc[1] in node)) { unk = 1; next }
                    if (node[cc[1]] == a) ++na; else ++nb }
        END { if (unk || na + nb == 0) print "unknown"; else printf "%d/%d\n", na, nb }'
}
