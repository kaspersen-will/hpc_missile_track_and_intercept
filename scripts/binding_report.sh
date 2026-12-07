#!/bin/bash
# Print where THIS process may run, one line per MPI rank:
#     host=<h> rank=<r> ncpu=<hw threads> cores=<physical core ids ;-sep> numa=<numa ids ;-sep>
# Launched through the same srun/mpirun command as the tracker, so the mask
# it reports is the mask the tracker's rank gets. slurm/hybrid_common.sh
# (hc_check_binding) then checks that every rank has exactly <threads> distinct
# physical cores and that no two ranks on a host share a core.
# Without /proc (macOS) it prints cores=unknown and the check is skipped.
rank=${SLURM_PROCID:-${OMPI_COMM_WORLD_RANK:-${PMIX_RANK:-0}}}
host=$(hostname -s)
if [ -r /proc/self/status ] && command -v lscpu >/dev/null; then
    mask=$(awk '/^Cpus_allowed_list/ {print $2}' /proc/self/status)
    lscpu -p=CPU,CORE,SOCKET,NODE | grep -v '^#' | awk -F, -v mask="$mask" \
        -v host="$host" -v rank="$rank" '
        BEGIN { n = split(mask, parts, ",")
                for (i = 1; i <= n; ++i) {
                    if (split(parts[i], ab, "-") == 2) { for (c = ab[1]; c <= ab[2]; ++c) on[c] = 1 }
                    else on[parts[i]] = 1 } }
        ($1 in on) { ++ncpu
                     key = $3 ":" $2; if (!(key in core)) { core[key] = 1; cl = cl (cl ? ";" : "") $2; ++nc }
                     if (!($4 in numa)) { numa[$4] = 1; nl = nl (nl ? ";" : "") $4 } }
        END { printf "host=%s rank=%s ncpu=%d ncores=%d cores=%s numa=%s\n", host, rank, ncpu, nc, cl, nl }'
else
    echo "host=$host rank=$rank ncpu=unknown ncores=unknown cores=unknown numa=unknown"
fi
