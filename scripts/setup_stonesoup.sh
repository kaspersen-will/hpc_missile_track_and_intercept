#!/bin/bash
# Find a Python for Stone Soup and install it into a virtualenv, recording
# every step (module spider output, which module was used, pip results).
#
#   bash scripts/setup_stonesoup.sh [LOG]       login node, laptop, or inside a job
#
# On success prints two lines for eval (everything else goes to stderr/LOG):
#   STONESOUP_MODULE=<module that provides python3/numpy/scipy, or empty>
#   STONESOUP_PYTHON=<python to run scripts/ss_compare.py with>
# The module has to be loaded before that python is used (EasyBuild puts
# numpy/scipy on PYTHONPATH, not into the venv); it is also saved in
# $SS_VENV/ss_module.txt. On failure: "STONESOUP_INSTALL: FAILED", exit 1.
# Use:  eval "$(bash scripts/setup_stonesoup.sh setup.log | grep '^STONESOUP_')"
#       [ -n "$STONESOUP_MODULE" ] && module load $STONESOUP_MODULE
# Knobs:
#   SS_VENV=$HOME/venvs/stonesoup      where the virtualenv goes
#   SS_PY_MODULE="..."                 module(s) to try first (cluster)
#   SS_PIP_SPEC="stonesoup==1.9.1"     what to install
# Order of attempts (stops at the first that imports stonesoup):
#   0. SS_VENV already has a working stonesoup -> reuse it
#   1. venv --system-site-packages + pip install stonesoup  (numpy, scipy and
#      matplotlib from the module, so pip does not have to build them; pip
#      failed for matplotlib on this cluster)
#   2. same venv, pip install --no-deps stonesoup + the two pure-Python
#      packages the comparison imports (ordered-set, ruamel.yaml)
#   3. no venv: pip install --user (same two variants)
# Compute nodes may have no internet; then run this once on the login node
# (the job reuses SS_VENV), or run the Stone Soup part on a laptop.
set -uo pipefail
LOG=${1:-/dev/null}
SS_VENV=${SS_VENV:-$HOME/venvs/stonesoup}
SS_PIP_SPEC=${SS_PIP_SPEC:-stonesoup==1.9.1}
log() { echo "$@" | tee -a "$LOG" >&2; }
run() { log "\$ $*"; "$@" >>"$LOG" 2>&1; local rc=$?; log "  -> exit $rc"; return $rc; }
CHECK='import stonesoup, numpy, scipy; from stonesoup.predictor.particle import ParticlePredictor; from stonesoup.updater.kalman import UnscentedKalmanUpdater; print("stonesoup", stonesoup.__version__, "numpy", numpy.__version__, "scipy", scipy.__version__)'

log "== Stone Soup setup: $(date -Is) on $(hostname -s) =="
if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
        [ -r "$f" ] && { . "$f" >/dev/null 2>&1; break; }
    done
fi
loaded=""
if [ -r "$SS_VENV/ss_module.txt" ] && type module >/dev/null 2>&1; then
    prev=$(cat "$SS_VENV/ss_module.txt")
    [ -n "$prev" ] && module load $prev >>"$LOG" 2>&1 && loaded=$prev && log "loaded module of existing venv: $prev"
fi
if type module >/dev/null 2>&1; then
    log "== module spider Python =="
    module spider Python 2>&1 | tee -a "$LOG" | grep -E '^\s+Python/' | sed 's/^/  /' >&2 || true
    log "== module spider SciPy-bundle / matplotlib (numpy+scipy without pip) =="
    module spider SciPy-bundle 2>&1 | grep -E '^\s+SciPy-bundle/' | tee -a "$LOG" >&2 || true
    module spider matplotlib 2>&1 | grep -E '^\s+matplotlib/' | tee -a "$LOG" >&2 || true
    for m in ${SS_PY_MODULE:-} "matplotlib/3.7.2-gfbf-2023a" "SciPy-bundle/2023.07-gfbf-2023a" \
             "Python/3.11.3-GCCcore-12.3.0"; do
        [ -n "$m" ] && [ -z "$loaded" ] || continue
        if module load "$m" >>"$LOG" 2>&1; then loaded=$m; log "loaded module: $m"; break; fi
        log "module load $m: failed"
    done
    [ -n "$loaded" ] || log "no Python module loaded; using $(command -v python3 || echo none)"
fi
type module >/dev/null 2>&1 && module list 2>&1 | sed 's/^/  /' >>"$LOG"
PY=$(command -v python3 || true)
[ -n "$PY" ] || { log "STONESOUP_INSTALL: FAILED (no python3)"; exit 1; }
log "python3: $PY ($($PY --version 2>&1))"
$PY -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
    || log "WARNING: Stone Soup needs Python >= 3.10"

try_import() {   # try_import <python> <method>
    local out
    if out=$("$1" -c "$CHECK" 2>>"$LOG"); then
        log "import check: $out"
        log "STONESOUP_INSTALL: ok ($2)"
        [ -d "$SS_VENV" ] && echo "$loaded" > "$SS_VENV/ss_module.txt"
        echo "STONESOUP_MODULE=$loaded"
        echo "STONESOUP_PYTHON=$1"
        exit 0
    fi
    return 1
}

if [ -x "$SS_VENV/bin/python" ]; then try_import "$SS_VENV/bin/python" "existing venv $SS_VENV"; fi
if run "$PY" -m venv --system-site-packages "$SS_VENV"; then
    VP=$SS_VENV/bin/python
    run "$VP" -m pip install "$SS_PIP_SPEC" && try_import "$VP" "venv + pip install $SS_PIP_SPEC"
    run "$VP" -m pip install --no-deps "$SS_PIP_SPEC" ordered-set ruamel.yaml \
        && try_import "$VP" "venv + pip install --no-deps"
else
    log "venv creation failed"
fi
run "$PY" -m pip install --user "$SS_PIP_SPEC" && try_import "$PY" "pip install --user"
run "$PY" -m pip install --user --no-deps "$SS_PIP_SPEC" ordered-set ruamel.yaml \
    && try_import "$PY" "pip install --user --no-deps"
log "STONESOUP_INSTALL: FAILED (see $LOG); run the Stone Soup part on a laptop (REPRODUCE.md section 9)"
exit 1
