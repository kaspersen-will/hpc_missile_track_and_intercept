#!/usr/bin/env python3
"""Stone Soup on exactly the inputs pf_track filters (library comparison).

Reads the world written by build/pf_dump (truth, radars, measurements, noise
and prior parameters for one seed) and runs Stone Soup filters on it:

  pf_rough   Stone Soup SIR particle filter, configured like pf_track:
             ESS < N/2 -> systematic resampling, then Gaussian roughening
             with the same Silverman bandwidth and per-component sd
             (RougheningRegulariser below, ~15 lines of Stone Soup API).
  pf_mcmc    same, but with Stone Soup's stock MCMCRegulariser
             (Metropolis-Hastings move step, full covariance kernel).
  pf_none    same, no regularisation (pf_track's comments say this diverges).
  ekf, ukf   Stone Soup extended / unscented Kalman filter, same models.

Shared model (custom Stone Soup classes, defined here):
  BallisticDragRK4    transition: one RK4 step of gravity + exponential-
                      atmosphere drag per update (exactly pf_rk4_d), plus
                      discrete white-noise acceleration: per axis one N(0,1)
                      draw n, position += qp n, velocity += qv n, i.e.
                      Q_axis = sig_acc^2 [[dt^4/4, dt^3/2], [dt^3/2, dt^2]]
                      (rank 3: rvs() is overridden, scipy cannot sample it).
  StackedRadars       Stone Soup's CombinedReversibleGaussianMeasurementModel
                      of one CartesianToElevationBearingRange per radar
                      (translation_offset = radar position). One 3R-dim
                      detection per update, so the PF weight is the product
                      of the R radar likelihoods, as in pf_track. logpdf is
                      the sum of the per-radar logpdfs (block-diagonal
                      covariance: identical value, and it keeps Stone Soup's
                      vectorised float path with its angle wrapping instead
                      of an object-dtype subtraction).
  Angle conventions   Stone Soup: bearing = atan2(dy, dx) (from +x, CCW),
                      elevation = asin(dz / range); pf_track: az = atan2(dy,
                      dx), el = atan2(dz, hypot(dx, dy)). Identical; checked
                      at start-up on the dumped truth (residuals of the
                      dumped measurements must look like the radar noise).

Accuracy columns match pf_track: rmse_pos_m = sqrt(mean_t |est_t - truth_t|^2)
over all updates, final_pos_err_m at the last update, impact from an ensemble
of M states drawn from the final estimate (PF: particles by weight; EKF/UKF:
samples of N(mean, P)) integrated to the ground with the same RK4 (DT_IMPACT)
as pf_track. Timing: wall time of predict + update per update (the same
stages as pf_track's t_predict + t_weight + t_resample), no impact ensemble.

usage:
  python3 scripts/ss_compare.py --world results/ss_world_<job> --seeds "1 2 3" \
      --filters "ekf ukf pf_rough" --particles "1000 10000 100000" --out ss.csv
  python3 scripts/ss_compare.py --world DIR --check-only     # conventions only
"""
import argparse
import csv
import math
import os
import platform
import sys
import time
from datetime import datetime, timedelta

import numpy as np

try:
    import stonesoup
    from stonesoup.base import Property
    from stonesoup.models.base import TimeVariantModel
    from stonesoup.models.transition.nonlinear import GaussianTransitionModel
    from stonesoup.models.measurement.nonlinear import (
        CartesianToElevationBearingRange, CombinedReversibleGaussianMeasurementModel)
    from stonesoup.predictor.particle import ParticlePredictor
    from stonesoup.updater.particle import ParticleUpdater
    from stonesoup.predictor.kalman import ExtendedKalmanPredictor, UnscentedKalmanPredictor
    from stonesoup.updater.kalman import ExtendedKalmanUpdater, UnscentedKalmanUpdater
    from stonesoup.resampler.particle import ESSResampler, SystematicResampler
    from stonesoup.regulariser.base import Regulariser
    from stonesoup.regulariser.particle import MCMCRegulariser
    from stonesoup.types.array import StateVector, StateVectors, CovarianceMatrix
    from stonesoup.types.angle import Bearing, Elevation
    from stonesoup.types.detection import Detection
    from stonesoup.types.hypothesis import SingleHypothesis
    from stonesoup.types.state import GaussianState, ParticleState
except ImportError as e:            # the job records this and carries on
    print(f"ss_compare: cannot import Stone Soup: {e}", file=sys.stderr)
    sys.exit(3)

EPOCH = datetime(2026, 1, 1)


# --------------------------------------------------------------------------
# World (pf_dump CSVs)
# --------------------------------------------------------------------------
class World:
    def __init__(self, prefix):
        self.prefix = prefix
        with open(prefix + "_params.csv") as f:
            self.p = {r["name"]: float(r["value"]) for r in csv.DictReader(f)}
        tr = np.loadtxt(prefix + "_truth.csv", delimiter=",", skiprows=1)
        self.truth = tr[:, 2:8]                       # (steps+1) x 6
        rd = np.loadtxt(prefix + "_radars.csv", delimiter=",", skiprows=1, ndmin=2)
        self.radar = rd[:, 1:4]
        self.sig = rd[:, 4:7]                         # range, az, el
        ms = np.loadtxt(prefix + "_meas.csv", delimiter=",", skiprows=1, ndmin=2)
        self.steps = int(self.p["steps"])
        self.R = int(self.p["radars"])
        assert ms.shape[0] == self.steps * self.R
        self.meas = ms[:, 3:6].reshape(self.steps, self.R, 3)   # r, az, el
        self.dt = self.p["dt"]
        self.prior = np.array([self.p["prior_" + k] for k in ("x", "y", "z", "vx", "vy", "vz")])
        self.prior_sd = np.array([self.p["prior_sd_" + k] for k in ("x", "y", "z", "vx", "vy", "vz")])
        self.true_impact = np.array([self.p["true_impact_x"], self.p["true_impact_y"]])


# --------------------------------------------------------------------------
# Physics: vectorised copy of pf_physics.inc (state rows x y z vx vy vz)
# --------------------------------------------------------------------------
class Physics:
    def __init__(self, p):
        self.g0, self.rho0, self.hs, self.beta = p["g0"], p["rho0"], p["h_scale"], p["beta"]

    def deriv(self, s):
        vx, vy, vz = s[3], s[4], s[5]
        z = np.maximum(s[2], 0.0)
        rho = self.rho0 * np.exp(-z / self.hs)
        v = np.sqrt(vx * vx + vy * vy + vz * vz)
        k = -0.5 * rho * v / self.beta
        return np.stack([vx, vy, vz, k * vx, k * vy, k * vz - self.g0])

    def rk4(self, s, h):
        k1 = self.deriv(s)
        k2 = self.deriv(s + 0.5 * h * k1)
        k3 = self.deriv(s + 0.5 * h * k2)
        k4 = self.deriv(s + h * k3)
        return s + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    def to_ground(self, s, h):
        """s: 6 x M float array. Returns (ix, iy, hit mask), like pf_propagate_to_ground."""
        s = np.array(s, dtype=float, copy=True)
        M = s.shape[1]
        ix, iy = np.full(M, np.nan), np.full(M, np.nan)
        alive = np.arange(M)
        for _ in range(200000):
            if alive.size == 0:
                break
            prev = s[:, alive]
            nxt = self.rk4(prev, h)
            down = nxt[2] <= 0.0
            if down.any():
                f = prev[2, down] / (prev[2, down] - nxt[2, down])
                idx = alive[down]
                ix[idx] = prev[0, down] + f * (nxt[0, down] - prev[0, down])
                iy[idx] = prev[1, down] + f * (nxt[1, down] - prev[1, down])
            s[:, alive] = nxt
            alive = alive[~down]
        return ix, iy, ~np.isnan(ix)


# --------------------------------------------------------------------------
# Stone Soup models
# --------------------------------------------------------------------------
class BallisticDragRK4(GaussianTransitionModel, TimeVariantModel):
    """Gravity + exponential-atmosphere drag, RK4 with step <= dt_max, plus
    discrete white-noise acceleration (one N(0,1) per axis drives position
    and velocity), exactly as pf_predict_particle."""
    g0: float = Property(default=9.80665)
    rho0: float = Property(default=1.225)
    h_scale: float = Property(default=7200.0)
    beta: float = Property(default=5000.0)
    sig_acc: float = Property(default=3.0, doc="m/s^2, process noise")
    dt_max: float = Property(default=0.1, doc="largest RK4 step (pf_track: one step of DT)")
    seed: int = Property(default=0, doc="seed of this model's noise generator")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._phys = Physics({"g0": self.g0, "rho0": self.rho0, "h_scale": self.h_scale,
                              "beta": self.beta})
        self._rng = np.random.default_rng(self.seed)

    @property
    def ndim_state(self):
        return 6

    def function(self, state, noise=False, **kwargs):
        dt = kwargs["time_interval"].total_seconds()
        sv = np.asarray(state.state_vector, dtype=float)
        if dt != 0.0:
            n = max(1, int(math.ceil(abs(dt) / self.dt_max - 1e-9)))
            for _ in range(n):
                sv = self._phys.rk4(sv, dt / n)
        if isinstance(noise, bool) or noise is None:
            noise = self.rvs(num_samples=sv.shape[1], **kwargs) if noise else 0
        return StateVectors(sv + noise) if sv.shape[1] > 1 else StateVector(sv + noise)

    def _gain(self, dt):
        qp, qv = 0.5 * self.sig_acc * dt * dt, self.sig_acc * dt
        G = np.zeros((6, 3))
        G[0:3, :] = qp * np.eye(3)
        G[3:6, :] = qv * np.eye(3)
        return G

    def covar(self, time_interval, **kwargs):
        G = self._gain(time_interval.total_seconds())
        return CovarianceMatrix(G @ G.T)

    def rvs(self, num_samples=1, time_interval=None, **kwargs):
        G = self._gain(time_interval.total_seconds())
        n = G @ self._rng.standard_normal((3, num_samples))
        return StateVectors(n) if num_samples > 1 else StateVector(n)

    def pdf(self, state1, state2, **kwargs):     # not used by these filters
        raise NotImplementedError("rank-deficient process noise has no density")


class StackedRadars(CombinedReversibleGaussianMeasurementModel):
    """All radars of one update as one detection (block-diagonal noise)."""

    def logpdf(self, state1, state2, **kwargs):
        sv1, out, i = state1.state_vector, 0.0, 0
        for m in self.model_list:
            part = Detection(sv1[i:i + m.ndim_meas, :], measurement_model=m)
            out = out + m.logpdf(part, state2, **kwargs)
            i += m.ndim_meas
        return out

    def pdf(self, state1, state2, **kwargs):
        return np.exp(self.logpdf(state1, state2, **kwargs))


class RougheningRegulariser(Regulariser):
    """pf_track's regularisation: after a resample, add N(0, sd_c^2) to every
    component c, sd_c = h_opt * (population sd of component c over the cloud),
    h_opt = (4 / (N (d + 2)))^(1 / (d + 4)), d = 6."""
    seed: int = Property(default=0)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rng = np.random.default_rng(self.seed)

    def regularise(self, prior, posterior, **kwargs):
        sv = np.asarray(posterior.state_vector, dtype=float)
        d, n = sv.shape
        h_opt = (4.0 / (n * (d + 2.0))) ** (1.0 / (d + 4.0))
        sd = h_opt * sv.std(axis=1)
        out = ParticleState.from_state(posterior, state_vector=StateVectors(
            sv + sd[:, None] * self._rng.standard_normal((d, n))))
        return out


class CountingESSResampler(ESSResampler):
    """ESSResampler that counts how often it actually resampled."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.count = 0

    def resample(self, particles, nparts=None):
        out = super().resample(particles, nparts)
        if out is not particles:
            self.count += 1
        return out


# --------------------------------------------------------------------------
# Setup helpers
# --------------------------------------------------------------------------
def make_models(W, seed):
    tm = BallisticDragRK4(g0=W.p["g0"], rho0=W.p["rho0"], h_scale=W.p["h_scale"],
                          beta=W.p["beta"], sig_acc=W.p["sig_acc"], dt_max=W.dt, seed=seed)
    radars = []
    for k in range(W.R):
        sr, sa, se = W.sig[k]
        radars.append(CartesianToElevationBearingRange(
            ndim_state=6, mapping=(0, 1, 2),
            noise_covar=CovarianceMatrix(np.diag([se ** 2, sa ** 2, sr ** 2])),
            translation_offset=StateVector(W.radar[k].reshape(3, 1))))
    mm = StackedRadars(model_list=radars)
    return tm, mm


def detections(W, mm):
    out = []
    for t in range(1, W.steps + 1):
        v = []
        for k in range(W.R):
            r, az, el = W.meas[t - 1, k]
            v += [Elevation(el), Bearing(az), r]          # Stone Soup order: el, az, range
        out.append(Detection(StateVector(v), timestamp=EPOCH + timedelta(seconds=t * W.dt),
                             measurement_model=mm))
    return out


def convention_check(W, mm, verbose=True):
    """Dumped measurements minus Stone Soup's model on the dumped truth must
    be zero-mean noise with the radar sd (an angle convention mismatch gives
    offsets of radians; a frame/offset error gives offsets of km)."""
    tr = StateVectors(W.truth[1:].T)
    pred = np.asarray(mm.function(GaussianState(tr, np.eye(6))), dtype=float)   # 3R x steps
    z = np.array([[W.meas[t, k, j] for k in range(W.R) for j in (2, 1, 0)]
                  for t in range(W.steps)]).T                                  # el, az, r
    res = z - pred
    for k in range(W.R):
        res[3 * k + 1] = (res[3 * k + 1] + np.pi) % (2 * np.pi) - np.pi
    sig = np.array([[W.sig[k, 2], W.sig[k, 1], W.sig[k, 0]] for k in range(W.R)]).ravel()
    zres = res / sig[:, None]
    ok = bool(np.all(np.abs(zres.mean(axis=1)) < 5 / math.sqrt(W.steps)) and
              np.all(np.abs(zres.std(axis=1) - 1) < 0.25) and np.all(np.abs(zres) < 6))
    # pf_track's own expressions (pf_measure_d) on the truth, for the record
    d = W.truth[1:, None, 0:3] - W.radar[None, :, :]
    h = np.hypot(d[..., 0], d[..., 1])
    own = np.stack([np.arctan2(d[..., 2], h), np.arctan2(d[..., 1], d[..., 0]),
                    np.sqrt(h * h + d[..., 2] ** 2)], axis=-1).reshape(W.steps, -1).T
    model_diff = np.abs(own - pred).max(axis=1)
    if verbose:
        print(f"[convention check] {W.prefix}: residual / sd per row (el, az, r per radar)")
        print("   mean " + " ".join(f"{x:+.2f}" for x in zres.mean(axis=1)))
        print("   sd   " + " ".join(f"{x:.2f}" for x in zres.std(axis=1)))
        print(f"   max |Stone Soup h - pf_measure h| on the truth: angles "
              f"{model_diff.reshape(W.R, 3)[:, :2].max():.2e} rad, range "
              f"{model_diff.reshape(W.R, 3)[:, 2].max():.2e} m")
        print(f"   -> {'OK' if ok else 'MISMATCH'}")
    return ok


def physics_check(W, verbose=True):
    phys = Physics(W.p)
    ix, iy, hit = phys.to_ground(W.truth[-1].reshape(6, 1), W.p["dt_impact"])
    err = math.hypot(ix[0] - W.true_impact[0], iy[0] - W.true_impact[1])
    s = W.truth[0].reshape(6, 1).copy()
    for _ in range(W.steps):
        for _ in range(int(W.p["truth_substeps"])):
            s = phys.rk4(s, W.dt / W.p["truth_substeps"])
    terr = np.abs(s[:, 0] - W.truth[-1]).max()
    ok = bool(hit[0]) and err < 1e-3 and terr < 1e-6
    if verbose:
        print(f"[physics check] numpy RK4 vs C: truth after {W.steps} updates max diff "
              f"{terr:.2e}, impact point diff {err:.2e} m -> {'OK' if ok else 'MISMATCH'}")
    return ok


# --------------------------------------------------------------------------
# One filter run
# --------------------------------------------------------------------------
def weighted_pos_cov(sv, w):
    m = (sv[0:3] * w).sum(axis=1)
    d = sv[0:3] - m[:, None]
    return (d * w) @ d.T


def run_filter(W, kind, N, rng_seed, ensemble, prior_scale=1.0):
    np.random.seed(rng_seed)                   # Stone Soup's resamplers use np.random
    rng = np.random.default_rng(rng_seed + 1000003)
    tm, mm = make_models(W, rng_seed)
    dets = detections(W, mm)
    truth0 = W.truth[0]
    prior_mean = truth0 + prior_scale * (W.prior - truth0)
    prior_sd = prior_scale * W.prior_sd
    t0 = EPOCH
    res_count = None

    if kind.startswith("pf"):
        reg = kind.split("_", 1)[1] if "_" in kind else "rough"
        resampler = CountingESSResampler(threshold=N / 2, resampler=SystematicResampler())
        regulariser = {"rough": RougheningRegulariser(seed=rng_seed + 7),
                       "mcmc": MCMCRegulariser(transition_model=tm),
                       "none": None}[reg]
        predictor = ParticlePredictor(transition_model=tm)
        updater = ParticleUpdater(measurement_model=mm, resampler=resampler,
                                  regulariser=regulariser)
        sv = prior_mean[:, None] + prior_sd[:, None] * rng.standard_normal((6, N))
        state = ParticleState(StateVectors(sv), log_weight=np.full(N, -math.log(N)),
                              timestamp=t0)
        res_count = resampler
    elif kind in ("ekf", "ukf"):
        if kind == "ekf":
            predictor, updater = ExtendedKalmanPredictor(tm), ExtendedKalmanUpdater(mm)
        else:
            predictor, updater = UnscentedKalmanPredictor(tm), UnscentedKalmanUpdater(mm)
        state = GaussianState(StateVector(prior_mean), CovarianceMatrix(np.diag(prior_sd ** 2)),
                              timestamp=t0)
        N = 0
    else:
        raise ValueError(kind)

    tp = np.zeros(W.steps)
    tu = np.zeros(W.steps)
    se_sum, final_err, status = 0.0, float("nan"), "ok"
    for t, det in enumerate(dets, start=1):
        c0 = time.perf_counter()
        try:
            with np.errstate(all="ignore"):
                pred = predictor.predict(state, timestamp=det.timestamp)
                c1 = time.perf_counter()
                state = updater.update(SingleHypothesis(pred, det))
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as e:
            # e.g. MCMCRegulariser on a collapsed cloud (singular covariance)
            status = f"error@{t}:{type(e).__name__}"
            break
        c2 = time.perf_counter()
        tp[t - 1], tu[t - 1] = c1 - c0, c2 - c1
        est = np.asarray(state.mean if kind.startswith("pf") else state.state_vector,
                         dtype=float).ravel()[0:3]
        if not np.all(np.isfinite(est)):
            status = f"collapsed@{t}"
            break
        e2 = float(((est - W.truth[t, 0:3]) ** 2).sum())
        se_sum += e2
        if t == W.steps:
            final_err = math.sqrt(e2)
    nt = t if status == "ok" else t - 1             # completed updates
    tp, tu = tp[:max(nt, 1)], tu[:max(nt, 1)]
    upd_ms = 1e3 * (tp + tu)

    row = dict(impl="stonesoup", filter=kind, particles=N, seed=int(W.p["seed"]),
               steps=W.steps, radars=W.R, prior_scale=prior_scale, rng_seed=rng_seed,
               n_resample=res_count.count if res_count else "",
               status=status, t_predict_s=tp.sum(), t_update_s=tu.sum(),
               t_filter_s=(tp + tu).sum(), update_mean_ms=upd_ms.mean(),
               update_p50_ms=float(np.percentile(upd_ms, 50)),
               update_p99_ms=float(np.percentile(upd_ms, 99)), update_max_ms=upd_ms.max())
    if status != "ok":
        row.update(rmse_pos_m=float("nan"), final_pos_err_m=float("nan"),
                   impact_err_m=float("nan"), impact_spread_m=float("nan"),
                   impact_x=float("nan"), impact_y=float("nan"), final_pos_sd_m=float("nan"))
        return row

    # final claimed position uncertainty + impact ensemble
    if kind.startswith("pf"):
        sv = np.asarray(state.state_vector, dtype=float)
        w = np.exp(np.asarray(state.log_weight, dtype=float))
        w /= w.sum()
        pos_sd = math.sqrt(np.trace(weighted_pos_cov(sv, w)))
        idx = rng.choice(sv.shape[1], size=ensemble, p=w)
        ens = sv[:, idx]
    else:
        m = np.asarray(state.state_vector, dtype=float).ravel()
        P = np.asarray(state.covar, dtype=float)
        pos_sd = math.sqrt(np.trace(P[0:3, 0:3]))
        ens = rng.multivariate_normal(m, P, size=ensemble, method="eigh").T
    ix, iy, hit = Physics(W.p).to_ground(ens, W.p["dt_impact"])
    if hit.any():
        mx, my = ix[hit].mean(), iy[hit].mean()
        spread = math.sqrt(ix[hit].var() + iy[hit].var())
    else:
        mx = my = spread = float("nan")
    row.update(rmse_pos_m=math.sqrt(se_sum / W.steps), final_pos_err_m=final_err,
               impact_err_m=math.hypot(mx - W.true_impact[0], my - W.true_impact[1]),
               impact_spread_m=spread, impact_x=mx, impact_y=my, final_pos_sd_m=pos_sd)
    return row


COLS = ["label", "impl", "filter", "particles", "seed", "steps", "radars", "prior_scale",
        "rng_seed", "repeat", "n_resample", "status", "rmse_pos_m", "final_pos_err_m",
        "impact_err_m", "impact_spread_m", "impact_x", "impact_y", "final_pos_sd_m",
        "t_filter_s", "t_predict_s", "t_update_s", "update_mean_ms", "update_p50_ms",
        "update_p99_ms", "update_max_ms", "host", "python", "stonesoup", "numpy",
        "blas_threads"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--world", required=True, help="directory with seed<S>_*.csv from pf_dump")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--filters", default="ekf ukf pf_rough")
    ap.add_argument("--particles", default="1000 10000")
    ap.add_argument("--ensemble", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--prior-scale", default="1",
                    help="stress test: scale prior offset and sd by these factors")
    ap.add_argument("--max-particles-mcmc", type=int, default=100000,
                    help="skip pf_mcmc above this N (it is ~3x the cost of pf_rough)")
    ap.add_argument("--label", default="ss")
    ap.add_argument("--out", default="-")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()

    seeds = a.seeds.split()
    worlds = {s: World(os.path.join(a.world, f"seed{s}")) for s in seeds}
    ok = True
    for s, W in worlds.items():
        _, mm = make_models(W, 0)
        ok &= convention_check(W, mm)
        ok &= physics_check(W)
    if not ok:
        print("CONVENTION/PHYSICS CHECK FAILED", file=sys.stderr)
        sys.exit(1)
    if a.check_only:
        print("CHECKS: PASS")
        return

    meta = dict(host=platform.node().split(".")[0], python=platform.python_version(),
                stonesoup=stonesoup.__version__, numpy=np.__version__,
                blas_threads=os.environ.get("OPENBLAS_NUM_THREADS",
                                            os.environ.get("OMP_NUM_THREADS", "unset")))
    f = sys.stdout if a.out == "-" else open(a.out, "a", newline="")
    wr = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
    if f is sys.stdout or f.tell() == 0:
        wr.writeheader()
    for rep in range(a.repeats):
        for scale in [float(x) for x in a.prior_scale.split()]:
            for s, W in worlds.items():
                for kind in a.filters.split():
                    sizes = [int(float(n)) for n in a.particles.split()] if kind.startswith("pf") else [0]
                    for N in sizes:
                        if kind == "pf_mcmc" and N > a.max_particles_mcmc:
                            continue
                        c0 = time.perf_counter()
                        row = run_filter(W, kind, N, rng_seed=1000 * int(s) + rep,
                                         ensemble=a.ensemble, prior_scale=scale)
                        row.update(meta, label=a.label, repeat=rep)
                        wr.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v)
                                     for k, v in row.items()})
                        f.flush()
                        print(f"[ss] seed={s} {kind:8s} N={N:<8d} scale={scale:g} "
                              f"rep={rep} {row['status']}: RMSE {row['rmse_pos_m']:.1f} m, "
                              f"final {row['final_pos_err_m']:.1f} m, impact err "
                              f"{row['impact_err_m']:.0f} m (spread {row['impact_spread_m']:.0f}), "
                              f"{row['update_mean_ms']:.2f} ms/update "
                              f"[{time.perf_counter() - c0:.1f} s]", file=sys.stderr, flush=True)
    if f is not sys.stdout:
        f.close()


if __name__ == "__main__":
    main()
