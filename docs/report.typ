// Final report, HPC group project. Build from the repository root:
//     typst compile --root . docs/report.typ docs/Group03_Part2_Final_Report.pdf
#set document(title: "Real-time multi-radar tracking and impact prediction")
#set page(paper: "a4", margin: (x: 1.9cm, y: 1.8cm), numbering: "1")
#set text(size: 10pt, lang: "en")
#set par(justify: true, leading: 0.58em, spacing: 0.75em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.05em, below: 0.6em, text(size: 12.5pt, it))
#show heading.where(level: 2): it => block(above: 0.85em, below: 0.5em, text(size: 10.5pt, it))
#show figure.caption: set text(size: 8.6pt)
#show table: set text(size: 8.4pt)
#set table(stroke: 0.4pt + luma(170), inset: (x: 4pt, y: 2.6pt))
#show raw: set text(size: 8.8pt)

#let fig(path, cap, w: 100%) = figure(image("../results/" + path, width: w), caption: cap)
#let two(a, b, cap) = figure(
  grid(columns: 2, gutter: 6pt, image("../results/" + a, width: 100%), image("../results/" + b, width: 100%)),
  caption: cap)

#align(center)[
  #text(size: 16pt, weight: "bold")[Real-time multi-radar tracking and impact prediction] \
  #v(0.2em)
  #text(size: 11pt)[A particle filter on CPUs, MPI and GPUs under a 100 ms deadline] \
  #v(0.35em)
  William Kaspersen · Georgy Lifshitz · Xander Chen · Elshan Ragimov \
  #text(size: 9pt)[Group 03 · HPC Group Project, Part 2 · repository: `github.com/kaspersen-will/hpc_missile_track_and_intercept` (tag `submission`)]
]

= Problem and motivation

A ballistic object re-entering the atmosphere is observed by several ground radars, each reporting range, azimuth and elevation with noise at 10 Hz. From these measurements we want (i) the current position and velocity of the object and (ii) a prediction of where it will hit the ground, with an uncertainty footprint. Because the dynamics (gravity plus drag in an exponential atmosphere) and the radar geometry are non-linear, we use a *particle filter*: the state distribution is represented by $N$ weighted samples ("particles"), and the impact point is predicted by flying a Monte Carlo ensemble of particles to the ground.

The problem is computationally interesting for three reasons. First, accuracy improves with $N$ (position error falls from 44 m at $10^4$ particles to 37 m at $10^7$), so there is always a reason to use more particles. Second, the filter is a *real-time* workload: every update must finish within the 100 ms between radar frames, so we measure not only total time but the fraction of updates that meet the deadline. Third, the three stages of each update have different characters: *predict* and *weight* are embarrassingly parallel, while *resampling* needs a prefix sum over all particles and, when particles are distributed, global communication. This mix makes it a good test case for comparing OpenMP, MPI and GPU programming.

The original proposal also included an interceptor-guidance stage. It was not built; Section 9 explains why and what replaced it.

= Application architecture

Each run simulates a fixed number of updates (200, i.e. 20 s of flight) and, at every update $t$:

+ *Predict:* every particle is advanced one 0.1 s step with a 4th-order Runge–Kutta integrator (gravity + drag) and process noise.
+ *Weight:* every particle's log-likelihood of all $R$ radar measurements is added to its log-weight; weights are normalised with a log-sum-exp, and the effective sample size $"ESS" = 1 / sum w_i^2$ is computed.
+ *Resample* (only when $"ESS" < N/2$): systematic resampling draws a new population from the cumulative distribution (CDF) of the weights, followed by "roughening" (small jitter scaled by the spread of the cloud) to avoid sample impoverishment.
+ *Impact ensemble* (every 10 updates): $M = 2000$ particles are integrated with RK4 to the ground; the mean and covariance of the impact points give the predicted footprint.

Two design decisions make all later comparisons possible. All random numbers come from a *counter-based* generator (a hash of seed, step, particle index and component), so a particle receives the same random numbers regardless of how many threads, ranks or GPU threads process it. Consequently the 1-rank MPI build, the OpenMP build and the CPU reference of the GPU code reproduce each other *bit for bit*, and different parallel configurations differ only through floating-point summation order. Second, every stage has its own timer and every run writes one CSV row with stage times, communication times, the worst update time, the share of updates within 100 ms, and the accuracy (position RMSE, impact error), so performance and correctness are always measured together.

= HPC implementation

*OpenMP (`src/pf_track.c`).* Predict, weight, the ESS reduction and the impact ensemble are `parallel for` loops over particles. Resampling was originally serial (CDF and walk) and was parallelised as the main optimisation (Section 7).

*MPI + OpenMP (`src/pf_track_mpi.c`).* The particles of one target are block-distributed over ranks, each rank running OpenMP threads on its block. The weight stage needs global reductions (max log-weight, weight sum, ESS, weighted mean), done with `MPI_Allreduce`. Resampling uses a distributed prefix sum: each rank computes its local CDF, `MPI_Exscan` gives its offset, every rank then knows which output indices it must produce, and the selected particles are moved to their new owners with one `MPI_Alltoallv`, so the load stays balanced. An `--comm overlap` mode fuses the three weight-stage reductions into one `MPI_Allgather` of per-rank log-sum-exp summaries and overlaps a non-blocking `MPI_Ialltoallv` with the computation of the roughening moments.

*CUDA (`src/pf_track_cuda.cu`).* One thread per particle for predict and weight; block-level reductions followed by a small final kernel; CUB `DeviceScan` for the CDF and a binary search per output particle for resampling. All particle data stay *resident* on the GPU; only about 50 bytes of reduction results per update return to the host. A `--transfer step` mode copies the particle arrays to the host and back every update, to measure what data movement would cost. FP32 and FP64 builds are compared.

*OpenACC (`src/pf_backend_acc.h`)*, the additional technology: the same stages as directive-annotated loops (`parallel loop gang vector` with reductions, explicit `present` data regions) and a three-level scan for resampling.

The GPU back ends share the model code (`src/pf_model.h`, `pf_physics.inc`) with a CPU (OpenMP) back end through one driver (`src/pf_driver.h`), which also contains a *self-test* that runs the CPU and GPU back ends in lock-step on identical inputs and compares every stage.

*Slurm.* All measurements ran as batch jobs (`slurm/*.sh`). Every job builds its binaries on the compute node into a per-job directory, runs a correctness check *before* any timing and stops if it fails, measures the actual core binding of every configuration, and writes a reproducibility record (commit, modules, compiler flags, nodes, environment) at the top of its log. MPI processes are launched with `srun`.

= Experimental methodology

#figure(
  table(columns: 4, align: left,
    table.header([*node*], [*CPU*], [*GPU*], [*used for*]),
    [julia], [2 × AMD EPYC 9745 (2 × 128 cores, 2 NUMA domains)], [RTX PRO 6000 Blackwell (sm_120)], [CPU and GPU jobs],
    [fortran], [2 × AMD EPYC 9755], [–], [2nd node of MPI jobs],
    [haskell], [2 × AMD EPYC 9755], [RTX 6000 Ada (sm_89)], [GPU jobs],
  ),
  caption: [Cluster nodes used. Toolchain: GCC 12.3.0, Open MPI 4.1.5, NVHPC 25.7 (nvcc 12.9, nvc 25.7), Nsight Systems 2025.3 (`env/README.md`).],
) <hw>

The QOS allows 32 physical cores per user (all jobs use `--hint=nomultithread`), so CPU scaling goes from 1 to 32 cores on one node and to 2 × 16 cores on two nodes. Unless stated otherwise a run is 200 updates, ensemble $M = 2000$, 3 radars, seed 12345, and each configuration is repeated three times (we report the median; the run-to-run spread was below 2% for most configurations and at most 19%). Speedup is relative to one core of the same build; parallel efficiency is speedup divided by cores. Problem sizes are $N = 10^4$ to $10^7$ particles; $10^6$ is our reference size. Accuracy was measured over 10 seeds (job 44724): with 3 radars the position RMSE is 41 ± 6 m at $N = 10^5$ and 39 ± 7 m at $10^6$; 6 and 12 radars reduce it to 29 ± 2 m and 22 ± 5 m. Every performance table also reports RMSE, which confirmed that no optimisation changed the filter's answers.

= Results

== OpenMP baseline and the hybrid MPI + OpenMP version

The serial baseline (1 thread, job 34211) needs 6.9 s for 200 updates at $N = 10^5$ (the worst update takes 136 ms, so only 90% of updates meet the deadline) and 51.1 s at $10^6$ (no update meets it). With the original serial resampling, 32 OpenMP threads reached 20.0× at $10^5$ and 19.5× at $10^6$ (efficiency 61–63%). After the optimisation of Section 7 the OpenMP version reaches 28.4× at $10^6$ and all updates meet the deadline from 8 cores upwards.

#fig("hybrid_43647_43648_43649_strong.png", [Strong scaling of the hybrid code (jobs 43647–43649): pure OpenMP (1 rank × $c$ threads), pure MPI ($c$ ranks × 1 thread), the best hybrid layout, and 2 nodes × $c/2$ cores.], w: 66%) <strong>

@strong shows the MPI + OpenMP version. On one node, all three ways of using 32 cores perform almost identically at $N = 10^6$: 28.2× (1 × 32), 28.0× (32 × 1) and 28.4× (8 ranks × 4 threads, the best layout), i.e. 88–89% efficiency. At fixed 32 cores every rank × thread layout is within 3% of the OpenMP-only binary, and the MPI communication share stays at 0–5% at $10^6$. Across two nodes efficiency drops to 81% at 32 cores (25.8×) and communication reaches 18% of the run time. The per-rank timers show that this is mostly *waiting*: the rank that waits least spends 0.02 s in MPI calls, the one that waits most 0.33 s, because the two nodes run at different speeds (one core of the first node of the 2-node job needs 46.4 s for the reference run, one core of julia 50.9 s) and the collectives synchronise every update. At $N = 10^7$, 32 cores (one or two nodes) keep 82% of the updates within 100 ms; that is the CPU limit of the real-time requirement.

== GPU (CUDA)

#fig("gpu_44726_44727_time.png", [CUDA vs 32 CPU cores (jobs 44726, 44727, 43620). Left: time for 200 updates; right: speedup. "Resident": particles stay on the GPU; "copy every update": particle arrays go to the host and back each update.]) <gpu>

With data resident on the device, the GPU is 4.6× (RTX 6000 Ada) and 4.4× (Blackwell) faster than 32 CPU cores at $N = 10^6$ in FP64, rising to 5.3× and 6.0× at $10^7$ (@gpu). In FP32 the speedups are 48× at $10^6$ and up to 60× at $10^7$, and FP32 gives the same accuracy (RMSE 37.36 m in both precisions at $10^7$). At small $N$ the GPU is limited by fixed per-update costs (kernel launches, the impact ensemble, reductions): the Blackwell card in FP64 only beats the CPU above $N ≈ 3.4 × 10^4$. Every GPU configuration keeps 100% of the updates within the deadline even at $10^7$ (worst update 27 ms FP64), where 32 CPU cores manage 82%. The FP64/FP32 time ratio of 5–13× reflects the reduced double-precision throughput of these workstation GPUs, which matters for the scale-up plan.

= Bottleneck analysis

*Mostly compute-bound, with memory bandwidth appearing at full core count.* gprof (job 43650, $N = 10^6$, serial) attributes 23% of the time to `atan2` (azimuth/elevation in the weight stage), 20% to `cos` (Box–Muller random normals), 7% to `log` and 6% to `exp`: more than half of the run is inside libm transcendental functions; most of the remaining 38% is the stage loops themselves (inlined into `main`). To test whether memory limits the parallel code, we built a byte model of each stage (96–344 bytes per particle and event) and compared the achieved bandwidth with STREAM Triad measured on the same cores (jobs 43651/43652). On 1–2 threads every stage reaches only 2–7% of STREAM: clearly compute-bound. On 32 threads the picture changes: *predict* stays compute-bound (20–24% of STREAM), but *weight* and *resample* reach 43–60% of the 89–117 GB/s available. This is why parallel efficiency falls from about 97% at 16 cores to 88% at 32, and why NUMA placement matters: spreading 32 threads over both sockets (both memory controllers) was 7% faster than packing them into one NUMA domain (1.74 s vs 1.87 s at $10^6$), and 8% faster at 16 threads.

*Amdahl's law in resampling.* With serial resampling, the resampling share of run time grew from 15% (1 thread) to 41% (32 threads) at $10^6$, because it did not shrink while the other stages did. An Amdahl fit $T(p) = s + r/p$ of the resampling stage gives a serial part $s = 0.70$ s — this was the limiting factor of the OpenMP baseline and the target of our optimisation.

*Communication between nodes is dominated by synchronisation.* As shown above, the 18% MPI share on two nodes is mostly ranks waiting for the slower node in the collectives, not data transfer — load imbalance caused by heterogeneous nodes rather than bandwidth.

*On the GPU, data movement would dominate if particles were not resident.* Copying the particle arrays every update takes 71% (Ada) and 52% (Blackwell) of the run time at $10^6$ and reduces the speedup from 4.6× to 1.35× (@gpu). With resident data, explicit transfers are 0.04% of the time (stage timers, cross-checked with Nsight Systems); the remaining time is in the predict and weight kernels.

= Optimization

#fig("opt_resample_37988_speedup.png", [Before/after the parallel prefix-sum resampling (job 37988).], w: 80%) <opt>

*1. Parallel resampling (main optimisation).* We replaced the serial CDF and walk by a two-pass blocked prefix sum (per-thread block sums, scan of the block totals, offsets) and split the systematic-resampling walk by *output* index: each thread finds its first source particle with one binary search and then walks forward exactly like the serial loop, so both versions pick the same particles. At 32 threads the whole application became 1.34× (at $10^5$) and 1.35× (at $10^6$) faster, the resampling stage 3.0× faster (0.94 s → 0.31 s at $10^6$), and the serial part of the Amdahl fit fell from 0.70 s to 0.09 s (@opt). At $N = 10^7$ the worst update halved (320 → 159 ms). Accuracy was unchanged.

*2. Removing a communication bottleneck in MPI.* The first hybrid run (job 43609) showed the 1 rank × 32 threads layout at 0.62× of the OpenMP binary, with 0.97 s in the resampling exchange although no data needed to move. The cause was `MPI_Alltoallv` copying the rank's own block through the MPI library. We copy the local block directly with a threaded `memcpy` and give MPI only the remote parts. After the fix (job 43647) every layout is within 3% of the OpenMP binary, 1 × 32 went from 2.87 s to 1.80 s (1.59×), and 8 × 4 from 1.96 s to 1.80 s.

*3. Overlapping communication and computation.* The `--comm overlap` mode (fewer, fused reductions; non-blocking exchange overlapped with computation) was 1.4–3.2% faster than blocking communication on two nodes at $10^6$ and $10^7$, beyond the run-to-run noise in all six comparisons. The gain is small because, as the bottleneck analysis showed, most MPI time is waiting for the slower node, which overlap cannot hide.

*4. GPU data residency and precision.* Keeping particles resident instead of copying every update gives 3.4× at $10^6$ on the Ada GPU (1.20 s → 0.35 s); FP32 gives a further 7–13× at unchanged accuracy.

= Technology exploration

#figure(
  table(columns: (auto, auto, auto, 1fr), align: left,
    table.header([*Technology*], [*Tested*], [*In final app*], [*Main observation*]),
    [Slurm], [Yes], [Yes], [All runs; per-job build, correctness gate and binding check before timing],
    [OpenMP], [Yes], [Yes], [28.4× on 32 cores at $10^6$ after parallel resampling (was 19.5×)],
    [MPI (+ OpenMP)], [Yes], [Yes], [Distributed particles; 88–89% efficiency on 1 node, 81% on 2 nodes],
    [CUDA], [Yes], [Yes], [4.4–6.0× vs 32 cores in FP64, up to 60× in FP32; deadline always met],
    [OpenACC], [Yes], [No], [Port compiles and offloads; GPU self-test fails in the weight stage (negative result)],
    [CUB / Thrust], [Yes], [Yes (CUB)], [CUB scan 1.6× faster than our best hand-written scan at $10^8$],
    [Stone Soup (Python)], [Yes], [No], [Same accuracy as our filter; 42× slower than our 32-thread code at $10^6$],
    [gprof], [Yes], [–], [Over half the time in libm (`atan2`, `cos`, `log`, `exp`)],
    [STREAM + byte model], [Yes], [–], [Predict compute-bound; weight and resample reach 43–60% of STREAM at 32 threads],
    [Nsight Systems, nvidia-smi], [Yes], [–], [Transfers 0.04% when resident, 52–71% when copying],
    [Nsight Compute], [Tried], [–], [Not usable: GPU performance counters are locked on the cluster],
  ),
  caption: [Technology matrix.],
) <matrix>

*OpenACC (additional technology, negative result).* We ported all four stages with OpenACC directives. The compiler report (`-Minfo=accel`) shows that every loop was offloaded with the intended gang/vector parallelism and reductions. However, before any timing, the GPU self-test compares the OpenACC and CPU back ends stage by stage on identical inputs, and on both GPUs (jobs 44728, 44729) the *weight* stage produced non-finite weights at $N = 10^5$ while all other stages (initialisation, predict, resampling, impact) matched to $10^{-10}$. The same source compiled for the host (directives ignored) passes, and the CUDA version of the same stage passes, so the fault is in how this one offloaded kernel executes; with the time available we did not isolate the cause. We therefore report no OpenACC timings. What we did learn: the directive port reused the shared model code almost unchanged, the explicit data regions made data movement easy to reason about, and the self-test prevented us from publishing timings of a kernel that computes wrong results.

*HPC libraries.* For the resampling CDF we benchmarked CUB, Thrust and two hand-written GPU scans (job 45286). CUB's scan was the fastest (1.08 ms vs 1.73 ms for our warp-shuffle scan at $N = 10^8$), so the CUDA tracker uses CUB. We also compared against Stone Soup, an open-source Python tracking library, on exactly the same simulated measurements (job 45285): its particle filter gives the same accuracy as ours (RMSE 36.3 m at $10^6$ in both), but takes 317 ms per update versus 7.5 ms for our code on 32 threads. Interestingly, its extended and unscented Kalman filters reach 34.5 m at about 1 ms per update: for this nearly-Gaussian scenario a Kalman filter is a strong, cheap baseline, and the particle filter's advantage would only appear with stronger non-linearity or multi-modal uncertainty.

*Application extensions.* Four further studies reuse the parallel tracker (details in Appendix A): a *sensor-placement study* run as an MPI task farm (7,692 tracker runs, 99.9% worker utilisation; the best 3-radar layout reduces position RMSE from 40.1 m to 14.6 m), *multiple simultaneous targets* on MPI rank groups (up to 57 targets within the deadline on 32 cores at $10^5$), a *debris break-up footprint* stage on CPU and GPU, and the library comparison above.

= Conclusions

*What worked.* The particle filter parallelises well once resampling is parallel: 28× on 32 cores with OpenMP or MPI, and 4–6× more on a single GPU in FP64 (up to 60× in FP32). The counter-based random numbers and the lock-step self-test were the most valuable design decisions: they let us verify every parallel version against the serial code and catch the OpenACC fault before it produced misleading numbers. Profiling showed that the application is limited mainly by transcendental-function throughput, with memory bandwidth becoming significant for the weight and resampling stages on a full node, and that inter-node MPI cost is mostly synchronisation with a slower node.

*What did not work, and obstacles.* The OpenACC port fails its correctness test (Section 8). Several obstacles came from the environment and are worth recording: the per-user QOS (32 cores, at most 8 queued jobs) forced CPU experiments to run one after another and queue times of days; GPU performance counters are locked, so Nsight Compute could not be used; the NVHPC module silently sets `CC=nvc`, which broke our first GPU jobs; cross-node MPI segfaulted in UCX until the course's workaround (`OMPI_MCA_pml=ob1`, TCP) was applied; and node-local `/var/tmp` broke a multi-node job whose steps ran on another node. Slurm reported several of these jobs as COMPLETED, so we checked every log, not only the job state.

*Scope change.* The proposal planned an interceptor-guidance stage after the tracker. It was not implemented: the AI coding assistant we used during development (Claude) declined to write interceptor-guidance or fire-control code, and we did not pursue that component further. We replaced it by a *debris break-up footprint* stage, which reuses the same tracker output and Monte Carlo propagation and poses the same HPC questions (a parallel workload of members × fragments under the real-time deadline, CPU versus GPU), while modelling only where fragments land, whatever caused the break-up.

*Next steps.* Isolate the OpenACC weight-stage fault; run the GPU tracker on datacenter GPUs with full FP64 throughput; distribute the debris stage with MPI; and scale the task-farm studies as described in the EuroHPC plan.

#pagebreak()

#heading(numbering: none)[EuroHPC scale-up plan]

*Why a larger system.* On the teaching cluster a single target at $10^6$ particles already fits the 100 ms deadline. What does not fit are the *studies built on the tracker*: the sensor-placement study (how many radars, and where, minimise the tracking and impact error) and the capacity question (how many simultaneous targets meet the deadline). Both need very many independent tracker runs. Our placement study evaluated 487 layouts of 3 radars for one trajectory at $10^5$ particles; a meaningful study varies the number of radars (3–8), uses many target trajectories, and needs $10^6$ particles for reliable rankings. The cost model below is based on measured rates.

*Measured basis.* The MPI task farm (job 44747) runs 15,941 tracker runs per hour on 32 cores with 99.9% of worker time inside tracker runs, i.e. 7.2 core-seconds per run at $10^5$ particles and 74.8 core-seconds at $10^6$ (job 45283). Throughput per core was the same from 1 to 32 cores (428–452 runs/h/core) and stayed the same across two nodes (2 × 16 cores: 15,055 runs/h, 470 runs/h/core, job 45343), and a radar-count factor of $1 + 0.062(R - 3)$ comes from job 34211. A Cramér–Rao bound computed in 0.2 ms per layout ranks layouts almost exactly like the full filter (Spearman ρ = 0.993), so most candidates can be screened without running the tracker.

#figure(
  table(columns: (1.5fr, auto, auto, auto, auto), align: (left, right, right, right, right),
    table.header([*experiment*], [*runs*], [*core-hours*], [*node-hours*], [*resources*]),
    [A. Placement screening: $R = 3..8$, 2000 layouts per $R$ (after CRLB pruning), 50 seeds, 20 trajectories, $10^5$ particles], [12,000,000], [29,300], [230], [CPU nodes],
    [B. Placement refinement: top 10% of A at $10^6$ particles], [1,200,000], [30,300], [240], [CPU nodes],
    [C. Multi-target capacity: 1–64 nodes, 2 sizes, 3 repeats], [≈ 400], [–], [150], [CPU nodes],
    [D. GPU tracker + debris at full FP64: 1–4 GPUs, $10^6$–$10^8$ particles, fragment sweeps], [≈ 300], [–], [60], [GPU nodes],
    [E. Porting, validation, profiling (≈ 15%)], [–], [–], [100 / 15], [CPU / GPU],
    table.cell(colspan: 3)[*Total request*], [*≈ 720 CPU + 75 GPU node-h*], [],
  ),
  caption: [Resource estimate (128-core CPU nodes; 4-GPU nodes). Rates from jobs 44744, 44747, 45283, 45343.],
)

*Target system.* A EuroHPC system with both a general-purpose CPU partition and a GPU partition with full double-precision throughput, e.g. MareNostrum 5 (GPP + ACC) or LUMI (LUMI-C + LUMI-G). The task farm needs only CPU cores and a modest interconnect; the GPU tracker needs datacenter GPUs: on our workstation GPUs FP64 was 5–13× slower than FP32, while datacenter GPUs (H100, MI250X) run FP64 at half the FP32 rate or better, which should close most of that gap and let us keep FP64 for the long impact integrations. An appropriate first step is a EuroHPC *Development Access* or *Benchmark Access* call.

*Nodes, memory, duration.* Experiments A and B are embarrassingly parallel: 16 nodes (2,048 cores) finish A in about 14 hours and B in about 15 hours of wall time, each split into jobs of at most 12 hours. Memory is small: a $10^6$-particle filter needs about 150 MB (state, weights, CDF, resampling buffer), so 128 concurrent runs use about 20 GB of a node's memory. The multi-target runs (C) are short (minutes) but use up to 64 nodes at once. Output is CSV, under 10 GB in total.

*Software.* GCC or the vendor compiler with OpenMP, an MPI library (Open MPI or Cray MPICH), CUDA or HIP (LUMI-G would require a HIP port of the CUDA back end, which is mechanical with `hipify`; the OpenACC path would be another option once fixed), Python with numpy/matplotlib for the analysis, and Slurm. No licensed software is needed.

*Expected scaling challenges.* (1) The farm's single master handles one small message per run; at $10^4$ ranks and runs of a few seconds that is about $10^3$ messages per second, which we estimate is still manageable, but beyond that we would use several masters or hand out tasks in batches. (2) For a single target, splitting particles over many nodes will not scale: on two nodes communication was already 18% of the time, mostly synchronisation in the per-update collectives, and this grows with node count. The scalable direction is the one our multi-target design takes: targets are distributed over *rank groups*, each group small enough to stay on one node, so the work grows with the number of targets rather than the communication per target. (3) The deadline is a latency requirement: any jitter (OS noise, a slow node) shows up directly as missed updates, so we would measure the deadline hit rate, not just mean time, at every scale. (4) Heterogeneous or slower nodes cause waiting in collectives, as we measured; a dynamic task farm is insensitive to that, the tightly coupled tracker is not.

*Support needed.* Help with the GPU partition (HIP porting if on LUMI-G, access to Nsight Compute or rocprof counters, which were locked on the teaching cluster), advice on MPI settings for the interconnect, and guidance on job-array or workflow tools for the 13 million task-farm runs.

#pagebreak()

#heading(numbering: none)[Appendix A. Application extensions]

*Sensor placement (MPI task farm, `src/placement_farm.c`).* A master thread inside rank 0 hands (layout, seed) tasks to all ranks, which each run the full tracker; rank 0 also works, so no core is reserved for the master. On 2 nodes × 16 cores the farm delivered 15,055 runs per hour (16,245 with 4 threads per run, 97% busy) against 14,253 on one node: it scales across nodes without loss (job 45343). 5,844 runs (487 layouts × 12 seeds) took 22 minutes on 32 cores with 99.9% busy time; the best 21 layouts were refined with 100 seeds. The best 3-radar layout places the radars under the observed part of the trajectory and reaches 14.6 ± 0.4 m RMSE, compared with 40.1 m for the default 3-radar ring and 22.1 m for the default 12-radar ring. If all radars must stay within 60 km of the protected point, the best layout gives 33.4 m. The Cramér–Rao surrogate ranks layouts almost like the filter (Spearman ρ = 0.993).

#two("placement_44747_map.png", "placement_44747_surrogate.png", [Sensor placement (jobs 44747, 45283): best layouts (left) and Cramér–Rao surrogate vs filter (right).])

*Multiple targets (`src/pf_track_mt.c`).* $K$ independent targets are distributed round-robin over groups of $R$ MPI ranks (`MPI_Comm_split`); each group runs the distributed filter on its own communicator. We searched for the largest $K$ with ≥ 99% of updates within 100 ms. At $N = 10^5$ on 32 cores, 22 targets fit when all impact ensembles run in the same update, and 57 when they are staggered across updates. With groups of 4 ranks, 2 nodes × 16 cores held 12 targets versus 8 on 1 node × 16 cores (job 45326). Large groups gain nothing from the second node: with 16 ranks per target the communication share rose from 4% to 19%.


*Debris break-up footprint (`src/pf_debris*.h`, `src/pf_track_cuda_debris.cu`).* At a user-supplied break-up altitude or dynamic pressure, each ensemble member splits into $K$ fragments with random drag coefficients and velocity perturbations, which are propagated to the ground; the stage reports the 95% footprint ellipse, arrival-time spread and probabilities of debris reaching user-defined ground zones. The CPU stage scales with 95% efficiency to 32 threads and then costs 66 ms per evaluation for 64,000 fragments; the GPU (Blackwell) is 2.9× faster there and 3.6× at 256,000 fragments, where only the GPU stays within the deadline. With a single fragment and no perturbation it reproduces the impact stage bit for bit, which is how it was validated.

#heading(numbering: none)[Appendix B. Reproducibility]

`REPRODUCE.md` lists the exact commands for every experiment (sections 1–10), `env/README.md` the modules, versions and compiler flags, and `data/README.md` how inputs are generated from seeds. Each job log in `results/` starts with a reproducibility record (git commit, nodes, modules, flags, environment variables, Slurm request). Correctness checks: `scripts/check_ref.sh`, `check_mpi.sh`, `check_mt.sh`, `check_placement.sh`, `check_debris.sh`. All figures are regenerated by the scripts in `scripts/` from the committed CSV files; the tables are in `results/tables/`.
