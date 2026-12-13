// Final presentation (5 min, 5 slides). Build from the repository root:
//     typst compile --root . docs/slides.typ docs/slides.pdf
#set page(width: 25.4cm, height: 14.29cm, margin: (x: 1.3cm, top: 1.1cm, bottom: 0.9cm),
          footer: context [#set text(size: 8pt, fill: luma(120)); Real-time multi-radar tracking and impact prediction #h(1fr) #counter(page).display()])
#set text(size: 16.5pt)
#set par(leading: 0.55em)
#show raw: set text(size: 12pt)
#let accent = rgb("#1f5fae")
#let title(t) = block(below: 0.5em, text(size: 22pt, weight: "bold", fill: accent, t))
#let img(p, w: 100%) = image("../results/" + p, width: w)
#let note(t) = text(size: 10pt, fill: luma(90), t)

// 1 -------------------------------------------------------------------------
#title[Problem and application]
#grid(columns: (1.15fr, 1fr), gutter: 0.8cm,
[
  - A ballistic object re-enters the atmosphere; *3–12 radars* measure range, azimuth, elevation at *10 Hz*
  - *Particle filter* with $N$ particles: predict → weight → resample
  - *Impact prediction:* Monte Carlo ensemble flown to the ground → footprint
  - Hard real-time: every update within *100 ms*
  - More particles = better accuracy (44 m → 37 m from $10^4$ to $10^7$), so the question is: *how many particles can we afford within the deadline, and on what hardware?*
],
[
  #set text(size: 14pt)
  *Why it is an HPC problem*
  - predict + weight: embarrassingly parallel
  - resample: global prefix sum → communication
  - measured as time *and* share of updates within 100 ms
  #v(0.4em)
  *Group:* W. Kaspersen, G. Lifshitz, X. Chen, E. Ragimov
  #v(0.2em)
  #note[Scope change: the planned interceptor stage was not built; a debris break-up footprint stage replaced it.]
])

#pagebreak()
// 2 -------------------------------------------------------------------------
#title[HPC architecture and technologies]
#grid(columns: (1fr, 1fr), gutter: 0.8cm,
[
  - *OpenMP*: parallel loops over particles; parallel prefix-sum resampling
  - *MPI + OpenMP*: particles split over ranks; `Allreduce` for weights, `Exscan` + `Alltoallv` for resampling; optional comm/compute overlap
  - *CUDA*: one thread per particle, CUB scan, data resident on the GPU
  - *OpenACC* (additional technology): directive port of the same stages
  - *Slurm*: every job builds on the node, *runs a correctness check before timing*, records modules/flags/commit
],
[
  #set text(size: 14pt)
  *Design decisions that made comparison possible*
  - counter-based random numbers → every version reproduces the serial code *bit for bit*
  - CPU ↔ GPU *lock-step self-test* of every stage
  - per-stage timers + accuracy in every CSV row
  #v(0.4em)
  *Hardware:* 2 × AMD EPYC 9745 / 9755 nodes (32 cores per user), RTX 6000 Ada and RTX PRO 6000 Blackwell GPUs
  #v(0.3em)
  #img("hybrid_43647_43648_43649_layouts.png")
])

#pagebreak()
// 3 -------------------------------------------------------------------------
#title[Performance and scaling]
#grid(columns: (1fr, 1fr), gutter: 0.5cm,
[
  #img("opt_resample_37988_speedup.png")
  #set text(size: 14.5pt)
  - *28×* on 32 cores ($N = 10^6$), OpenMP or MPI; 88–89% efficiency
  - 2 nodes: 81% efficiency, 18% time in MPI
  - MPI layouts all within 3% of OpenMP
],
[
  #img("gpu_44726_44727_time.png")
  #set text(size: 14.5pt)
  - CUDA vs 32 cores: *4.4–6.0×* (FP64), up to *60×* (FP32, same accuracy)
  - GPU: 100% of updates in deadline at $10^7$; CPU: 82%
  - copying particles every update: 52–71% of GPU time
])

#pagebreak()
// 4 -------------------------------------------------------------------------
#title[Bottlenecks and optimisations]
#grid(columns: (1fr, 1fr), gutter: 0.8cm,
[
  *What limits performance (evidence)*
  #set text(size: 14pt)
  - gprof: *> 50%* of time in libm (`atan2`, `cos`, `log`, `exp`) → compute
  - byte model vs STREAM: predict 20%, weight/resample *43–60%* of bandwidth at 32 threads → efficiency 97% → 88%; spreading over both sockets +7%
  - serial resampling: Amdahl serial part 0.70 s, 41% of time at 32 threads
  - 2 nodes: MPI time is *waiting for the slower node*, not data transfer
],
[
  *Optimisations, before → after*
  #set text(size: 14pt)
  - parallel prefix-sum resampling: *19.5× → 28.4×* at 32 threads; worst update at $10^7$: 320 → 159 ms
  - MPI self-copy out of `Alltoallv`: 1 × 32 layout *2.87 s → 1.80 s*
  - comm/compute overlap: +1.4–3.2% (small: it cannot hide waiting)
  - GPU data resident instead of copied: *3.4×*
  - OpenACC: *negative result*, GPU self-test fails in the weight stage → no timings published
])

#pagebreak()
// 5 -------------------------------------------------------------------------
#title[Lessons learned and EuroHPC scale-up]
#grid(columns: (1fr, 1fr), gutter: 0.8cm,
[
  *Lessons*
  #set text(size: 14pt)
  - verify before you time: the self-test caught a wrong GPU kernel
  - remove the serial part first (Amdahl), then look at communication
  - on GPUs, *where the data lives* matters more than the kernels
  - the environment is part of the experiment: QOS limits, locked GPU counters, a UCX fault across nodes, node-local `/tmp`; check logs, not only job states
  - Kalman filters (Stone Soup) are a strong cheap baseline for this scenario
],
[
  *EuroHPC plan*
  #set text(size: 14pt)
  - target: CPU + full-FP64 GPU partitions (MareNostrum 5 or LUMI)
  - workload: sensor-placement and multi-target studies = millions of independent tracker runs (task farm, 99.9% busy, measured 7.2 core-s/run)
  - estimate: *≈ 720 CPU node-hours + 75 GPU node-hours*
  - challenges: single-target MPI does not scale across many nodes → distribute *targets* over rank groups; deadline jitter at scale
])
