# stiff-ode-omp

OpenMP target-offload port of `src/stiff-ode-hip`: a backward-Euler chemistry step at the size of the detailed n-heptane mechanism (560 species, 2500 reactions), with an analytic Jacobian, modified Newton, and a dense 560×560 LU with partial pivoting. The reaction table is the element-balanced isomer network in `../stiff-ode-cuda/workload.h`. The host reference `../stiff-ode-cuda/reference.h`, shared with the HIP, CUDA, and SYCL ports, runs the same modified Newton and LU on the CPU with the zones spread over OpenMP threads.

One zone is one team. The kernel does split assembly (storing each row as \(I - \Delta t\,J\)), then factors J (global memory) in panels, a sub-panel at a time, through a team-shared tile of all 560 rows at an odd stride, and substitutes in 16-row blocks. The trailing columns take each panel's updates in one pass with their U entries in registers. The shape is the same on every device: 512 threads (`kBlock`) with 40-column panels (`kPanel`) and 8-column sub-panels (`kSub`, a 40320 B tile).

## Build and run

```bash
make run                  # icpx -fiopenmp -fopenmp-targets=spir64
make -f Makefile.aomp run # ROCm clang, AMD target set by ARCH
make -f Makefile.nvc run  # nvc++ -mp=gpu, target set by SM
```

`make run` checks one launch, then times the kernel. `STEPS` (default 100), `WARMUP` (default 5), and `ITERS` (default 10) are the step count and the untimed and timed launch counts. `Makefile.aomp` is the ROCm/AOMP clang build; `ARCH` sets the AMD target. `Makefile` is the Intel `icpx -fiopenmp -fopenmp-targets=spir64` build. `Makefile.nvc` is `nvc++ -mp=gpu`; `SM` sets the compute capability, and the compiler comes from `module load nvhpc`. All three honor `EXTRA_CFLAGS`. The program runs on the OpenMP default device and does not query the hardware.

```text
./main [--zones N] [--iters N] [--steps N] [--warmup N] [--dt SEC]
```

The program checks one launch of `--steps` steps from the initial state against the host reference at 1e-12 relative tolerance and returns if that check fails. It then times the kernel over `--warmup` untimed and `--iters` timed launches. The host reference finishes before the timing. Times are per launch, from `std::chrono::steady_clock` around the synchronous launches, so they include launch overhead. The default zone count is 2048 (`kDefaultZones` in `../stiff-ode-cuda/workload.h`) in every port, so a run is the same problem on any device; `--zones N` overrides it. Zones repeat 45 canonical states (`init_zone` depends on `zone % 9` and `zone % 5`), so the host reference integrates those 45 and every GPU zone is compared against its canonical zone; the CPU time does not grow with the zone count. One zone is one team (`num_teams(zones)`).

## OpenMP mapping

`kinetics.h` and `main.cpp` keep the HIP function names, variables, and operation order. A launch is `target teams num_teams(zones)` with a nested `parallel num_threads(...)`. The team size is `omp_get_num_threads()`, and `#pragma omp barrier` stands in for `__syncthreads()`. The LU tile, the pivot lane partials, the row interchanges, and the scalars are team-shared: every compiler takes them as variables declared in the teams region, outside the parallel region (OpenMP 4.5). OpenMP may field fewer threads than requested. Every loop strides by the team size and a trailing partial row group takes no assembly rows, so any team of at least one row group (32 threads) gives the same result.

- `thread_limit` must be a compile-time constant, and it fixes the register budget, so `launch_solver` uses `thread_limit(kBlock)`, the analog of HIP's `__launch_bounds__`.
- There is no portable wavefront shuffle. In the pivot search, 16 threads (`kScanLanes`) each scan every 16th row of the column with two independent maxima and publish their best row to the team-shared lane buffer; after a barrier every thread folds those 16 partials as a tree in registers, giving the same row as the serial scan and the HIP butterfly. Folding every lane's partial serially on dependent shared-memory loads cost more than the scan saved.
- Split assembly gives each row to a group of 32 threads (`kRowGroup`, a compile-time constant, so each lane's column accumulators stay in registers), and the groups stride the rows. HIP, CUDA, and SYCL instead take rows from a team-shared counter with a wave broadcast, which OpenMP lacks; an AMD-only `readfirstlane` counter was measured and gave no gain. Neither the group width nor the row order changes any entry. The read-only reaction tables and CSR pointers reach the kernel through `declare target` globals (`g_tab`, `g_row_off`, `g_row_reac`) rather than the `firstprivate` argument struct, so clang can keep those pointers in scalar registers instead of spilling per-lane copies. nvc++ builds read the tables from the argument struct.
- The triangular solve is blocked by 16 rows (`lu_solve_block`). For each diagonal block, thread 0 substitutes the block from the team-shared tile, then every thread applies the block's columns to one row outside it, so a block costs two barriers instead of one per column. HIP, CUDA, and SYCL run the solve on one wave and broadcast each solved entry across the lanes; OpenMP has no lane broadcast or wave-level barrier. Every entry still sees the same operations in the same order as the host `lu_solve`.
