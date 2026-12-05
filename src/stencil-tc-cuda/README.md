# stencil-tc (CUDA, HIP, SYCL)
The benchmark compares a 2D or 3D tensor-core stencil against a tiled
baseline. Use `./main <shape 0=box|1=star> <radius 1|3|7> <dims 2|3>
<size> <repeat> <verify 0|1>` with the legacy Makefiles; the CMake executable
is named `stencil-tc`. The size must be a positive multiple of 64. Use
`verify=1` to compare with the CPU reference and print `PASSED` on success.

- CUDA needs FP16 WMMA (Volta `sm_70` or newer); CMake skips this target on
  the `cuda-sm60` preset.
- HIP needs rocWMMA on a CDNA GPU with wave64. CMake skips this target on
  the RDNA presets, including `hip-gfx1012` and `hip-gfx1030`.
- SYCL needs the FP16 × FP16 → FP32 `joint_matrix` combination for
  16×16×16 tiles. The AMD backend requires a DPC++ compiler containing
  [intel/llvm#22682](https://github.com/intel/llvm/pull/22682). Both build
  systems use `-fno-bundle-offload-arch` for separate AMD compilation and
  linking so the resulting device image contains the kernels.

The optional cuDNN and MIOpen paths require the packed tensor strides to
fit in an `int`. Enable the optional library comparisons with `CUDNN=yes`,
`MIOPEN=yes`, or `ONEDNN=yes` under Make; CMake detects available libraries.

Run the registered correctness and invalid-size tests with
`ctest --test-dir <build-dir> -R '^stencil-tc-' --output-on-failure`.
