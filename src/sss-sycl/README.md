DPmixGGM
========

This folder contains source codes for the "GPU-powered Stochastic Shotgun Search for Dirichlet proces mixtures of Gaussian Graphical Models" 
by Chiranjit Mukherjee and Abel Rodriguez. 

The "DPmixGGM_SSS_main.cpp" file contains tuning parameters for the algorithm, as elaborated below:
1. Run the SSS 
2. Run the SYCL kernels on a GPU (`make`, the default `GPU=yes`) or on the CPU (`make GPU=no`), or run the
   sequential host version by defining the macro SSS_HOST_ONLY (`make EXTRA_CFLAGS=-DSSS_HOST_ONLY`).
3. Specify maximum number of mixture components that the model should accommodate (for pre-allocation of memory).
4. Set SSS runtime parameters C, D, R, S, M, g, h, f, t.
5. Set SSS number of chain parameters. User needs to provide at least one initial point.
7. Set hyperparameters of for the prior on (mu, K | G) with N0, DELTA0.

Complie source codes using the "make" command and run with "./main f9_n150_p50" command.

The program expects an input-data file (e.g. f9_n150_p50) in the DATA/ folder and at least one initialization point (e.g. f9_n150_p50_init1). 
The input-data file should specify n and p in the first row and then provide n rows of length p. The initial point data-file should specify n, p
and L of the initial model configuration in the first row and xi-indices of the initial point in the second row. Subsequent L rows specify 
G_l (l=1:L).

A list of highest-score models is stored in folder RES/.

Dependencies
------------
None beyond a C++17 compiler. The uniform random number generator (MT19937) and
the adaptive Gauss-Kronrod quadrature the sampler needs are implemented in
`../sss-cuda/gsl_compat.h`, which this variant shares with the CUDA variant
along with the rest of the host sources.
