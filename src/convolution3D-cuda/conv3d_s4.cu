  cudnnDataType_t cudnn_dtype = CUDNN_DATA_FLOAT;
  if constexpr (std::is_same_v<T, __half>) {
    cudnn_dtype = CUDNN_DATA_HALF;
  } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    cudnn_dtype = CUDNN_DATA_BFLOAT16;
  }

  cudnnHandle_t cudnn;
  checkCUDNN(cudnnCreate(&cudnn));

  cudnnTensorDescriptor_t input_descriptor;
  checkCUDNN(cudnnCreateTensorDescriptor(&input_descriptor));
  checkCUDNN(cudnnSetTensor4dDescriptor(input_descriptor,
                                        /*format=*/CUDNN_TENSOR_NCHW,
                                        /*dataType=*/cudnn_dtype,
                                        /*batch_size=*/N,
                                        /*channels=*/C,
                                        /*image_height=*/Hin,
                                        /*image_width=*/Win));

  cudnnFilterDescriptor_t kernel_descriptor;
  checkCUDNN(cudnnCreateFilterDescriptor(&kernel_descriptor));
  checkCUDNN(cudnnSetFilter4dDescriptor(kernel_descriptor,
                                        /*dataType=*/cudnn_dtype,
                                        /*format=*/CUDNN_TENSOR_NCHW,
                                        /*out_channels=*/M,
                                        /*in_channels=*/C,
                                        /*kernel_height=*/K,
                                        /*kernel_width=*/K));

  cudnnConvolutionDescriptor_t convolution_descriptor;
  checkCUDNN(cudnnCreateConvolutionDescriptor(&convolution_descriptor));
  checkCUDNN(cudnnSetConvolution2dDescriptor(convolution_descriptor,
                                             /*pad_height=*/0,
                                             /*pad_width=*/0,
                                             /*vertical_stride=*/1,
                                             /*horizontal_stride=*/1,
                                             /*dilation_height=*/1,
                                             /*dilation_width=*/1,
                                             /*mode=*/CUDNN_CROSS_CORRELATION,
                                             /*computeType=*/CUDNN_DATA_FLOAT));

  int batch_size{0}, channels{0}, height{0}, width{0};
  checkCUDNN(cudnnGetConvolution2dForwardOutputDim(convolution_descriptor,
                                                   input_descriptor,
                                                   kernel_descriptor,
                                                   &batch_size,
                                                   &channels,
                                                   &height,
                                                   &width));

  #ifdef DEBUG
  std::cerr << "Output Image(NxHxWxC): " << batch_size << " x "
            << height << " x " << width << " x " << channels << std::endl;
  #endif

  cudnnTensorDescriptor_t output_descriptor;
  checkCUDNN(cudnnCreateTensorDescriptor(&output_descriptor));
  checkCUDNN(cudnnSetTensor4dDescriptor(output_descriptor,
                                        /*format=*/CUDNN_TENSOR_NCHW,
                                        /*dataType=*/cudnn_dtype,
                                        /*batch_size=*/N,
                                        /*channels=*/M,
                                        /*image_height=*/Hout,
                                        /*image_width=*/Wout));

  int requestedAlgoCount = CUDNN_CONVOLUTION_FWD_ALGO_COUNT;
  int returnedAlgoCount = 0;
  cudnnConvolutionFwdAlgoPerf_t results[CUDNN_CONVOLUTION_FWD_ALGO_COUNT];

  cudnnStatus_t find_status = cudnnFindConvolutionForwardAlgorithm(cudnn,
                                                                   input_descriptor,
                                                                   kernel_descriptor,
                                                                   convolution_descriptor,
                                                                   output_descriptor,
                                                                   requestedAlgoCount,
                                                                   &returnedAlgoCount,
                                                                   results);
  checkCUDNN(find_status);

  #ifdef DEBUG
  std::cout << "Testing cudnnFindConvolutionForwardAlgorithm ...\n";
  for(int algoIndex = 0; algoIndex < returnedAlgoCount; ++algoIndex){
    printf("^^^^ %s for Algo %d: %f time requiring %llu memory\n",
           cudnnGetErrorString(results[algoIndex].status),
           results[algoIndex].algo, results[algoIndex].time,
           (unsigned long long)results[algoIndex].memory);
  }
  #endif

  void* d_workspace{nullptr};
  if (find_status == CUDNN_STATUS_SUCCESS && returnedAlgoCount > 0 &&
      results[0].status == CUDNN_STATUS_SUCCESS) {
    cudnnConvolutionFwdAlgo_t convolution_algorithm = results[0].algo;

    size_t workspace_bytes{0};
    cudnnStatus_t ws_status = cudnnGetConvolutionForwardWorkspaceSize(cudnn,
                                                                      input_descriptor,
                                                                      kernel_descriptor,
                                                                      convolution_descriptor,
                                                                      output_descriptor,
                                                                      convolution_algorithm,
                                                                      &workspace_bytes);
    checkCUDNN(ws_status);
    if (ws_status == CUDNN_STATUS_SUCCESS) {
      if (workspace_bytes > 0) {
        std::cerr << "Workspace size: " << (workspace_bytes / 1048576.0) << "MB"
                  << std::endl;
        checkCUDA(cudaMalloc(&d_workspace, workspace_bytes));
      }

      const float alpha = 1.0f, beta = 0.0f;
      bool exec_ok = true;

      start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; i++) {
        cudnnStatus_t conv_status = cudnnConvolutionForward(cudnn,
                                                            &alpha,
                                                            input_descriptor,
                                                            dX, //d_input,
                                                            kernel_descriptor,
                                                            dW, //d_kernel,
                                                            convolution_descriptor,
                                                            convolution_algorithm,
                                                            d_workspace,
                                                            workspace_bytes,
                                                            &beta,
                                                            output_descriptor,
                                                            dY ); //d_output
        if (conv_status != CUDNN_STATUS_SUCCESS) {
          checkCUDNN(conv_status);
          exec_ok = false;
          break;
        }
      }

      checkCUDA(cudaDeviceSynchronize());
      end = std::chrono::steady_clock::now();
      if (exec_ok) {
        time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        printf("Average kernel execution time of conv3d_s4 kernel: %f (us)\n",
               (time * 1e-3f) / repeat);
        s4_ok = true;
      }
    }
  } else {
    std::cerr << "No valid cuDNN convolution forward algorithm found." << std::endl;
  }

  if (d_workspace) checkCUDA(cudaFree(d_workspace));
  cudnnDestroyTensorDescriptor(input_descriptor);
  cudnnDestroyTensorDescriptor(output_descriptor);
  cudnnDestroyFilterDescriptor(kernel_descriptor);
  cudnnDestroyConvolutionDescriptor(convolution_descriptor);
  cudnnDestroy(cudnn);
