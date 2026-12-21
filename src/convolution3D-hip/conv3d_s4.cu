  miopenDataType_t miopen_dtype = miopenFloat;
  if constexpr (std::is_same_v<T, __half>) {
    miopen_dtype = miopenHalf;
  } else if constexpr (std::is_same_v<T, hip_bfloat16>) {
    miopen_dtype = miopenBFloat16;
  }

  miopenHandle_t h;
  checkMIOpen(miopenCreate(&h));

  miopenTensorDescriptor_t input_descriptor;
  checkMIOpen(miopenCreateTensorDescriptor(&input_descriptor));
  checkMIOpen(miopenSet4dTensorDescriptor(input_descriptor,
                                          /*dataType=*/miopen_dtype,
                                          /*batch_size=*/N,
                                          /*channels=*/C,
                                          /*image_height=*/Hin,
                                          /*image_width=*/Win));

  miopenTensorDescriptor_t kernel_descriptor;
  checkMIOpen(miopenCreateTensorDescriptor(&kernel_descriptor));
  checkMIOpen(miopenSet4dTensorDescriptor(kernel_descriptor,
                                          /*dataType=*/miopen_dtype,
                                          /*out_channels=*/M,
                                          /*in_channels=*/C,
                                          /*kernel_height=*/K,
                                          /*kernel_width=*/K));

  miopenConvolutionDescriptor_t convolution_descriptor;
  checkMIOpen(miopenCreateConvolutionDescriptor(&convolution_descriptor));
  checkMIOpen(miopenInitConvolutionDescriptor(convolution_descriptor,
                                              /*mode=*/miopenConvolution,
                                              /*pad_height=*/0,
                                              /*pad_width=*/0,
                                              /*vertical_stride=*/1,
                                              /*horizontal_stride=*/1,
                                              /*dilation_height=*/1,
                                              /*dilation_width=*/1));

  int batch_size{0}, channels{0}, height{0}, width{0};
  checkMIOpen(miopenGetConvolutionForwardOutputDim(convolution_descriptor,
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

  miopenTensorDescriptor_t output_descriptor;
  checkMIOpen(miopenCreateTensorDescriptor(&output_descriptor));
  checkMIOpen(miopenSet4dTensorDescriptor(output_descriptor,
                                          /*dataType=*/miopen_dtype,
                                          /*batch_size=*/N,
                                          /*channels=*/M,
                                          /*image_height=*/Hout,
                                          /*image_width=*/Wout));

  size_t workspace_bytes{0};
  checkMIOpen(miopenConvolutionForwardGetWorkSpaceSize(h,
                                                       input_descriptor,
                                                       kernel_descriptor,
                                                       convolution_descriptor,
                                                       output_descriptor,
                                                       &workspace_bytes));
  void* d_workspace{nullptr};
  if (workspace_bytes > 0) {
    std::cerr << "Workspace size: " << (workspace_bytes / 1048576.0) << "MB"
              << std::endl;
    checkHIP(hipMalloc(&d_workspace, workspace_bytes));
  }


  int requestedAlgoCount = 2;
  int returnedAlgoCount = 0;
  miopenConvAlgoPerf_t results[2];

  miopenStatus_t find_status = miopenFindConvolutionForwardAlgorithm(h,
                                                                     input_descriptor,
                                                                     dX, //d_input,
                                                                     kernel_descriptor,
                                                                     dW, //d_kernel,
                                                                     convolution_descriptor,
                                                                     output_descriptor,
                                                                     dY, //d_output
                                                                     requestedAlgoCount,
                                                                     &returnedAlgoCount,
                                                                     results,
                                                                     d_workspace,
                                                                     workspace_bytes,
                                                                     true);
  checkMIOpen(find_status);

  #ifdef DEBUG
  std::cout << "Testing miopenFindConvolutionForwardAlgorithm ...\n";
  for(int algoIndex = 0; algoIndex < returnedAlgoCount; ++algoIndex){
    printf("^^^^ for Algo %d: %f time requiring %llu memory\n",
           results[algoIndex].fwd_algo, results[algoIndex].time,
           (unsigned long long)results[algoIndex].memory);
  }
  #endif

  if (find_status == miopenStatusSuccess && returnedAlgoCount > 0) {
    miopenConvFwdAlgorithm_t convolution_algorithm = results[0].fwd_algo;

    const float alpha = 1.0f, beta = 0.0f;
    bool exec_ok = true;

    // Re-fill dY with NaN after algorithm search (which writes to dY).
    checkHIP(hipMemset(dY, 0xFF, Y_bytes));
    checkHIP(hipDeviceSynchronize());

    start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; i++) {
      miopenStatus_t conv_status = miopenConvolutionForward(h,
                                                            &alpha,
                                                            input_descriptor,
                                                            dX, //d_input,
                                                            kernel_descriptor,
                                                            dW, //d_kernel,
                                                            convolution_descriptor,
                                                            convolution_algorithm,
                                                            &beta,
                                                            output_descriptor,
                                                            dY, //d_output
                                                            d_workspace,
                                                            workspace_bytes);
      if (conv_status != miopenStatusSuccess) {
        checkMIOpen(conv_status);
        exec_ok = false;
        break;
      }
    }

    checkHIP(hipDeviceSynchronize());
    end = std::chrono::steady_clock::now();
    if (exec_ok) {
      time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      printf("Average kernel execution time of conv3d_s4 kernel: %f (us)\n",
             (time * 1e-3f) / repeat);
      s4_ok = true;
    }
  } else {
    std::cerr << "No valid MIOpen convolution forward algorithm found." << std::endl;
  }

  if (d_workspace) checkHIP(hipFree(d_workspace));
  miopenDestroyTensorDescriptor(input_descriptor);
  miopenDestroyTensorDescriptor(output_descriptor);
  miopenDestroyTensorDescriptor(kernel_descriptor);
  miopenDestroyConvolutionDescriptor(convolution_descriptor);
  miopenDestroy(h);
