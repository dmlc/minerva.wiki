### "invalid device function" error
    Some people encounter this error when running the applications. This is because we compile the code for new GPUs in order to maximize performance. If you have and old GPU, the compiled code will not be able to run on your GPU. To fix this:
1. lookup the "compute capability" of your GPU in [this page](http://en.wikipedia.org/wiki/List_of_Nvidia_graphics_processing_units) 
2. Modify {minerva_root_dir}\CMakeLists.txt, in line 32, replace
        _set(CUDA_NVCC_FLAGS "-arch sm_35")_
    with 
        _set(CUDA_NVCC_FLAGS "-arch sm_{your_compute_capability}")_
