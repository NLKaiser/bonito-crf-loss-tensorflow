# 1. Compile CUDA kernel
nvcc -O2 -std=c++17 -c logz_fwd_kernel.cu.cc -o logz_fwd_kernel.o -D GOOGLE_CUDA=1 -x cu -Xcompiler -fPIC \
$(python -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_compile_flags()))') \
--expt-relaxed-constexpr

# 2. Compile and link .cc and .o into shared object
g++ -O2 -std=c++17 -fPIC -shared logz_fwd_op.cc logz_fwd_kernel.o -o logz_fwd_op.so \
$(python -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_compile_flags()))') \
$(python -c 'import tensorflow as tf; print(" ".join(tf.sysconfig.get_link_flags()))') \
-L${CUDA_HOME}/lib -lcudart
