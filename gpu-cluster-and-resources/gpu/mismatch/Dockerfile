# 一次编译，两个运行镜像；nvcc 默认静态链接 cudart
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04 AS build
COPY probe.cu /src/probe.cu
RUN nvcc -O2 -o /src/cuda-probe /src/probe.cu

# 带 compat 库：官方 runtime 镜像，自带 cuda-compat-13-0 和 NVIDIA_REQUIRE_CUDA
FROM nvidia/cuda:13.0.0-runtime-ubuntu24.04 AS with-compat
COPY --from=build /src/cuda-probe /usr/local/bin/cuda-probe
CMD ["cuda-probe"]

# 不带 compat 库：普通 Ubuntu，自己声明版本要求
FROM ubuntu:24.04 AS no-compat
ENV NVIDIA_REQUIRE_CUDA="cuda>=13.0"
COPY --from=build /src/cuda-probe /usr/local/bin/cuda-probe
CMD ["cuda-probe"]
