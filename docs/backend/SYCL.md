# llama.cpp for SYCL

- [Background](#background)
- [Recommended Release](#recommended-release)
- [News](#news)
- [OS](#os)
- [Hardware](#hardware)
- [Docker](#docker)
- [Linux](#linux)
- [Windows](#windows)
- [Environment Variable](#environment-variable)
- [Memory placement](#memory-placement)
- [Cross-device KV placement contract](#cross-device-kv-placement-contract)
- [Known Issue](#known-issues)
- [Q&A](#qa)
- [TODO](#todo)

## Background

**SYCL** is a high-level parallel programming model designed to improve developers productivity writing code across various hardware accelerators such as CPUs, GPUs, and FPGAs. It is a single-source language designed for heterogeneous computing and based on standard C++17.

**oneAPI** is an open ecosystem and a standard-based specification, supporting multiple architectures including but not limited to Intel CPUs, GPUs and FPGAs. The key components of the oneAPI ecosystem include:

- **DPCPP** *(Data Parallel C++)*: The primary oneAPI SYCL implementation, which includes the icpx/icx Compilers.
- **oneAPI Libraries**: A set of highly optimized libraries targeting multiple domains *(e.g. Intel oneMKL, oneMath and oneDNN)*.
- **oneAPI LevelZero**: A high performance low level interface for fine-grained control over Intel iGPUs and dGPUs.
- **Nvidia & AMD Plugins**: These are plugins extending oneAPI's DPCPP support to SYCL on Nvidia and AMD GPU targets.

### Llama.cpp + SYCL

The llama.cpp SYCL backend is primarily designed for **Intel GPUs**.
SYCL cross-platform capabilities enable support for Nvidia GPUs as well, with limited support for AMD.

## Recommended Release

The following releases are verified and recommended:

|Commit ID|Tag|Release|Verified  Platform| Update date|
|-|-|-|-|-|
|24e86cae7219b0f3ede1d5abdf5bf3ad515cccb8|b5377 |[llama-b5377-bin-win-sycl-x64.zip](https://github.com/ggml-org/llama.cpp/releases/download/b5377/llama-b5377-bin-win-sycl-x64.zip) |ArcB580/Linux/oneAPI 2025.1<br>LNL Arc GPU/Windows 11/oneAPI 2025.1.1|2025-05-15|
|3bcd40b3c593d14261fb2abfabad3c0fb5b9e318|b4040 |[llama-b4040-bin-win-sycl-x64.zip](https://github.com/ggml-org/llama.cpp/releases/download/b4040/llama-b4040-bin-win-sycl-x64.zip) |Arc770/Linux/oneAPI 2024.1<br>MTL Arc GPU/Windows 11/oneAPI 2024.1| 2024-11-19|
|fb76ec31a9914b7761c1727303ab30380fd4f05c|b3038 |[llama-b3038-bin-win-sycl-x64.zip](https://github.com/ggml-org/llama.cpp/releases/download/b3038/llama-b3038-bin-win-sycl-x64.zip) |Arc770/Linux/oneAPI 2024.1<br>MTL Arc GPU/Windows 11/oneAPI 2024.1||


## News

- 2026.11
  - Update the CI and release build for oneAPI 2026.2 and Level Zero SDK 1.34.0. oneDNN is updated to the 2026.1 stand-alone package.

- 2026.09
  - Update the CI build environment for oneAPI 2026.1 (unified oneAPI Toolkit). oneDNN is removed from the Deep Learning Essentials package in 2026.0, so the CI now uses the oneAPI Toolkit installer which still includes oneDNN.
  - oneAPI 2026.1 improves the SYCL build performance: measured with the same code on Arc B570, prompt processing 1331 vs 434 t/s (3.1x) vs the 2025.3-based release build.

- 2025.11
  - Support malloc memory on device more than 4GB.

- 2025.2
  - Optimize MUL_MAT Q4_0 on Intel GPU for all dGPUs and built-in GPUs since MTL. Increase the performance of LLM (llama-2-7b.Q4_0.gguf) 21%-87% on Intel GPUs (MTL, ARL-H, Arc, Flex, PVC).
    |GPU|Base tokens/s|Increased tokens/s|Percent|
    |-|-|-|-|
    |PVC 1550|39|73|+87%|
    |Flex 170|39|50|+28%|
    |Arc770|42|55|+30%|
    |MTL|13|16|+23%|
    |ARL-H|14|17|+21%|

- 2024.11
  - Use syclcompat to improve the performance on some platforms. This requires to use oneAPI 2025.0 or newer (tested with 2025.3.1).

- 2024.8
  - Use oneDNN as the default GEMM library, improve the compatibility for new Intel GPUs.

- 2024.5
  - Performance is increased: 34 -> 37 tokens/s of llama-2-7b.Q4_0 on Arc770.
  - Arch Linux is verified successfully.

- 2024.4
  - Support data types: GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M.

- 2024.3
  - Release binary files of Windows.
  - A blog is published: **Run LLM on all Intel GPUs Using llama.cpp**: [intel.com](https://www.intel.com/content/www/us/en/developer/articles/technical/run-llm-on-all-gpus-using-llama-cpp-artical.html) or [medium.com](https://medium.com/@jianyu_neo/run-llm-on-all-intel-gpus-using-llama-cpp-fd2e2dcbd9bd).
  - New base line is ready: [tag b2437](https://github.com/ggml-org/llama.cpp/tree/b2437).
  - Support multiple cards: **--split-mode**: [none|layer]; not support [row], it's on developing.
  - Support to assign main GPU by **--main-gpu**, replace $GGML_SYCL_DEVICE.
  - Support detecting all GPUs with level-zero and same top **Max compute units**.
  - Support OPs
    - hardsigmoid
    - hardswish
    - pool2d

- 2024.1
  - Create SYCL backend for Intel GPU.
  - Support Windows build

## OS

| OS      | Status  | Verified                                       |
|---------|---------|------------------------------------------------|
| Linux   | Support | Ubuntu 22.04, Fedora Silverblue 39, Arch Linux |
| Windows | Support | Windows 11                                     |


## Hardware

### Intel GPU

SYCL backend supports Intel GPU Family:

- Intel Data Center Max Series
- Intel Flex Series, Arc Series
- Intel Built-in Arc GPU
- Intel iGPU in Core CPU (11th Generation Core CPU and newer, refer to [oneAPI supported GPU](https://www.intel.com/content/www/us/en/developer/articles/system-requirements/intel-oneapi-base-toolkit-system-requirements.html#inpage-nav-1-1)).

#### Verified devices

| Intel GPU                     | Status  | Verified Model                        |
|-------------------------------|---------|---------------------------------------|
| Intel Data Center Max Series  | Support | Max 1550, 1100                        |
| Intel Data Center Flex Series | Support | Flex 170                              |
| Intel Arc Series              | Support | Arc 770, 730M, Arc A750, B580         |
| Intel built-in Arc GPU        | Support | built-in Arc GPU in Meteor Lake, Arrow Lake, Lunar Lake |
| Intel iGPU                    | Support | iGPU in 13700k, 13400, i5-1250P, i7-1260P, i7-1165G7  |

*Notes:*

- **Memory**
  - The device memory is a limitation when running a large model. The loaded model size is displayed in the log when running `./bin/llama-completion`, for example *`load_tensors: SYCL0 model buffer size = 3577.56 MiB`*.
  - Please make sure the GPU shared memory from the host is large enough to account for the model's size. For e.g. the *llama-2-7b.Q4_0* requires at least 8.0GB for integrated GPU and 4.0GB for discrete GPU.

- **Execution Unit (EU)**
  - If the iGPU has less than 80 EUs, the inference speed will likely be too slow for practical use.

### Other Vendor GPU

**Verified devices**

| Nvidia GPU               | Status    | Verified Model |
|--------------------------|-----------|----------------|
| Ampere Series            | Supported | A100, A4000    |
| Ampere Series *(Mobile)* | Supported | RTX 40 Series  |

| AMD GPU                  | Status       | Verified Model |
|--------------------------|--------------|----------------|
| Radeon Pro               | Experimental | W6800          |
| Radeon RX                | Experimental | 6700 XT        |

Note: AMD GPU support is highly experimental and is incompatible with F16.
Additionally, it only supports GPUs with a sub_group_size (warp size) of 32.

## Docker

The docker build option is currently limited to *Intel GPU* targets.

### Build image

```sh
# Using FP16
docker build -t llama-cpp-sycl --build-arg="GGML_SYCL_F16=ON" --target light -f .devops/intel.Dockerfile .

# Using FP32
docker build -t llama-cpp-sycl --build-arg="GGML_SYCL_F16=OFF" --target light -f .devops/intel.Dockerfile .
```

*Notes*:

You can also use the `.devops/llama-server-intel.Dockerfile`, which builds the *"server"* alternative.
Check the [documentation for Docker](../docker.md) to see the available images.

### Run container

```sh
# First, find all the DRI cards
ls -la /dev/dri
# Then, pick the card that you want to use (here for e.g. /dev/dri/card1).
docker run -it --rm -v "/path/to/models:/models" --device /dev/dri/renderD128:/dev/dri/renderD128 --device /dev/dri/card0:/dev/dri/card0 llama-cpp-sycl -m /models/7B/ggml-model-q4_0.gguf -p "Building a website can be done in 10 simple steps:" -n 400 -e -ngl 33 -c 4096 -s 0
```

*Notes:*
- Docker has been tested successfully on native Linux. WSL support has not been verified yet.
- You may need to install Intel GPU driver on the **host** machine *(Please refer to the [Linux configuration](#linux) for details)*.

## Linux

### I. Setup Environment

1. **Install GPU drivers**

  - **Intel GPU**

Intel data center GPUs drivers installation guide and download page can be found here: [Get intel dGPU Drivers](https://dgpu-docs.intel.com/driver/installation.html#ubuntu-install-steps).

*Note*: for client GPUs *(iGPU & Arc A-Series)*, please refer to the [client iGPU driver installation](https://dgpu-docs.intel.com/driver/client/overview.html).

Once installed, add the user(s) to the `video` and `render` groups.

```sh
sudo usermod -aG render $USER
sudo usermod -aG video $USER
```

*Note*: logout/re-login for the changes to take effect.

Verify installation through `clinfo`:

```sh
sudo apt install clinfo
sudo clinfo -l
```

Sample output:

```sh
Platform #0: Intel(R) OpenCL Graphics
 `-- Device #0: Intel(R) Arc(TM) A770 Graphics

Platform #0: Intel(R) OpenCL HD Graphics
 `-- Device #0: Intel(R) Iris(R) Xe Graphics [0x9a49]
```

- **Nvidia GPU**

In order to target Nvidia GPUs through SYCL, please make sure the CUDA/CUBLAS native requirements *-found [here](README.md#cuda)-* are installed.

- **AMD GPU**

To target AMD GPUs with SYCL, the ROCm stack must be installed first.

2. **Install Intel® oneAPI Toolkit**

SYCL backend depends on:
  - Intel® oneAPI DPC++/C++ compiler/running-time.
  - Intel® oneAPI DPC++/C++ library (oneDPL).
  - Intel® oneAPI Deep Neural Network Library (oneDNN).
  - Intel® oneAPI Math Kernel Library (oneMKL).

- **For Intel GPU**

With the 2026.0 release, the Intel® oneAPI Base toolkit and the HPC toolkit are combined into the **Intel® oneAPI Toolkit**, and **oneDNN is removed from the Intel® Deep Learning Essentials** package (oneDNN is distributed separately since then). The **Intel® oneAPI Toolkit** includes oneDNN until 2027.0.

It's recommended to install the **Intel® oneAPI Toolkit**. This includes all dependencies for the SYCL backend.

The **Intel® oneAPI Toolkit** can be obtained from the official [Intel® oneAPI Toolkit](https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html) page.

Please follow the instructions for downloading and installing the Toolkit for Linux, and preferably keep the default installation values unchanged, notably the installation path *(`/opt/intel/oneapi` by default)*.

Following guidelines/code snippets assume the default installation values. Otherwise, please make sure the necessary changes are reflected where applicable.

Upon a successful installation, SYCL is enabled for the available intel devices, along with relevant libraries such as oneAPI oneDNN for Intel GPUs.

|Verified release|
|-|
|2026.2 |
|2026.1 |
|2025.3.3 |
|2025.3.1|
|2025.2.1|
|2025.1|
|2024.1|

- **Adding support to Nvidia GPUs**

**oneAPI Plugin**: In order to enable SYCL support on Nvidia GPUs, please install the [Codeplay oneAPI Plugin for Nvidia GPUs](https://developer.codeplay.com/products/oneapi/nvidia/download). User should also make sure the plugin version matches the installed base toolkit one *(previous step)* for a seamless "oneAPI on Nvidia GPU" setup.

**oneDNN**: The current oneDNN releases *(shipped with the oneAPI base-toolkit)* do not include the NVIDIA backend. Therefore, oneDNN must be compiled from source to enable the NVIDIA target:

```sh
git clone https://github.com/oneapi-src/oneDNN.git
cd oneDNN
cmake -GNinja -Bbuild-nvidia -DDNNL_CPU_RUNTIME=DPCPP -DDNNL_GPU_RUNTIME=DPCPP -DDNNL_GPU_VENDOR=NVIDIA -DONEDNN_BUILD_GRAPH=OFF -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx
cmake --build build-nvidia --config Release
```

- **Adding support to AMD GPUs**

**oneAPI Plugin**: In order to enable SYCL support on AMD GPUs, please install the [Codeplay oneAPI Plugin for AMD GPUs](https://developer.codeplay.com/products/oneapi/amd/download). As with Nvidia GPUs, the user should also make sure the plugin version matches the installed base toolkit.

3. **Verify installation and environment**

In order to check the available SYCL devices on the machine, please use the `sycl-ls` command.
```sh
source /opt/intel/oneapi/setvars.sh
sycl-ls
```

- **Intel GPU**

When targeting an intel GPU, the user should expect one or more devices among the available SYCL devices. Please make sure that at least one GPU is present via `sycl-ls`, for instance `[level_zero:gpu]` in the sample output below:

```
[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over Level-Zero, Intel(R) Arc(TM) A770 Graphics 12.55.8 [1.3.29735+27]
[level_zero:gpu][level_zero:1] Intel(R) oneAPI Unified Runtime over Level-Zero, Intel(R) UHD Graphics 730 12.2.0 [1.3.29735+27]
[opencl:cpu][opencl:0] Intel(R) OpenCL, 13th Gen Intel(R) Core(TM) i5-13400 OpenCL 3.0 (Build 0) [2025.20.8.0.06_160000]
[opencl:gpu][opencl:1] Intel(R) OpenCL Graphics, Intel(R) Arc(TM) A770 Graphics OpenCL 3.0 NEO  [24.39.31294]
[opencl:gpu][opencl:2] Intel(R) OpenCL Graphics, Intel(R) UHD Graphics 730 OpenCL 3.0 NEO  [24.39.31294]
```

- **Nvidia GPU**

Similarly, user targeting Nvidia GPUs should expect at least one SYCL-CUDA device [`cuda:gpu`] as below:

```
[opencl:acc][opencl:0] Intel(R) FPGA Emulation Platform for OpenCL(TM), Intel(R) FPGA Emulation Device OpenCL 1.2  [2023.16.12.0.12_195853.xmain-hotfix]
[opencl:cpu][opencl:1] Intel(R) OpenCL, Intel(R) Xeon(R) Gold 6326 CPU @ 2.90GHz OpenCL 3.0 (Build 0) [2023.16.12.0.12_195853.xmain-hotfix]
[cuda:gpu][cuda:0] NVIDIA CUDA BACKEND, NVIDIA A100-PCIE-40GB 8.0 [CUDA 12.5]
```

- **AMD GPU**

For AMD GPUs we should expect at least one SYCL-HIP device [`hip:gpu`]:

```
[opencl:cpu][opencl:0] Intel(R) OpenCL, 12th Gen Intel(R) Core(TM) i9-12900K OpenCL 3.0 (Build 0) [2024.18.6.0.02_160000]
[hip:gpu][hip:0] AMD HIP BACKEND, AMD Radeon PRO W6800 gfx1030 [HIP 60140.9]
```

### II. Build llama.cpp

HTTPS downloads, including Hugging Face models, require OpenSSL development libraries at build time. See the [build prerequisites](../build.md) for installation commands. If OpenSSL is not found, the build can still complete without HTTPS support.

#### Intel GPU

```sh
./examples/sycl/build.sh
```

or

```sh
# Export relevant ENV variables
source /opt/intel/oneapi/setvars.sh

# Option 1: Use FP32 (recommended for better performance in most cases)
cmake -B build -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx

# Option 2: Use FP16
cmake -B build -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_SYCL_F16=ON

# build all binary
cmake --build build --config Release -j -v
```

It is possible to come across some precision issues when running tests that stem from using faster
instructions, which can be circumvented by setting the environment variable `SYCL_PROGRAM_COMPILE_OPTIONS`
as `-cl-fp32-correctly-rounded-divide-sqrt`

#### Nvidia GPU

The SYCL backend depends on [oneMath](https://github.com/uxlfoundation/oneMath) for Nvidia and AMD devices.
By default it is automatically built along with the project. A specific build can be provided by setting the CMake flag `-DoneMath_DIR=/path/to/oneMath/install/lib/cmake/oneMath`.

```sh
# Build LLAMA with Nvidia BLAS acceleration through SYCL
# Setting GGML_SYCL_DEVICE_ARCH is optional but can improve performance
GGML_SYCL_DEVICE_ARCH=sm_80 # Example architecture

# Option 1: Use FP32 (recommended for better performance in most cases)
cmake -B build -DGGML_SYCL=ON -DGGML_SYCL_TARGET=NVIDIA -DGGML_SYCL_DEVICE_ARCH=${GGML_SYCL_DEVICE_ARCH} -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DDNNL_DIR=/path/to/oneDNN/build-nvidia/install/lib/cmake/dnnl

# Option 2: Use FP16
cmake -B build -DGGML_SYCL=ON -DGGML_SYCL_TARGET=NVIDIA -DGGML_SYCL_DEVICE_ARCH=${GGML_SYCL_DEVICE_ARCH} -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_SYCL_F16=ON -DDNNL_DIR=/path/to/oneDNN/build-nvidia/install/lib/cmake/dnnl

# build all binary
cmake --build build --config Release -j -v
```

It is possible to come across some precision issues when running tests that stem from using faster
instructions, which can be circumvented by passing the `-fno-fast-math` flag to the compiler.

#### AMD GPU

The SYCL backend depends on [oneMath](https://github.com/uxlfoundation/oneMath) for Nvidia and AMD devices.
By default it is automatically built along with the project. A specific build can be provided by setting the CMake flag `-DoneMath_DIR=/path/to/oneMath/install/lib/cmake/oneMath`.

```sh
# Build LLAMA with rocBLAS acceleration through SYCL

## AMD
# Use FP32, FP16 is not supported
# Find your GGML_SYCL_DEVICE_ARCH with rocminfo, under the key 'Name:'
GGML_SYCL_DEVICE_ARCH=gfx90a # Example architecture
cmake -B build -DGGML_SYCL=ON -DGGML_SYCL_TARGET=AMD -DGGML_SYCL_DEVICE_ARCH=${GGML_SYCL_DEVICE_ARCH} -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx

# build all binary
cmake --build build --config Release -j -v
```

### III. Run the inference

#### Retrieve and prepare model

You can refer to the general [*Prepare and Quantize*](README.md#prepare-and-quantize) guide for model preparation, or download an already quantized model like [llama-2-7b.Q4_0.gguf](https://huggingface.co/TheBloke/Llama-2-7B-GGUF/resolve/main/llama-2-7b.Q4_0.gguf?download=true) or [Meta-Llama-3-8B-Instruct-Q4_0.gguf](https://huggingface.co/aptha/Meta-Llama-3-8B-Instruct-Q4_0-GGUF/resolve/main/Meta-Llama-3-8B-Instruct-Q4_0.gguf).

##### Check device

1. Enable oneAPI running environment

```sh
source /opt/intel/oneapi/setvars.sh
```

2. List devices information

Similar to the native `sycl-ls`, available SYCL devices can be queried as follow:

```sh
./build/bin/llama-ls-sycl-device
```

This command will only display the selected backend that is supported by SYCL. The default backend is level_zero. For example, in a system with 2 *intel GPU* it would look like the following:
```
found 2 SYCL devices:

|  |                  |                                             |Compute   |Max compute|Max work|Max sub|               |
|ID|       Device Type|                                         Name|capability|units      |group   |group  |Global mem size|
|--|------------------|---------------------------------------------|----------|-----------|--------|-------|---------------|
| 0|[level_zero:gpu:0]|               Intel(R) Arc(TM) A770 Graphics|       1.3|        512|    1024|     32|    16225243136|
| 1|[level_zero:gpu:1]|                    Intel(R) UHD Graphics 770|       1.3|         32|     512|     32|    53651849216|
```

#### Choose level-zero devices

`ONEAPI_DEVICE_SELECTOR` uses the `backend:devices` syntax. The device list is
comma-separated; semicolons separate independent filters/backends. The
`[level_zero:gpu:0]` strings printed by `llama-ls-sycl-device` are display IDs,
not valid `ONEAPI_DEVICE_SELECTOR` values.

|Chosen Device ID|Setting|
|-|-|
|0|`export ONEAPI_DEVICE_SELECTOR="level_zero:0"` or no action|
|1|`export ONEAPI_DEVICE_SELECTOR="level_zero:1"`|
|All level-zero GPUs|`export ONEAPI_DEVICE_SELECTOR="level_zero:gpu"`|
|0 & 1|`export ONEAPI_DEVICE_SELECTOR="level_zero:0,1"`|

#### Execute

Choose one of following methods to run.

1. Script

- Use device 0:

```sh
./examples/sycl/run-llama2.sh 0
# OR
./examples/sycl/run-llama3.sh 0
```
- Use multiple devices:

```sh
./examples/sycl/run-llama2.sh
# OR
./examples/sycl/run-llama3.sh
```

2. Command line
Launch inference

There are two device selection modes:

- Single device: Use one device assigned by user. Default device id is 0.
- Multiple devices: Automatically choose the devices with the same backend.

In two device selection modes, the default SYCL backend is level_zero, you can choose other backend supported by SYCL by setting environment variable ONEAPI_DEVICE_SELECTOR.

| Device selection | Parameter                              |
|------------------|----------------------------------------|
| Single device    | --split-mode none --main-gpu DEVICE_ID |
| Multiple devices | --split-mode layer (default)           |

Examples:

- Use device 0:

```sh
ZES_ENABLE_SYSMAN=1 ./build/bin/llama-completion -no-cnv -m models/llama-2-7b.Q4_0.gguf -p "Building a website can be done in 10 simple steps:" -n 400 -e -ngl 99 -sm none -mg 0 --load-mode auto
```

- Use multiple devices:

```sh
ZES_ENABLE_SYSMAN=1 ./build/bin/llama-completion -no-cnv -m models/llama-2-7b.Q4_0.gguf -p "Building a website can be done in 10 simple steps:" -n 400 -e -ngl 99 -sm layer --load-mode auto
```

*Notes:*

- Upon execution, verify the selected device(s) ID(s) in the output log, which can for instance be displayed as follow:

```sh
detect 1 SYCL GPUs: [0] with top Max compute units:512
```
Or
```sh
use 1 SYCL GPUs: [0] with Max compute units:512
```

User can use the device management in [docs/multi-gpu.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md), like parameter `--device SYCL0,SYCL1` to assign one or more devices.

> **Fork caveat (this machine's topology):** the B70 and B50 have **no direct
> P2P path** (different CPU root ports, no shared PCIe switch — see `CLAUDE.md`
> "Patched compute-runtime & P2P topology"), so a multi-device `--device
> SYCL0,SYCL1` run silently host-bounces all cross-device traffic rather than
> running device-to-device. Expect roughly halved throughput versus one card.

## Windows

### I. Setup Environment

1. Install GPU driver

Intel GPU drivers instructions guide and download page can be found here: [Get Intel GPU Drivers](https://www.intel.com/content/www/us/en/products/docs/discrete-gpus/arc/software/drivers.html).

2. Install Visual Studio

If you already have a recent version of Microsoft Visual Studio, you can skip this step. Otherwise, please refer to the official download page for [Microsoft Visual Studio](https://visualstudio.microsoft.com/).

3. Install Intel® oneAPI Toolkit

SYCL backend depends on:
  - Intel® oneAPI DPC++/C++ compiler/running-time.
  - Intel® oneAPI DPC++/C++ library (oneDPL).
  - Intel® oneAPI Deep Neural Network Library (oneDNN).
  - Intel® oneAPI Math Kernel Library (oneMKL).

a. Install the toolkit

It's recommended to install the [Intel® oneAPI Toolkit](https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit.html).
Alternatively, users can install **Intel® Deep Learning Essentials** + **oneDNN** to provide the necessary libraries with lesser size.

Please follow the instructions for downloading and installing the Toolkit for Windows, and preferably keep the default installation values unchanged, notably the installation path *(`C:\Program Files (x86)\Intel\oneAPI` by default)*.

Following guidelines/code snippets assume the default installation values. Otherwise, please make sure the necessary changes are reflected where applicable.

b. Enable oneAPI running environment:

- Type "oneAPI" in the search bar, then open the `Intel oneAPI command prompt for Intel 64 for Visual Studio 2022` App.

- On the command prompt, enable the runtime environment with the following:
```
"C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64
```

- if you are using Powershell, enable the runtime environment with the following:

```
cmd.exe "/K" '"C:\Program Files (x86)\Intel\oneAPI\setvars.bat" && powershell'
```

c. Verify installation

In the oneAPI command line, run the following to print the available SYCL devices:

```
sycl-ls.exe
```

There should be one or more *level-zero* GPU devices displayed as **[ext_oneapi_level_zero:gpu]**. Below is example of such output detecting an *intel Iris Xe* GPU as a Level-zero SYCL device:

Output (example):
```
[opencl:acc:0] Intel(R) FPGA Emulation Platform for OpenCL(TM), Intel(R) FPGA Emulation Device OpenCL 1.2  [2023.16.10.0.17_160000]
[opencl:cpu:1] Intel(R) OpenCL, 11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz OpenCL 3.0 (Build 0) [2023.16.10.0.17_160000]
[opencl:gpu:2] Intel(R) OpenCL Graphics, Intel(R) Iris(R) Xe Graphics OpenCL 3.0 NEO  [31.0.101.5186]
[ext_oneapi_level_zero:gpu:0] Intel(R) Level-Zero, Intel(R) Iris(R) Xe Graphics 1.3 [1.3.28044]
```

4. Install build tools

a. Download & install cmake for Windows: https://cmake.org/download/ (CMake can also be installed from Visual Studio Installer)
b. The new Visual Studio will install Ninja as default. (If not, please install it manually: https://ninja-build.org/)


### II. Build llama.cpp

You could download the release package for Windows directly, which including binary files and depended oneAPI dll files.

Choose one of following methods to build from source code.

#### 1. Script

```sh
.\examples\sycl\win-build-sycl.bat
```

#### 2. CMake

On the oneAPI command line window, step into the llama.cpp main directory and run the following:

```
@call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 --force

# Option 1: Use FP32 (recommended for better performance in most cases)
cmake -B build -G "Ninja" -DGGML_SYCL=ON -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=icx  -DCMAKE_BUILD_TYPE=Release

# Option 2: Or FP16
cmake -B build -G "Ninja" -DGGML_SYCL=ON -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=icx  -DCMAKE_BUILD_TYPE=Release -DGGML_SYCL_F16=ON

cmake --build build --config Release -j
```

Or, use CMake presets to build:

```sh
cmake --preset x64-windows-sycl-release
cmake --build build-x64-windows-sycl-release -j --target llama-cli

cmake -DGGML_SYCL_F16=ON --preset x64-windows-sycl-release
cmake --build build-x64-windows-sycl-release -j --target llama-cli

cmake --preset x64-windows-sycl-debug
cmake --build build-x64-windows-sycl-debug -j --target llama-cli
```

#### 3. Visual Studio

You have two options to use Visual Studio to build llama.cpp:
- As CMake Project using CMake presets.
- Creating a Visual Studio solution to handle the project.

**Note**:

All following commands are executed in PowerShell.

##### - Open as a CMake Project

You can use Visual Studio to open the `llama.cpp` folder directly as a CMake project. Before compiling, select one of the SYCL CMake presets:

- `x64-windows-sycl-release`

- `x64-windows-sycl-debug`

*Notes:*
- For a minimal experimental setup, you can build only the inference executable using:

    ```Powershell
    cmake --build build --config Release -j --target llama-cli
    ```

##### - Generating a Visual Studio Solution

You can use Visual Studio solution to build and work on llama.cpp on Windows. You need to convert the CMake Project into a `.sln` file.

If you want to use the Intel C++ Compiler for the entire `llama.cpp` project, run the following command:

```Powershell
cmake -B build -G "Visual Studio 17 2022" -T "Intel C++ Compiler 2025" -A x64 -DGGML_SYCL=ON -DCMAKE_BUILD_TYPE=Release
```

If you prefer to use the Intel C++ Compiler only for `ggml-sycl`, ensure that `ggml` and its backend libraries are built as shared libraries ( i.e. `-DBUILD_SHARED_LIBRARIES=ON`, this is default behaviour):

```Powershell
cmake -B build -G "Visual Studio 17 2022" -A x64 -DGGML_SYCL=ON -DCMAKE_BUILD_TYPE=Release \
      -DSYCL_INCLUDE_DIR="C:\Program Files (x86)\Intel\oneAPI\compiler\latest\include" \
      -DSYCL_LIBRARY_DIR="C:\Program Files (x86)\Intel\oneAPI\compiler\latest\lib"
```

If successful the build files have been written to: *path/to/llama.cpp/build*
Open the project file **build/llama.cpp.sln** with Visual Studio.

Once the Visual Studio solution is created, follow these steps:

1. Open the solution in Visual Studio.

2. Right-click on `ggml-sycl` and select **Properties**.

3. In the left column, expand **C/C++** and select **DPC++**.

4. In the right panel, find **Enable SYCL Offload** and set it to `Yes`.

5. Apply the changes and save.


*Navigation Path:*

```
Properties -> C/C++ -> DPC++ -> Enable SYCL Offload (Yes)
```

Now, you can build `llama.cpp` with the SYCL backend as a Visual Studio project.
To do it from menu: `Build -> Build Solution`.
Once it is completed, final results will be in **build/Release/bin**

*Additional Note*

- You can avoid specifying `SYCL_INCLUDE_DIR` and `SYCL_LIBRARY_DIR` in the CMake command by setting the environment variables:

    - `SYCL_INCLUDE_DIR_HINT`

    - `SYCL_LIBRARY_DIR_HINT`

- Above instruction has been tested with Visual Studio 17 Community edition and oneAPI 2025.3.1. We expect them to work also with future version if the instructions are adapted accordingly.

### III. Run the inference

#### Retrieve and prepare model

You can refer to the general [*Prepare and Quantize*](README.md#prepare-and-quantize) guide for model preparation, or download an already quantized model like [llama-2-7b.Q4_0.gguf](https://huggingface.co/TheBloke/Llama-2-7B-GGUF/blob/main/llama-2-7b.Q4_0.gguf) or [Meta-Llama-3-8B-Instruct-Q4_0.gguf](https://huggingface.co/aptha/Meta-Llama-3-8B-Instruct-Q4_0-GGUF/resolve/main/Meta-Llama-3-8B-Instruct-Q4_0.gguf).

##### Check device

1. Enable oneAPI running environment

On the oneAPI command line window, run the following and step into the llama.cpp directory:
```
"C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64
```

2. List devices information

Similar to the native `sycl-ls`, available SYCL devices can be queried as follow:

```
build\bin\llama-ls-sycl-device.exe
```

This command will only display the selected backend that is supported by SYCL. The default backend is level_zero. For example, in a system with 2 *Intel GPU* it would look like the following:
```
found 2 SYCL devices:
|  |                  |                                             |Compute   |Max compute|Max work|Max sub|               |
|ID|       Device Type|                                         Name|capability|units      |group   |group  |Global mem size|
|--|------------------|---------------------------------------------|----------|-----------|--------|-------|---------------|
| 0|[level_zero:gpu:0]|               Intel(R) Arc(TM) A770 Graphics|       1.3|        512|    1024|     32|    16225243136|
| 1|[level_zero:gpu:1]|                    Intel(R) UHD Graphics 770|       1.3|         32|     512|     32|    53651849216|

```

#### Choose level-zero devices

`ONEAPI_DEVICE_SELECTOR` uses the `backend:devices` syntax. The device list is
comma-separated; semicolons separate independent filters/backends. The
`[level_zero:gpu:0]` strings printed by `llama-ls-sycl-device` are display IDs,
not valid `ONEAPI_DEVICE_SELECTOR` values.

|Chosen Device ID|Setting|
|-|-|
|0|Default option. You may also want to `set ONEAPI_DEVICE_SELECTOR="level_zero:0"`|
|1|`set ONEAPI_DEVICE_SELECTOR="level_zero:1"`|
|All level-zero GPUs|`set ONEAPI_DEVICE_SELECTOR="level_zero:gpu"`|
|0 & 1|`set ONEAPI_DEVICE_SELECTOR="level_zero:0,1"`|

#### Execute

Choose one of following methods to run.

1. Script

```
examples\sycl\win-run-llama-2.bat
```

or

```
examples\sycl\win-run-llama-3.bat
```

2. Command line

Launch inference

There are two device selection modes:

- Single device: Use one device assigned by user. Default device id is 0.
- Multiple devices: Automatically choose the devices with the same backend.

In two device selection modes, the default SYCL backend is level_zero, you can choose other backend supported by SYCL by setting environment variable ONEAPI_DEVICE_SELECTOR.

| Device selection | Parameter                              |
|------------------|----------------------------------------|
| Single device    | --split-mode none --main-gpu DEVICE_ID |
| Multiple devices | --split-mode layer (default)           |

Examples:

- Use device 0:

```
build\bin\llama-completion.exe -no-cnv -m models\llama-2-7b.Q4_0.gguf -p "Building a website can be done in 10 simple steps:\nStep 1:" -n 400 -e -ngl 99 -sm none -mg 0 --load-mode auto
```

- Use multiple devices:

```
build\bin\llama-completion.exe -no-cnv -m models\llama-2-7b.Q4_0.gguf -p "Building a website can be done in 10 simple steps:\nStep 1:" -n 400 -e -ngl 99 -sm layer --load-mode auto
```


Note:

- Upon execution, verify the selected device(s) ID(s) in the output log, which can for instance be displayed as follow:

```sh
detect 1 SYCL GPUs: [0] with top Max compute units:512
```

Or

```sh
use 1 SYCL GPUs: [0] with Max compute units:512
```

User can use the device management in [docs/multi-gpu.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md), like parameter `--device SYCL0,SYCL1` to assign one or more devices.

> **Fork caveat (this machine's topology):** the B70 and B50 have **no direct
> P2P path** (different CPU root ports, no shared PCIe switch — see `CLAUDE.md`
> "Patched compute-runtime & P2P topology"), so a multi-device `--device
> SYCL0,SYCL1` run silently host-bounces all cross-device traffic rather than
> running device-to-device. Expect roughly halved throughput versus one card.

## Environment Variable

#### Build

| Name               | Value                                 | Function                                    |
|--------------------|---------------------------------------|---------------------------------------------|
| GGML_SYCL          | ON (mandatory)                        | Enable build with SYCL code path.           |
| GGML_SYCL_TARGET   | INTEL *(default)* \| NVIDIA \| AMD    | Set the SYCL target device type.            |
| GGML_SYCL_DEVICE_ARCH | Optional (except for AMD)             | Set the SYCL device architecture, optional except for AMD. Setting the device architecture can improve the performance. See the table [--offload-arch](https://github.com/intel/llvm/blob/sycl/sycl/doc/design/OffloadDesign.md#--offload-arch) for a list of valid architectures. |
| GGML_SYCL_F16      | OFF *(default)* \|ON *(optional)*     | Enable FP16 build with SYCL code path. (1.) |
| GGML_SYCL_SUPPORT_XMX | ON *(default)* \|OFF *(Optional)* | Build the code paths that use XMX (DPAS) instructions. Set OFF for AOT builds targeting iGPUs without XMX, which otherwise fail to compile. |
| GGML_SYCL_GRAPH    | ON *(default)* \|OFF *(Optional)*     | Enable build with [SYCL Graph extension](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_oneapi_graph.asciidoc). |
| GGML_SYCL_DNN      | ON *(default)* \|OFF *(Optional)*     | Enable build with oneDNN.                   |
| GGML_SYCL_MMQ_ESIMD | OFF *(default)* \|ON *(optional)* | Compile the opt-in ESIMD Q4_0 mmq kernels (`mmq-esimd.hpp`), selected at run time with `GGML_SYCL_MMQ_ESIMD=<n>`. OFF because ocloc 26.35.39758.11 / IGC 2.41.9 segfault compiling them, which fails every SYCL device link (llama.cpp-xtvl). With it OFF, setting the run-time variable above 0 logs one warning at backend init (whether or not any Q4_0 mmq op is reached) and the regular mmq kernels run. (4.) |
| GGML_SYCL_XMX_EMULATION | OFF *(default)* \|ON *(debug)* | Compute the XMX instructions (ESIMD `dpas`, `joint_matrix`) in software (`xmx-compat.hpp`), so kernels run on devices that lack their XMX shape, e.g. the 8-wide Xe-HPG kernels on Xe2 (see `GGML_SYCL_XMX_EMULATED_HW`); a `joint_matrix` kernel of a sub-group size the device lacks runs on logical sub-groups. Slow. |
| CMAKE_C_COMPILER   | `icx` *(Linux)*, `icx/cl` *(Windows)* | Set `icx` compiler for SYCL code path.      |
| CMAKE_CXX_COMPILER | `icpx` *(Linux)*, `icx` *(Windows)*   | Set `icpx/icx` compiler for SYCL code path. |
| GGML_SYCL_DEVICE_LINK_JOBS | 8 *(default)*                  | Parallel llvm-spirv/ocloc jobs per SYCL device link (`-fsycl-max-parallel-link-jobs`). (2.) |
| GGML_SYCL_OCLOC_CACHE | ON *(default)* \| OFF              | Reuse ocloc binaries for unchanged device images across links. (2.) (3.) |
| GGML_SYCL_DEVICE_LINK_POOL | 2 *(default)*                  | Ninja only: maximum concurrent SYCL device links. (2.) |

1. FP16 is recommended for better prompt processing performance on quantized models. Performance is equivalent in text generation but set `GGML_SYCL_F16=OFF` if you are experiencing issues with FP16 builds.
2. The device link -- libggml-sycl, every test executable that embeds the backend objects, and with `GGML_SYCL_BUILD_XMX_TESTS=ON` the XMX test executables -- is almost all ocloc AOT-compiling ~112 split images per Battlemage target. These three settings change only how those compiles are scheduled and reused, never what they produce. Every device link runs through `ggml/src/ggml-sycl/sycl-device-link.sh`, which also gives it a private `TMPDIR` that it removes on exit. Measured on the libggml-sycl link: 1519 s serial, 643 s with 8 jobs, 27 s with a warm cache. Size the pool by memory: one link peaks at roughly 8 jobs x 1.4 GB. Without the pool, only `ninja -j` (nproc by default) limits how many links start together. `./scripts/sycl-build.sh --dev [target...]` builds only llama-bench, llama-cli, llama-completion and the named targets, which skips the ~48 test-executable device links a bare build pays for.
3. The cache lives in `${GGML_SYCL_OCLOC_CACHE_ROOT:-~/.cache/ggml-sycl-ocloc}`, one directory per toolchain (icpx, ocloc, the IGC libraries and their package versions), so a compiler or driver upgrade never reads an older entry. A hit returns the stored binary bit for bit. **The first variant cached sticks:** IGC's codegen for some images (the ESIMD flash-attention kernels and the MXFP4 MoE DPAS kernels, on ocloc 26.31) differs from one uncached compile to the next, so without the cache every rebuild re-rolls that machine code; with it, the variant stored first is what every later link embeds until the toolchain or that image's SPIR-V changes. To draw a fresh variant, delete the toolchain's cache directory or configure with `-DGGML_SYCL_OCLOC_CACHE=OFF`. `scripts/sycl-device-image-inventory.sh` compares the device images of two builds. On disk, a full libggml-sycl link stores ~190 MB. A link keeps its own toolchain's directory and the most recently used other one (the toolchain a rollback returns to) and removes older ones. Each is capped by NEO at `GGML_SYCL_OCLOC_CACHE_MAX_SIZE` (default 4 GiB), so the cache stays under 8 GiB. When the cache's filesystem has less than `GGML_SYCL_OCLOC_CACHE_MIN_FREE` free (default 4 GiB), a link warns and uses a throwaway cache in its private `TMPDIR` instead, so it compiles every image but adds nothing to the full disk. It does the same when any `IGC_*` regkey or `NEOReadDebugKeys` is set: those change or dump the ISA and no cache key covers the environment, so a cached link would dump nothing, or store a non-default image for every later build. The launcher's variables are listed in `docs/backend/sycl-env-vars.md`.
4. The ESIMD Q4_0 mmq kernels are AOS-only and opt-in: they never run unless `GGML_SYCL_MMQ_ESIMD` is set at run time and the weight is in AOS layout, so default runs are identical with the option OFF. Turn it ON only on a toolchain whose ocloc/IGC compiles them (re-check after a compute-runtime upgrade). The root cause is an IGC bug that only the V3 kernel triggers; the evidence, a standalone reproducer and the upstream issue text are in `docs/backend/igc-2.41-esimd-mmq-crash.md` (llama.cpp-666p).

**ccache `base_dir`: on by default (llama.cpp-vuy0, verified in llama.cpp-7mqd).** `scripts/sycl-build.sh` runs ccache with `base_dir` set to the source tree, so a checkout at another path -- a git worktree -- reuses the compile cache instead of starting cold. `GGML_SYCL_CCACHE_BASE_DIR=0` (or `off`, `false`, `no`) keeps plain ccache; any value other than those and `1`/`on`/`true`/`yes` is an error. It needs ccache 4.8 or newer; with an older ccache, or one whose version cannot be read, the script keeps plain ccache and says so. **The first build after the launcher changes, in either direction, reruns every host compile once per checkout.** The launcher is part of every compile command, so the build reconfigures and ninja reruns every compile. Plain and `base_dir` entries never hit each other, so those reruns miss only where no matching entry exists yet. Switching to `base_dir`, they hit whatever any checkout has stored under `base_dir` for the same sources. Switching back to plain, they hit the tree's own earlier plain entries: a plain build of `ggml-sycl` right after a `base_dir` build of the same tree hit 106 of its 107 cacheable compiles, missing only `ggml.c`, whose commit had changed. A tree with no such entries recompiles cold: the same tree's first-ever plain build hit 0 of 213. Measured on a first build of `ggml-sycl` plus the seven source-reading tests in a fresh worktree, after one other worktree had built the same commit: 206 of the 213 cacheable compiles were direct hits, among them both `ggml-sycl.cpp` compiles (0.4 s and 0.2 s, against 292 s and 238 s for the same two compiles in the first tree's cold build). The seven misses were the tests' own translation units, whose absolute `LLAMA_CPP_SOURCE_ROOT` differs per tree. The build took 99 s, against 464 s for the first tree's all-miss build; the ocloc cache was warm in both. What remains of a hit build is mostly the device links and host load (99-219 s across four hit builds of the same targets), and an uncached device link costs far more (note 2). With plain ccache the same build hit 0 of 213, although a plain build of the same commit at the other path had just stored every entry. The results matched a fresh compile in every check. `libggml-sycl` and every hit object were byte-identical to the other tree's, and so were the device-image inventories. A plain-ccache build of the same commit links the same device images too, so moving to `base_dir` adds no ocloc cache entries. Every object and binary was byte-identical to a `CCACHE_RECACHE=1` rebuild in the second tree, and `strings` found the other tree's path in none of its binaries or objects. The seven source-reading tests, run from a foreign working directory with the other tree moved away, found their sources through `LLAMA_CPP_SOURCE_ROOT`. Six passed. `test-sycl-moe-fusion-noactivation` fails its line-192 source contract identically in a plain build: `abecb785d` moved the identifiers it looks for to `mmvq.cpp` (llama.cpp-ssfo). The device links still run at a new path, because its `build/` has nothing linked yet. They hit the ocloc cache (note 3) wherever a link on this toolchain already stored the same SPIR-V, because that cache is keyed by toolchain and SPIR-V, not by path: `libggml-sycl` linked in 27 s in the fresh worktree, against 643 s uncached. A toolchain upgrade or changed SPIR-V misses in every tree. Some compiles do start cold at a new path. The twelve C++ `ggml-cpu` compiles (icpx with `-march=native`) are never cached: ccache counts them as `internal_error`, logging "Did not find line to hash for -march=native", and runs icpx on the original command line, so `libggml-cpu` keeps the absolute path of the tree that built it (the three C ones, built by icx with the same flag, do hit). The source-reading tests' own translation units always miss, and so does `ggml.c` whenever the commit changes, because it carries `GGML_COMMIT`. ccache applies `base_dir` by passing paths relative to the build directory. It prints diagnostics with absolute paths again (`absolute_paths_in_stderr`, set alongside `base_dir`), so warnings and errors name files that open from anywhere; the cached text stays relative, so hits are unaffected. `__FILE__` and `__builtin_FILE()` stay relative: the built `libggml-sycl` contains `../ggml/src/ggml-sycl/ggml-sycl.cpp`. So `GGML_ABORT` messages read `../ggml/src/ggml-sycl/ggml-sycl.cpp:<line>:`, which the `ggml-sycl\.cpp:[0-9]+:` probe still matches. The kernel profiler and the timeline record their callsites under that relative string, so **captures taken with and without `base_dir` key the same callsite under different strings** -- compare across that boundary by basename and line. Tests that read the source tree at run time locate it through the absolute `LLAMA_CPP_SOURCE_ROOT` their build defines. A `GGML_SYCL_PROFILING_DEBUG` build (`-g`) keeps plain ccache: `base_dir` would make its DWARF include directories relative, which `scripts/parse-sycl-zebin-line-table.py` cannot match against absolute paths.

#### Runtime

| Name              | Value            | Function                                                                                                                  |
|-------------------|------------------|---------------------------------------------------------------------------------------------------------------------------|
| GGML_SYCL_DEBUG   | 0 (default) or 1 | Enable log function by macro: GGML_SYCL_DEBUG                                                                             |
| GGML_SYCL_DISABLE_GRAPH | 0 or 1 (default) | Disable running computations through SYCL Graphs feature. Disabled by default because graph performance isn't yet better than non-graph performance. |
| GGML_SYCL_DISABLE_DNN | 0 (default) or 1 | Disable running computations through oneDNN and always use oneMKL. |
| GGML_SYCL_CPU_OFFLOAD | 0 (default) or 1 | Enable CPU offload dispatch for host-resident layers when a SYCL CPU device is available. |
| GGML_SYCL_CPU_OFFLOAD_ASYNC | 1 (default) or 0 | CPU offload staging sync policy: `1` waits at staging-bank reuse/boundaries, `0` uses eager per-op draining. |
| GGML_SYCL_CPU_DEVICE_SELECTOR | e.g. `opencl:cpu` | Optional override for CPU offload queue selection when `ONEAPI_DEVICE_SELECTOR` does not expose a CPU device. |
| GGML_SYCL_CPU_BATCH_THRESHOLD | integer | Legacy global CPU batch threshold (applies to both PP and TG when set). |
| GGML_SYCL_CPU_BATCH_THRESHOLD_PP | 4 (default) | CPU offload batch threshold for prompt-processing phase. |
| GGML_SYCL_CPU_BATCH_THRESHOLD_TG | 16 (default) | CPU offload batch threshold for decode/token-generation phase. |
| GGML_SYCL_HOST_COMPUTE | 0 (default) or 1 | Use host-pinned compute buffers for CPU-offload activation tensors. Keep `0` for best/stable mixed L0+OpenCL offload throughput; `1` is opt-in for debugging/experiments. |
| GGML_SYCL_CPU_STAGING_GROW_GRANULARITY_KB | 256 (default) | CPU offload staging growth granularity in KiB (larger value reduces realloc churn at the cost of extra headroom). |
| GGML_SYCL_CPU_OFFLOAD_VECDOT_MIN_WORK | 512 (default) | Minimum vec_dot output work (`N*M`) required before enabling TBB parallelization in CPU offload `MUL_MAT`. |
| GGML_SYCL_CPU_OFFLOAD_VECDOT_MIN_ROWS_PER_TASK | 4 (default) | Minimum rows-per-task grain for TBB partitioning in CPU offload vec_dot path. |
| GGML_SYCL_CPU_OFFLOAD_VECDOT_TASKS_PER_THREAD | 2 (default) | Target number of TBB vec_dot tasks per CPU thread in the offload path. |
| GGML_SYCL_OFFLOAD_STATS | 0 (default) or 1 | Emit per-graph offload summary counters (`wait_count`, alloc counts, pool hit/miss, transfer counts/bytes, CPU/GPU dispatch counts, transition wait/elide counts). |
| GGML_SYCL_OFFLOAD_LOCALITY | 1 (default) or 0 | Enable locality smoothing for CPU/GPU offload planning to reduce ping-pong segments. |
| GGML_SYCL_OFFLOAD_HYSTERESIS | phase-aware default (PP=3, TG=2) | Minimum segment length before flipping domain in locality smoothing. |
| GGML_SYCL_OFFLOAD_CROSS_COST | phase-aware default (PP=2, TG=1) | Additional penalty for short CPU segments when locality smoothing is enabled. |
| GGML_SYCL_OFFLOAD_BOUNDARY_WAIT_BYTES | 1048576 (default) | In async offload mode, only force GPU→CPU boundary queue wait when tracked boundary bytes are at least this threshold. |
| GGML_SYCL_OFFLOAD_PLAN_DUMP | 0 (default) or 1 | Dump CPU/GPU segment plan, boundary count, and estimated boundary bytes for each graph. |
| GGML_SYCL_MOE_PHASE_MATERIALIZE | unset (automatic), 0, or 1 | Automatically switch planner-owned MXFP4 gate/up tensors from PP-safe SOA to decode XMX_TILED only when the placement plan recorded PP SOA promotion and the device reports XMX INT8 support. Per-tensor role/shape/residency checks remain fail-closed. Set `0` to disable the automatic phase switch or `1` to force the diagnostic path. |
| GGML_SYCL_MOE_PHASE_BULK_XMX | unset (automatic), 0, or 1 | Use whole-tensor XMX materialization for the automatic phase route. Complete gate/up pairs must be available together; a failed conversion demotes the pair and attempts to restore SOA. Set `0` to force the slower per-expert diagnostic path or `1` to force bulk materialization. The grouped-decode diagnostic may still require bulk materialization independently. |
| GGML_SYCL_MOE_DOWN_SUM_DIRECT | 0 (default) or 1 | Experimental direct down-projection weighted-sum path. It remains opt-in because the current B50 ordered ablation added less than 5% TG and its down-bias artifact ownership still requires promotion-grade validation. |
| GGML_SYCL_MOE_GATEUP_SINGLE_XMX | 0 (default) or 1 | Experimental GPT-OSS MXFP4 gate/up proof mode. Requires gate/up experts to use one persistent `GGML_LAYOUT_XMX_TILED` VRAM layout consumed by both PP and TG. No persistent SOA gate/up duplicate and no per-token gate/up prepack are allowed. Parser validation must include `--require-single-xmx-gateup --forbid-gateup-soa-fallback`. Lead-only non-dry-run B50/B580/model validation is required before promotion; workers must use dry-run-only gates. |
| GGML_SYCL_MOE_GATEUP_M2_TG1_INDEX | 0 (default) or 1 | Default-off GPT-OSS MXFP4 decode-only proof knob for the packed-Q8 M2 gate/up route. When enabled, it specializes `mxfp4.gateup.xmx_tiled_dpas_m2` indexing for `n_tokens == 1`; it must not affect prompt processing or authorize V2, bundle4, M4, prefetch, direct-q8, or default-on behavior without lead-owned correctness and throughput evidence. |
| GGML_SYCL_MOE_DOWN_Q8_DPAS_TILE | unset (default is OFF), `tile2`, or `tile4` | Experimental/default-off GPT-OSS MXFP4 decode-only down Q8 DPAS tile candidate. Task 7 validation rejected default-on promotion: count gates passed, but neither tile met end-to-end TG or named-kernel performance criteria. |
| GGML_SYCL_DMA_SLICE_MB | 1024 (default) | Unified-cache DMA streaming slice size in MB (aligned to row size). |
| GGML_SYCL_DMA_BUFFERS | 2 (default) | Unified-cache DMA streaming buffer count (staging buffers). Alias: `GGML_SYCL_DMA_SLICES`. |
| GGML_SYCL_DMA_RESERVE_MB | (auto) | VRAM headroom reserved for DMA staging buffers; overrides slice/buffer-derived default. |
| GGML_SYCL_SET_TENSOR_STREAM_FENCE | 0 (default) or 1 | In `set_tensor`, wait only on the current stream before host copy (safer than no fence, cheaper than global drain). |
| GGML_SYCL_SET_TENSOR_GLOBAL_DRAIN | 0 (default) or 1 | In `set_tensor`, force legacy global queue drain before host copy. Mainly for debugging/bisecting. |
| GGML_SYCL_COPY_TO_DEVICE_SYNC | 0 (default) or 1 | Force legacy synchronous `copy_to_device_async` behavior for bringup/debug. |
| GGML_SYCL_GRAPH_EVICTION_TIMEOUT | 10 (default) or positive integer | Seconds a cached SYCL graph can go unused before it is evicted. Checked on a sweep that runs every half of this timeout. |
| GGML_SYCL_UPLOAD_STAGING_SLOTS | 4 (default) or non-negative integer | Number of 8 MiB pinned host slots used to stage tensor uploads (model loading), so the host copy of one slot overlaps the transfer of the previous one. Set to 0 to use the old path: a malloc'd bounce buffer and a blocking copy per tensor. |
| GGML_SYCL_FA_DPAS | 0 (default) or 1 | Run flash attention over a q4_0 or q8_0 KV cache (`-ctk q4_0 -ctv q4_0` or `-ctk q8_0 -ctv q8_0`) on the XMX (DPAS) kernel. Opt-in in this fork (upstream defaults it on); the scope, the conditions under which it is admitted and its diagnostics are in [sycl-env-vars.md](sycl-env-vars.md). |
| GGML_SYCL_ENABLE_XMX_ESIMD | 0 or 1 (default) | Use the XMX (DPAS) multi-column mat-vec kernels for reordered Q2_K to Q6_K and Q8_0 weights on Xe2 GPUs. Speeds up speculative decoding and short prompt batches. |
| GGML_SYCL_XMX_MAX_COLS | non-negative integer, 80 (default) | Most activation columns (batch size) the `GGML_SYCL_ENABLE_XMX_ESIMD` kernels take; wider batches use the other mat-mul kernels. A larger value keeps XMX for bigger batches (as repeated launches), `0` never uses it. |
| GGML_SYCL_XMX_GLU_MAX_COLS | 0 to 16, 16 (default) | Most columns the fused gate and up XMX kernel takes; wider batches run gate and up as separate mat-vecs. 16 is the most the kernel is built for, larger values are clamped to 16 and `0` turns the fused kernel off. |
| GGML_SYCL_XMX_GATHER_TYPES | decimal bitmask, all bits set (default) | Weight formats that may use the XMX dequant-GEMM paths, which dequantize weights straight into the XMX tiles. This speeds up prompt processing of MoE models on GPUs with XMX units (Arc A- and B-series, Arc Pro, Data Center GPU Max), for example pp512 of Qwen3-30B-A3B UD-IQ3_XXS by about 50% on an Arc Pro B60. Bits:<br>* 1: IQ4_NL, 2: IQ3_S, 4: IQ4_XS, 8: IQ3_XXS, 16: IQ2_XXS, 32: IQ2_XS, 64: IQ2_S, 128: IQ1_S, 256: IQ1_M<br>* 512: Q8_0, 1024: Q4_K, 2048: Q5_K, 4096: Q6_K, 8192: Q2_K, 16384: Q3_K (MoE `MUL_MAT_ID` only)<br>Add values to combine them, for example `3` for IQ4_NL and IQ3_S; `0` disables the paths. A set bit does not force the path: batches of more than 64 tokens per expert use the library GEMM unless the device schedule width heuristic is overridden with `GGML_SYCL_MMID_SCHED=3`. Row lengths must be a multiple of 256 (32 for IQ4_NL and Q8_0). |
| GGML_SYCL_MMID_ESIMD | 0, 1 (default), 2 | The `MUL_MAT_ID` grouped XMX dequant-GEMM as an ESIMD kernel that dequantizes the weights straight into the `dpas` register operands, with no shared local memory image of them, from either weight layout (the per-expert reorder or the canonical blocks). q8_0, iq4_nl, iq4_xs, iq3_s, iq3_xxs and q2_K to q6_K. It stands in for the 8x16x16 sub-group-16 combination of f16 or bf16 (Xe2, Xe-HPC) and for the 8x8x16 sub-group-8 one (Xe-HPG: Arc A-series, ARL-H; there it works on 16 rows a thread and reads with 1D block loads, since that architecture has half the register file and no 2D block loads); while it is on, a grouped call whose weight type it covers is moved to that combination from any other shape of its type and sub-group size, whatever `GGML_SYCL_XMX_GATHER_SHAPES` allows, because the shape bits choose among `joint_matrix` tiles and the ESIMD kernel tiles on its own. A call it declines runs that combination's `joint_matrix` kernel. 0 uses the `joint_matrix` kernel, 1 the ESIMD one, 2 the ESIMD one summing K in the `joint_matrix` kernel's order (bit-identical output for f16; slower). In an AOT build `grf_size<256>` does not reach an ESIMD kernel; only the `-ze-opt-enable-auto-large-GRF-mode` device link option does, and the CMake build applies it to the Q4_K prompt library (`libggml-sycl-prompt`) alone, so this kernel keeps the default 128-register file (a JIT build was not measured). Not built with `GGML_SYCL_SUPPORT_XMX=OFF`. |
| GGML_SYCL_XMX_EMULATED_HW | decimal bitmask, 0 (default) | In a `GGML_SYCL_XMX_EMULATION` build (ignored otherwise), adds the XMX combinations of other architectures to the device's own, so `GGML_SYCL_XMX_GATHER_SHAPES` can pick their kernels on this device: 1: Xe-HPG (Arc A-series, ARL-H; the sub-group-8 combinations), 2: Xe2, Xe3, Xe-HPC (the sub-group-16 ones). The device's own combinations stay available, so 0 is the real device. Example, the Xe-HPG f16 kernel on Xe2: `GGML_SYCL_XMX_EMULATED_HW=1 GGML_SYCL_XMX_GATHER_SHAPES=16`. |
| GGML_SYCL_XMX_GATHER_SHAPES | decimal bitmask, 255 (default) | XMX `joint_matrix` combinations the paths of `GGML_SYCL_XMX_GATHER_TYPES` may use; the operand type comes from `GGML_SYCL_DYNAMIC_PRECISION` and the best supported combination is picked automatically (logged as `fg_pick_combo`). Bits:<br>* Xe2, Xe3, Xe-HPC: 1: f16 8x16x16, 2: f16 16x16x16, 4: f16 32x64x16, 8: f16 32x64x32, 32: tf32 8x16x8, 64: bf16 8x16x16<br>* Xe-HPG (Arc A770, ARL-H): 16: f16 8x8x16, 128: bf16 8x8x16<br>Clear a bit to exclude a combination, or set a single bit to force one for testing. |
| GGML_SYCL_DYNAMIC_PRECISION | `F16` (default with `GGML_SYCL_F16=ON`), `BF16`, `TF32` or `F32` (default otherwise) | Operand type of the XMX dequant-GEMM paths (`GGML_SYCL_XMX_GATHER_TYPES`); accumulation is always f32. `F16` is the fastest, but activations above 65504 overflow. `BF16` keeps the f32 range at a 7-bit mantissa, `TF32` keeps the range and the f16 mantissa but is about 30% slower and needs Xe2, Xe3 or Xe-HPC, and `F32` turns the XMX paths off. Ops that request a higher src1 precision ([TAG_GGML_PREC]) get it regardless of this setting. |
| GGML_SYCL_DYNAMIC_REQUIRED_PRECISION | `F32` (default), `TF32`, `BF16` or `F16` | Lowest type the XMX paths may use for an op that requests an F32 src1, such as Mistral 4 `ffn_down_exps`. The default runs such ops on the library f32 GEMM; `TF32` or `BF16` trade mantissa for speed while keeping the f32 range. `F16` ignores the request and can overflow; it is meant for testing only. |
| GGML_SYCL_MMVQ_WIDE | 0 or 1 (default) | Use the wide-load variant of the reordered Q8_0 mat-vec kernel, which reads four contiguous dwords per operand instead of one value at a time. Set to 0 to fall back to the per-value loads. Only affects Q8_0 weights in the reordered layout. |
| ZES_ENABLE_SYSMAN | 0 (default) or 1 | Support to get free memory of GPU by sycl::aspect::ext_intel_free_memory.<br>Recommended to use when --split-mode = layer |
| UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS | 0 (default) or 1 | Support malloc device memory more than 4GB.|

### MXFP4 MoE TG Microbench Suite

`sycl-mxfp4-moe-bench` is a synthetic research tool for B50 GPT-OSS MXFP4 token-generation route screening. It does not change llama runtime dispatch and is worker-safe only when used in `--dry-run` mode.

Worker-safe smoke commands:

```bash
./scripts/sycl-build.sh sycl-mxfp4-moe-bench
python3 scripts/run-sycl-mxfp4-tg-microbenches.py --dry-run --out-dir /tmp/mxfp4_tg_dryrun
python3 scripts/parse-sycl-mxfp4-tg-bench.py /tmp/mxfp4_tg_dryrun/baseline.jsonl --require-route baseline
```

Lead-only non-dry-run and model validation are documented in activation/mxfp4-tg-microbench-lead-validation.md.

## Memory placement

SYCL builds use the unified cache as the memory placement authority. Model
weights, KV cache, pinned host memory, and backend-visible SYCL buffers must be
placed by the unified cache planner or by SYCL buffer types that delegate to it.

The generic llama.cpp fit path (`-fit`, `--fit-target`, and `--fit-ctx`) is
disabled for SYCL builds. That path rewrites `n_gpu_layers`, tensor split, and
tensor buffer overrides before model loading, which duplicates and can conflict
with unified cache placement. In SYCL builds, common initialization ignores
`-fit on`, `llama-bench` ignores `--fit-target`/`--fit-ctx`, and direct calls to
`common_fit_params()` return without modifying placement parameters.

#### Flash Attention oneDNN Layout Policy

The SYCL flash-attention oneDNN path uses the oneDNN Graph SDPA pattern
`MatMul(Q,K^T) -> Divide(scale) -> Add(mask) -> SoftMax -> MatMul(V)`.
The direct path is enabled only when tensor metadata can be represented safely
as oneDNN strided logical tensors:

- MHA uses 4-D logical tensors `(batch, heads, seq, head_dim)`.
- GQA/MQA uses 5-D logical tensors `(batch, kv_heads, head_repetition, seq, head_dim)`.
- Q/K/V must be f16, mask must be f16 or f32, `head_dim <= 512`, no attention sinks,
  no logit softcap, no FP8 KV, no multi-sequence batch, tensor batch must be the
  proven batch-1 descriptor class, K/V must not use paged layouts, and the query
  must have at least `GGML_SYCL_FA_ONEDNN_MIN_NCOLS` rows (default `2`; one row
  is decode and stays on the decode kernels).
- Direct GQA/MQA additionally requires the physical K/V token stride to match
  `head_dim`. If `nc_stride != head_dim`, the planner marks the shape as
  `MATERIALIZE_REQUIRED` and repacks K/V into dense f16 device buffers before
  oneDNN execute. Allocation or repack failure still falls back to native FA.
- oneDNN's GQA example (`/opt/intel/oneapi/dnnl/2025.3/share/doc/dnnl/examples/gqa.cpp`)
  defines 5-D GQA as Q/output `(mb, kv_heads, head_rep, seq, head_size)`,
  K/V `(mb, kv_heads, 1, seq, head_size)`, score
  `(mb, kv_heads, head_rep, seq, seq)`, and mask `(mb, 1, 1, 1, seq)`.
  The SYCL backend follows that rank/order while using explicit strides for
  GGML storage.

`GGML_SYCL_FA_FORCE_PATH=onednn` is diagnostic for unsupported layouts: it prints
the planner reason and falls back instead of bypassing safety. For proven
MATERIALIZE_REQUIRED GQA/MQA shapes it exercises the materialized oneDNN path.

⚠️ **`GGML_SYCL_FA_ONEDNN_ALLOW` does not exist.** This paragraph used to end
"`GGML_SYCL_FA_ONEDNN_ALLOW` does not override the layout planner", which reads
as though the name were a live but ineffective knob. `3c8f296fd` (2026-05-15)
removed the `getenv("GGML_SYCL_FA_ONEDNN_ALLOW")` bypass; setting the name today
is a no-op. The variable that does exist is **`GGML_SYCL_FA_ONEDNN`** (default
ON, `=0` disables), and disabling it costs roughly 39% of Mistral PP512 on the
B50. Corrected history, with the interleaved paired A/B behind that figure, is
in `docs/backend/sycl-perf-baselines.md` ("Historical — Arc Pro B50, ECC
disabled", RETIRED-2026-08-08 note), which named this line as one it could not
reach.

Token-generation decode uses a separate native FA policy. The conservative
safe-decode fallback remains available, but the default now bypasses it for
single-query f16 descriptor classes with an integral Q-head/KV-head ratio. The
ESIMD f16 decode kernel implements stateless attention modifiers directly:
attention sinks, logit softcap, and ALiBi bias may use the fast path. FP8 KV,
paged K/V, multi-sequence routing/IDs, and multi-token decode remain on the
conservative path until those address/ownership variants have separate proof.
`GGML_SYCL_FA_SAFE_DECODE=1` forces the fallback for debugging, and
`GGML_SYCL_FA_SAFE_DECODE=0` disables the safe-decode gate entirely for A/B
testing. `GGML_SYCL_FA_DISPATCH_DEBUG=1` prints the selected decode kernel
(`esimd_f16`, `vec_f16`, `tile_f16`, `xmx_*`, or `onednn`) and the fast-decode
eligibility bit.

On B580 with Mistral 7B Q4_0, build `5b206c499-dirty`, the fixed default
`-fa 1` policy measured PP512 `2173.92 +/- 10.01` tok/s and TG128
`88.42 +/- 0.47` tok/s. The deterministic completion gate also produced the
expected `1, 2, 3, ..., 10` sequence while default decode selected `esimd_f16`.
Logs for that validation were `/tmp/kkxtv7.7-default-fa-completion.log` and
`/tmp/kkxtv7.7-default-fa-pp512-tg128.log`.

On B50 with GPT-OSS 20B MXFP4, build `5b206c499-dirty`, a decode-focused
`-p 1 -n 16 -fa 1` run selected `esimd_f16` with `fast_esimd_safe=1` for the
sinks+softcap decode path and measured TG16 `14.65 +/- 0.05` tok/s. The full
PP512/TG128 GPT-OSS B50 benchmark is currently blocked before decode by a
separate MoE CPU expert host-zone allocation abort in `MUL_MAT_ID`; see
`/tmp/kkxtv7.7-gptoss20b-b50-fa-op-relax-pp512-tg128.log`.

`GGML_SYCL_MOE_GATEUP_SINGLECOL=1` is an experimental GPT-OSS MXFP4 TG-only
gate/up candidate. It remains default-off: JD32 synthetic proof on B50 showed
`singlecol` rows were numerically exact but slower than the packed-Q8 M2
synthetic baseline, so full-model promotion was skipped. Promotion would still
require exact count correctness, `fatal.total 0`, `PP512 >= 1200`, `TG128 >=
45`, `singlecol-gateup` route evidence, and gate/up profile `<= 4.2 ms`. This
flag does not authorize prompt XMX or persistent duplicate gate/up layouts.

A same-expert multi-RHS MXFP4 gate/up benchmark-only candidate was also
rejected before runtime wiring. B50 synthetic rows validated exactly, but
`mxfp4_pair_glu_xmx_tiled_multirhs_n2_r8` measured `605.034755 us` and
`mxfp4_pair_glu_xmx_tiled_multirhs_n4_r8` measured `1323.299220 us` versus the
packed-Q8 M2 baseline at `235.588515 us`. No production
`GGML_SYCL_MOE_GATEUP_MULTIRHS` route is authorized or wired; the benchmark
result does not authorize role-column gate/up fusion or persistent duplicate
gate/up layouts.

The benchmark-only `XMX_TILED_V2` aligned-payload MXFP4 gate/up layout candidate
was rejected before runtime wiring. On B50, `/tmp/v2_gateup_synth.jsonl` showed
the current packed-Q8 M2 synthetic baseline at `237.084865 us` with
`max_abs_error=0.000000`, while
`mxfp4_pair_glu_xmx_tiled_v2_packed_r8_m2_sparse32_bias` validated exactly but
measured `251.179255 us` with `max_abs_error=0.000000`, missing the `<= 188.47
us` continue gate. Launch-timing diagnostics then showed non-device launch/drain
overhead at only `3.19%` of raw summed gate/up time, and host-only expert
histogram diagnostics produced no histogram lines in the canonical single-stream
B50 run because `ids_host` was not available. No V2 runtime route, graphlet
promotion, grouped-reuse route, or persistent duplicate gate/up layout is
authorized by this evidence.

The benchmark-only `bundle4` MXFP4 gate/up layout candidate was also rejected
for runtime follow-up after lead-owned synthetic and VTune checks in
`/tmp/sycl_mxfp4_gateup_bundle4_20260701_152716`. It was exact, but only
`1.14%` faster than the refreshed packed-Q8 M2 baseline: baseline
`274.483888 us`, V2 `282.588609 us`, and bundle4 `271.363688 us`, all with
`max_abs_error=0.000000`. VTune instruction-count mode reported baseline
`100224000` GPU instructions and bundle4 `101151360`; both had spill memory
`0`, `SIMD Utilization(%)=91.3`, `dpas.8x8=4`, and `send.ugm=65` from ocloc
assembly summaries. VTune stdout labeled the GPU as `Battlemage G21 [Arc B580]`
despite the process running with `ONEAPI_DEVICE_SELECTOR=level_zero:1`, so this
record uses the VTune data only for relative instruction/disassembly evidence
and does not make B50-specific absolute VTune claims. Decision:
`bundle4-rejected`; no runtime route, default-on behavior, production promotion,
graphlet route, or persistent duplicate gate/up layout is authorized by this
evidence.

A follow-up benchmark-only bundle4 opportunity pass added a non-bias route,
full-group A loads, and vectorized full-tile bias/output stores, then recorded
lead-owned evidence in
`/tmp/sycl_mxfp4_bundle4_opportunities_20260701_221449`. All synthetic rows were
exact, but the fastest route still missed the `10%` runtime-followup gate:
packed-Q8 M2 sparse/bias baseline `272.495794 us`, non-bias bundle4
`249.225306 us` (`9.34%` faster), and sparse/bias bundle4 `251.723551 us`
(`8.25%` faster), all with `max_abs_error=0.000000`. VTune compute-extended
active-kernel rows reported XMX-active / read-bandwidth values of `0.0%` /
`0.0 GB/s` for baseline, `0.0%` / `0.0 GB/s` for non-bias bundle4, and `6.9%`
/ `224.411295 GB/s` for sparse/bias bundle4; the zeroed baseline/non-bias rows
are retained as collected evidence but are not overinterpreted. VTune
mem-latency reported active-kernel read latency / estimated GPU cycles of
`318 cycles` / `469561326` for baseline, `526 cycles` / `479885090` for
non-bias bundle4, and `471 cycles` / `432343346` for sparse/bias bundle4. ocloc
assembly summaries kept `dpas.8x8=4` and spill memory `0`; baseline had
`send.ugm=65`, `16` scalar store comments, and no vector-store comments, while
optimized bundle4 had `send.ugm=75`, `16` scalar store comments from the
retained tail fallback, and `2` vector-store comments for the full-tile path.
VTune summaries again labeled
the target as `Battlemage G21 [Arc B580]` despite
`ONEAPI_DEVICE_SELECTOR=level_zero:1` and `target-gpu=0:7:0.0`, so these numbers
are relative benchmark evidence and not B50-specific absolute VTune claims.
Decision: `bundle4-opportunity-rejected`; no runtime route, default-on behavior,
production promotion, graphlet route, or persistent duplicate gate/up layout is
authorized by this evidence.

The planner-owned materialization contract is implemented separately from the
oneDNN execute gate:

- Source K/V are f16 GGML flash-attention views with dimensions
  `[head_dim, kv_tokens, kv_heads, batch]` and byte strides carried by
  `fattn_params`; the executable materialized path is currently limited to
  `batch == 1`.
- Target K/V are dense f16 device buffers on the planned SYCL device with token
  stride `head_dim * sizeof(f16)` and head stride
  `kv_tokens * head_dim * sizeof(f16)`.
- Target allocation ownership is through the unified-cache allocation policy and
  exposed to users as smart `mem_handle` objects. Private FA caches and raw
  untracked cross-device buffers are not valid ownership.
- Materialization is not attempted during SYCL graph recording or for paged K/V;
  native FA handles those cases.
- End-to-end oneDNN consumption of materialized GQA/MQA K/V is enabled only for
  the proven f16 descriptor class above. The output logical tensor is not dense
  `(batch, heads, seq, head_dim)` storage: it writes directly to GGML dst layout
  `[head_dim, heads, seq, batch]`, so the required output strides are
  4-D `{heads * seq * head_dim, head_dim, heads * head_dim, 1}` and 5-D
  `{heads * seq * head_dim, head_rep * head_dim, head_dim, heads * head_dim, 1}`.
  The old dense output descriptor is rejected by the synthetic descriptor test
  because it permutes query/head output and reproduces deterministic corruption.

#### CPU Offload Bench + VTune Harness

Use the helper script to run PP/TG separately with unified-cache CPU offload and optional VTune collection:

```bash
./scripts/sycl-cpu-offload-bench-vtune.sh \
  --model /models/mistral-7b-v0.1.Q4_0.gguf \
  --profile nonstream-cpuoffload
```

Defaults used by the script:
- `ONEAPI_DEVICE_SELECTOR='level_zero:0;opencl:cpu'`
- Unified cache is mandatory; no enable flag is required.
- `GGML_SYCL_CPU_OFFLOAD=1`
- `GGML_SYCL_CPU_OFFLOAD_ASYNC=1`
- `GGML_SYCL_CPU_BATCH_THRESHOLD_PP=4`
- `GGML_SYCL_CPU_BATCH_THRESHOLD_TG=16`
- `GGML_SYCL_VRAM_BUDGET_PCT=25`

The harness reports PP/TG separately and can enforce metric gates:
- `zeMemAllocHost` call count
- `zeEventHostSynchronize` call count
- `ggml_backend_sycl_buffer_set_tensor` CPU time

## Cross-device KV placement contract

This contract applies to hidden-device multi-GPU runs where the SYCL backend may
expose fewer scheduler devices than physical Level Zero GPUs. For example, the
runtime can expose `device_count == 1` to the ggml scheduler while still keeping
`total_gpu_count > device_count` physical GPUs available to the unified cache for
expert, weight, KV, or activation ownership.

The planner is the source of truth for ownership. The `kv_device` and `layer_device` fields have distinct meanings: `layer_device` identifies the
device that should execute a layer's dense work, and `kv_device` identifies the
device that owns that layer's KV roots. A non-negative `kv_device` is a physical
SYCL device ordinal in the unified-cache device namespace, even when that ordinal
is greater than or equal to scheduler-visible `device_count`. Host KV is valid
only when the planner explicitly chooses host placement, an explicit KV-host mode
is enabled, or a documented fail-fast allocation error is being reported.

`SYCL_KV_Tiered` must materialize `cache_k_l*` and `cache_v_l*` root tensors on
the planned owner. Remote device-planned KV must never be represented as ordinary host-pinned fallback. A tensor planned for physical device 1 remains device-owned
by device 1; it is not a host tensor merely because the scheduler currently runs
the graph on device 0.

Smart handles carry this ownership across roots, views, and staging decisions.
The KV root tensor must have an `extra_gpu` smart handle for the planned owner,
and views of that root must resolve through root plus `view_offs` for the
requested device. A view-local raw pointer or stale direct handle is not allowed
to override the root smart-handle owner. If execution needs data on another GPU,
the routing layer must either execute on the KV owner or explicitly stage/migrate
through unified-cache handles.

CPU fallback is invalid for device-planned F16 attention and KV. When F16 attention consumes device-planned KV, code should fail fast with ownership
diagnostics or route the operation to a GPU owner. It must not silently recover
by running CPU attention over host-pinned copies of KV that the planner assigned
to a GPU.

The safe default for hidden-device multi-GPU MoE is expert-mode execution, and hybrid/layer placement remains explicit until cross-device KV routing is implemented. In expert mode, dense activations and KV stay local to the
scheduler-visible GPU while experts use the unified cache across physical GPUs.
Hybrid/layer can assign KV to a hidden physical device and therefore requires
the full ownership and routing contract described here.

Diagnostics for future cross-device KV tasks must report, at minimum, the planned device, materialized owner, buffer type, root extra/smart-handle status, and routing decision for each affected KV layer or F16 attention operation.

## Known Issues

- **An asynchronous SYCL error fails its device's contexts one graph late.** A command that fails after it was
  submitted (a device fault, a host task that throws) is recorded by the backend's async handler for its device; it no
  longer terminates the process. The backend logs `[SYCL-ASYNC-FAILURE]`, and every later `graph_compute` of every
  context on that device that existed before the failure returns `GGML_STATUS_FAILED`, so `llama_decode` returns -3.
  The failure is first seen in `ggml_backend_synchronize`, which cannot return a status, so the outputs of the graph
  that failed (its logits or embeddings, and a token sampled from them) reach the caller before the next
  `llama_decode` reports it. Treat every output read after the error line as invalid, and create a new context: a
  failed context never computes again. A context created after the failure starts clean. A lost device is the
  exception: the process then ends with status 69 (next subsection).

### Exit status 69 after a device loss

When the backend records a lost device, it prints `[SYCL-FATAL] device lost: ...`. From then on the process ends
with status 69 at its next failed SYCL check, or when it exits. A site that cannot continue after a loss ends the
process at once, with its own `[SYCL-FATAL] <function>:` line and the same status. A `ggml_backend_synchronize`
whose drain fails after the loss is such a check: it prints its `[SYCL-SYNC-DIAG]` line and then
`[SYCL-FATAL] SYCL_CHECK failed after a device loss`, before the context's cleanup would drain the lost card. A
drain that fails for any other reason is latched and reported as above, and the process runs on.

No teardown runs on the way out. Only when the process leaves through a normal exit do exit handlers registered after
the loss still run first. On a lost card the driver's teardown can hang, and the process would then hold its memory
and the card until it was killed.

This has consequences for a normal exit after the loss:

- The process exits with status 69, whatever `main` returned or `exit()` was given. This also happens when only a
  start-up probe saw the loss and the run then finished on another card or on the CPU.
- Exit handlers and static destructors that were registered before the loss do not run. That covers the
  application's own and the backend's own, such as the CPU worker shutdown and the end-of-run dumps (the counter
  dump, the alloc-trace dump and the mem-copy census).
- Log lines still queued in the application's logger are lost.
- C stdio streams (`FILE *`) are flushed first, so output already written through them reaches its file. A C++ file
  stream that is still open loses what its buffer holds.

Read status 69 as "the device was lost". It means that even when the run's output was complete.

After such an exit, wait a few seconds before starting another process on the same card. A process started about one
second after a fast exit on a healthy card has been seen to hang on its first copy, and the kernel reset the card
about 35 seconds later. This applies to an exit with status 1 as well: the backend leaves the same way when an
operation fails for a reason other than a lost device.

## Runtime Allocation Policy

- Managed runtime allocations must go through unified allocator APIs in `unified-cache.cpp`.
- Do not add new direct `sycl::malloc_device`, `sycl::malloc_host`, or `sycl::malloc_shared` calls in managed runtime paths.
- Use `./scripts/check-sycl-alloc-usage.sh` to validate policy compliance locally.
- Allowed managed placement tiers are:
  - device VRAM (`malloc_device`)
  - host pinned (`malloc_host`)
  - mmap tracked reservations (budget accounting only)
- Shared USM (`malloc_shared`) is not allowed for managed CPU-offload/host-compute paths.

- `Split-mode:[row]` is not supported.

## Q&A

- Error:  `error while loading shared libraries: libsycl.so: cannot open shared object file: No such file or directory`.

  - Potential cause: Unavailable oneAPI installation or not set ENV variables.
  - Solution: Install *oneAPI base toolkit* and enable its ENV through: `source /opt/intel/oneapi/setvars.sh`.

- General compiler error:

  - Remove **build** folder or try a clean-build.

- I can **not** see `[ext_oneapi_level_zero:gpu]` afer installing the GPU driver on Linux.

  Please double-check with `sudo sycl-ls`.

  If it's present in the list, please add video/render group to your user then **logout/login** or restart your system:

  ```
  sudo usermod -aG render $USER
  sudo usermod -aG video $USER
  ```
  Otherwise, please double-check the GPU driver installation steps.

- Can I report Ollama issue on Intel GPU to llama.cpp SYCL backend?

  No. We can't support Ollama issue directly, because we aren't familiar with Ollama.

  Sugguest reproducing on llama.cpp and report similar issue to llama.cpp. We will surpport it.

  It's same for other projects including llama.cpp SYCL backend.

- `Native API failed. Native API returns: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)`, `ggml_backend_sycl_buffer_type_alloc_buffer: can't allocate 3503030272 Bytes of memory on device`, or `failed to allocate SYCL0 buffer`

  You are running out of Device Memory.

  |Reason|Solution|
  |-|-|
  | The default context is too big. It leads to excessive memory usage.|Set `-c 8192` or a smaller value.|
  | The model is too big and requires more memory than what is available.|Choose a smaller model or change to a smaller quantization, like Q5 -> Q4;<br>Alternatively, use more than one device to load model.|

- `ggml_backend_sycl_buffer_type_alloc_buffer: can't allocate 5000000000 Bytes of memory on device`

  You need to enable to support 4GB memory malloc by:
  ```
    export UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
    set UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
  ```

- When I set `SYCL_CACHE_PERSISTENT=1` in running time, I meet crash.

  `SYCL_CACHE_PERSISTENT=1` is not recommended by llama.cpp SYCL backend.
  When cache is enabled, SYCL runtime will try to cache and reuse JIT-compiled binaries.

  We find some AI will tell user this cmd to speed up SYCL backend. It only speeds up the startup to skip the JIT process, instead of running speed.

  It will bring negative impact when the SYCL binary file is changed frequently in your running environment. The new & old codes mix will lead to crash.

  Compare to the benefit, it has brought more failed cases.
  If you are not familiar with the SYCL compiler principle of JIT and AOT, please don't use it.

  To restore, you need to remove the local cache: `~/.cache/libsycl_cache/` and execute `unset SYCL_CACHE_PERSISTENT` in running time.

- How to use iGPU and dGPU in same time?

  1. Detect the devices in your running time.
  ```
  source /opt/intel/oneapi/setvars.sh
  ./build/bin/llama-server --list-devices

  or
  ./build/bin/llama-cli --list-devices
  ./build/bin/llama-bench --list-devices
  ./build/bin/llama-completion --list-devices

  Available devices:
    SYCL0: Intel(R) Arc(TM) A770 Graphics (15473 MiB, 15473 MiB free)
    SYCL1: Intel(R) UHD Graphics 770 (59675 MiB, 44986 MiB free)
  ```

  The dGPU will be in the head of this list and iGPU will be the end.
  If not all GPUs are listed, please check the env var: ONEAPI_DEVICE_SELECTOR and unset it.

  2. Set the iGPU and dGPU

  Set the iGPU and dGPU by `./build/bin/llama-server --device SYCL0,SYCL1,SYCLxxx`.

  > **Fork caveat:** on this fork's hardware the iGPU reports ~94% of system
  > RAM as "VRAM" and the default budget claims it (the `llama.cpp-403s`
  > integrated-GPU VRAM-budget hazard — see `CLAUDE.md` "Hard-Won Rules").
  > Prefer pinning discrete cards only (`ONEAPI_DEVICE_SELECTOR=level_zero:0,1`)
  > unless you specifically need the iGPU, and note the P2P host-bounce caveat
  > above applies to any multi-device set.


### **GitHub contribution**:
Please add the `SYCL :` prefix/tag in issues/PRs titles to help the SYCL contributors to check/address them without delay.

### Named SYCL kernel event profiler

Set `GGML_SYCL_KERNEL_PROFILE=1` to enable the backend-wide named kernel profiler. The profiler records SYCL event profiling timestamps under human labels assigned by llama.cpp, not VTune task names. VTune computing-task attribution is not the source of truth for this route; SYCL event profiling timestamps are.

Useful variables:

| Variable | Effect |
|---|---|
| `GGML_SYCL_KERNEL_PROFILE=1` | Enable named event collection. |
| `GGML_SYCL_KERNEL_PROFILE_OUTPUT=/tmp/sycl-kernels` | Write scriptable artifacts. `.csv` and/or `.json` suffixes are added for `both`. |
| `GGML_SYCL_KERNEL_PROFILE_FORMAT=csv,json,both` | Select artifact format. |
| `GGML_SYCL_KERNEL_PROFILE_TOP_N=40` | Number of rows in the stderr top-k summary. |
| `GGML_SYCL_KERNEL_PROFILE_FLUSH=final,window,none` | `final` harvests at explicit teardown/tool flushes, `window` waits at requested profiler flush points, and `none` records opportunistically without forcing completeness. |
| `GGML_SYCL_KERNEL_PROFILE_RAW=1` | Include raw per-event rows when supported. |

Model-free smoke command:

```bash
set +u; source /opt/intel/oneapi/setvars.sh --force; set -u
ONEAPI_DEVICE_SELECTOR=level_zero:1 \
GGML_SYCL_KERNEL_PROFILE=1 \
GGML_SYCL_KERNEL_PROFILE_OUTPUT=/tmp/sycl-kernels \
GGML_SYCL_KERNEL_PROFILE_FORMAT=both \
GGML_SYCL_KERNEL_PROFILE_FLUSH=window \
./build/bin/sycl-kernel-bench \
  --kernel=mxfp4_pair_glu_xmx_tiled_packed_r8_m2 \
  --quant=MXFP4 --dim_m=2880 --dim_n=4 --dim_k=2880 \
  --iterations=10 --warmup=2 --output=json

python3 scripts/parse-sycl-kernel-profile.py \
  --require-kernel mxfp4.gateup.xmx_tiled_dpas_m2 \
  /tmp/sycl-kernels.csv
```

### MXFP4 down-variant named profile matrix

`scripts/sycl-gptoss-down-variant-profile-matrix.sh` is a lead-only helper for comparing default-off GPT-OSS MXFP4 decode down variants with the named SYCL event profiler. It is dry-run by default and must not launch real model work unless the lead passes `--execute`.

The baseline, row-group, and atomic rows use the valid FA-on B50 GPT-OSS baseline environment: `-fa 1`, `GGML_SYCL_MOE_PHASE_MATERIALIZE=1`, `GGML_SYCL_MOE_PHASE_BULK_XMX=1`, and `GGML_SYCL_MOE_DOWN_SUM_DIRECT=1`. Cached q8-SOA rows are diagnostic only and explicitly set `GGML_SYCL_MOE_DOWN_SUM_DIRECT=0`; they are not promotion candidates for the current FA-on direct-sum baseline.

MXFP4 direct-final down remains default-off. Existing `GGML_SYCL_MOE_DOWN_SUM_*_DIRECT_FINAL*` knobs are proof/debug controls only, and direct-final promotion requires a separate approved plan plus lead-owned GPT-OSS correctness, PP preservation, and TG throughput gates.

### GPT-OSS MXFP4 end-to-end TG profile ledger

`GGML_SYCL_E2E_TG_PROFILE=1` enables a default-off decode ledger for GPT-OSS MXFP4 token generation. The ledger complements `[MXFP4-MOE-TG-PROFILE]` by reporting full decode stage evidence rather than MoE-only timing.

The summary line is:

```text
[SYCL-E2E-TG-PROFILE] tokens=1 ops=512 moe_calls=72 total_host=18.250 ms total_device=7.125 ms
```

Stage rows are:

```text
[SYCL-E2E-TG-STAGE] stage=moe calls=72 host=0.900 ms device=6.500 ms bytes=0 last_path=packed-q8-m2
[SYCL-E2E-TG-STAGE] stage=attention calls=32 host=0.450 ms device=0.500 ms bytes=1048576 last_path=xmx_v2_f16_pp_ncols32
```

Parse logs with:

```bash
python3 scripts/parse-sycl-moe-profile.py \
  --require-no-fatal-markers \
  --require-mxfp4-profile-evidence \
  --require-e2e-profile-evidence \
  --require-e2e-stage moe \
  --require-e2e-stage attention \
  /tmp/sycl_gptoss_e2e_profile_lead_20260630_000000/baseline/bench.stdout \
  /tmp/sycl_gptoss_e2e_profile_lead_20260630_000000/baseline/bench.stderr
```

For command generation, use dry-run mode first:

```bash
bash scripts/sycl-gptoss-e2e-profile-matrix.sh --dry-run
```

Real model validation is lead-owned and validates the explicitly selected device.
The harness defaults to `ONEAPI_DEVICE_SELECTOR=level_zero:1` (B50 on this
workstation); use `--device-selector level_zero:0` for the Arc Pro B70 or
another explicit selector. (`level_zero:0` was a B580 until 2026-07-24, when
that card was replaced by the B70; see `CLAUDE.md`, "SYCL Device Selection",
for the current PCI/render-node mapping. Any B580 figure elsewhere in this
document is history for a card that is no longer installed.) Real execution
requires:

```bash
bash scripts/sycl-gptoss-e2e-profile-matrix.sh --run --i-understand-this-runs-gpu-models
```

Do not use this ledger to bypass existing safety gates. Runtime optimization remains default-off until the canonical GPT-OSS correctness gate, fatal-marker parser gates, PP preservation, and TG improvement are all proven on lead-owned hardware.

### SYCL decode timeline profiler

`GGML_SYCL_TIMELINE` enables the decode timeline profiler for host-side attribution around SYCL graph-compute work. Use it with the existing FA-on GPT-OSS baseline guidance above; the timeline is diagnostic evidence and does not make no-FA profiling a valid replacement for the canonical GPT-OSS correctness, fatal-marker, PP-preservation, and TG-throughput gates.

Runtime knobs:

| Variable | Effect |
|---|---|
| `GGML_SYCL_TIMELINE=summary` | Enable the profiler configuration without recording Chrome Trace spans. This is useful for confirming the code path is active with minimal artifact volume. |
| `GGML_SYCL_TIMELINE=timeline` | Record host spans to the timeline artifact. |
| `GGML_SYCL_TIMELINE=timeline+events` | Record host spans plus GPU `sycl.event` profiling spans harvested from named SYCL events. |
| `GGML_SYCL_TIMELINE_OUTPUT=/tmp/sycl-decode-timeline.json` | Write the Chrome Trace JSON artifact at profiler flush. |
| `GGML_SYCL_TIMELINE_TOKEN_START=N` | Start recording at graph-compute invocation index `N`. This limit is enforced. |
| `GGML_SYCL_TIMELINE_TOKEN_COUNT=N` | Record at most `N` graph-compute invocations after the start index. This limit is enforced; `0` means unbounded. |
| `GGML_SYCL_TIMELINE_MAX_EVENTS=N` | Cap buffered timeline events; use a large enough value for the selected token window. |

`GGML_SYCL_TIMELINE_TOKEN_START` and `GGML_SYCL_TIMELINE_TOKEN_COUNT` count graph-compute invocations, not text tokens. Prefill also consumes graph-compute indices, so set `GGML_SYCL_TIMELINE_TOKEN_START` past the prefill graph-compute count when you need to isolate pure decode.

Parse the artifact with `scripts/parse-sycl-timeline.py`:

```bash
python3 scripts/parse-sycl-timeline.py \
  --wall-ms 1000 \
  --top-callsites 40 \
  /tmp/sycl-decode-timeline.json
```

The parser reports `category.*` host totals, `callsite.*` host-side file:line attribution, GPU event coverage, and reconstructed `gap.*` metrics. `--top-callsites` is supported for limiting host callsite rows.

`timeline.gaps.parse` is the first artifact to inspect when `timeline.unattributed_ms_x1000` is large. Generate it with `scripts/parse-sycl-timeline.py --top-gaps 20 --top-host-gap-overlaps 40`. The `gap_transition.*` rows show adjacent named SYCL events that bound device-timestamp gaps. The `host_gap_overlap.*` rows show host `compute_forward_node` ops that overlap gaps between adjacent submit spans. A residual `gap.device*` total is not by itself proof of GPU idle; it may be unprofiled kernels, runtime queue scheduling, graph replay work, or host-side dispatch between named events.

Open the same JSON in Perfetto for visual inspection. Host spans are the visual timeline. GPU `sycl.event` spans are anchored at `ts=0` because their timestamps use device profiling clocks; the device nanosecond fields are carried in event args (`device_submit_ns`, `device_start_ns`, `device_end_ns`) and do not visually interleave with host spans. Use `scripts/parse-sycl-timeline.py` for GPU gap metrics because it reconstructs `gap.*` from that event metadata.

Default attribution is host-side file:line callsites plus named GPU kernel labels. `scripts/sycl-gptoss-decode-timeline-profile.sh` now writes `cost-ranking.parse` and `wall-ledger.parse` in addition to `timeline.parse`, `timeline.gaps.parse`, and `kernels.parse`. Use `cost-ranking.parse` for the ranked named-kernel table, and use `wall-ledger.parse` to compare timeline `sycl.event` coverage against the kernel-profile total. A `ledger.coverage_status` of `ok` requires nonempty device timings, equal sample counts per kernel name and device, no failed timestamps, and a shorter/longer duration ratio of at least 0.90 by default. Durations are compared in nanoseconds before rounding. Host markers are counted separately and do not contribute to the GPU totals.

`ledger.timeline_missing_samples` and `ledger.timeline_extra_samples` compare the timeline with successfully timed kernel samples. A difference can reflect a token window, a span cap or zero-duration events, not necessarily a dropped submission. `ledger.kernel_failed_timestamps` counts attempts without valid timings. A mismatch is diagnostic (exit 0); malformed samples fail parsing (exit 2). Even matching totals only reconcile the two instruments: they cannot detect work absent from both. Overlapping queues make `ledger.unknown_wall_residual_ms_x1000` an estimate, not proof of GPU idle.

### VTune GPU source-line attribution enablement

VTune GPU source-line attribution is an optional deep dive only, not a prerequisite for using the decode timeline profiler and not the source of truth for default host callsite attribution. Exact GPU source-line profiling is enabled only when three independent evidence layers agree:

1. **ZEBin DWARF line table** evidence: the dumped `.zebin` contains a usable DWARF `.debug_line` section for the selected kernel. `.debug_line` is necessary but not sufficient, because VTune can still report unknown source rows if it cannot map samples back through the compute task.
2. **VTune computing-task selection** evidence: the VTune computing-task report identifies the intended kernel/task, and any `computing-tasks-of-interest` filter matches that task instead of accidentally profiling a neighboring SYCL kernel.
3. **VTune `gpu-source-line`** evidence: the exported VTune `gpu-source-line` CSV contains non-`[Unknown]` rows for the target kernel. The final parser must report `source_line.status pass`; otherwise keep exact-line attribution blocked and use the existing named-kernel and host-callsite evidence. If VTune reports that "no GPU-side trace data was collected", the checker records `source_line.blocker vtune_no_gpu_side_trace`; this is lower-level than generic `[Unknown]` source rows and points at VTune/GTPin/API-trace collection rather than missing DWARF.

Probe-first order is mandatory: the `sycl-source-line-probe` matrix must produce an accepted source-line status before MXFP4 source-line feasibility runs. Use `scripts/sycl-source-line-debug-matrix.sh` to prove the debug flag/build/VTune/DWARF workflow on the tiny probe first, then use `scripts/sycl-vtune-source-line-feasibility.sh` for the MXFP4 microbench only after the matrix artifact contains `source_line.status pass`, `source_line.status asm-line-static-cost`, or `source_line.status dwarf-line-table-only`.

Safe dry-run command for the probe matrix:

```bash
bash scripts/sycl-source-line-debug-matrix.sh \
  --dry-run \
  --out-root /tmp/sycl_source_line_matrix_dryrun \
  --device-selector level_zero:1
```

Lead-only execute command for the probe matrix. Keep the oneAPI wrapper exactly around the environment source step so `set -u` shells do not fail inside Intel's setup script:

```bash
set +u
source /opt/intel/oneapi/setvars.sh --force
set -u
bash scripts/sycl-source-line-debug-matrix.sh \
  --execute \
  --i-understand-this-runs-gpu-source-probe \
  --out-root /tmp/sycl_source_line_matrix_$(date +%Y%m%d_%H%M%S) \
  --device-selector level_zero:1
```

On multi-GPU hosts, add a VTune target such as `--vtune-target-gpu 0:7:0.0` only after confirming it is the same physical device selected by `ONEAPI_DEVICE_SELECTOR`. Do not hard-code target GPU values across hosts or boots; bus/function IDs and VTune ordering can change.

After a passing probe matrix, dry-run the MXFP4 feasibility gate with the matrix parse file wired in explicitly:

```bash
bash scripts/sycl-vtune-source-line-feasibility.sh \
  --dry-run \
  --out-root /tmp/sycl_vtune_source_line_mxfp4_dryrun \
  --device-selector level_zero:1 \
  --require-matrix-pass /tmp/sycl_source_line_matrix_20260705_120000/build-matrix/debug_full/source-line-feasibility.parse
```

Lead-owned MXFP4 execution changes `--dry-run` to `--execute` and must add `--i-understand-this-runs-gpu-microbenchmarks`. Workers must not run GPU/model/profiler commands, VTune collection, `sycl-source-line-probe`, `sycl-kernel-bench`, MXFP4 feasibility execution, or any `--execute` runner; workers may update these docs and run doc-only tests.

### Non-VTUNE source-line row statuses

The SYCL source-line tooling keeps VTune exact source rows, runtime sampled PC rows, static assembly rows, and DWARF coverage as separate evidence levels. Source Attribution Mode `asm-line-static` is static assembly/source evidence, not sampled VTune exact timing.

| Evidence | Runtime sampled? | Source-line ranked? | Accepted status |
|---|---:|---:|---|
| VTune GPU source rows | yes | yes | `source_line.status pass` |
| PC sample CSV mapped through DWARF | yes | yes | `source_line.status sampled-line-cost` |
| IGA PC static instruction rows mapped through DWARF | no | yes | `source_line.status asm-line-static-cost` |
| DWARF line-table coverage only | no | no cost ranking | `source_line.status dwarf-line-table-only` |

- `source_line.status pass` = VTune sampled GPU source-line rows; only status that may become `source_attribution.status exact_source_line`.
- `source_line.status sampled-line-cost` = real runtime PC sample rows from a `pc-samples.csv` producer mapped through DWARF; sampled and line-ranked, but still distinct from VTune exact source rows and does not become `exact_source_line`.
- `source_line.status asm-line-static-cost` = ZEBin DWARF line-table rows joined with EU assembly instruction addresses and aggregated by source line; exact static source-line cost rows, but not sampled VTune exact timing.
- `source_line.status dwarf-line-table-only` = decoded line-table coverage without instruction-level or sampled cost rows.

When VTune/GTPin cannot provide gpu-source-line rows, prefer `sampled-line-cost` if a real positive-count PC sample CSV exists; otherwise prefer `asm-line-static-cost` for line-ranked optimization and keep `pass` reserved for VTune exact source rows.

`asm-line-static-cost` should be produced from IGA PC rows when available. The runner extracts or selects one kernel `.text.*` section, runs Intel IGA with `-Xprint-json -Xprint-pc`, parses the resulting instruction PCs, applies the section base address, and joins those PCs to ZEBin DWARF line-table ranges. This is an exact static source-line cost from kernel-matched IGA PC rows, not sampled VTune exact timing. Label-only `ocloc` assembly such as `L0:` is not address evidence and must remain a blocker or fallback path rather than being reported as static line cost.

### Full layered SYCL profiling closure

`scripts/sycl-gptoss-full-attribution-profile.sh` is the lead-owned runner for closing GPT-OSS MXFP4 SYCL decode attribution across application spans, SYCL event profiling, Level Zero, Unified Runtime, VTune, and source-attribution fallback evidence. It is dry-run by default and prints the artifact root plus every real model/profiler command before anything is executed.

Dry-run command:

```bash
bash scripts/sycl-gptoss-full-attribution-profile.sh \
  --dry-run \
  --out-root /tmp/sycl_gptoss_full_attribution_dryrun
```

Lead-only real command. Keep the oneAPI wrapper exactly around the environment source step so `set -u` shells do not fail inside Intel's setup script:

```bash
set +u
source /opt/intel/oneapi/setvars.sh --force
set -u
bash scripts/sycl-gptoss-full-attribution-profile.sh \
  --execute \
  --i-understand-this-runs-gpu-models-and-profilers \
  --out-root /tmp/sycl_gptoss_full_attribution_$(date +%Y%m%d_%H%M%S)
```

Artifact root defaults to `$SYCL_GPTOSS_FULL_ATTRIBUTION_OUT` or `/tmp/sycl_gptoss_full_attribution_<timestamp>`. The runner writes raw artifacts, profiler exports, and parsed summaries under that root:

| Path under artifact root | Contents | Primary parser output |
|---|---|---|
| `raw/` | llama-bench stdout/stderr-adjacent timeline and named SYCL kernel profiler outputs (`raw/timeline/sycl-timeline.json`, `raw/kernel/sycl-kernels.csv/json`). | `parsed/timeline.parse`, `parsed/kernel-cost.parse` |
| `pti/` | Level Zero API trace, normally `pti/level-zero-api.jsonl`. The runner enables the external trace hook with `ZE_ENABLE_TRACING_LAYER=1` and advertises `PTI_L0_TRACE_OUTPUT`; if the active PTI/Level Zero tracing layer does not produce the JSONL file, execute mode fails closed before ledger parsing. | `parsed/l0.parse` |
| `ur/` | Unified Runtime trace log, normally `ur/sycl-ur-trace.log`. The runner enables `SYCL_UR_TRACE=2`, captures `UR_TRACE` rows from stderr when a separate log file is not produced, and fails closed if no UR trace evidence remains. | `parsed/ur.parse` |
| `vtune/` | VTune result directory and exported kernel/source CSVs. | `parsed/vtune.parse` |
| `source-line/` | Source-line debug matrix probe, dumped ZEBin section list, and VTune GPU source-line CSV. | `parsed/source-line.parse` |
| `parsed/` | Consolidated parser summaries and final attribution rows. | `parsed/layer-ledger.parse`, `parsed/source-attribution.parse` |

The main closure evidence is `parsed/layer-ledger.parse` plus `parsed/source-line.parse` and `parsed/source-attribution.parse`. Interpret status rows as follows:

| Status row | PASS / accepted value | Failure or blocked value | Meaning |
|---|---|---|---|
| `coverage.layer_status` | `ok` | `missing_layers`; treat any future `coverage_mismatch` or `unknown_wall_residual` row as incomplete until the numeric reason rows are reviewed. | `ok` means required raw timeline/kernel, Level Zero, Unified Runtime, and VTune parse inputs were present for the wall-time ledger. Missing layers mean the run is not full-attribution evidence. |
| `source_line.status` | `pass`, `sampled-line-cost`, `asm-line-static-cost`, or `dwarf-line-table-only` | `fail` with `source_line.blocker` such as `missing_debug_line` or `vtune_unknown_source`. | `pass` is sampled VTune exact source-line evidence. `sampled-line-cost` is runtime sampled PC evidence mapped through DWARF, but not VTune exact source rows. `asm-line-static-cost` is non-sampled static source-line cost from DWARF plus addressed assembly. `dwarf-line-table-only` is line-table coverage without sampled or static instruction cost rows. |
| `source_attribution.status` | `exact_source_line`, `sampled_line_cost`, `asm_line_static_cost`, `dwarf_line_table_only`, or `source_region_plus_ablation` | `source_region`, `missing_parser`, or parse failure. | `exact_source_line` is preferred and requires `source_line.status pass`. `sampled_line_cost` requires `source_line.status sampled-line-cost` and a kernel match. `asm_line_static_cost` requires `source_line.status asm-line-static-cost`; `dwarf_line_table_only` requires `source_line.status dwarf-line-table-only`. The fallback `source_region_plus_ablation` is accepted when exact/sampled/static/DWARF source-line evidence is unavailable and the region map plus ablation delta identify the hot kernel region. Plain `source_region` is useful triage but is not closure-quality evidence by itself. |

Real model/GPU validation is lead-owned. Under delegated documentation/source-test work, workers must not run this runner with `--execute`, real model/GPU validation, llama-bench, sycl-kernel-bench, VTune, sycl-ls, DRM, lsof, or P2P probes. Workers may run documentation/source-only tests such as pytest checks for this section.

### Staged layered SYCL profiling closure

`scripts/sycl-gptoss-staged-attribution-profile.sh` is the preferred closure pipeline when the monolithic full runner cannot collect stable all-in-one VTune, Unified Runtime, Level Zero, timeline, kernel, and ablation evidence. It keeps profiling perturbation low by collecting independent stages, writing a `stage-manifest.json` for each stage, and then merging only metadata-matched evidence with `scripts/merge-sycl-staged-ledger.py`. It is dry-run by default; real execution requires both `--execute --i-understand-this-runs-staged-gpu-profiling` and lead ownership.

Dry-run command:

```bash
bash scripts/sycl-gptoss-staged-attribution-profile.sh \
  --dry-run \
  --out-root /tmp/sycl_gptoss_staged_attribution_dryrun
```

Lead-only real command. Keep the oneAPI wrapper exactly around the environment source step so `set -u` shells do not fail inside Intel's setup script:

```bash
set +u
source /opt/intel/oneapi/setvars.sh --force
set -u
bash scripts/sycl-gptoss-staged-attribution-profile.sh \
  --execute \
  --i-understand-this-runs-staged-gpu-profiling \
  --out-root /tmp/sycl_gptoss_staged_attribution_$(date +%Y%m%d_%H%M%S)
```

Use the canonical GPT-OSS FA-on staged knobs for this closure path: `-fa 1`, `GGML_SYCL_MOE_PHASE_MATERIALIZE=1`, `GGML_SYCL_MOE_PHASE_BULK_XMX=1`, and `GGML_SYCL_MOE_DOWN_SUM_DIRECT=1`. PP/TG measurements collected by the staged runner are guardrails only; this workflow closes attribution evidence and does not optimize TG performance.

Each stage writes its own root plus manifest, and the merger rejects cross-run evidence unless all stage manifests metadata-match on build/model/device/FA/MoE/prompt/gen/repeat:

| Stage directory | Evidence role |
|---|---|
| `base/` | Baseline timeline, named SYCL kernel profiler output, E2E stderr, and `base/stage-manifest.json`. |
| `l0/` | Level Zero API trace conversion plus `l0/stage-manifest.json`. |
| `ur/` | Unified Runtime trace conversion plus `ur/stage-manifest.json`. |
| `vtune-source/` | VTune/source-line feasibility matrix verdict, exact-line blocker if any, and `vtune-source/stage-manifest.json`. |
| `ablation/` | MXFP4 source-region ablation deltas and `ablation/stage-manifest.json`. |
| `merged/` | Strict ledger emitted by `merge-sycl-staged-ledger.py` after manifest and source-attribution checks. |

Strict staged closure is accepted only when the merged ledger reports all required layers and one closure-quality source-attribution path:

| Status or metric | Accepted value | Meaning |
|---|---|---|
| `coverage.layer_status` | `ok` | All required staged layers have real observed evidence after manifest metadata matching. |
| `layer.unknown_wall_ms_x1000` | Present integer metric | Residual wall time remains explicit in the ledger instead of being hidden or treated as success by omission. |
| Exact sampled source-line attribution | `source_line.status pass` with `source_attribution.status exact_source_line` | Preferred closure path when VTune sampled source-line evidence can name concrete GPU source lines. |
| Runtime sampled PC source-line cost | `source_line.status sampled-line-cost` with `source_attribution.status sampled_line_cost` | Accepted sampled PC path only when a real positive-count `pc-samples.csv` is mapped through DWARF for the required kernel. This is line-ranked sampled cost, but `exact_source_line` remains reserved for VTune `pass`. |
| ASM static source-line attribution | `source_line.status asm-line-static-cost` with `source_attribution.status asm_line_static_cost` | Accepted non-VTUNE path when DWARF line-table rows join to addressed EU assembly rows. This is static instruction/source evidence, not sampled timing. |
| DWARF line-table source coverage | `source_line.status dwarf-line-table-only` with `source_attribution.status dwarf_line_table_only` | Accepted fallback when line-table rows identify source coverage but neither sampled VTune rows nor addressable ASM static-cost rows are available. |
| Source-region fallback | `source_line.status fail`, a recorded `source_line.blocker`, `source_attribution.status source_region_plus_ablation`, and `source_attribution.ablation_delta_ms_x1000` | Accepted only when exact/static/DWARF source-line paths are unavailable for a documented blocker and the fallback reaches source-region-plus-ablation evidence with a measured ablation delta. |
| `metadata_mismatch` | Reject | One or more stage manifests differ; rerun or recollect matching stages rather than merging mixed evidence. |
| `source_attribution_incomplete` | Reject | No accepted source-attribution path was reached: exact sampled VTune source lines, runtime sampled PC source-line cost, ASM static source lines, DWARF line-table-only source coverage, or source-region-plus-ablation with `source_attribution.ablation_delta_ms_x1000`. |

Exact sampled VTune source lines may fail or be unavailable when the blocker is recorded in the source-line verdict and an accepted fallback path is present. `sampled_line_cost` requires real runtime PC samples and stays distinct from `exact_source_line`; `asm_line_static_cost` and `dwarf_line_table_only` keep their non-sampled semantics; plain source-region mapping is triage evidence, not closure. All stage manifests must metadata-match before interpreting `coverage.layer_status ok` as a staged closure result.

Worker safety: workers must not run staged profiling with `--execute`, real model/GPU validation, `/Storage` models, llama-bench, sycl-kernel-bench, VTune, sycl-ls, `/dev/dri` or other DRM probes, lsof, P2P probes, or any real harness execution. Workers may run source/doc assertions and script dry-runs only; lead validation owns the real oneAPI/GPU execution.

## TODO

- Review ZES_ENABLE_SYSMAN: https://github.com/intel/compute-runtime/blob/master/programmers-guide/SYSMAN.md#support-and-limitations
