# Building AudioScript with CUDA on Linux

**English** · [Español](cuda_linux.es.md)

This guide documents how to install **CUDA Toolkit 12.8.1** in an isolated prefix, build AudioScript with CUDA support for **CTranslate2** (LMT-60 Fast) without affecting CPU-only builds or the system NVIDIA driver, and compares differences between **Arch Linux** and other distributions.

> **Branch status:** the `cuda` Cargo feature is opt-in and not part of default builds; CPU-only remains the default configuration.

---

## 1. Technical Summary and Pinned Versions

| Component | Version / Commit | Notes |
| --- | --- | --- |
| `ct2rs` | `0.10.1` (`samuelrubiodev/ctranslate2-rs` @ `dfe6c6b8d5137f3e62f79d0bbd986b69ad802707`, branch `cuda-thrust-cccl-2.7.0`) | Pins the `CTranslate2` submodule to the persistent fork with the PCI patch |
| `CTranslate2` | `v4.8.2` + MKL fix + PCI patch (`samuelrubiodev/CTranslate2` @ `b4e743dd90c9fda74d657ed256cf434c96adb111`, branch `cuda-thrust-cccl-2.7.0`) | Preserves runtime MKL allocator selection (`a353c14e`) and the TU116/TU117 table |
| `third_party/thrust` | **CCCL 2.7.0** (`b5fe509fd11a925f90d6495176707cc1184eed9d`) | Required when compiling with `WITH_CUDA=ON` (`cub/`, `thrust/`, `libcudacxx/`) |
| `third_party/cutlass` | `bbe579a9e3beb6ea6626d9227ec32d0dae119a49` | Skipped by Cargo (`update = none`); unused without `flash-attention` |
| **CUDA Toolkit** | **12.8.1** (`nvcc` `V12.8.93`, `cuBLAS` `12.8.4.1`) | Official reference version for CTranslate2 v4.8.2 |
| **Host compiler (`nvcc`)** | **GCC/G++ 14** (CUDA 12.8 official range: GCC 6–14) | Kept separate from the system compiler |
| **cuDNN / Flash Attention** | **Disabled** | cuDNN is optional since CTranslate2 v4.6.3; Flash Attention requires `sm_80+` |

### Why CUDA 12.8.1 instead of CUDA 13.x

- CTranslate2 v4.8.2 pins **CCCL 2.7.0** (CUDA 12.x era). CUDA 13.x moves to **CCCL 3.x** (`include/cccl/` and incompatible header/API changes); full support in CTranslate2 is planned for 5.0.
- NVIDIA driver **620.85.02** (`CUDA UMD 13.5`) is backward-compatible with applications built against CUDA 12.8.
- CUDA 13.x only officially supports up to GCC 15, so on rolling distros with GCC 16 it still requires a separate older GCC.

### What the `cuda` feature does in `src-tauri/Cargo.toml`

```toml
[features]
cuda = ["ct2rs/cuda", "ct2rs/cuda-dynamic-loading", "ct2rs/cuda-small-binary"]
```

- `ct2rs/cuda`: enables `WITH_CUDA=ON` in CMake and compiles `.cu` kernels.
- `ct2rs/cuda-dynamic-loading`: avoids statically linking `libcublas_static.a`, `libcublasLt_static.a`, and `libculibos.a`. Instead it compiles `cublas_stub.cc`, which loads `libcublas.so.12` via `dlopen` at runtime.
  - **Important:** it does *not* remove the compile-time CUDA Toolkit requirement. `ct2rs/build.rs` still links `libcudart_static.a` and `nvcc` requires `cuda.h`, `cublas_v2.h`, `curand_kernel.h`, and CCCL 2.7.0.
- `ct2rs/cuda-small-binary`: passes `-Xfatbin=-compress-all` to `nvcc` to reduce binary size.
- **CPU-only intact:** `cuda` is not in `default`. A normal `cargo build` or `cargo test` never touches CUDA or GCC 14.

---

## 2. GPU Architecture (`CUDA_ARCH_LIST`)

`ct2rs/build.rs` reads `CUDA_ARCH_LIST` to avoid compiling unnecessary kernels for other architectures.

| GPU | Architecture | Compute Capability | `CUDA_ARCH_LIST` | Notes |
| --- | --- | --- | --- | --- |
| GTX 1660 SUPER / RTX 20xx / T4 | Turing | `sm_75` | **`7.5`** | No BF16 or Flash Attention (`sm_80+`). Supports `int8`, `int8_float32`, `float32`; `int8_float16`/`float16` work on Tensor Core Turing SKUs and are rejected on TU116/TU117. |
| A100 | Ampere | `sm_80` | `8.0` | Supports BF16 and Flash Attention |
| RTX 30xx | Ampere | `sm_86` | `8.6` | Supports BF16 and Flash Attention |
| RTX 40xx | Ada Lovelace | `sm_89` | `8.9` | Supports BF16 and Flash Attention |
| Multiple GPUs | Mixed | — | `"7.5;8.6"` | Separated by `;` |

---

## 3. Differences Between Arch Linux and Other Distributions

| Aspect | Arch Linux (rolling) | Ubuntu 22.04 / 24.04 / Debian | Fedora / RHEL / Rocky |
| --- | --- | --- | --- |
| **Default GCC compiler** | Very recent (e.g. **GCC 16.2.1**), incompatible with `nvcc` 12.8 | Ubuntu 22.04: GCC 11; 24.04: GCC 13/14 (compatible out of the box) | Recent Fedora can exceed GCC 14; RHEL 8/9 uses older GCC or `gcc-toolset` |
| **Installing GCC 14 alongside system GCC** | Prebuilt `gcc14` from binary/AUR repo (avoids compiling GCC from source) | `sudo apt install gcc-14 g++-14` | `sudo dnf install gcc14 gcc14-c++` (or `gcc-toolset-*`) |
| **`libxml2` for NVIDIA's `.run` installer** | Ships `libxml2.so.16`; the `.run` installer fails asking for `libxml2.so.2` → install **`libxml2-legacy`** | Usually already provides `libxml2.so.2` (`libxml2`) | Version-dependent; usually included or provided by `.rpm` packages |
| **CUDA 12.8 installation** | Arch's `cuda` package tracks the latest branch (13.x); use the **isolated `.run`** into `/opt/cuda-12.8` | Official NVIDIA repo (`cuda-toolkit-12-8`) in `/usr/local/cuda-12.8` | Official NVIDIA repo (`cuda-toolkit-12-8`) via `dnf` |
| **CMake** | `cmake 4.x` (still ships `FindCUDA.cmake`; `ct2rs/build.rs` sets `CMAKE_POLICY_VERSION_MINIMUM=3.5`) | `cmake 3.22–3.28` | `cmake 3.22+` |
| **`glibc` (conflict with CUDA 12.8)** | **glibc 2.41–2.44+**: `noexcept (true)` conflict on `cospi`/`sinpi`/`rsqrt` → fixed without `sudo` via [`scripts/cuda_glibc_compat.h`](../scripts/cuda_glibc_compat.h) | Ubuntu 22.04/24.04 (glibc ≤ 2.39): usually unaffected | Recent Fedora with glibc ≥ 2.41 also benefits from the compat header |
| **`/tmp` for the `.run` installer** | Often `tmpfs` (RAM-limited, e.g. 7.7 GB) → use **`/var/tmp`** | Usually disk-backed, though worth checking `df -h /tmp` | Often `tmpfs` → use **`/var/tmp`** |
| **NVIDIA driver** | `nvidia-open` + `nvidia-utils` via `pacman` (never pass `--driver` to `.run`) | `nvidia-driver-*` via `apt` / `ubuntu-drivers` | `akmod-nvidia` (RPM Fusion) |

> **NixOS / immutable environments:** instead of the `.run` installer, use a `nix-shell` / FHS flake with `cudaPackages_12_8` and `gcc14`, passing `CUDA_TOOLKIT_ROOT_DIR`, `CC`, and `CXX`.

### Important note on `NVCC_CCBIN` vs `CC`/`CXX`

In `CTranslate2/CMakeLists.txt`, CMake executes:

```cmake
set(CUDA_HOST_COMPILER ${CMAKE_CXX_COMPILER})
```

Therefore, **setting `NVCC_CCBIN` alone is not enough**: you must set **`CC`** and **`CXX`** to `gcc-14` and `g++-14` so both C++ compilation and `nvcc`'s host compiler use GCC 14.

---

## 4. Isolated CUDA Toolkit 12.8.1 Installation (`.run`)

Designed primarily for Arch Linux (and any distro where you do not want to overwrite the system driver or system CUDA package).

### 4.1. Prerequisites on Arch Linux

```bash
# 1. Only if the .run installer fails with: libxml2.so.2: cannot open shared object file
sudo pacman -S libxml2-legacy

# 2. Install gcc14 / g++-14 without replacing /usr/bin/gcc (16.x)
# (On this machine, prebuilt gcc14 was installed from a binary/AUR repo.)
# Verify both coexist:
gcc --version | head -n 1      # 16.x (system)
gcc-14 --version | head -n 1   # 14.x (for CUDA 12.8)
```

### 4.2. Download and Verify (use `/var/tmp`, not `/tmp`)

Requires ~18–22 GB peak temporary space (5.1 GiB `.run` + extraction + install) and ~6–9 GB final disk usage.

```bash
mkdir -p /var/tmp/cuda-12.8-install /var/tmp/cuda-extract
cd /var/tmp/cuda-12.8-install
curl -L -O https://developer.download.nvidia.com/compute/cuda/12.8.1/local_installers/cuda_12.8.1_570.124.06_linux.run

# Official MD5 published by NVIDIA (12.8.1 does not publish sha256sum.txt)
echo "e281945bf4ea42788db29457ebc1e6ae  cuda_12.8.1_570.124.06_linux.run" | md5sum -c -
# Reference SHA-256 recorded locally:
# 228f6bcaf5b7618d032939f431914fc92d0e5ed39ebe37098a24502f26a19797
```

### 4.3. Install Only the Toolkit into `/opt/cuda-12.8`

Try **without `--override`** first:

```bash
sudo sh /var/tmp/cuda-12.8-install/cuda_12.8.1_570.124.06_linux.run \
  --silent \
  --toolkit \
  --toolkitpath=/opt/cuda-12.8 \
  --tmpdir=/var/tmp/cuda-extract \
  --no-man-page
```

- **Never pass `--driver`** when the driver is already managed by your distribution.
- If it fails the compiler version check (on Arch with GCC 16.2.1, `/var/log/cuda-installer.log` will show `unsupported compiler version: 16.2.1`), it is safe to add `--override` because it **only** skips that installer check (the prebuilt Toolkit compiles nothing during installation).

### 4.4. Post-Install Verification

```bash
/opt/cuda-12.8/bin/nvcc --version
ls -la /opt/cuda-12.8/include/cuda.h \
       /opt/cuda-12.8/lib64/libcudart_static.a \
       /opt/cuda-12.8/lib64/libcublas.so.12*
nvidia-smi --query-gpu=name,driver_version --format=csv
ls -ld /opt/cuda-12.8 /opt/cuda /usr/local/cuda 2>&1 || true
ls -la /etc/ld.so.conf.d/cuda* 2>&1 || true
```

> **Global side effects of the `.run` installer:**
> Although there is no `--no-symlinks` flag, the official 12.8.1 installer typically creates:
> 1. `/usr/local/cuda -> /opt/cuda-12.8/`
> 2. `/etc/ld.so.conf.d/cuda-12-8.conf` (registers `libcudart.so.12`, `libcublas.so.12`, and `libcublasLt.so.12` in `ldconfig` without shadowing `/usr/lib/libcuda.so`).
>
> For complete isolation without either:
> ```bash
> # Verify symlink target before deleting
> readlink -f /usr/local/cuda
> sudo rm /usr/local/cuda
> sudo rm /etc/ld.so.conf.d/cuda-12-8.conf && sudo ldconfig
> ```
> Once `/etc/ld.so.conf.d/cuda-12-8.conf` is removed, pass `LD_LIBRARY_PATH=/opt/cuda-12.8/lib64` when running the CUDA binary (`scripts/build-cuda.fish --run` and `--dev` do this automatically).

### 4.5. Cleanup and Uninstall

```bash
# Remove installer files after confirming everything works (~5.1 GiB)
rm -rf /var/tmp/cuda-12.8-install /var/tmp/cuda-extract

# Full Toolkit removal (if needed)
sudo /opt/cuda-12.8/bin/cuda-uninstaller
sudo rm -rf /opt/cuda-12.8
# (Optionally remove /usr/local/cuda and /etc/ld.so.conf.d/cuda-12-8.conf as above)
```

---

## 5. Building and Testing AudioScript with CUDA

### 5.1. With Fish (`scripts/build-cuda.fish`)

[scripts/build-cuda.fish](../scripts/build-cuda.fish) validates paths, `nvcc` and `gcc-14`, and exports the CUDA environment **only** for that command:

```fish
# Start development in a single terminal (Tauri runs beforeDevCommand: pnpm dev)
scripts/build-cuda.fish --dev

# Debug build (GTX 1660 SUPER / sm_75) and inspect dynamic dependencies
scripts/build-cuda.fish --inspect

# Release build (requires `pnpm build` first; enables `tauri/custom-protocol`)
pnpm build
scripts/build-cuda.fish --release --inspect

# Fast type/link check
scripts/build-cuda.fish --check

# Run CUDA-enabled translation tests
scripts/build-cuda.fish --test

# Run local release binary with embedded frontend and isolated LD_LIBRARY_PATH
scripts/build-cuda.fish --release --run

# Override defaults for other GPUs/distros (e.g. Ubuntu with GCC 13 and RTX 4070)
CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.8 CUDA_ARCH_LIST=8.9 CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13 scripts/build-cuda.fish --release
```

### 5.2. Bash / Zsh (and POSIX `sh`) Equivalent

On distros with **glibc ≥ 2.41** (such as Arch Linux), also pass `NVCC_PREPEND_FLAGS` with [scripts/cuda_glibc_compat.h](../scripts/cuda_glibc_compat.h) (`scripts/build-cuda.fish` adds it automatically):

```bash
# Debug build
CUDA_TOOLKIT_ROOT_DIR=/opt/cuda-12.8 \
CUDA_ARCH_LIST="7.5" \
CC=/usr/bin/gcc-14 \
CXX=/usr/bin/g++-14 \
NVCC_PREPEND_FLAGS="-Xcompiler -include,$PWD/scripts/cuda_glibc_compat.h -diag-suppress=541" \
cargo build --manifest-path src-tauri/Cargo.toml --features cuda

# Release build (embeds frontendDist when dist/ is built)
pnpm build
CUDA_TOOLKIT_ROOT_DIR=/opt/cuda-12.8 \
CUDA_ARCH_LIST="7.5" \
CC=/usr/bin/gcc-14 \
CXX=/usr/bin/g++-14 \
NVCC_PREPEND_FLAGS="-Xcompiler -include,$PWD/scripts/cuda_glibc_compat.h -diag-suppress=541" \
cargo build --manifest-path src-tauri/Cargo.toml --features "cuda,tauri/custom-protocol" --release

# Run CUDA-enabled translation tests
CUDA_TOOLKIT_ROOT_DIR=/opt/cuda-12.8 \
CUDA_ARCH_LIST="7.5" \
CC=/usr/bin/gcc-14 \
CXX=/usr/bin/g++-14 \
NVCC_PREPEND_FLAGS="-Xcompiler -include,$PWD/scripts/cuda_glibc_compat.h -diag-suppress=541" \
cargo test --manifest-path src-tauri/Cargo.toml --features cuda --lib translate::tests

# Inspect dynamic dependencies
ldd src-tauri/target/debug/AudioScript | grep -iE 'libcuda|libcudart|libcublas|libcudnn' || true
readelf -d src-tauri/target/debug/AudioScript | grep -iE 'NEEDED.*(libcuda|libcudart|libcublas|libcudnn)' || true
ldconfig -p | grep -iE 'libcuda\.so|libcudart|libcublas'

# Run AudioScript with process-scoped LD_LIBRARY_PATH
LD_LIBRARY_PATH="/opt/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./src-tauri/target/release/AudioScript
```

### 5.3. CPU-only Build (unchanged)

```bash
cargo build --manifest-path src-tauri/Cargo.toml
cargo test --manifest-path src-tauri/Cargo.toml --lib translate::tests
```

---

## 6. Quick Reference: Fish vs Bash / Zsh

| Action | Fish | Bash / Zsh |
| --- | --- | --- |
| Single-command env var | `env VAR=value cmd` *(or `VAR=value cmd` in Fish 3.1+)* | `VAR=value cmd` |
| Local script variable | `set -l var value` | `var=value` (or `local var=value`) |
| Exported session variable | `set -gx VAR value` | `export VAR=value` |
| Last command exit code | `$status` | `$?` |
| Fallback on failure | `cmd; or true` | `cmd \|\| true` |
| `LD_LIBRARY_PATH` without trailing `:` | `set -l lp "/opt/cuda-12.8/lib64"; test -n "$LD_LIBRARY_PATH"; and set lp "$lp:$LD_LIBRARY_PATH"` | `LD_LIBRARY_PATH="/opt/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"` |
| Conditional | `if test "$RC" -ne 0; ...; end` | `if [ "$RC" -ne 0 ]; then ...; fi` |
| Chain on success | `cmd1; and cmd2` | `cmd1 && cmd2` |

---

## 7. Verifying `cuda-dynamic-loading` and Troubleshooting

- **`libcublas.so.12` does not appear in `ldd`:** expected with `cuda-dynamic-loading`. CTranslate2 loads `libcublas.so.12` via `dlopen()` at runtime (`src/cuda/cublas_stub.cc`). Works whenever `/etc/ld.so.conf.d/cuda-12-8.conf` is active or `LD_LIBRARY_PATH=/opt/cuda-12.8/lib64` is passed.
- **`./cuda-installer: error while loading shared libraries: libxml2.so.2`:** on Arch, install `libxml2-legacy` (`sudo pacman -S libxml2-legacy`).
- **`unsupported compiler version: 16.2.1` during `.run` install:** verify in `/var/log/cuda-installer.log` that it is the only error, then add `--override`.
- **`#error -- unsupported GNU version!` when compiling with `nvcc`:** make sure both `CC=/usr/bin/gcc-14` and `CXX=/usr/bin/g++-14` are set (`NVCC_CCBIN` alone is not enough).
- **`exception specification is incompatible` on `cospi`/`sinpi`/`rsqrt` (`bits/mathcalls.h`):** happens on **glibc ≥ 2.41** (e.g. Arch Linux glibc 2.44) + CUDA 12.8. Pass [scripts/cuda_glibc_compat.h](../scripts/cuda_glibc_compat.h) via `NVCC_PREPEND_FLAGS="-Xcompiler -include,$PWD/scripts/cuda_glibc_compat.h -diag-suppress=541"` (`scripts/build-cuda.fish` does this automatically). No `sudo` or edits to `/opt/cuda-12.8` required.
- **`CUDA_TOOLKIT_ROOT_DIR is not specified`:** verify `$CUDA_TOOLKIT_ROOT_DIR/include/cuda.h` exists.
- **`Library libcublas.so.12 is not found or cannot be loaded` at runtime:** check `ldconfig -p | grep cublas` or launch with `LD_LIBRARY_PATH=/opt/cuda-12.8/lib64` (`scripts/build-cuda.fish --run`).
- **`/tmp` runs out of space while extracting `.run`:** download and pass `--tmpdir=/var/tmp/cuda-extract`.
- **Other translation engines:** `ComputeDevice::Cuda` is currently wired for **LMT-60 Fast** (`src-tauri/src/translate/lmt.rs`). `local_nmt` and `nllb` still reject `Cuda` explicitly until wired.

---

## 8. `sm_75` Tensor Core PCI Exceptions (TU116 / TU117)

- **Problem:** Turing (`sm_75`) includes both chips **with** Tensor Cores (`TU102`/`TU104`/`TU106`, e.g. RTX 2060 `10DE:1F08`) and chips **without** physical Tensor Cores (`TU116`/`TU117`, e.g. GTX 1660 SUPER `10DE:21C4`). Checking `major >= 7` alone caused false positives in `gpu_has_fp16_tensor_cores()` and `gpu_has_int8_tensor_cores()`, making `ComputeType::AUTO` pick `int8_float16` instead of `int8_float32`.
- **Solution:** minimal exception table keyed by `Vendor ID:Device ID`, queried via `cudaDeviceGetAttribute(..., cudaDevAttrGpuPciDeviceId, device)` (CUDA 12.8+, no `nvidia-smi`, NVML, or CUPTI). Only consulted when `major == 7 && minor == 5`.
- **Classification source:** official `/usr/share/hwdata/pci.ids` version `2026.12.03` (38 verified `TU116`/`TU117` IDs covering desktop, workstation, and mobile SKUs; `10DE:21C4` also verified on live hardware).
- **Capability separation:** `gpu_supports_int8()` remains untouched (`true` on `sm_75`, native DP4A). Tensor Core checks do not disable CUDA or INT8.
- **Limitations:**
  - Requires `CUDART_VERSION >= 12080` (on older Toolkits the query returns `false` and the prior heuristic is kept).
  - Not a universal detector: unknown or future PCI IDs follow the standard Compute Capability heuristic.
  - No unconfirmed placeholder PCI IDs are included.
- **Adding a future exception:** verify the chip's real `Vendor:Device` in `pci.ids` and silicon technical docs (not just the marketing name), add it to the `switch` in `is_known_no_tensor_cores_pci_id()` inside `CTranslate2/src/cuda/utils.cc` with a comment `(Vendor:Device | silicon | reason | source)`, and validate both the table and `resolve_compute_type(AUTO)` on hardware or C++ regression tests.
- **Persistent patch:** committed in `samuelrubiodev/CTranslate2` @ `b4e743dd90c9fda74d657ed256cf434c96adb111` (branch `cuda-thrust-cccl-2.7.0`) and kept as a reference copy in [`scripts/patches/ctranslate2-tu116-tu117-no-tensor-cores.patch`](../scripts/patches/ctranslate2-tu116-tu117-no-tensor-cores.patch).
