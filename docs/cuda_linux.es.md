# Compilación CUDA de AudioScript en Linux

[English](cuda_linux.md) · **Español**

Esta guía documenta cómo instalar **CUDA Toolkit 12.8.1** en una ruta aislada, compilar AudioScript con soporte CUDA para **CTranslate2** (LMT-60 Fast) sin afectar las compilaciones CPU-only ni el driver NVIDIA del sistema, y comparar las diferencias entre **Arch Linux** y otras distribuciones.

> **Estado de la característica:** `cuda` es opt-in y no forma parte de las features por defecto; la compilación CPU-only sigue siendo la configuración predeterminada.

---

## 1. Resumen técnico y versiones fijadas

| Componente | Versión / Commit | Notas |
| --- | --- | --- |
| `ct2rs` | `0.10.1` (`samuelrubiodev/ctranslate2-rs` @ `dfe6c6b8d5137f3e62f79d0bbd986b69ad802707`, rama `cuda-thrust-cccl-2.7.0`) | Fija el submódulo `CTranslate2` al fork persistente con el parche PCI |
| `CTranslate2` | `v4.8.2` + fix MKL + parche PCI (`samuelrubiodev/CTranslate2` @ `b4e743dd90c9fda74d657ed256cf434c96adb111`, rama `cuda-thrust-cccl-2.7.0`) | Conserva la selección en runtime del allocator MKL (`a353c14e`) y la tabla TU116/TU117 |
| `third_party/thrust` | **CCCL 2.7.0** (`b5fe509fd11a925f90d6495176707cc1184eed9d`) | Obligatorio al compilar con `WITH_CUDA=ON` (`cub/`, `thrust/`, `libcudacxx/`) |
| `third_party/cutlass` | `bbe579a9e3beb6ea6626d9227ec32d0dae119a49` | Omitido por Cargo (`update = none`); no se usa sin `flash-attention` |
| **CUDA Toolkit** | **12.8.1** (`nvcc` `V12.8.93`, `cuBLAS` `12.8.4.1`) | Versión oficial de referencia de CTranslate2 v4.8.2 |
| **Host compiler (`nvcc`)** | **GCC/G++ 14** (rango oficial de CUDA 12.8: GCC 6–14) | Se mantiene separado del compilador del sistema |
| **cuDNN / Flash Attention** | **Desactivados** | cuDNN es opcional desde CTranslate2 v4.6.3; Flash Attention es solo `sm_80+` |

### Por qué CUDA 12.8.1 y no CUDA 13.x

- CTranslate2 v4.8.2 fija **CCCL 2.7.0** (era CUDA 12.x). CUDA 13.x migra a **CCCL 3.x** (`include/cccl/` y cambios incompatibles de headers/APIs); su soporte completo en CTranslate2 se planifica para 5.0.
- El driver NVIDIA **620.85.02** (`CUDA UMD 13.5`) es retrocompatible con aplicaciones compiladas con CUDA 12.8.
- CUDA 13.x solo admite oficialmente hasta GCC 15, así que en distribuciones rolling con GCC 16 tampoco evita instalar un GCC anterior.

### Qué hace la feature `cuda` en `src-tauri/Cargo.toml`

```toml
[features]
cuda = ["ct2rs/cuda", "ct2rs/cuda-dynamic-loading", "ct2rs/cuda-small-binary"]
```

- `ct2rs/cuda`: activa `WITH_CUDA=ON` en CMake y compila los kernels `.cu`.
- `ct2rs/cuda-dynamic-loading`: evita enlazar estáticamente `libcublas_static.a`, `libcublasLt_static.a` y `libculibos.a`. En su lugar compila `cublas_stub.cc`, que carga `libcublas.so.12` con `dlopen` en tiempo de ejecución.
  - **Importante:** *no* elimina la necesidad del CUDA Toolkit durante la compilación. `ct2rs/build.rs` sigue enlazando `libcudart_static.a` y `nvcc` necesita `cuda.h`, `cublas_v2.h`, `curand_kernel.h` y CCCL 2.7.0.
- `ct2rs/cuda-small-binary`: pasa `-Xfatbin=-compress-all` a `nvcc` para reducir el tamaño del binario.
- **CPU-only intacto:** `cuda` no está en `default`. Un `cargo build` o `cargo test` normal no usa CUDA ni GCC 14.

---

## 2. Arquitectura GPU (`CUDA_ARCH_LIST`)

`ct2rs/build.rs` lee `CUDA_ARCH_LIST` para no compilar kernels innecesarios para otras arquitecturas.

| GPU | Arquitectura | Compute Capability | `CUDA_ARCH_LIST` | Notas |
| --- | --- | --- | --- | --- |
| GTX 1660 SUPER / RTX 20xx / T4 | Turing | `sm_75` | **`7.5`** | Sin BF16 ni Flash Attention (`sm_80+`). Soporta `int8`, `int8_float32`, `float32`; `int8_float16`/`float16` funcionan en Turing con Tensor Cores y se rechazan en TU116/TU117. |
| A100 | Ampere | `sm_80` | `8.0` | Soporta BF16 y Flash Attention |
| RTX 30xx | Ampere | `sm_86` | `8.6` | Soporta BF16 y Flash Attention |
| RTX 40xx | Ada Lovelace | `sm_89` | `8.9` | Soporta BF16 y Flash Attention |
| Múltiples GPUs | Varias | — | `"7.5;8.6"` | Separadas por `;` |

---

## 3. Diferencias entre Arch Linux y otras distribuciones

| Aspecto | Arch Linux (rolling) | Ubuntu 22.04 / 24.04 / Debian | Fedora / RHEL / Rocky |
| --- | --- | --- | --- |
| **Compilador GCC por defecto** | Muy reciente (p. ej. **GCC 16.2.1**), incompatible con `nvcc` 12.8 | Ubuntu 22.04: GCC 11; 24.04: GCC 13/14 (compatibles directo) | Fedora reciente puede superar GCC 14; RHEL 8/9 usa GCC más antiguo o `gcc-toolset` |
| **Cómo instalar GCC 14 aparte** | `gcc14` precompilado desde repo AUR/binario (evita compilar GCC desde fuente) | `sudo apt install gcc-14 g++-14` | `sudo dnf install gcc14 gcc14-c++` (o `gcc-toolset-*`) |
| **`libxml2` para el `.run` de NVIDIA** | Tiene `libxml2.so.16`; el instalador `.run` falla pidiendo `libxml2.so.2` → instalar **`libxml2-legacy`** | Generalmente ya dispone de `libxml2.so.2` (`libxml2`) | Depende de la versión; suele incluirse o resolverse usando paquetes `.rpm` |
| **Instalación de CUDA 12.8** | El paquete `cuda` de Arch va por la última rama (13.x); para 12.8 se usa el **`.run` aislado** en `/opt/cuda-12.8` | Repo oficial de NVIDIA (`cuda-toolkit-12-8`) en `/usr/local/cuda-12.8` | Repo oficial de NVIDIA (`cuda-toolkit-12-8`) con `dnf` |
| **CMake** | `cmake 4.x` (todavía incluye `FindCUDA.cmake`; `ct2rs/build.rs` fija `CMAKE_POLICY_VERSION_MINIMUM=3.5`) | `cmake 3.22–3.28` | `cmake 3.22+` |
| **`glibc` (conflicto con CUDA 12.8)** | **glibc 2.41–2.44+**: conflicto `noexcept (true)` en `cospi`/`sinpi`/`rsqrt` → resuelto sin `sudo` con [`scripts/cuda_glibc_compat.h`](../scripts/cuda_glibc_compat.h) | Ubuntu 22.04/24.04 (glibc ≤ 2.39): no suele ocurrir | Fedora reciente con glibc ≥ 2.41: también se beneficia del header |
| **`/tmp` para el `.run`** | Suele ser `tmpfs` (limitado en RAM, p. ej. 7.7 GB) → usar **`/var/tmp`** | Suele estar en disco, aunque conviene verificar `df -h /tmp` | Suele ser `tmpfs` → usar **`/var/tmp`** |
| **Driver NVIDIA** | `nvidia-open` + `nvidia-utils` vía `pacman` (no usar `--driver` en el `.run`) | `nvidia-driver-*` vía `apt` / `ubuntu-drivers` | `akmod-nvidia` (RPM Fusion) |

> **NixOS / entornos inmutables:** en lugar del `.run`, usa un `nix-shell` / flake FHS con `cudaPackages_12_8` y `gcc14`, pasando `CUDA_TOOLKIT_ROOT_DIR`, `CC` y `CXX`.

### Detalle importante sobre `NVCC_CCBIN` vs `CC`/`CXX`

En `CTranslate2/CMakeLists.txt`, CMake ejecuta:

```cmake
set(CUDA_HOST_COMPILER ${CMAKE_CXX_COMPILER})
```

Por tanto, **no basta con definir `NVCC_CCBIN`**: debes pasar **`CC`** y **`CXX`** apuntando a `gcc-14` y `g++-14` para que tanto la compilación C++ como el host compiler de `nvcc` usen GCC 14.

---

## 4. Instalación aislada de CUDA Toolkit 12.8.1 (`.run`)

Pensada especialmente para Arch Linux (y cualquier distro donde no quieras sobrescribir el driver ni el paquete CUDA del sistema).

### 4.1. Requisitos previos en Arch Linux

```bash
# 1. Solo si usas el instalador .run y falla con: libxml2.so.2: cannot open shared object file
sudo pacman -S libxml2-legacy

# 2. Instalar gcc14 / g++-14 sin reemplazar /usr/bin/gcc (16.x)
# (En este equipo se instaló gcc14 precompilado desde un repositorio binario/AUR.)
# Verifica que coexisten:
gcc --version | head -n 1      # 16.x (sistema)
gcc-14 --version | head -n 1   # 14.x (para CUDA 12.8)
```

### 4.2. Descarga y verificación (en `/var/tmp`, no en `/tmp`)

Se necesitan ~18–22 GB de pico temporal (5.1 GiB de `.run` + extracción + instalación) y ~6–9 GB finales.

```bash
mkdir -p /var/tmp/cuda-12.8-install /var/tmp/cuda-extract
cd /var/tmp/cuda-12.8-install
curl -L -O https://developer.download.nvidia.com/compute/cuda/12.8.1/local_installers/cuda_12.8.1_570.124.06_linux.run

# MD5 oficial publicado por NVIDIA (12.8.1 no publica sha256sum.txt)
echo "e281945bf4ea42788db29457ebc1e6ae  cuda_12.8.1_570.124.06_linux.run" | md5sum -c -
# SHA-256 de referencia registrado localmente:
# 228f6bcaf5b7618d032939f431914fc92d0e5ed39ebe37098a24502f26a19797
```

### 4.3. Instalar únicamente el Toolkit en `/opt/cuda-12.8`

Primero **sin `--override`**:

```bash
sudo sh /var/tmp/cuda-12.8-install/cuda_12.8.1_570.124.06_linux.run \
  --silent \
  --toolkit \
  --toolkitpath=/opt/cuda-12.8 \
  --tmpdir=/var/tmp/cuda-extract \
  --no-man-page
```

- **Nunca añadas `--driver`** si el driver ya está gestionado por tu distribución.
- Si falla por comprobación de compilador (en Arch con GCC 16.2.1, `/var/log/cuda-installer.log` mostrará `unsupported compiler version: 16.2.1`), es seguro añadir `--override` porque **solo** omite esa comprobación del instalador (el Toolkit precompilado no compila nada al instalarse).

### 4.4. Verificación posterior

```bash
/opt/cuda-12.8/bin/nvcc --version
ls -la /opt/cuda-12.8/include/cuda.h \
       /opt/cuda-12.8/lib64/libcudart_static.a \
       /opt/cuda-12.8/lib64/libcublas.so.12*
nvidia-smi --query-gpu=name,driver_version --format=csv
ls -ld /opt/cuda-12.8 /opt/cuda /usr/local/cuda 2>&1 || true
ls -la /etc/ld.so.conf.d/cuda* 2>&1 || true
```

> **Efectos globales del instalador `.run`:**
> Aunque no existe un flag `--no-symlinks`, el instalador oficial 12.8.1 suele crear:
> 1. `/usr/local/cuda -> /opt/cuda-12.8/`
> 2. `/etc/ld.so.conf.d/cuda-12-8.conf` (registra `libcudart.so.12`, `libcublas.so.12` y `libcublasLt.so.12` en `ldconfig` sin sombrear `/usr/lib/libcuda.so`).
>
> Si quieres aislamiento absoluto y prescindir de ambos:
> ```bash
> # Verificar destino antes de borrar
> readlink -f /usr/local/cuda
> sudo rm /usr/local/cuda
> sudo rm /etc/ld.so.conf.d/cuda-12-8.conf && sudo ldconfig
> ```
> Con `/etc/ld.so.conf.d/cuda-12-8.conf` eliminado, deberás pasar `LD_LIBRARY_PATH=/opt/cuda-12.8/lib64` al ejecutar el binario CUDA (los modos `--run` y `--dev` de `scripts/build-cuda.fish` ya lo hacen).

### 4.5. Limpieza de temporales y reversión

```bash
# Limpiar el instalador tras confirmar que todo funciona (~5.1 GiB)
rm -rf /var/tmp/cuda-12.8-install /var/tmp/cuda-extract

# Reversión completa del Toolkit (si quieres desinstalarlo)
sudo /opt/cuda-12.8/bin/cuda-uninstaller
sudo rm -rf /opt/cuda-12.8
# (Y opcionalmente retirar /usr/local/cuda y /etc/ld.so.conf.d/cuda-12-8.conf como arriba)
```

---

## 5. Compilar y probar AudioScript con CUDA

### 5.1. Con Fish (`scripts/build-cuda.fish`)

El script [scripts/build-cuda.fish](../scripts/build-cuda.fish) valida rutas, versiones de `nvcc` y `gcc-14`, y exporta las variables **únicamente** para ese comando de Cargo:

```fish
# Iniciar desarrollo desde una sola terminal (Tauri ejecuta beforeDevCommand: pnpm dev)
scripts/build-cuda.fish --dev

# Compilar en debug (GTX 1660 SUPER / sm_75) e inspeccionar dependencias
scripts/build-cuda.fish --inspect

# Compilar en release (requiere `pnpm build` previo; activa `tauri/custom-protocol`)
pnpm build
scripts/build-cuda.fish --release --inspect

# Solo comprobación rápida de tipos/enlaces
scripts/build-cuda.fish --check

# Ejecutar tests de traducción compilados con CUDA
scripts/build-cuda.fish --test

# Ejecutar el binario release local con frontend embebido y LD_LIBRARY_PATH aislado
scripts/build-cuda.fish --release --run

# Sobrescribir valores en otras GPUs o distros (ej. Ubuntu con GCC 13 y RTX 4070)
CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-12.8 CUDA_ARCH_LIST=8.9 CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13 scripts/build-cuda.fish --release
```

### 5.2. Equivalente en Bash / Zsh (y `sh` POSIX)

En distros con **glibc ≥ 2.41** (como Arch Linux), pasa también `NVCC_PREPEND_FLAGS` con [scripts/cuda_glibc_compat.h](../scripts/cuda_glibc_compat.h) (`scripts/build-cuda.fish` lo añade automáticamente):

```bash
# Compilar en debug
CUDA_TOOLKIT_ROOT_DIR=/opt/cuda-12.8 \
CUDA_ARCH_LIST="7.5" \
CC=/usr/bin/gcc-14 \
CXX=/usr/bin/g++-14 \
NVCC_PREPEND_FLAGS="-Xcompiler -include,$PWD/scripts/cuda_glibc_compat.h -diag-suppress=541" \
cargo build --manifest-path src-tauri/Cargo.toml --features cuda

# Compilar en release (embebe frontendDist una vez compilado dist/)
pnpm build
CUDA_TOOLKIT_ROOT_DIR=/opt/cuda-12.8 \
CUDA_ARCH_LIST="7.5" \
CC=/usr/bin/gcc-14 \
CXX=/usr/bin/g++-14 \
NVCC_PREPEND_FLAGS="-Xcompiler -include,$PWD/scripts/cuda_glibc_compat.h -diag-suppress=541" \
cargo build --manifest-path src-tauri/Cargo.toml --features "cuda,tauri/custom-protocol" --release

# Ejecutar tests de traducción con CUDA
CUDA_TOOLKIT_ROOT_DIR=/opt/cuda-12.8 \
CUDA_ARCH_LIST="7.5" \
CC=/usr/bin/gcc-14 \
CXX=/usr/bin/g++-14 \
NVCC_PREPEND_FLAGS="-Xcompiler -include,$PWD/scripts/cuda_glibc_compat.h -diag-suppress=541" \
cargo test --manifest-path src-tauri/Cargo.toml --features cuda --lib translate::tests

# Inspeccionar dependencias dinámicas
ldd src-tauri/target/debug/AudioScript | grep -iE 'libcuda|libcudart|libcublas|libcudnn' || true
readelf -d src-tauri/target/debug/AudioScript | grep -iE 'NEEDED.*(libcuda|libcudart|libcublas|libcudnn)' || true
ldconfig -p | grep -iE 'libcuda\.so|libcudart|libcublas'

# Ejecutar AudioScript con LD_LIBRARY_PATH limitado al proceso
LD_LIBRARY_PATH="/opt/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  ./src-tauri/target/release/AudioScript
```

### 5.3. Compilación CPU-only (sin cambios)

```bash
cargo build --manifest-path src-tauri/Cargo.toml
cargo test --manifest-path src-tauri/Cargo.toml --lib translate::tests
```

---

## 6. Equivalencias rápidas: Fish vs Bash / Zsh

| Acción | Fish | Bash / Zsh |
| --- | --- | --- |
| Variable solo para un comando | `env VAR=valor cmd` *(o `VAR=valor cmd` en Fish 3.1+)* | `VAR=valor cmd` |
| Variable local en script | `set -l var valor` | `var=valor` (o `local var=valor`) |
| Variable exportada en sesión | `set -gx VAR valor` | `export VAR=valor` |
| Código de salida del último comando | `$status` | `$?` |
| Fallback si comando falla | `cmd; or true` | `cmd \|\| true` |
| `LD_LIBRARY_PATH` sin `:` suelto | `set -l lp "/opt/cuda-12.8/lib64"; test -n "$LD_LIBRARY_PATH"; and set lp "$lp:$LD_LIBRARY_PATH"` | `LD_LIBRARY_PATH="/opt/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"` |
| Condicional | `if test "$RC" -ne 0; ...; end` | `if [ "$RC" -ne 0 ]; then ...; fi` |
| Encadenar si tiene éxito | `cmd1; and cmd2` | `cmd1 && cmd2` |

---

## 7. Verificación de `cuda-dynamic-loading` y resolución de problemas

- **`libcublas.so.12` no aparece en `ldd`:** es el comportamiento esperado con `cuda-dynamic-loading`. CTranslate2 carga `libcublas.so.12` mediante `dlopen()` en runtime (`src/cuda/cublas_stub.cc`). Si `/etc/ld.so.conf.d/cuda-12-8.conf` está activo o pasas `LD_LIBRARY_PATH=/opt/cuda-12.8/lib64`, la carga funciona correctamente.
- **`./cuda-installer: error while loading shared libraries: libxml2.so.2`:** en Arch, instala `libxml2-legacy` (`sudo pacman -S libxml2-legacy`).
- **`unsupported compiler version: 16.2.1` al instalar el `.run`:** confirma en `/var/log/cuda-installer.log` que es el único error y añade `--override`.
- **`#error -- unsupported GNU version!` al compilar con `nvcc`:** asegúrate de pasar `CC=/usr/bin/gcc-14 CXX=/usr/bin/g++-14` (no basta con `NVCC_CCBIN`).
- **`exception specification is incompatible` en `cospi`/`sinpi`/`rsqrt` (`bits/mathcalls.h`):** ocurre con **glibc ≥ 2.41** (p. ej. Arch Linux glibc 2.44) + CUDA 12.8. Usa [scripts/cuda_glibc_compat.h](../scripts/cuda_glibc_compat.h) vía `NVCC_PREPEND_FLAGS="-Xcompiler -include,$PWD/scripts/cuda_glibc_compat.h -diag-suppress=541"` (`scripts/build-cuda.fish` lo hace automáticamente). No requiere `sudo` ni editar `/opt/cuda-12.8`.
- **`CUDA_TOOLKIT_ROOT_DIR is not specified`:** verifica que `$CUDA_TOOLKIT_ROOT_DIR/include/cuda.h` existe.
- **`Library libcublas.so.12 is not found or cannot be loaded` en runtime:** comprueba `ldconfig -p | grep cublas` o lanza el binario con `LD_LIBRARY_PATH=/opt/cuda-12.8/lib64` (`scripts/build-cuda.fish --run`).
- **`/tmp` se queda sin espacio al extraer el `.run`:** descarga y usa `--tmpdir=/var/tmp/cuda-extract`.
- **Diferencia con otros motores:** actualmente la selección de dispositivo `ComputeDevice::Cuda` está cableada en **LMT-60 Fast** (`src-tauri/src/translate/lmt.rs`). `local_nmt` y `nllb` siguen rechazando `Cuda` explícitamente hasta cablearlos.

---

## 8. Excepciones PCI de Tensor Cores en `sm_75` (TU116 / TU117)

- **Problema:** en la arquitectura Turing (`sm_75`) coexisten chips **con** Tensor Cores (`TU102`/`TU104`/`TU106`, p. ej. RTX 2060 `10DE:1F08`) y chips **sin** Tensor Cores físicos (`TU116`/`TU117`, p. ej. GTX 1660 SUPER `10DE:21C4`). Comprobar solo `major >= 7` provocaba falsos positivos en `gpu_has_fp16_tensor_cores()` y `gpu_has_int8_tensor_cores()`, haciendo que `ComputeType::AUTO` eligiera `int8_float16` en lugar de `int8_float32`.
- **Solución:** tabla mínima de excepciones basada en `Vendor ID:Device ID` consultada con `cudaDeviceGetAttribute(..., cudaDevAttrGpuPciDeviceId, device)` (CUDA 12.8+, sin `nvidia-smi`, NVML ni CUPTI). Solo se aplica cuando `major == 7 && minor == 5`.
- **Fuente de clasificación:** base oficial `/usr/share/hwdata/pci.ids` versión `2026.12.03` (38 IDs `TU116`/`TU117` verificados con nombre comercial/profesional/móvil; `10DE:21C4` verificado además en hardware real).
- **Separación de capacidades:** `gpu_supports_int8()` permanece intacta (`true` en `sm_75`, DP4A nativo). Las funciones de Tensor Cores no desactivan CUDA ni INT8.
- **Limitaciones:**
  - Requiere `CUDART_VERSION >= 12080` (en Toolkits anteriores la consulta devuelve `false` y se mantiene la heurística previa).
  - No es un detector universal: los identificadores desconocidos o futuros siguen la política general basada en Compute Capability.
  - No se incluyen placeholders PCI sin nombre comercial confirmado.
- **Cómo añadir una excepción futura:** verifica el `Vendor:Device` real del chip en `pci.ids` y en documentación técnica del silicio (no solo el nombre comercial), añádelo al `switch` de `is_known_no_tensor_cores_pci_id()` en `CTranslate2/src/cuda/utils.cc` con comentario `(Vendor:Device | silicio | motivo | fuente)` y valida tanto la tabla como `resolve_compute_type(AUTO)` en hardware real o pruebas C++ de regresión.
- **Parche reproducible:** incorporado en `samuelrubiodev/CTranslate2` @ `b4e743dd90c9fda74d657ed256cf434c96adb111` (rama `cuda-thrust-cccl-2.7.0`) y conservado como referencia en [`scripts/patches/ctranslate2-tu116-tu117-no-tensor-cores.patch`](../scripts/patches/ctranslate2-tu116-tu117-no-tensor-cores.patch).
