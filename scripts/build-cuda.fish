#!/usr/bin/env fish
# Compila o verifica AudioScript con el backend CUDA de CTranslate2 (sm_75 por defecto)
# sin modificar la configuración global del shell ni del sistema.
#
# Uso:
#   scripts/build-cuda.fish [opciones]
#
# Opciones:
#   --dev        Inicia AudioScript en modo desarrollo (Tauri + Vite + CUDA en una terminal)
#   --release    Compila en perfil release
#   --check      Ejecuta `cargo check` en lugar de `cargo build`
#   --test       Ejecuta `cargo test --lib translate::tests`
#   --inspect    Inspecciona dependencias dinámicas (`ldd` / `readelf`) del binario generado
#   --run        Ejecuta `AudioScript` con LD_LIBRARY_PATH limitado al proceso (si existe lib64)
#   -h, --help   Muestra esta ayuda
#
# Variables sobreescribibles:
#   CUDA_TOOLKIT_ROOT_DIR  (por defecto: /opt/cuda-12.8)
#   CUDA_ARCH_LIST         (por defecto: 7.5 — Turing / GTX 1660 SUPER)
#   CC                     (por defecto: /usr/bin/gcc-14)
#   CXX                    (por defecto: /usr/bin/g++-14)
#   CMAKE_PARALLEL         (opcional: número de hilos para CMake)

set -l script_dir (cd (dirname (status filename)); and pwd)
set -l repo_root (cd "$script_dir/.."; and pwd)
set -l manifest "$repo_root/src-tauri/Cargo.toml"

# Defaults aislados (solo se pasan al subproceso env/cargo)
set -l cuda_root (test -n "$CUDA_TOOLKIT_ROOT_DIR"; and echo "$CUDA_TOOLKIT_ROOT_DIR"; or echo "/opt/cuda-12.8")
set -l cuda_arch (test -n "$CUDA_ARCH_LIST"; and echo "$CUDA_ARCH_LIST"; or echo "7.5")
set -l cc_bin (test -n "$CC"; and echo "$CC"; or echo "/usr/bin/gcc-14")
set -l cxx_bin (test -n "$CXX"; and echo "$CXX"; or echo "/usr/bin/g++-14")

set -l action "build"
set -l profile "debug"
set -l do_dev 0
set -l do_check 0
set -l do_test 0
set -l do_release 0
set -l do_inspect 0
set -l do_run 0
set -l cargo_args

for arg in $argv
    switch $arg
        case --dev
            set action "dev"
            set do_dev 1
        case --release
            set profile "release"
            set do_release 1
        case --check
            set action "check"
            set do_check 1
        case --test
            set action "test"
            set do_test 1
        case --inspect
            set do_inspect 1
        case --run
            set do_run 1
        case -h --help
            sed -n '2,22p' (status filename) | string replace -r '^# ?' ''
            exit 0
        case '*'
            set -a cargo_args $arg
    end
end

# Validación de combinaciones ambiguas
if test $do_dev -eq 1
    if test $do_release -eq 1 -o $do_check -eq 1 -o $do_test -eq 1 -o $do_run -eq 1 -o $do_inspect -eq 1
        echo "Error: --dev no se puede combinar con --release, --check, --test, --run ni --inspect." >&2
        echo "Uso: scripts/build-cuda.fish --dev" >&2
        exit 2
    end
end

if test $do_check -eq 1 -a $do_test -eq 1
    echo "Error: --check y --test son mutuamente excluyentes." >&2
    exit 2
end

if test $do_check -eq 1 -a $do_run -eq 1
    echo "Error: --check no genera binario ejecutable, no se puede combinar con --run." >&2
    exit 2
end

# Comprobaciones previas antes de invocar Cargo
if not test -x "$cuda_root/bin/nvcc"
    echo "Error: no se encontró nvcc ejecutable en $cuda_root/bin/nvcc" >&2
    echo "Ajusta CUDA_TOOLKIT_ROOT_DIR o revisa docs/cuda_linux.md" >&2
    exit 1
end

if not test -f "$cuda_root/include/cuda.h"
    echo "Error: falta $cuda_root/include/cuda.h" >&2
    exit 1
end

if not test -x "$cc_bin"
    echo "Error: no se encontró compilador C en $cc_bin (CUDA 12.8 requiere GCC <= 14)" >&2
    echo "Ajusta CC o instala GCC 14 independiente (ver docs/cuda_linux.md)." >&2
    exit 1
end

if not test -x "$cxx_bin"
    echo "Error: no se encontró compilador C++ en $cxx_bin (CUDA 12.8 requiere G++ <= 14)" >&2
    echo "Ajusta CXX o instala G++ 14 independiente (ver docs/cuda_linux.md)." >&2
    exit 1
end

set -l nvcc_ver ("$cuda_root/bin/nvcc" --version | string match -r 'release [0-9.]+, V[0-9.]+' | head -n 1)
set -l gcc_ver ("$cc_bin" --version | head -n 1)

set -l cargo_features "cuda"
if test "$action" = "build" -a "$profile" = "release"
    # Sin `tauri/custom-protocol`, un `cargo build --release` directo compila con
    # `cfg(dev)=true` y apunta a `http://localhost:5183` en lugar de embeber `../dist`.
    set cargo_features "cuda,tauri/custom-protocol"
end

echo "==> Configuracion CUDA experimental (solo para este comando)"
echo "    CUDA_TOOLKIT_ROOT_DIR = $cuda_root ($nvcc_ver)"
echo "    CUDA_ARCH_LIST        = $cuda_arch"
echo "    CC                    = $cc_bin ($gcc_ver)"
echo "    CXX                   = $cxx_bin"
echo "    Cargo action/profile  = $action / $profile (features: $cargo_features)"

if command -q nvidia-smi
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sed 's/^/    GPU                   = /'
else
    echo "    GPU                   = (nvidia-smi no disponible; se continúa solo con compilación)"
end

set -l env_args \
    "CUDA_TOOLKIT_ROOT_DIR=$cuda_root" \
    "CUDA_ARCH_LIST=$cuda_arch" \
    "CC=$cc_bin" \
    "CXX=$cxx_bin"

# Compatibilidad con glibc 2.41+ (p. ej. Arch Linux glibc 2.44) + CUDA 12.8 sin tocar /opt/cuda-12.8
set -l glibc_compat "$script_dir/cuda_glibc_compat.h"
if test -f "$glibc_compat"
    set -l nvcc_flags "-Xcompiler -include,$glibc_compat -diag-suppress=541"
    if test -n "$NVCC_PREPEND_FLAGS"
        set nvcc_flags "$nvcc_flags $NVCC_PREPEND_FLAGS"
    end
    set -a env_args "NVCC_PREPEND_FLAGS=$nvcc_flags"
    echo "    glibc compat header   = $glibc_compat"
end

if test -n "$CMAKE_PARALLEL"
    set -a env_args "CMAKE_PARALLEL=$CMAKE_PARALLEL"
end

set -l cuda_lib "$cuda_root/lib64"
set -l ld_path "$cuda_lib"
if test -n "$LD_LIBRARY_PATH"
    set ld_path "$cuda_lib:$LD_LIBRARY_PATH"
end

set -l profile_flag
if test "$profile" = "release"
    set profile_flag "--release"
end

switch $action
    case dev
        if not command -q pnpm
            echo "Error: no se encontró pnpm en PATH (requerido por --dev para Tauri y Vite)." >&2
            exit 1
        end
        echo "    LD_LIBRARY_PATH       = $ld_path"
        echo "==> Iniciando AudioScript en modo desarrollo (Tauri ejecutará beforeDevCommand: pnpm dev)"
        cd "$repo_root"; and exec env $env_args "LD_LIBRARY_PATH=$ld_path" pnpm tauri dev --features=cuda $cargo_args
    case check
        env $env_args cargo check --manifest-path "$manifest" --features "$cargo_features" $profile_flag $cargo_args
    case test
        env $env_args cargo test --manifest-path "$manifest" --features "$cargo_features" $profile_flag --lib translate::tests $cargo_args
    case build
        if test "$profile" = "release"
            if not test -f "$repo_root/dist/index.html"; or not test -f "$repo_root/dist/overlay.html"
                echo "Error: falta dist/index.html o dist/overlay.html para empaquetar el frontend en release." >&2
                echo "Ejecuta primero: pnpm build" >&2
                exit 1
            end
        end
        env $env_args cargo build --manifest-path "$manifest" --features "$cargo_features" $profile_flag $cargo_args
end
or exit $status

set -l bin_path "$repo_root/src-tauri/target/$profile/AudioScript"

if test $do_inspect -eq 1
    if not test -f "$bin_path"
        echo "Aviso: no existe $bin_path para inspeccionar" >&2
    else
        echo "==> Dependencias dinamicas (ldd)"
        ldd "$bin_path" | grep -iE 'libcuda|libcudart|libcublas|libcudnn'; or echo "    (ninguna referencia directa DT_NEEDED a cuda/cublas/cudnn; con cuda-dynamic-loading, libcublas.so.12 se carga con dlopen en runtime)"
        if command -q readelf
            echo "==> Entradas NEEDED (readelf -d)"
            readelf -d "$bin_path" | grep -iE 'NEEDED.*(libcuda|libcudart|libcublas|libcudnn)'; or echo "    (sin entradas NEEDED de cuda/cublas/cudnn)"
        end
        echo "==> Bibliotecas CUDA visibles en ldconfig"
        ldconfig -p | grep -iE 'libcuda\.so|libcudart|libcublas'; or echo "    (ninguna en ldconfig)"
    end
end

if test $do_run -eq 1
    if not test -f "$bin_path"
        echo "Error: no se encontró el binario $bin_path" >&2
        exit 1
    end
    echo "==> Ejecutando $bin_path con LD_LIBRARY_PATH=$ld_path"
    env "LD_LIBRARY_PATH=$ld_path" "$bin_path"
end
