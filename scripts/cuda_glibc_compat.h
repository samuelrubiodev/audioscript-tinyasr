#ifndef AUDIOSCRIPT_CUDA_GLIBC_COMPAT_H
#define AUDIOSCRIPT_CUDA_GLIBC_COMPAT_H

/* glibc 2.41+ (e.g. Arch Linux glibc 2.44) declares cospi/sinpi/rsqrt and
 * their float variants with `noexcept(true)` under IEC 60559 C23 extensions,
 * causing hard errors when parsed after CUDA 12.8's crt/math_functions.h.
 * Including <math.h> before CUDA's header on the nvcc frontend pass only
 * (avoiding double-inclusion during the host g++ post-cudafe pass) keeps
 * _GNU_SOURCE intact for libstdc++ and lets nvcc compile cleanly. */
#if defined(__linux__) && defined(__CUDACC__) && !defined(__CUDA_INTERNAL_COMPILATION__)
#  include <features.h>
#  if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 41))
#    include <math.h>
#  endif
#endif

#endif
