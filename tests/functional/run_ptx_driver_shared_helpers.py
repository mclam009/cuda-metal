#!/usr/bin/env python3
"""Raw-PTX modules whose kernels share a helper load on the typed backend and run.

The driver lowers each entry of a module to its own Metal translation unit and links them into one metallib. A helper
that the lowering synthesizes (the 32-bit CAS loop, the threadgroup float add, the 64-bit atomics) had external
linkage, so two entries that both needed one defined it twice and the AIR link failed ("symbol multiply defined"). The
emitter then fell back to an experimental container with one kernel, which the driver took for a missing Metal
toolchain: the typed lowering was dropped without a word, and when the legacy lowering could not take the module
either, cuModuleLoadData answered CUDA_ERROR_JIT_COMPILER_NOT_FOUND. An OpenMP program with two reductions across
teams (a counter and a sum) is such a module.

Each module here has two entries that need the same helper, or call the same `.func`; it must load in the default and
the strict typed mode (CUMETAL_PTX_BACKEND=cumetal-ir), and both kernels must compute their results.
"""
import ctypes as c
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ptr, u32, u64 = c.c_void_p, c.c_uint32, c.c_uint64
SUCCESS = 0

HEADER = """
.version 7.0
.target sm_80
.address_size 64
"""

# Each kernel writes its result to out[slot] (eight bytes per slot).
CAS = HEADER + """
.visible .entry cas_a(.param .u64 out)
{
    .reg .b32 %r<2>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    atom.global.cas.b32 %r1, [%rd2], 0, 7;
    ret;
}

.visible .entry cas_b(.param .u64 out)
{
    .reg .b32 %r<2>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    atom.global.cas.b32 %r1, [%rd2+8], 0, 9;
    ret;
}
"""


def shared_add(name, slot, addend):
    return f"""
.visible .entry {name}(.param .u64 out)
{{
    .shared .align 4 .b8 sum_{name}[4];
    .reg .pred %p<2>;
    .reg .b32 %r<2>;
    .reg .f32 %f<3>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    setp.eq.u32 %p1, %r1, 0;
    mov.u64 %rd3, sum_{name};
    @%p1 st.shared.f32 [%rd3], 0f00000000;
    bar.sync 0;
    atom.shared.add.f32 %f1, [%rd3], {addend};
    bar.sync 0;
    @%p1 ld.shared.f32 %f2, [%rd3];
    @%p1 st.global.f32 [%rd2+{8 * slot}], %f2;
    ret;
}}
"""


SHARED_FLOAT_ADD = HEADER + shared_add('shared_add_a', 0, '0f3F800000') + shared_add('shared_add_b', 1, '0f40000000')


def wide_add(name, slot):
    return f"""
.visible .entry {name}(.param .u64 out)
{{
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    atom.global.add.u64 %rd3, [%rd2+{8 * slot}], 4294967296;
    ret;
}}
"""


WIDE_ADD = HEADER + wide_add('wide_add_a', 0) + wide_add('wide_add_b', 1)


def caller(name, slot, argument):
    return f"""
.visible .entry {name}(.param .u64 out)
{{
    .reg .b32 %r<3>;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, {argument};
    {{
    .param .b32 param0;
    st.param.b32 [param0], %r1;
    .param .b32 retval0;
    call.uni (retval0), twice_plus_one, (param0);
    ld.param.b32 %r2, [retval0];
    }}
    st.global.u32 [%rd2+{8 * slot}], %r2;
    ret;
}}
"""


SHARED_FUNC = HEADER + """
.func (.param .b32 func_retval0) twice_plus_one(.param .b32 twice_plus_one_param_0)
.noinline
{
    .reg .b32 %r<4>;
    ld.param.u32 %r1, [twice_plus_one_param_0];
    add.s32 %r2, %r1, %r1;
    add.s32 %r3, %r2, 1;
    st.param.b32 [func_retval0], %r3;
    ret;
}
""" + caller('func_a', 0, 20) + caller('func_b', 1, 49)

# name, PTX, kernels with their block size, the 64-bit words expected in out[0], out[1]
MODULES = [
    ('32-bit device CAS', CAS, [('cas_a', 1), ('cas_b', 1)], [7, 9]),
    ('threadgroup float add', SHARED_FLOAT_ADD, [('shared_add_a', 64), ('shared_add_b', 64)],
     [struct.unpack('<I', struct.pack('<f', 64.0))[0], struct.unpack('<I', struct.pack('<f', 128.0))[0]]),
    ('64-bit atomic add', WIDE_ADD, [('wide_add_a', 32), ('wide_add_b', 16)], [32 << 32, 16 << 32]),
    ('shared .func', SHARED_FUNC, [('func_a', 1), ('func_b', 1)], [41, 99]),
]

lib = None


def api(name, types, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = types, c.c_int
    return fn(*args)


def check(name, ptx, kernels, wanted, backend):
    label = f'{backend or "default"}: {name}'
    if backend is None:
        os.environ.pop('CUMETAL_PTX_BACKEND', None)
    else:
        os.environ['CUMETAL_PTX_BACKEND'] = backend
    module = ptr()
    text = f'// {label}\n{ptx}'.encode() + b'\0'
    status = api('cuModuleLoadData', [c.POINTER(ptr), c.c_char_p], c.byref(module), text)
    if status != SUCCESS:
        return [f'{label}: the module did not load ({status})']
    out = u64()
    assert api('cuMemAlloc', [c.POINTER(u64), c.c_size_t], c.byref(out), 16) == SUCCESS
    assert api('cuMemsetD8', [u64, c.c_ubyte, c.c_size_t], out, 0, 16) == SUCCESS
    failures = []
    for kernel, threads in kernels:
        handle = ptr()
        if api('cuModuleGetFunction', [c.POINTER(ptr), ptr, c.c_char_p], c.byref(handle), module,
               kernel.encode()) != SUCCESS:
            failures.append(f'{label}: no kernel {kernel}')
            continue
        argument = u64(out.value)
        params = (c.c_void_p * 1)(c.cast(c.byref(argument), c.c_void_p))
        status = api('cuLaunchKernel', [ptr, u32, u32, u32, u32, u32, u32, u32, ptr, c.POINTER(c.c_void_p),
                                        c.POINTER(c.c_void_p)], handle, 1, 1, 1, threads, 1, 1, 0, None, params, None)
        if status != SUCCESS or api('cuCtxSynchronize', []) != SUCCESS:
            failures.append(f'{label}: {kernel} did not run ({status})')
    host = (c.c_uint64 * 2)()
    assert api('cuMemcpyDtoH', [ptr, u64, c.c_size_t], c.cast(host, ptr), out, 16) == SUCCESS
    if not failures and list(host) != wanted:
        failures.append(f'{label}: the kernels wrote {[hex(v) for v in host]}, expected {[hex(v) for v in wanted]}')
    api('cuMemFree', [u64], out)
    api('cuModuleUnload', [ptr], module)
    return failures


def main():
    global lib
    build = Path(sys.argv[1]).resolve()
    if shutil.which('xcrun') is None or subprocess.run(['xcrun', '--find', 'metal'], capture_output=True).returncode:
        print('SKIP: the Metal toolchain is not installed')
        return 77
    lib = c.CDLL(str(build / 'libcumetal.dylib'))
    context = ptr()
    assert api('cuInit', [u32], 0) == SUCCESS
    assert api('cuCtxCreate', [c.POINTER(ptr), u32, c.c_int], c.byref(context), 0, 0) == SUCCESS
    failures = []
    for backend in (None, 'cumetal-ir'):
        for name, ptx, kernels, wanted in MODULES:
            failures += check(name, ptx, kernels, wanted, backend)
    for failure in failures:
        print('FAIL:', failure)
    if failures:
        return 1
    print('PTX_DRIVER_SHARED_HELPERS_OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
