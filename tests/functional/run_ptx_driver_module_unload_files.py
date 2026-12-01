#!/usr/bin/env python3
"""cuModuleUnload removes what the driver's PTX JIT wrote to $TMPDIR for the module: each metallib and its ABI sidecar.

The JIT compiles a raw-PTX module into a metallib in the temporary directory, with the `.cumetal-abi` sidecar (the
kernels' argument counts and the module's globals with their initializers) beside it, and the module owns both. The
unload removed the metallibs, and the sidecars of all but the module's first metallib: one file was left behind per
load. Checked for the typed lowering (one metallib for the module, here with a global) and for the legacy lowering of
a module with one entry and with two (a metallib per entry), each loaded, launched and unloaded twice.
"""
import ctypes as c
import os
import struct
import sys
import tempfile
from pathlib import Path

ptr, u32, u64 = c.c_void_p, c.c_uint32, c.c_uint64

SUCCESS, JIT_COMPILER_NOT_FOUND = 0, 221

HEADER = """
.version 7.0
.target sm_80
.address_size 64
"""

COUNTER = """
.visible .global .align 4 .u32 counter = 41;

.visible .entry bump(.param .u64 out)
{
    .reg .b64 %rd<3>;
    .reg .b32 %r<3>;
    ld.param.u64 %rd1, [out];
    ld.global.u32 %r1, [counter];
    add.u32 %r2, %r1, 1;
    st.global.u32 [counter], %r2;
    st.global.u32 [%rd1], %r2;
    ret;
}
"""


def constant_entry(name, value):
    return f"""
.visible .entry {name}(.param .u64 out)
{{
    .reg .b64 %rd<3>;
    .reg .b32 %r<2>;
    ld.param.u64 %rd1, [out];
    mov.u32 %r1, {value};
    st.global.u32 [%rd1], %r1;
    ret;
}}
"""


# (label, CUMETAL_PTX_BACKEND, PTX, [(kernel, the value it stores)])
CASES = (
    ('typed, with a global', None, HEADER + COUNTER, [('bump', 42)]),
    ('legacy, one entry', 'legacy', HEADER + constant_entry('first', 7), [('first', 7)]),
    ('legacy, two entries', 'legacy', HEADER + constant_entry('first', 7) + constant_entry('second', 9),
     [('first', 7), ('second', 9)]),
)

lib = None


def api(name, types, *args, expected=SUCCESS):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = types, c.c_int
    status = fn(*args)
    if expected is not None and status != expected:
        raise AssertionError(f'{name} -> {status}, expected {expected}')
    return status


def expect(condition, message):
    if not condition:
        raise AssertionError(message)


def set_environment(key, value):
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value


def jit_files(directory):
    """What the driver's PTX JIT keeps in DIRECTORY: metallibs and their sidecars (cumetal-driver-*)."""
    return sorted(path.name for path in Path(directory).glob('cumetal-driver*'))


def load_module(label, backend, ptx):
    saved = os.environ.get('CUMETAL_PTX_BACKEND')
    set_environment('CUMETAL_PTX_BACKEND', backend)
    try:
        module = ptr()
        status = api('cuModuleLoadData', [c.POINTER(ptr), c.c_char_p], c.byref(module), ptx.encode() + b'\0',
                     expected=None)
    finally:
        set_environment('CUMETAL_PTX_BACKEND', saved)
    if status == JIT_COMPILER_NOT_FOUND:
        print('SKIP: the Metal toolchain is not installed')
        sys.exit(77)
    expect(status == SUCCESS, f'{label}: the module did not load ({status})')
    return module


def main():
    global lib
    build = Path(sys.argv[1]).resolve()
    lib = c.CDLL(str(build / 'libcumetal.dylib'))
    context = ptr()
    api('cuInit', [u32], 0)
    api('cuCtxCreate', [c.POINTER(ptr), u32, c.c_int], c.byref(context), 0, 0)
    out = u64()
    api('cuMemAlloc', [c.POINTER(u64), c.c_size_t], c.byref(out), 64)

    saved_tmpdir = os.environ.get('TMPDIR')
    with tempfile.TemporaryDirectory(prefix='cumetal-unload-files-') as directory:
        # The driver puts what it compiles in std::filesystem::temp_directory_path(), which reads TMPDIR.
        os.environ['TMPDIR'] = directory
        try:
            for label, backend, ptx, kernels in CASES:
                for cycle in (1, 2):
                    where = f'{label}, load {cycle}'
                    module = load_module(where, backend, ptx)
                    written = jit_files(directory)
                    expect(any(name.endswith('.metallib') for name in written) and
                           any(name.endswith('.cumetal-abi') for name in written),
                           f'{where}: the JIT wrote no metallib with a sidecar to TMPDIR: {written}')
                    for kernel, value in kernels:
                        handle = ptr()
                        api('cuModuleGetFunction', [c.POINTER(ptr), ptr, c.c_char_p], c.byref(handle), module,
                            kernel.encode())
                        argument = u64(out.value)
                        params = (c.c_void_p * 1)(c.cast(c.byref(argument), c.c_void_p))
                        api('cuLaunchKernel', [ptr, u32, u32, u32, u32, u32, u32, u32, ptr, c.POINTER(c.c_void_p),
                                               c.POINTER(c.c_void_p)], handle, 1, 1, 1, 1, 1, 1, 0, None, params,
                            None)
                        api('cuCtxSynchronize', [])
                        host = (c.c_uint8 * 4)()
                        api('cuMemcpyDtoH', [ptr, u64, c.c_size_t], c.cast(host, ptr), out.value, 4)
                        seen = struct.unpack('<I', bytes(host))[0]
                        expect(seen == value, f'{where}: {kernel} stored {seen}, wanted {value}')
                    api('cuModuleUnload', [ptr], module)
                    left = jit_files(directory)
                    expect(not left, f'{where}: cuModuleUnload left {left} in TMPDIR')
        finally:
            set_environment('TMPDIR', saved_tmpdir)
    api('cuMemFree', [u64], out)
    print('DRIVER_MODULE_UNLOAD_FILES_OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
