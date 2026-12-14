#!/usr/bin/env python3
"""Device globals of a raw-PTX module on the driver-API path: their initial bytes, the modules the driver cannot carry,
and the ABI sidecar that describes them.

A promoted device global is module-owned storage that the driver allocates and seeds from the module's ABI sidecar
(registration owns it for a .cu program). What the sidecar says is therefore all that a kernel sees of its initial
value, and what it cannot say must stop the load, not be left out of a module that loads:

1. The bytes come from the typed importer, whatever the declaration's spelling: a `.u8` and a numeric `.u64` array and
   an octal `.u32` read back as declared, in the default and the strict typed mode, from a raw `cuModuleLoadData` and
   (for the three) from the offline metallib's sidecar. Controls: `.b8`, no initializer, an explicit zero, a private
   writable global. A host write through cuModuleGetGlobal is what two kernels read.
2. A kernel with no arguments and one hidden global keeps its global (a known zero argument count is a count).
3. A global of 65,536 bytes aligned to 256 loads and round-trips; 65,537 bytes, or 512-byte alignment, fails the load
   with CUDA_ERROR_INVALID_PTX and a message that names the symbol, in the default, strict and forced-legacy modes, for
   a module with the offending entry first or last; the legacy lowering, which has no global records, refuses any entry
   that binds one, and a module without globals still loads on it. cumetalc writes no metallib with such a global (from
   PTX, and from .cu through NVRTC, whose compile fails with the reason in its log), and NVRTC's module of the largest
   global loads, keeps a host write and launches both its kernels.
4. The sidecar the reader accepts is bounded by its size, not by 4,096 tokens: 64 kernels with 13 globals each load from
   PTX, and crafted sidecars of 4,096 and 4,097 tokens, and a global of the largest size with its initializer, read
   back whole. A sidecar with a malformed last block is rejected as a whole (no partial success), an absent sidecar
   means no globals, a sidecar that cannot be staged fails the load. A prebuilt metallib whose sidecar is unreadable
   (as cumetalc wrote it for a global over the limit) hands out no function, also none that uses no global, whose
   launch would guess its argument count.
5. Lookups and lifetimes. A kernel that calls a helper keeps its global; a bare image and two packed images of the same
   code keep their own ABIs, and an image with invalid metadata publishes no file; cumetalc's legacy backend refuses a
   kernel whose global its sidecar cannot describe. A JIT module's ABI is read before the module is published, so its
   kernels and globals do not depend on the sidecars in $TMPDIR; a caller's metallib is read where it is used (a
   sidecar corrupted after the function lookup fails cuModuleGetGlobal), and two threads look up its function and its
   global together. Destroying a context unloads the modules that it owns (their storage, handles and JIT files) and
   no others, releasing the primary context leaves the current context's modules alone, and an unload whose files
   cannot be removed still succeeds and says so.
"""
from __future__ import annotations

import ctypes as c
import os
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier

ptr, u32, u64 = c.c_void_p, c.c_uint32, c.c_uint64

SUCCESS, INVALID_IMAGE, INVALID_PTX, NOT_FOUND, JIT_COMPILER_NOT_FOUND, UNKNOWN = 0, 200, 218, 500, 221, 999
NVRTC_SUCCESS, NVRTC_ERROR_COMPILATION = 0, 6

INITIALIZED = """
.version 7.0
.target sm_80
.address_size 64

.visible .global .align 1 .u8 g_u8[4] = {1, 2, 3, 4};
.visible .global .align 8 .u64 g_u64[2] = {7, 9};
.visible .global .align 4 .u32 g_octal = 010;
.visible .global .align 1 .b8 g_b8[4] = {1, 2, 3, 4};
.visible .global .align 4 .u32 g_plain;
.visible .global .align 4 .u32 g_zero = 0;
.global .align 4 .b8 g_private[4] = {5, 0, 0, 0};

.visible .entry read_globals(.param .u64 out)
{
    .reg .b64 %rd<4>;
    .reg .b32 %r<12>;
    ld.param.u64 %rd1, [out];
    ld.global.u8 %r1, [g_u8];
    ld.global.u64 %rd2, [g_u64];
    ld.global.u32 %r2, [g_octal];
    ld.global.u8 %r3, [g_b8];
    ld.global.u32 %r4, [g_plain];
    ld.global.u32 %r5, [g_zero];
    ld.global.u32 %r6, [g_private];
    add.u32 %r7, %r6, 1;
    st.global.u32 [g_private], %r7;
    st.global.u8 [%rd1], %r1;
    st.global.u64 [%rd1+8], %rd2;
    st.global.u32 [%rd1+16], %r2;
    add.u32 %r8, %r3, %r4;
    add.u32 %r9, %r8, %r5;
    st.global.u32 [%rd1+20], %r9;
    ret;
}

.visible .entry read_octal(.param .u64 out)
{
    .reg .b64 %rd<3>;
    .reg .b32 %r<3>;
    ld.param.u64 %rd1, [out];
    ld.global.u32 %r1, [g_octal];
    st.global.u32 [%rd1], %r1;
    ret;
}

.visible .entry read_octal_plus_one(.param .u64 out)
{
    .reg .b64 %rd<3>;
    .reg .b32 %r<3>;
    ld.param.u64 %rd1, [out];
    ld.global.u32 %r1, [g_octal];
    add.u32 %r2, %r1, 1;
    st.global.u32 [%rd1], %r2;
    ret;
}
"""

NO_ARGUMENTS = """
.version 7.0
.target sm_80
.address_size 64

.visible .global .align 4 .u32 zcounter = 41;

.visible .entry zbump()
{
    .reg .b32 %r<3>;
    ld.global.u32 %r1, [zcounter];
    add.u32 %r2, %r1, 1;
    st.global.u32 [zcounter], %r2;
    ret;
}
"""

ORDINARY = """
.visible .entry ordinary(.param .u64 out)
{
    .reg .b64 %rd<3>;
    .reg .b32 %r<2>;
    ld.param.u64 %rd1, [out];
    mov.u32 %r1, 7;
    st.global.u32 [%rd1], %r1;
    ret;
}
"""


def big_global(size, align=4):
    return f""".visible .global .align {align} .b8 big[{size}];
"""


USES_BIG = """
.visible .entry uses_big(.param .u64 out)
{
    .reg .b64 %rd<3>;
    .reg .b32 %r<3>;
    ld.param.u64 %rd1, [out];
    ld.global.u8 %r1, [big];
    add.u32 %r2, %r1, 1;
    st.global.u32 [%rd1], %r2;
    ret;
}
"""

HEADER = """
.version 7.0
.target sm_80
.address_size 64
"""

# CUDA C++ with a global of COUNT floats, a kernel that uses it and one that does not (first).
LUT_CU = """
__device__ float lut[{count}];

extern "C" __global__ void plain(unsigned int* out) {{ out[0] = 1u; }}

extern "C" __global__ void use(unsigned int* out) {{ out[0] = (unsigned int)lut[0] + 1u; }}
"""


def many_kernels(kernels, globals_per_kernel):
    declarations = ''.join(
        f'.visible .global .align 4 .u32 cap_g{j} = {j + 1};\n' for j in range(globals_per_kernel))
    text = HEADER + declarations
    for k in range(kernels):
        text += f'\n.visible .entry cap_k{k}(.param .u64 out)\n{{\n'
        text += f'    .reg .b64 %rd<3>;\n    .reg .b32 %r<{globals_per_kernel + 3}>;\n'
        text += '    ld.param.u64 %rd1, [out];\n'
        for j in range(globals_per_kernel):
            text += f'    ld.global.u32 %r{j + 1}, [cap_g{j}];\n'
        accumulator = globals_per_kernel + 1
        text += f'    add.u32 %r{accumulator}, %r1, %r2;\n'
        for j in range(2, globals_per_kernel):
            text += f'    add.u32 %r{accumulator}, %r{accumulator}, %r{j + 1};\n'
        text += f'    st.global.u32 [%rd1], %r{accumulator};\n    ret;\n}}\n'
    return text


lib = None


def api(name, types, *args, expected: int | None = SUCCESS):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = types, c.c_int
    status = fn(*args)
    if expected is not None and status != expected:
        raise AssertionError(f'{name} -> {status}, expected {expected}')
    return status


@contextmanager
def environment(**values):
    saved = {key: os.environ.get(key) for key in values}
    for key, value in values.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def captured_stderr():
    """What the C library writes to file descriptor 2 inside the block, as a list holding one string."""
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile(mode='w+b') as sink:
        os.dup2(sink.fileno(), 2)
        out = ['']
        try:
            yield out
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            sink.seek(0)
            out[0] = sink.read().decode(errors='replace')


def load_ptx(text):
    module = ptr()
    status = api('cuModuleLoadData', [c.POINTER(ptr), c.c_char_p], c.byref(module), text.encode() + b'\0',
                 expected=None)
    return status, module


def load_packed(metallib, sidecar):
    image = b'CUMTLMD1' + struct.pack('<QQ', len(metallib), len(sidecar)) + metallib + sidecar
    module = ptr()
    buffer = c.create_string_buffer(image, len(image))
    status = api('cuModuleLoadData', [c.POINTER(ptr), ptr], c.byref(module), c.cast(buffer, ptr), expected=None)
    return status, module


def function(module, name):
    handle = ptr()
    api('cuModuleGetFunction', [c.POINTER(ptr), ptr, c.c_char_p], c.byref(handle), module, name.encode())
    return handle


def global_bytes(module, name, expected_size, expected=SUCCESS):
    """The address and the bytes (read through the driver) of a module global. A lookup that fails as expected has
    no bytes."""
    address, size = u64(), c.c_size_t()
    status = api('cuModuleGetGlobal', [c.POINTER(u64), c.POINTER(c.c_size_t), ptr, c.c_char_p], c.byref(address),
                 c.byref(size), module, name.encode(), expected=expected)
    if status != SUCCESS:
        return (address, b''), status
    if size.value != expected_size:
        raise AssertionError(f'{name}: cuModuleGetGlobal says {size.value} bytes, expected {expected_size}')
    host = (c.c_uint8 * expected_size)()
    api('cuMemcpyDtoH', [ptr, u64, c.c_size_t], c.cast(host, ptr), address, expected_size)
    return (address, bytes(host)), status


def launch(handle, out=None, parameters=True):
    if parameters:
        assert out is not None
        argument = u64(out.value)
        params = (c.c_void_p * 1)(c.cast(c.byref(argument), c.c_void_p))
    else:
        params = None
    api('cuLaunchKernel', [ptr, u32, u32, u32, u32, u32, u32, u32, ptr, c.POINTER(c.c_void_p),
                           c.POINTER(c.c_void_p)], handle, 1, 1, 1, 1, 1, 1, 0, None, params, None)
    api('cuCtxSynchronize', [])


def read_device(address, size):
    host = (c.c_uint8 * size)()
    api('cuMemcpyDtoH', [ptr, u64, c.c_size_t], c.cast(host, ptr), address, size)
    return bytes(host)


def expect(condition, message):
    if not condition:
        raise AssertionError(message)


def check_initialized(backend, out):
    with environment(CUMETAL_PTX_BACKEND=backend):
        status, module = load_ptx(INITIALIZED)
    if status == JIT_COMPILER_NOT_FOUND:
        print('SKIP: the Metal toolchain is not installed')
        sys.exit(77)
    expect(status == SUCCESS, f'{backend or "default"}: raw PTX with initialized globals did not load ({status})')

    # Before any function is looked up: the module's globals, with the bytes that the PTX declared.
    wanted = {
        'g_u8': (4, bytes([1, 2, 3, 4])),
        'g_u64': (16, struct.pack('<QQ', 7, 9)),
        'g_octal': (4, struct.pack('<I', 8)),  # 010 is octal
        'g_b8': (4, bytes([1, 2, 3, 4])),
        'g_plain': (4, bytes(4)),
        'g_zero': (4, bytes(4)),
        'g_private': (4, bytes([5, 0, 0, 0])),
    }
    addresses = {}
    for name, (size, bytes_) in wanted.items():
        (address, found), _ = global_bytes(module, name, size)
        addresses[name] = address
        expect(found == bytes_, f'{backend or "default"}: {name} starts as {found.hex()}, declared {bytes_.hex()}')

    read_globals = function(module, 'read_globals')
    launch(read_globals, out)
    seen = read_device(out.value, 24)
    expect(seen[0] == 1 and struct.unpack_from('<Q', seen, 8)[0] == 7 and struct.unpack_from('<I', seen, 16)[0] == 8
           and struct.unpack_from('<I', seen, 20)[0] == 1, f'{backend or "default"}: read_globals gave {seen.hex()}')
    (_, private_after), _ = global_bytes(module, 'g_private', 4)
    expect(private_after == bytes([6, 0, 0, 0]), f'a private writable global kept {private_after.hex()}, wanted 6')

    # A host write through cuModuleGetGlobal is what two kernels of the module read.
    seed = (u32 * 1)(147)
    api('cuMemcpyHtoD', [u64, ptr, c.c_size_t], addresses['g_octal'], c.cast(seed, ptr), 4)
    launch(function(module, 'read_octal'), out)
    first = struct.unpack('<I', read_device(out.value, 4))[0]
    launch(function(module, 'read_octal_plus_one'), out)
    second = struct.unpack('<I', read_device(out.value, 4))[0]
    expect((first, second) == (147, 148), f'a host write was read as {first}, {second}; wanted 147, 148')
    api('cuModuleUnload', [ptr], module)


def check_offline_sidecar(build):
    cumetalc = build / 'cumetalc'
    with tempfile.TemporaryDirectory(prefix='cumetal-raw-globals-') as work:
        source = Path(work) / 'initialized.ptx'
        source.write_text(INITIALIZED)
        metallib = Path(work) / 'initialized.metallib'
        built = subprocess.run([str(cumetalc), str(source), '--backend=cumetal-ir', '--emit=metallib', '--overwrite',
                                '-o', str(metallib)], capture_output=True, text=True)
        if built.returncode != 0 or not metallib.exists():
            print(f'SKIP: offline metallib build unavailable: {built.stderr.strip()[:300]}')
            return
        sidecar = Path(str(metallib) + '.cumetal-abi').read_text()
    for wanted in ('global g_u8 4 1 01020304', 'global g_u64 16 8 07000000000000000900000000000000',
                   'global g_octal 4 4 08000000', 'global g_b8 4 1 01020304', 'global g_plain 4 4 -',
                   'global g_zero 4 4 00000000', 'global g_private 4 4 05000000'):
        expect(wanted in sidecar, f'the offline sidecar lacks {wanted!r}:\n{sidecar}')


def check_no_arguments(out):
    status, module = load_ptx(NO_ARGUMENTS)
    expect(status == SUCCESS, f'a kernel without arguments and with a global did not load ({status})')
    bump = function(module, 'zbump')
    for expected in (42, 43):
        launch(bump, parameters=False)
        (_, found), _ = global_bytes(module, 'zcounter', 4)
        expect(struct.unpack('<I', found)[0] == expected,
               f'a kernel without arguments left its global at {found.hex()}, wanted {expected}')
    api('cuModuleUnload', [ptr], module)


def check_helper_global():
    text = HEADER + """
.visible .global .align 4 .u32 zcounter = 41;
.func (.param .b32 result) increment(.param .b32 arg)
.noinline
{
    .reg .b32 %r<3>;
    ld.param.u32 %r1, [arg];
    add.u32 %r2, %r1, 1;
    st.param.b32 [result], %r2;
    ret;
}
.visible .entry bump()
{
    .reg .b32 %r<3>;
    ld.global.u32 %r1, [zcounter];
    {
    .param .b32 arg;
    .param .b32 result;
    st.param.b32 [arg], %r1;
    call.uni (result), increment, (arg);
    ld.param.b32 %r2, [result];
    }
    st.global.u32 [zcounter], %r2;
    ret;
}
"""
    with environment(CUMETAL_PTX_BACKEND='cumetal-ir'):
        status, module = load_ptx(text)
    expect(status == SUCCESS, f'helper and global: load returned {status}')
    expect(global_bytes(module, 'zcounter', 4)[0][1] == struct.pack('<I', 41), 'lost the kernel initializer')
    launch(function(module, 'bump'), parameters=False)
    expect(global_bytes(module, 'zcounter', 4)[0][1] == struct.pack('<I', 42), 'helper did not update the global')
    api('cuModuleUnload', [ptr], module)


def check_offline_legacy_global(build):
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / 'legacy.ptx'
        output = source.with_suffix('.metallib')
        command = [str(build / 'cumetalc'), str(source), '--backend=legacy', '--emit=metallib', '-o', str(output)]
        source.write_text(HEADER + """
.visible .global .align 8 .u64 wide = 41;
.visible .entry read_wide(.param .u64 out)
{
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [out];
    ld.global.u64 %rd2, [wide];
    st.global.u64 [%rd1], %rd2;
    ret;
}
""")
        failed = subprocess.run(command, capture_output=True, text=True)
        expect(failed.returncode != 0 and 'wide' in failed.stderr and 'global' in failed.stderr,
               f'legacy backend did not diagnose the hidden global: {failed.returncode}, {failed.stderr}')
        expect(not output.exists() and not Path(str(output) + '.cumetal-abi').exists(), 'published incomplete ABI')
        source.write_text(HEADER + ORDINARY)
        subprocess.run(command, check=True, capture_output=True)
        expect('kernel ordinary' in Path(str(output) + '.cumetal-abi').read_text(), 'lost ordinary legacy ABI')


def check_limits(out):
    # The largest global, aligned as far as the sidecar goes, loads and keeps what the host writes.
    status, module = load_ptx(HEADER + big_global(65536, 256) + USES_BIG)
    expect(status == SUCCESS, f'a 65,536-byte global aligned to 256 did not load ({status})')
    (address, found), _ = global_bytes(module, 'big', 65536)
    expect(found == bytes(65536), 'an uninitialized global of 65,536 bytes is not zero')
    pattern = bytes((i * 7 + 3) % 256 for i in range(65536))
    buffer = c.create_string_buffer(pattern, 65536)
    api('cuMemcpyHtoD', [u64, ptr, c.c_size_t], address, c.cast(buffer, ptr), 65536)
    launch(function(module, 'uses_big'), out)
    expect(struct.unpack('<I', read_device(out.value, 4))[0] == pattern[0] + 1, 'the largest global was not read')
    expect(global_bytes(module, 'big', 65536)[0][1] == pattern, 'the largest global did not keep a host write')
    api('cuModuleUnload', [ptr], module)

    unsupported = {
        '65,537 bytes': HEADER + big_global(65537) + USES_BIG,
        'alignment 512': HEADER + big_global(16, 512) + USES_BIG,
        'ordinary entry first': HEADER + big_global(65537) + ORDINARY + USES_BIG,
        'ordinary entry last': HEADER + big_global(65537) + USES_BIG + ORDINARY,
    }
    for backend in (None, 'cumetal-ir', 'legacy'):
        for label, text in unsupported.items():
            with environment(CUMETAL_PTX_BACKEND=backend), captured_stderr() as seen:
                status, module = load_ptx(text)
            where = f'{backend or "default"} / {label}'
            expect(status == INVALID_PTX, f'{where}: the load returned {status}, wanted CUDA_ERROR_INVALID_PTX')
            expect(not module.value, f'{where}: a module handle was returned')
            expect('big' in seen[0], f'{where}: the message does not name the global:\n{seen[0]}')
            if backend != 'legacy':
                expect(('65537' in seen[0]) or ('512' in seen[0]), f'{where}: no size or alignment in:\n{seen[0]}')

    # Without globals the legacy lowering is a legitimate fallback, and the forced one still loads such a module.
    for backend in (None, 'legacy'):
        with environment(CUMETAL_PTX_BACKEND=backend):
            status, module = load_ptx(HEADER + ORDINARY)
        expect(status == SUCCESS, f'{backend or "default"}: a module without globals did not load ({status})')
        launch(function(module, 'ordinary'), out)
        expect(struct.unpack('<I', read_device(out.value, 4))[0] == 7, f'{backend or "default"}: ordinary gave wrong')
        api('cuModuleUnload', [ptr], module)


def cumetalc_metallib(build, work, name, ptx):
    """cumetalc's metallib of PTX (its first entry): the finished process and the path of the metallib."""
    source = Path(work) / f'{name}.ptx'
    source.write_text(ptx)
    metallib = Path(work) / f'{name}.metallib'
    built = subprocess.run([str(build / 'cumetalc'), str(source), '--backend=cumetal-ir', '--emit=metallib',
                            '--overwrite', '-o', str(metallib)], capture_output=True, text=True)
    return built, metallib


def check_offline_limits(build):
    # cumetalc's sidecar holds to the readers' limits. It wrote a record of any size, which made the driver refuse the
    # whole file: every global of the module was CUDA_ERROR_INVALID_IMAGE, a kernel that uses none launched by guessing
    # its argument count (and crashed), and NVRTC's module image did not load.
    with tempfile.TemporaryDirectory(prefix='cumetal-raw-globals-') as work:
        built, metallib = cumetalc_metallib(build, work, 'largest', HEADER + big_global(65536, 256) + USES_BIG)
        if built.returncode != 0 or not metallib.exists():
            print(f'SKIP: offline metallib build unavailable: {built.stderr.strip()[:300]}')
            return
        sidecar = Path(str(metallib) + '.cumetal-abi').read_text()
        expect('global big 65536 256 -' in sidecar, f'the offline sidecar lacks the largest global:\n{sidecar}')
        for index, (label, text, number) in enumerate((
                ('65,537 bytes', HEADER + big_global(65537) + USES_BIG + ORDINARY, '65537'),
                ('alignment 512', HEADER + big_global(16, 512) + USES_BIG, '512'))):
            built, metallib = cumetalc_metallib(build, work, f'unsupported{index}', text)
            expect(built.returncode != 0, f'{label}: cumetalc wrote a metallib that its sidecar cannot describe')
            expect(not metallib.exists() and not Path(str(metallib) + '.cumetal-abi').exists(),
                   f'{label}: cumetalc left a metallib or a sidecar')
            expect("'big'" in built.stderr and number in built.stderr,
                   f'{label}: the message does not name the global and its {number}:\n{built.stderr}')


def nvrtc_module(build, source, name):
    """NVRTC's module image of SOURCE for sm_80: the status of nvrtcCompileProgram, its log, and the image or None."""
    program = ptr()
    api('nvrtcCreateProgram', [c.POINTER(ptr), c.c_char_p, c.c_char_p, c.c_int, ptr, ptr], c.byref(program),
        source.encode(), name.encode(), 0, None, None)
    options = (c.c_char_p * 1)(b'--gpu-architecture=sm_80')
    with environment(CUMETAL_NVRTC_COMPILER=str(build / 'cumetalc')):
        status = api('nvrtcCompileProgram', [ptr, c.c_int, c.POINTER(c.c_char_p)], program, 1, options, expected=None)
    size = c.c_size_t()
    api('nvrtcGetProgramLogSize', [ptr, c.POINTER(c.c_size_t)], program, c.byref(size))
    log = c.create_string_buffer(size.value)
    api('nvrtcGetProgramLog', [ptr, ptr], program, c.cast(log, ptr))
    image = None
    if status == NVRTC_SUCCESS:
        api('nvrtcGetCUBINSize', [ptr, c.POINTER(c.c_size_t)], program, c.byref(size))
        image = c.create_string_buffer(size.value)
        api('nvrtcGetCUBIN', [ptr, ptr], program, c.cast(image, ptr))
    api('nvrtcDestroyProgram', [c.POINTER(ptr)], c.byref(program))
    return status, log.value.decode(errors='replace'), image


def check_nvrtc_limits(build, out):
    # The largest global from CUDA C++: NVRTC's module loads, and its two kernels launch with the global bound.
    status, log, image = nvrtc_module(build, LUT_CU.format(count=16384), 'largest_lut')
    if image is None:
        print(f'SKIP: NVRTC compilation unavailable ({status}): {log.strip()[:300]}')
        return
    module = ptr()
    api('cuModuleLoadData', [c.POINTER(ptr), ptr], c.byref(module), c.cast(image, ptr))
    (address, found), _ = global_bytes(module, 'lut', 65536)
    expect(found == bytes(65536), 'an uninitialized global of 16,384 floats is not zero')
    seed = (c.c_float * 1)(41.0)
    api('cuMemcpyHtoD', [u64, ptr, c.c_size_t], address, c.cast(seed, ptr), 4)
    launch(function(module, 'use'), out)
    expect(struct.unpack('<I', read_device(out.value, 4))[0] == 42, 'NVRTC: use did not read the host write to lut')
    launch(function(module, 'plain'), out)
    expect(struct.unpack('<I', read_device(out.value, 4))[0] == 1, 'NVRTC: plain gave wrong')
    api('cuModuleUnload', [ptr], module)

    # One float more than the sidecar describes: the compile fails and says why (it compiled, and then
    # cuModuleLoadData refused its sidecar with CUDA_ERROR_INVALID_IMAGE).
    for count in (16385, (1 << 30) + 1):
        check_oversized_lut(build, count)


def check_oversized_lut(build, count):
    status, log, _ = nvrtc_module(build, LUT_CU.format(count=count), 'oversized_lut')
    expect(status == NVRTC_ERROR_COMPILATION, f'NVRTC did not reject a {4 * count}-byte global ({status})')
    expect("'lut'" in log and str(4 * count) in log, f'NVRTC did not diagnose the global and its size:\n{log}')


def sidecar_text(kernels):
    """kernels: [(name, [(buffer or bytes size)...], [(global, size, alignment, hex or '-')...])]."""
    text = 'CUMETAL_ABI_V2\n'
    for name, arguments, globals_ in kernels:
        text += f'kernel {name}\nshared 0\n'
        for kind, size in arguments:
            text += f'arg {kind} {size}\n'
        for symbol, size, alignment, initializer in globals_:
            text += f'global {symbol} {size} {alignment} {initializer}\n'
    return text


def tokens(text):
    return len(text.split()) - 1  # the header line is not a token of the records


def check_jit_abi_in_memory():
    # The ABI of a JIT module is read before it is published: its kernels and globals do not depend on the sidecars
    # in $TMPDIR, which nothing else writes and which may be cleaned away while the process runs.
    with tempfile.TemporaryDirectory() as work, environment(TMPDIR=work, CUMETAL_PTX_BACKEND='cumetal-ir'):
        status, module = load_ptx(NO_ARGUMENTS)
        expect(status == SUCCESS, f'JIT module with a global did not load ({status})')
        sidecars = list(Path(work).glob('cumetal-driver-*.cumetal-abi'))
        expect(bool(sidecars), 'the JIT wrote no sidecar')
        for sidecar in sidecars:
            sidecar.unlink()
        (_, value), _ = global_bytes(module, 'zcounter', 4)
        expect(value == struct.pack('<I', 41), f'a JIT global without its sidecar file reads {value.hex()}')
        launch(function(module, 'zbump'), parameters=False)
        (_, value), _ = global_bytes(module, 'zcounter', 4)
        expect(value == struct.pack('<I', 42), f'a JIT kernel without its sidecar file left {value.hex()}')
        api('cuModuleUnload', [ptr], module)


def check_path_lookups(context):
    with tempfile.TemporaryDirectory() as work:
        image = Path(work) / 'prebuilt.metallib'
        image.write_bytes(b'MTLB-prebuilt')
        sidecar = image.with_suffix('.metallib.cumetal-abi')
        abi = sidecar_text([('k', [], [('g', 4, 4, '07000000')])])
        sidecar.write_text(abi)
        module = ptr()
        api('cuModuleLoad', [c.POINTER(ptr), c.c_char_p], c.byref(module), os.fsencode(image))
        function(module, 'k')
        sidecar.write_text(abi + 'kernel')
        with captured_stderr():
            global_bytes(module, 'g', 4, expected=INVALID_IMAGE)
        sidecar.write_text(abi)
        start = Barrier(2)

        def lookups(functions):
            api('cuCtxSetCurrent', [ptr], context)
            start.wait(timeout=10)
            for _ in range(32):
                if functions:
                    function(module, 'k')
                else:
                    (_, value), _ = global_bytes(module, 'g', 4)
                    expect(value == b'\x07\0\0\0', 'wrong module global')

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lookups, (True, False)))
        api('cuModuleUnload', [ptr], module)


def check_image_isolation():
    # A bare image and two packed images carry the same code, but three different ABIs.
    code = b'MTLB' + bytes(12) + struct.pack('<Q', 64) + bytes(40)
    with tempfile.TemporaryDirectory() as cache, environment(CUMETAL_CACHE_DIR=cache):
        modules = []
        for value in (1, 2):
            abi = sidecar_text([('k', [], [('g', 4, 4, struct.pack('<I', value).hex())])])
            status, module = load_packed(code, abi.encode())
            expect(status == SUCCESS, f'packed image {value}: {status}')
            modules.append(module)
        bare = ptr()
        api('cuModuleLoadData', [c.POINTER(ptr), c.c_char_p], c.byref(bare), code)
        global_bytes(bare, 'g', 4, expected=NOT_FOUND)
        files = set(Path(cache).rglob('*'))
        with captured_stderr():
            status, rejected = load_packed(code, b'CUMETAL_ABI_V2\nkernel')
        expect(status == INVALID_IMAGE and not rejected.value, 'accepted incomplete image metadata')
        expect(files == set(Path(cache).rglob('*')), 'published files for rejected metadata')
        for value, module in enumerate(modules, 1):
            found = global_bytes(module, 'g', 4)[0][1]
            expect(found == struct.pack('<I', value), f'image {value}: wrong initial value {found.hex()}')
            api('cuModuleUnload', [ptr], module)
        api('cuModuleUnload', [ptr], bare)


def check_context_modules(survivor):
    invalid_value = 1  # CUDA_ERROR_INVALID_VALUE is the driver's rejected-handle/address result.
    with tempfile.TemporaryDirectory() as work, environment(TMPDIR=work, CUMETAL_CACHE_DIR=work + '/cache',
                                                            CUMETAL_PTX_BACKEND='cumetal-ir'):
        def jit_files():
            return set(Path(work).glob('cumetal-driver-*'))

        status, live = load_ptx(NO_ARGUMENTS)
        expect(status == SUCCESS, 'surviving module failed to load')
        live_files = jit_files()
        owner = ptr()
        api('cuCtxCreate', [c.POINTER(ptr), u32, c.c_int], c.byref(owner), 0, 0)
        api('cuCtxSetCurrent', [ptr], owner)
        status, owned = load_ptx(NO_ARGUMENTS)
        expect(status == SUCCESS, 'owned module failed to load')
        handle = function(owned, 'zbump')
        (address, value), _ = global_bytes(owned, 'zcounter', 4)
        expect(value == struct.pack('<I', 41), 'wrong initial bytes')
        new_files = jit_files() - live_files
        expect({p.suffix for p in new_files} >= {'.metallib', '.cumetal-abi'}, 'no owned JIT files')

        source = next(p for p in new_files if p.suffix == '.metallib')
        external = Path(work) / 'caller.metallib'
        external.write_bytes(source.read_bytes())
        external_abi = Path(str(external) + '.cumetal-abi')
        external_abi.write_bytes(Path(str(source) + '.cumetal-abi').read_bytes())
        path_module = ptr()
        api('cuModuleLoad', [c.POINTER(ptr), c.c_char_p], c.byref(path_module), os.fsencode(external))
        status, packed = load_packed(external.read_bytes(), external_abi.read_bytes())
        expect(status == SUCCESS, 'packed module failed to load')
        cached = [p for p in (Path(work) / 'cache').rglob('*') if p.is_file()]
        expect(bool(cached), 'no staged packed image')

        api('cuCtxSetCurrent', [ptr], survivor)
        api('cuCtxDestroy', [ptr], owner)
        expect(jit_files() == live_files, 'context destruction did not remove exactly its own JIT files')
        expect(all(p.is_file() for p in [external, external_abi, *cached]), 'caller or cache file was removed')
        api('cuMemGetAddressRange', [c.POINTER(u64), c.POINTER(c.c_size_t), u64], None,
            c.byref(c.c_size_t()), address, expected=invalid_value)
        api('cuFuncGetAttribute', [c.POINTER(c.c_int), c.c_int, ptr], c.byref(c.c_int()), 0, handle,
            expected=invalid_value)
        for module in (owned, path_module, packed):
            api('cuModuleUnload', [ptr], module, expected=invalid_value)
        # Releasing the primary context leaves the current context, and the modules it owns, alone.
        primary = ptr()
        api('cuDevicePrimaryCtxRetain', [c.POINTER(ptr), c.c_int], c.byref(primary), 0)
        expect(primary.value not in (None, survivor.value), 'the primary context is the current one')
        api('cuDevicePrimaryCtxRelease', [c.c_int], 0)
        launch(function(live, 'zbump'), parameters=False)
        (_, value), _ = global_bytes(live, 'zcounter', 4)
        expect(value == struct.pack('<I', 42), 'surviving module no longer works')
        api('cuModuleUnload', [ptr], live)
        expect(not jit_files(), 'explicit unload left JIT files')


def check_release_failures(survivor):
    # The handles are gone whatever happens to a module's files: a file that cannot be removed is reported, and
    # cuModuleUnload and cuCtxDestroy still succeed (an error would ask for a retry that could not be made).
    with tempfile.TemporaryDirectory() as work, environment(TMPDIR=work, CUMETAL_PTX_BACKEND='cumetal-ir'):
        status, module = load_ptx(NO_ARGUMENTS)
        expect(status == SUCCESS, f'JIT module did not load ({status})')
        owner = ptr()
        api('cuCtxCreate', [c.POINTER(ptr), u32, c.c_int], c.byref(owner), 0, 0)
        api('cuCtxSetCurrent', [ptr], owner)
        status, owned = load_ptx(NO_ARGUMENTS)
        expect(status == SUCCESS, f'JIT module of the second context did not load ({status})')
        api('cuCtxSetCurrent', [ptr], survivor)
        files = list(Path(work).glob('cumetal-driver-*'))
        expect(len(files) >= 4, f'expected a metallib and a sidecar for each of the two modules: {files}')
        os.chmod(work, 0o555)  # the JIT files cannot be removed
        try:
            with captured_stderr() as seen:
                api('cuModuleUnload', [ptr], module)
                api('cuCtxDestroy', [ptr], owner)
        finally:
            os.chmod(work, 0o755)
        expect(all(p.name in seen[0] and p.exists() for p in files),
               f'the files left behind were not reported:\n{seen[0]}')
        for handle in (module, owned):
            api('cuModuleUnload', [ptr], handle, expected=1)  # CUDA_ERROR_INVALID_VALUE: the handles are gone


def check_sidecar_capacity(out):
    # 64 kernels with a block of 64 tokens: 4,096 tokens before the header. One kernel with one global less and two
    # arguments more makes 4,097 (the reader used to refuse the whole file at that point).
    names = [f'k{i}' for i in range(64)]
    shared = [(f'g{j}', 4, 4, struct.pack('<I', j + 1).hex()) for j in range(12)]
    exact = sidecar_text([(name, [], shared) for name in names])
    plus = sidecar_text([(name, [], shared) for name in names[:-1]] +
                        [(names[-1], [('buffer', 8), ('bytes', 4)], shared[:-1])])
    for label, text, count in (('exact', exact, 4096), ('plus', plus, 4097)):
        expect(tokens(text) == count, f'{label}: the fixture has {tokens(text)} tokens, wanted {count}')
        with tempfile.TemporaryDirectory(prefix='cumetal-raw-globals-') as cache, environment(CUMETAL_CACHE_DIR=cache):
            status, module = load_packed(b'MTLB-capacity-' + label.encode(), text.encode())
            expect(status == SUCCESS, f'{label}: a valid sidecar of {tokens(text)} tokens did not load ({status})')
            (_, first), _ = global_bytes(module, 'g0', 4)
            (_, last), _ = global_bytes(module, 'g11' if label == 'exact' else 'g10', 4)
            expect(first == struct.pack('<I', 1), f'{label}: first global is {first.hex()}')
            expect(last == struct.pack('<I', 12 if label == 'exact' else 11), f'{label}: last global is {last.hex()}')
            api('cuModuleUnload', [ptr], module)

    # A global of the largest size with the largest initializer: 131,072 hexadecimal digits.
    maximum = bytes((i * 31 + 5) % 256 for i in range(65536))
    text = sidecar_text([('big_kernel', [], [('maximum', 65536, 256, maximum.hex())])])
    with tempfile.TemporaryDirectory(prefix='cumetal-raw-globals-') as cache, environment(CUMETAL_CACHE_DIR=cache):
        status, module = load_packed(b'MTLB-maximum', text.encode())
        expect(status == SUCCESS, f'a global of the largest size with its initializer did not load ({status})')
        (_, found), _ = global_bytes(module, 'maximum', 65536)
        expect(found == maximum, 'the largest initializer did not read back whole')
        api('cuModuleUnload', [ptr], module)

    # A malformed last block makes the whole sidecar invalid: no earlier kernel is a partial success.
    for label, last_block in (('size zero', 'kernel bad\nglobal x 0 4 -\n'),
                              ('unknown record', 'kernel bad\nbogus 1\n'),
                              ('short initializer', 'kernel bad\nglobal y 4 4 0102\n'),
                              ('name without block', 'kernel')):
        broken = exact + last_block
        with tempfile.TemporaryDirectory(prefix='cumetal-raw-globals-') as cache, \
                environment(CUMETAL_CACHE_DIR=cache), captured_stderr() as seen:
            status, module = load_packed(b'MTLB-broken-' + label.encode(), broken.encode())
        expect(status == INVALID_IMAGE, f'{label}: a sidecar with a malformed last block loaded ({status})')
        expect('sidecar' in seen[0], f'{label}: no diagnostic about the sidecar:\n{seen[0]}')

    # A prebuilt metallib without a sidecar holds no global (and its kernels are found); with an unreadable one it is
    # an error, not NOT_FOUND.
    with tempfile.TemporaryDirectory(prefix='cumetal-raw-globals-') as work:
        prebuilt = Path(work) / 'prebuilt.metallib'
        prebuilt.write_bytes(b'MTLB-prebuilt')
        module = ptr()
        api('cuModuleLoad', [c.POINTER(ptr), c.c_char_p], c.byref(module), str(prebuilt).encode())
        global_bytes(module, 'anything', 4, expected=NOT_FOUND)
        function(module, 'k')
        Path(str(prebuilt) + '.cumetal-abi').write_text('CUMETAL_ABI_V2\nkernel k\nglobal g 4 4 -\nkernel\n')
        with captured_stderr():
            global_bytes(module, 'g', 4, expected=INVALID_IMAGE)
        # As cumetalc wrote it for a global over the limit: the kernel that uses no global is not handed out either. It
        # was, and its launch guessed the argument count at a NULL terminator (CUDA's kernelParams have none: a crash).
        Path(str(prebuilt) + '.cumetal-abi').write_text(sidecar_text(
            [('plain', [('buffer', 8)], []), ('use', [('buffer', 8)], [('lut', 131072, 4, '-')])]))
        handle = ptr()
        with captured_stderr() as seen:
            api('cuModuleGetFunction', [c.POINTER(ptr), ptr, c.c_char_p], c.byref(handle), module, b'plain',
                expected=INVALID_IMAGE)
            global_bytes(module, 'lut', 131072, expected=INVALID_IMAGE)
        expect(not handle.value, 'a function of a module whose sidecar is unreadable was handed out')
        expect('sidecar' in seen[0] and 'lut' in seen[0], f'no diagnostic that names the sidecar and lut:\n{seen[0]}')
        api('cuModuleUnload', [ptr], module)

    # A sidecar that cannot be staged fails the load: it does not fall back to whatever file is there.
    with tempfile.TemporaryDirectory(prefix='cumetal-raw-globals-') as cache, environment(CUMETAL_CACHE_DIR=cache):
        metallib = b'MTLB-staging'
        status, module = load_packed(metallib, sidecar_text([('s', [], [('s0', 4, 4, '-')])]).encode())
        expect(status == SUCCESS, f'the staging fixture did not load ({status})')
        api('cuModuleUnload', [ptr], module)
        staged = [p for p in Path(cache).rglob('*.cumetal-abi')]
        expect(len(staged) == 1, f'expected one staged sidecar, found {staged}')
        staged[0].unlink()
        staged[0].mkdir()  # a directory where the file goes: publishing it fails
        with captured_stderr() as seen:
            status, module = load_packed(metallib, sidecar_text([('s', [], [('s0', 4, 4, '-')])]).encode())
        expect(status == UNKNOWN, f'a sidecar that could not be staged loaded ({status})')
        expect('stage' in seen[0], f'no diagnostic about the staging:\n{seen[0]}')

    # From PTX: many kernels with many globals each (4,608 tokens), which the reader used to refuse as a whole.
    status, module = load_ptx(many_kernels(64, 13))
    expect(status == SUCCESS, f'64 kernels with 13 globals each did not load ({status})')
    (_, first), _ = global_bytes(module, 'cap_g0', 4)
    (_, last), _ = global_bytes(module, 'cap_g12', 4)
    expect(first == struct.pack('<I', 1) and last == struct.pack('<I', 13), 'the globals of a large module are lost')
    launch(function(module, 'cap_k63'), out)
    expect(struct.unpack('<I', read_device(out.value, 4))[0] == 91, 'the last of 64 kernels does not see its globals')
    api('cuModuleUnload', [ptr], module)


def main():
    global lib
    build = Path(sys.argv[1]).resolve()
    if not (build / 'cumetalc').exists():
        print('SKIP: cumetalc is not built')
        return 77
    lib = c.CDLL(str(build / 'libcumetal.dylib'))
    context = ptr()
    api('cuInit', [u32], 0)
    api('cuCtxCreate', [c.POINTER(ptr), u32, c.c_int], c.byref(context), 0, 0)
    out = u64()
    api('cuMemAlloc', [c.POINTER(u64), c.c_size_t], c.byref(out), 64)

    for backend in (None, 'cumetal-ir'):
        check_initialized(backend, out)
    check_offline_sidecar(build)
    check_no_arguments(out)
    check_helper_global()
    check_image_isolation()
    check_path_lookups(context)
    check_jit_abi_in_memory()
    check_context_modules(context)
    check_release_failures(context)
    check_offline_legacy_global(build)
    check_limits(out)
    check_offline_limits(build)
    check_nvrtc_limits(build, out)
    check_sidecar_capacity(out)
    api('cuMemFree', [u64], out)
    print('DRIVER_RAW_GLOBALS_OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
