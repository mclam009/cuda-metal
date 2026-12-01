#!/usr/bin/env python3
"""Conversions between integers and binary64 in raw PTX on the GPU, bit for bit, in every backend and FP64 mode.

A register holds IEEE binary64 bits in every FP64 mode, so `cvt` between an integer and f64 is exact wherever binary64
is, and rounds as its modifier says where it is not. The FP32-pair emulation (fast48) of the legacy LLVM lowering had
no 64-bit integer conversion at all: a module that converted `(double)k` for a 64-bit k did not load (OpenMP target
code widens 32-bit loop indices to 64 bits, so an ordinary loop over `(double)i` is cvt.rn.f64.u64), and its 32-bit
conversions went through one float: (double)16777217 came back as 16777216, and a value just below an integer
truncated to that integer.

int_to_f64 converts each 64-bit input, its low 32 and 16 bits and the low 8 bits of its 16-bit register (PTX takes the
low bits of a wider source register) with cvt.{rn,rz,rm,rp}.f64.{u,s}{64,32,16,8}. f64_to_int converts each binary64
input with cvt.{rni,rzi,rmi,rpi}.{s,u}{64,32,16,8}.f64, which saturate to the destination's range; NaN gives
1 << (width - 1), the most negative value of a signed type (the PTX ISA, cvt: zero only for a source other than f64
and a destination narrower than 64 bits). An 8-bit result is read as the whole 16-bit register it was written to,
where a signed one is sign-extended and an unsigned one zero-extended. The references are computed on the host with
exact integer arithmetic. Both kernels run with the typed backend (CUMETAL_PTX_BACKEND=cumetal-ir) and the legacy one
(=legacy), in the fast48, wide48 and ieee64 modes.
"""
import ctypes as c
import math
import os
import random
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ptr, u32, u64 = c.c_void_p, c.c_uint32, c.c_uint64
SUCCESS = 0

ROUNDINGS = ('rn', 'rz', 'rm', 'rp')
WIDTHS = (64, 32, 16, 8)
# Every width, signedness and rounding mode, in the order of each input's results.
INT_TO_F64 = [(rounding, bits, is_signed) for bits in WIDTHS for is_signed in (False, True) for rounding in ROUNDINGS]
F64_TO_INT = [(rounding + 'i', bits, is_signed) for bits in WIDTHS for is_signed in (True, False)
              for rounding in ROUNDINGS]


def kernel(name, results, body):
    """A kernel that reads the 64-bit input %rd5 of its thread and writes `results` 64-bit words of `body`."""
    return f"""
.visible .entry {name}(.param .u64 in, .param .u64 out)
{{
    .reg .b16 %rs<64>;
    .reg .b32 %r<64>;
    .reg .b64 %rd<64>;
    ld.param.u64 %rd1, [in];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 8;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.u64 %rd5, [%rd4];
    mul.wide.u32 %rd6, %r1, {8 * results};
    add.s64 %rd7, %rd2, %rd6;
{body}    ret;
}}
"""


def int_to_f64_body():
    # The 8-bit conversions read the low 8 bits of the 16-bit register.
    source = {64: '%rd5', 32: '%r2', 16: '%rs1', 8: '%rs1'}
    lines = ['    cvt.u32.u64 %r2, %rd5;', '    cvt.u16.u64 %rs1, %rd5;']
    for j, (rounding, bits, is_signed) in enumerate(INT_TO_F64):
        kind = ('s' if is_signed else 'u') + str(bits)
        lines.append(f'    cvt.{rounding}.f64.{kind} %rd{10 + j}, {source[bits]};')
        lines.append(f'    st.global.u64 [%rd7+{8 * j}], %rd{10 + j};')
    return ''.join(line + '\n' for line in lines)


def f64_to_int_body():
    lines = []
    for j, (rounding, bits, is_signed) in enumerate(F64_TO_INT):
        kind = ('s' if is_signed else 'u') + str(bits)
        if bits == 64:
            lines.append(f'    cvt.{rounding}.{kind}.f64 %rd{10 + j}, %rd5;')
        elif bits == 32:
            lines.append(f'    cvt.{rounding}.{kind}.f64 %r{10 + j}, %rd5;')
            widen = 's64.s32' if is_signed else 'u64.u32'
            lines.append(f'    cvt.{widen} %rd{10 + j}, %r{10 + j};')
        else:
            lines.append(f'    cvt.{rounding}.{kind}.f64 %rs{10 + j}, %rd5;')
            # A 16-bit result is widened as its type says; an 8-bit one is read as the whole 16-bit register.
            widen = 'u64.u16' if bits == 8 or not is_signed else 's64.s16'
            lines.append(f'    cvt.{widen} %rd{10 + j}, %rs{10 + j};')
        lines.append(f'    st.global.u64 [%rd7+{8 * j}], %rd{10 + j};')
    return ''.join(line + '\n' for line in lines)


PTX = ('.version 7.0\n.target sm_80\n.address_size 64\n' +
       kernel('int_to_f64', len(INT_TO_F64), int_to_f64_body()) +
       kernel('f64_to_int', len(F64_TO_INT), f64_to_int_body()))

MASK64 = (1 << 64) - 1


def signed(value, bits):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def f64_bits(value):
    return struct.unpack('<Q', struct.pack('<d', value))[0]


def bits_f64(bits):
    return struct.unpack('<d', struct.pack('<Q', bits))[0]


def int_to_f64(value, mode):
    """The binary64 nearest to the integer `value` in rounding mode rn, rz, rm or rp (exact host arithmetic)."""
    nearest = float(value)  # Python rounds an int to the nearest binary64, ties to even
    if nearest == value or mode == 'rn':
        return nearest
    if mode == 'rz':
        return math.nextafter(nearest, 0.0) if abs(nearest) > abs(value) else nearest
    if mode == 'rm':
        return math.nextafter(nearest, -math.inf) if nearest > value else nearest
    return math.nextafter(nearest, math.inf) if nearest < value else nearest


def f64_to_int(value, mode, bits, is_signed):
    """PTX cvt.{mode}.{s,u}{bits}.f64: rounded to an integer and saturated to the range; NaN gives 1 << (bits - 1),
    which is the most negative value of a signed type."""
    if math.isnan(value):
        return -(1 << (bits - 1)) if is_signed else 1 << (bits - 1)
    low, high = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if is_signed else (0, (1 << bits) - 1)
    if math.isinf(value):
        return high if value > 0 else low
    rounded = {'rni': round, 'rzi': math.trunc, 'rmi': math.floor, 'rpi': math.ceil}[mode](value)
    return min(max(rounded, low), high)


def int_inputs():
    values = [0, 1, 2, 3, 7, 127, 128, 255, 256, 0x17F, 0xFF7F, 32767, 32768, 65535, 65536, 16777215, 16777216,
              16777217, 2**31 - 1, 2**31, 2**32 - 1, 2**32, 2**32 + 1, 2**52 - 1, 2**52, 2**52 + 1, 2**53 - 1, 2**53,
              2**53 + 1, 2**53 + 2, 2**53 + 3, 2**54 + 1, 2**54 + 2, 2**54 + 6, 2**62 + 1, 2**63 - 1, 2**63, 2**63 + 1,
              2**63 + 1024, 2**63 + 3072, 2**64 - 1, 2**64 - 1024, 2**64 - 2048, 2**64 - 3072, 0x123456789ABCDEF0,
              0xFEDCBA9876543210]
    values += [(-v) & MASK64 for v in (1, 2, 16777217, 2**31, 2**31 + 1, 2**53 + 1, 2**53 + 3, 2**62 + 1, 2**63 - 1)]
    generator = random.Random(20261130)
    for _ in range(150):
        width = generator.randint(1, 64)
        values.append(generator.getrandbits(width) | (1 << (width - 1)))
    return values


def f64_inputs():
    values = [0.0, -0.0, 0.3, 0.5, 0.7, 1.0, 1.5, 2.5, 3.5, -0.3, -0.5, -0.7, -1.0, -1.5, -2.5, 2.9999999999,
              -2.9999999999, 0.49999999999999994, -0.49999999999999994, 126.5, 127.0, 127.5, 128.0, -127.5,
              -128.0, -128.5, -129.0, 254.5, 255.0, 255.5, 256.0, -32767.5, 4503599627370495.5, -4503599627370495.5,
              16777216.5, 16777217.0, 32767.5, 32768.0, -32768.5, -32769.0, 65535.5, 65536.0, 2147483646.5,
              2147483647.0, 2147483647.5, 2147483648.0, -2147483648.0, -2147483648.5, -2147483649.0, 4294967295.0,
              4294967295.5, 4294967296.0, 2.0**53, 2.0**53 + 2, 2.0**62, 2.0**63 - 1024, 2.0**63, -2.0**63,
              -2.0**63 - 2048, 2.0**64 - 2048, 2.0**64, 1e300, -1e300, math.inf, -math.inf, math.nan, -math.nan,
              bits_f64(0x7ff0000000000001), bits_f64(0xfff4000000000000), 5e-324, -5e-324, 2.2250738585072014e-308,
              -2.2250738585072014e-308]
    generator = random.Random(1130)
    for _ in range(150):
        values.append(generator.uniform(-1.0, 1.0) * 2.0 ** generator.randint(-4, 66))
    return values


lib = None


def api(name, types, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = types, c.c_int
    status = fn(*args)
    if status != SUCCESS:
        raise AssertionError(f'{name} -> {status}')


def run(module, kernel, inputs, per_input):
    count = len(inputs)
    host_in = (c.c_uint64 * count)(*inputs)
    host_out = (c.c_uint64 * (count * per_input))()
    device_in, device_out = u64(), u64()
    api('cuMemAlloc', [c.POINTER(u64), c.c_size_t], c.byref(device_in), 8 * count)
    api('cuMemAlloc', [c.POINTER(u64), c.c_size_t], c.byref(device_out), 8 * count * per_input)
    api('cuMemcpyHtoD', [u64, ptr, c.c_size_t], device_in, c.cast(host_in, ptr), 8 * count)
    handle = ptr()
    api('cuModuleGetFunction', [c.POINTER(ptr), ptr, c.c_char_p], c.byref(handle), module, kernel.encode())
    arguments = (u64 * 2)(device_in.value, device_out.value)
    params = (c.c_void_p * 2)(c.cast(c.byref(arguments, 0), c.c_void_p), c.cast(c.byref(arguments, 8), c.c_void_p))
    api('cuLaunchKernel', [ptr, u32, u32, u32, u32, u32, u32, u32, ptr, c.POINTER(c.c_void_p), c.POINTER(c.c_void_p)],
        handle, 1, 1, 1, count, 1, 1, 0, None, params, None)
    api('cuCtxSynchronize', [])
    api('cuMemcpyDtoH', [ptr, u64, c.c_size_t], c.cast(host_out, ptr), device_out, 8 * count * per_input)
    api('cuMemFree', [u64], device_in)
    api('cuMemFree', [u64], device_out)
    return list(host_out)


def check_int_to_f64(module, label):
    inputs = int_inputs()
    out = run(module, 'int_to_f64', inputs, len(INT_TO_F64))
    failures = []
    for i, value in enumerate(inputs):
        for j, (mode, bits, is_signed) in enumerate(INT_TO_F64):
            source = signed(value, bits) if is_signed else value & ((1 << bits) - 1)
            expected = int_to_f64(source, mode)
            got = out[len(INT_TO_F64) * i + j]
            if got != f64_bits(expected):
                kind = ('s' if is_signed else 'u') + str(bits)
                failures.append(f'{label}: cvt.{mode}.f64.{kind} of {value:#x}: got {bits_f64(got)!r} ({got:#018x}), '
                                f'expected {expected!r}')
    return failures


def check_f64_to_int(module, label):
    inputs = f64_inputs()
    out = run(module, 'f64_to_int', [f64_bits(v) for v in inputs], len(F64_TO_INT))
    failures = []
    for i, value in enumerate(inputs):
        for j, (mode, bits, is_signed) in enumerate(F64_TO_INT):
            expected = f64_to_int(value, mode, bits, is_signed)
            got = out[len(F64_TO_INT) * i + j]
            if bits == 8:
                # The 16-bit register: a signed result sign-extended into it, an unsigned one zero-extended.
                expected &= 0xFFFF
            elif is_signed:
                got = signed(got, 64)
            if got != expected:
                kind = ('s' if is_signed else 'u') + str(bits)
                failures.append(f'{label}: cvt.{mode}.{kind}.f64 of {value!r} ({f64_bits(value):#018x}): got {got:#x}, '
                                f'expected {expected:#x}')
    return failures


def main():
    global lib
    build = Path(sys.argv[1]).resolve()
    if shutil.which('xcrun') is None or subprocess.run(['xcrun', '--find', 'metal'], capture_output=True).returncode:
        print('SKIP: the Metal toolchain is not installed')
        return 77
    lib = c.CDLL(str(build / 'libcumetal.dylib'))
    context = ptr()
    api('cuInit', [u32], 0)
    api('cuCtxCreate', [c.POINTER(ptr), u32, c.c_int], c.byref(context), 0, 0)
    failures, unloaded = [], []
    for backend in ('cumetal-ir', 'legacy'):
        for mode in ('fast48', 'wide48', 'ieee64'):
            label = f'{backend}/{mode}'
            os.environ['CUMETAL_PTX_BACKEND'] = backend
            os.environ['CUMETAL_FP64_MODE'] = mode
            module = ptr()
            # The comment makes each module's text, and with it any cache key, its own.
            text = f'// {label}\n{PTX}'.encode() + b'\0'
            fn = lib.cuModuleLoadData
            fn.argtypes, fn.restype = [c.POINTER(ptr), c.c_char_p], c.c_int
            status = fn(c.byref(module), text)
            if status != SUCCESS:
                unloaded.append(f'{label}: the module did not load ({status})')
                continue
            failures += check_int_to_f64(module, label)
            failures += check_f64_to_int(module, label)
            api('cuModuleUnload', [ptr], module)
    shown = {}
    for failure in failures:
        label = failure.split(':', 1)[0]
        shown[label] = shown.get(label, 0) + 1
        if shown[label] <= 12:
            print('FAIL:', failure)
    for label, count in shown.items():
        print(f'FAIL: {label}: {count} conversions differ')
    for failure in unloaded:
        print('FAIL:', failure)
    if failures or unloaded:
        print(f'FAIL: {len(failures)} conversions differ, {len(unloaded)} modules did not load')
        return 1
    print('PTX_FP64_INTEGER_CONVERSIONS_OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
