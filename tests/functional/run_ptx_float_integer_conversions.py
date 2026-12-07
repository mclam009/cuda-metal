#!/usr/bin/env python3
"""Conversions from f32 and f16 to integers in raw PTX on the GPU, bit for bit, with both backends.

PTX's cvt.{rni,rzi,rmi,rpi}.{s,u}{8,16,32,64}.{f32,f16} rounds to an integer and saturates to the destination's range;
a NaN gives 0, but 1 << 63 for a 64-bit destination (the PTX ISA, cvt). The legacy LLVM lowering left the 64-bit ones
to the GPU's conversion, which neither saturates nor gives that (+inf became 0, 1e20 wrapped, a NaN gave 0), and
emitted an f16 source as a double, which no Metal compiler took: a module with such a conversion did not load. The
GPU flushes a subnormal f32 operand of floor and ceil, so cvt.rmi and cvt.rpi of one gave 0 instead of -1 or 1.

Each kernel converts its thread's input with every width, signedness and rounding mode, the f32 one also with .ftz,
which flushes a subnormal operand to a zero of its sign (there cvt.rmi and cvt.rpi give 0); an 8-bit result is read as
the whole 16-bit register it was written to, where a signed one is sign-extended and an unsigned one zero-extended. The
references are computed on the host with exact arithmetic. The f32 and the f16 kernel are modules of their own, each
loaded with the typed backend (CUMETAL_PTX_BACKEND=cumetal-ir) and the legacy one (=legacy).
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

WIDTHS = (64, 32, 16, 8)


def conversions(source):
    """(rounding, flushes a subnormal operand, bits, signed) of each conversion; .ftz takes an f32 source only."""
    return [(rounding, ftz, bits, is_signed) for ftz in ((False, True) if source == 'f32' else (False,))
            for bits in WIDTHS for is_signed in (True, False) for rounding in ('rni', 'rzi', 'rmi', 'rpi')]


def module_text(source):
    """A kernel that converts the f32 or f16 in the low bits of its thread's 32-bit input in every way."""
    value = '%r2' if source == 'f32' else '%rs1'
    lines = []
    for j, (rounding, ftz, bits, is_signed) in enumerate(conversions(source)):
        kind = ('s' if is_signed else 'u') + str(bits)
        rounding += '.ftz' if ftz else ''
        if bits == 64:
            lines.append(f'    cvt.{rounding}.{kind}.{source} %rd{10 + j}, {value};')
        elif bits == 32:
            widen = 's64.s32' if is_signed else 'u64.u32'
            lines.append(f'    cvt.{rounding}.{kind}.{source} %r{10 + j}, {value};')
            lines.append(f'    cvt.{widen} %rd{10 + j}, %r{10 + j};')
        else:
            widen = 'u64.u16' if bits == 8 or not is_signed else 's64.s16'
            lines.append(f'    cvt.{rounding}.{kind}.{source} %rs{10 + j}, {value};')
            lines.append(f'    cvt.{widen} %rd{10 + j}, %rs{10 + j};')
        lines.append(f'    st.global.u64 [%rd7+{8 * j}], %rd{10 + j};')
    registers = 10 + len(conversions(source))
    body = ''.join(line + '\n' for line in lines)
    return f"""// {source}
.version 7.0
.target sm_80
.address_size 64

.visible .entry {source}_to_int(.param .u64 in, .param .u64 out)
{{
    .reg .b16 %rs<{registers}>;
    .reg .b32 %r<{registers}>;
    .reg .b64 %rd<{registers}>;
    ld.param.u64 %rd1, [in];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.u32 %r2, [%rd4];
    cvt.u16.u32 %rs1, %r2;
    mul.wide.u32 %rd6, %r1, {8 * len(conversions(source))};
    add.s64 %rd7, %rd2, %rd6;
{body}    ret;
}}
"""


def signed(value, bits):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def f32_bits(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def decode(bits, source):
    if source == 'f32':
        return struct.unpack('<f', struct.pack('<I', bits))[0]
    return struct.unpack('<e', struct.pack('<H', bits))[0]


def to_int(value, mode, bits, is_signed, ftz=False):
    """PTX cvt.{mode}{.ftz}.{s,u}{bits}.{f32,f16}: rounded to an integer and saturated to the range; NaN gives 0, but
    1 << 63 for a 64-bit destination. .ftz flushes a subnormal f32 to a zero of its sign."""
    if ftz and 0 < abs(value) < 2.0**-126:
        value = math.copysign(0.0, value)
    if math.isnan(value):
        return (-(1 << 63) if is_signed else 1 << 63) if bits == 64 else 0
    low, high = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if is_signed else (0, (1 << bits) - 1)
    if math.isinf(value):
        return high if value > 0 else low
    rounded = {'rni': round, 'rzi': math.trunc, 'rmi': math.floor, 'rpi': math.ceil}[mode](value)
    return min(max(rounded, low), high)


def f32_inputs():
    values = [0.0, -0.0, 0.3, 0.5, 0.7, 1.0, 1.5, 2.5, 3.5, -0.3, -0.5, -0.7, -1.0, -1.5, -2.5, 126.5, 127.5, 128.0,
              -128.5, -129.0, 254.5, 255.5, 256.0, 32767.5, 32768.0, -32768.5, -32769.0, 65535.5, 65536.0,
              2.0**31 - 128, 2.0**31, -2.0**31, -2.0**31 - 256, 2.0**32 - 256, 2.0**32, 2.0**63 - 2.0**39, 2.0**63,
              -2.0**63, -2.0**63 - 2.0**40, 2.0**64 - 2.0**40, 2.0**64, 1e20, -1e20, 3.4028234663852886e38,
              -3.4028234663852886e38, math.inf, -math.inf]
    bits = [f32_bits(v) for v in values] + [0x7fc00000, 0xffc00000, 0x7f800001, 0xff800001, 1, 0x80000001,
                                                0x007fffff, 0x807fffff]
    generator = random.Random(20261206)
    for _ in range(120):
        bits.append(f32_bits(generator.uniform(-1.0, 1.0) * 2.0 ** generator.randint(-4, 66)))
    return bits


def f16_inputs():
    values = [0.0, -0.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 126.5, 127.5, 128.0, -128.5, -129.0, 254.5, 255.5, 256.0,
              32768.0, -32768.0, -32800.0, 60000.0, 65504.0, -65504.0, math.inf, -math.inf]
    bits = [struct.unpack('<H', struct.pack('<e', v))[0] for v in values] + [0x7e00, 0xfe00, 0x7c01, 0xfc01, 1, 0x8001,
                                                                                0x03ff, 0x83ff]
    generator = random.Random(1206)
    for _ in range(120):
        bits.append(struct.unpack('<H', struct.pack('<e', generator.uniform(-1.0, 1.0) * 2.0 **
                                                    generator.randint(-2, 15)))[0])
    return bits


lib = None


def api(name, types, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = types, c.c_int
    status = fn(*args)
    if status != SUCCESS:
        raise AssertionError(f'{name} -> {status}')


def run(module, kernel, inputs, per_input):
    count = len(inputs)
    host_in = (c.c_uint32 * count)(*inputs)
    host_out = (c.c_uint64 * (count * per_input))()
    device_in, device_out = u64(), u64()
    api('cuMemAlloc', [c.POINTER(u64), c.c_size_t], c.byref(device_in), 4 * count)
    api('cuMemAlloc', [c.POINTER(u64), c.c_size_t], c.byref(device_out), 8 * count * per_input)
    api('cuMemcpyHtoD', [u64, ptr, c.c_size_t], device_in, c.cast(host_in, ptr), 4 * count)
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


def check(module, source, inputs, label):
    per_input = len(conversions(source))
    out = run(module, f'{source}_to_int', inputs, per_input)
    failures = []
    for i, bits_in in enumerate(inputs):
        value = decode(bits_in, source)
        for j, (mode, ftz, bits, is_signed) in enumerate(conversions(source)):
            expected = to_int(value, mode, bits, is_signed, ftz)
            got = out[per_input * i + j]
            if bits == 8:
                # The 16-bit register: a signed result sign-extended into it, an unsigned one zero-extended.
                expected &= 0xFFFF
            elif is_signed:
                got = signed(got, 64)
            if got != expected:
                kind = ('.ftz.' if ftz else '.') + ('s' if is_signed else 'u') + str(bits)
                failures.append(f'{label}: cvt.{mode}{kind}.{source} of {value!r} ({bits_in:#x}): got {got:#x}, '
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
        os.environ['CUMETAL_PTX_BACKEND'] = backend
        for source, inputs in (('f32', f32_inputs()), ('f16', f16_inputs())):
            label = f'{backend}/{source}'
            module = ptr()
            text = f'// {backend}\n{module_text(source)}'.encode() + b'\0'
            fn = lib.cuModuleLoadData
            fn.argtypes, fn.restype = [c.POINTER(ptr), c.c_char_p], c.c_int
            status = fn(c.byref(module), text)
            if status != SUCCESS:
                unloaded.append(f'{label}: the module did not load ({status})')
                continue
            failures += check(module, source, inputs, label)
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
    print('PTX_FLOAT_INTEGER_CONVERSIONS_OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
