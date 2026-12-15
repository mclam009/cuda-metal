#!/usr/bin/env python3
"""cvt.{rni,rzi,rmi,rpi}.f64.f64, a double rounded to an integral double, in raw PTX on the GPU, bit for bit, in every
backend and FP64 mode.

NVPTX emits these for the floor, trunc, ceil and rint of a double: llvm.floor.f64 in an OpenMP target region is
cvt.rmi.f64.f64. The typed backend rounded only rni; rzi, rmi and rpi came back as the operand, unrounded (floor(2.5)
was 2.5), with no refusal that would send the module to the legacy lowering. Every result is the one of IEEE 754's
roundToIntegral: ties to even for rni, toward zero, -infinity and +infinity for the others; a zero result keeps the
sign of the operand, an infinity is its own result and a NaN gives a NaN. The references are computed on the host with
exact integer arithmetic. The FP32-pair emulation of fast48 and wide48 keeps about 48 significant bits in the exponent
range of a float, so those two modes are given operands it holds exactly; ieee64 also gets the whole range of binary64.
The typed backend (CUMETAL_PTX_BACKEND=cumetal-ir) and the legacy one (=legacy) run the same kernel.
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

MODES = ('rni', 'rzi', 'rmi', 'rpi')

PTX = f"""
.version 7.0
.target sm_80
.address_size 64

.visible .entry round_to_integral(.param .u64 in, .param .u64 out)
{{
    .reg .b32 %r<4>;
    .reg .b64 %rd<16>;
    .reg .f64 %fd<8>;
    ld.param.u64 %rd1, [in];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 8;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.u64 %rd5, [%rd4];
    mul.wide.u32 %rd6, %r1, {8 * len(MODES)};
    add.s64 %rd7, %rd2, %rd6;
    mov.b64 %fd1, %rd5;
""" + ''.join(f"""    cvt.{mode}.f64.f64 %fd{2 + j}, %fd1;
    mov.b64 %rd{10 + j}, %fd{2 + j};
    st.global.u64 [%rd7+{8 * j}], %rd{10 + j};
""" for j, mode in enumerate(MODES)) + """    ret;
}
"""


def f64_bits(value):
    return struct.unpack('<Q', struct.pack('<d', value))[0]


def bits_f64(bits):
    return struct.unpack('<d', struct.pack('<Q', bits))[0]


def round_to_integral(value, mode):
    """IEEE 754 roundToIntegral of the double `value`, as a double."""
    if math.isnan(value) or math.isinf(value) or value == 0.0:
        return value
    rounded = {'rni': round, 'rzi': math.trunc, 'rmi': math.floor, 'rpi': math.ceil}[mode](value)
    # A zero result has the sign of the operand: ceil(-0.3) is -0.0
    return float(rounded) if rounded else math.copysign(0.0, value)


def exact_inputs():
    """Operands that the 48-bit pairs of fast48 and wide48 hold exactly (at most 24 significant bits, below 2**40),
    each with its negative."""
    values = [0.0, 0.1, 0.25, 0.3, 0.5, 0.75, 0.7, 0.9, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.5, 4.5, 7.5, 126.5, 127.5,
              128.5, 254.5, 255.5, 1234.5, 65535.5, 16777215.5, 16777216.5, 2147483647.5, 2147483648.5,
              4294967295.5, 2.0**39 + 0.5, 2.0**40 - 0.5]
    values += [-value for value in values]
    values += [math.inf, -math.inf, math.nan]
    generator = random.Random(20261215)
    for _ in range(150):
        values.append(generator.randint(-(1 << 23), 1 << 23) * 2.0 ** generator.randint(-24, 16))
    return values


def wide_inputs():
    """The ones of the whole binary64 range that only ieee64 holds."""
    values = [0.49999999999999994, 0.5000000000000001, 1.4999999999999998, 2.5000000000000004, 2.9999999999999996,
              4503599627370495.5, 4503599627370496.5, 2.0**52, 2.0**53, 2.0**53 + 2, 2.0**62, 2.0**63, 2.0**64,
              2.0**1023, 1e300, 1.7976931348623157e308, 5e-324, 2.2250738585072014e-308, 2.2250738585072009e-308,
              bits_f64(0x7ff0000000000001), bits_f64(0xfff4000000000000)]
    values += [-value for value in values]
    generator = random.Random(1215)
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


def run(module, inputs):
    count = len(inputs)
    host_in = (c.c_uint64 * count)(*[f64_bits(value) for value in inputs])
    host_out = (c.c_uint64 * (count * len(MODES)))()
    device_in, device_out = u64(), u64()
    api('cuMemAlloc', [c.POINTER(u64), c.c_size_t], c.byref(device_in), 8 * count)
    api('cuMemAlloc', [c.POINTER(u64), c.c_size_t], c.byref(device_out), 8 * count * len(MODES))
    api('cuMemcpyHtoD', [u64, ptr, c.c_size_t], device_in, c.cast(host_in, ptr), 8 * count)
    handle = ptr()
    api('cuModuleGetFunction', [c.POINTER(ptr), ptr, c.c_char_p], c.byref(handle), module, b'round_to_integral')
    arguments = (u64 * 2)(device_in.value, device_out.value)
    params = (c.c_void_p * 2)(c.cast(c.byref(arguments, 0), c.c_void_p), c.cast(c.byref(arguments, 8), c.c_void_p))
    api('cuLaunchKernel', [ptr, u32, u32, u32, u32, u32, u32, u32, ptr, c.POINTER(c.c_void_p), c.POINTER(c.c_void_p)],
        handle, 1, 1, 1, count, 1, 1, 0, None, params, None)
    api('cuCtxSynchronize', [])
    api('cuMemcpyDtoH', [ptr, u64, c.c_size_t], c.cast(host_out, ptr), device_out, 8 * count * len(MODES))
    api('cuMemFree', [u64], device_in)
    api('cuMemFree', [u64], device_out)
    return list(host_out)


def check(module, label, inputs):
    out = run(module, inputs)
    failures = []
    for i, value in enumerate(inputs):
        for j, mode in enumerate(MODES):
            expected = round_to_integral(value, mode)
            got = out[len(MODES) * i + j]
            same = math.isnan(bits_f64(got)) if math.isnan(expected) else got == f64_bits(expected)
            if not same:
                failures.append(f'{label}: cvt.{mode}.f64.f64 of {value!r} ({f64_bits(value):#018x}): got '
                                f'{bits_f64(got)!r} ({got:#018x}), expected {expected!r}')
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
            failures += check(module, label, exact_inputs() + (wide_inputs() if mode == 'ieee64' else []))
            api('cuModuleUnload', [ptr], module)
    shown = {}
    for failure in failures:
        label = failure.split(':', 1)[0]
        shown[label] = shown.get(label, 0) + 1
        if shown[label] <= 12:
            print('FAIL:', failure)
    for label, count in shown.items():
        print(f'FAIL: {label}: {count} results differ')
    for failure in unloaded:
        print('FAIL:', failure)
    if failures or unloaded:
        print(f'FAIL: {len(failures)} results differ, {len(unloaded)} modules did not load')
        return 1
    print('PTX_FP64_ROUND_TO_INTEGRAL_OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
