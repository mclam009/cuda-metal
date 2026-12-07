#!/usr/bin/env python3
"""libdevice's float -> integer conversions and f32 rounding to integers in raw PTX on the GPU, bit for bit.

A PTX module that calls libdevice's __nv_float2{int,uint,ll,ull}_{rn,rz,ru,rd} or
__nv_double2{int,uint,ll,ull}_{rn,rz,ru,rd} as external functions (clang leaves them so when it links no libdevice,
as for OpenMP offload without CUDA) gets CuMetal's versions of them. They are PTX's
cvt.{rni,rzi,rpi,rmi}.{s32,u32,s64,u64}.{f32,f64} (NVVM's llvm.nvvm.f2ll.rm and its kind, which libdevice calls, are
selected as these cvt): rounded as the name says and saturated to the destination's range; a NaN gives 0, but
1 << (width - 1) for an f64 source or a 64-bit destination. The legacy LLVM lowering left the 64-bit ones from f32
to the GPU's conversion, which neither saturates nor gives that (+inf became 0, 1e20 wrapped, a NaN gave 0), took an
f64 NaN to 0 in every FP64 mode, and gave 0 for the _rd and _ru conversions of an f32 subnormal that round away from
zero: the GPU flushes the operand of floor and ceil. That flush made cvt.rmi.f32.f32 and cvt.rpi.f32.f32 (floorf,
ceilf) and __nv_floorf and __nv_ceilf of a subnormal 0 in both backends: floorf(-1e-45) was -0.0, not -1.0.

f32_to_int and f64_to_int convert their thread's input with every route; a 32-bit result is widened as its type says.
f32_round rounds the f32 to an integral f32 with cvt.{rni,rzi,rmi,rpi}{,.ftz}.f32.f32 and __nv_{rint,trunc,floor,
ceil}f; .ftz flushes a subnormal operand to a zero of its sign. The references are computed on the host with exact
arithmetic, and the signs of zeros count. Each kernel is a module of its own, loaded with the typed backend
(CUMETAL_PTX_BACKEND=cumetal-ir) and the legacy one (=legacy), the f64 one in the fast48, wide48 and ieee64 modes.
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

# (libdevice name, destination bits, signed, PTX's integer rounding)
ROUTE_KINDS = (('int', 32, True), ('uint', 32, False), ('ll', 64, True), ('ull', 64, False))
ROUTE_MODES = (('rn', 'rni'), ('rz', 'rzi'), ('ru', 'rpi'), ('rd', 'rmi'))
F32_ROUTES = [(f'__nv_float2{kind}_{mode}', bits, is_signed, cvt) for kind, bits, is_signed in ROUTE_KINDS
              for mode, cvt in ROUTE_MODES]
F64_ROUTES = [(f'__nv_double2{kind}_{mode}', bits, is_signed, cvt) for kind, bits, is_signed in ROUTE_KINDS
              for mode, cvt in ROUTE_MODES]
# (PTX instruction or libdevice function, integer rounding, flushes a subnormal operand)
F32_ROUNDINGS = ([(f'cvt.{mode}.f32.f32', mode, False) for mode in ('rni', 'rzi', 'rmi', 'rpi')] +
                 [(f'cvt.{mode}.ftz.f32.f32', mode, True) for mode in ('rni', 'rzi', 'rmi', 'rpi')] +
                 [('__nv_rintf', 'rni', False), ('__nv_truncf', 'rzi', False), ('__nv_floorf', 'rmi', False),
                  ('__nv_ceilf', 'rpi', False)])


def kernel(name, source_bits, results, body):
    """A kernel that reads its thread's input into %r2 (an f32) or %rd5 (an f64) and writes `results` 64-bit words."""
    load = ('    mul.wide.u32 %rd3, %r1, 4;\n    add.s64 %rd4, %rd1, %rd3;\n    ld.global.u32 %r2, [%rd4];\n'
            if source_bits == 32 else
            '    mul.wide.u32 %rd3, %r1, 8;\n    add.s64 %rd4, %rd1, %rd3;\n    ld.global.u64 %rd5, [%rd4];\n')
    return f"""
.visible .entry {name}(.param .u64 in, .param .u64 out)
{{
    .reg .b32 %r<64>;
    .reg .b64 %rd<64>;
    ld.param.u64 %rd1, [in];
    ld.param.u64 %rd2, [out];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mov.u32 %r1, %tid.x;
{load}    mul.wide.u32 %rd6, %r1, {8 * results};
    add.s64 %rd7, %rd2, %rd6;
{body}    ret;
}}
"""


def call(name, argument, argument_bits, result, result_bits):
    """A call of the external function `name`, as clang emits it."""
    return (f'    {{\n    .param .b{argument_bits} param0;\n    .param .b{result_bits} retval0;\n'
            f'    st.param.b{argument_bits} [param0], {argument};\n    call.uni (retval0), {name}, (param0);\n'
            f'    ld.param.b{result_bits} {result}, [retval0];\n    }}\n')


def declaration(name, argument_bits, result_bits):
    return f'.extern .func (.param .b{result_bits} func_retval0) {name}(.param .b{argument_bits} {name}_param_0);\n'


def to_int_body(routes, argument, argument_bits):
    lines = []
    for j, (name, bits, is_signed, _) in enumerate(routes):
        if bits == 64:
            lines.append(call(name, argument, argument_bits, f'%rd{10 + j}', 64))
        else:
            lines.append(call(name, argument, argument_bits, f'%r{10 + j}', 32))
            lines.append(f'    cvt.{"s64.s32" if is_signed else "u64.u32"} %rd{10 + j}, %r{10 + j};\n')
        lines.append(f'    st.global.u64 [%rd7+{8 * j}], %rd{10 + j};\n')
    return ''.join(lines)


def round_body():
    lines = []
    for j, (name, _, _) in enumerate(F32_ROUNDINGS):
        if name.startswith('cvt.'):
            lines.append(f'    {name} %r{10 + j}, %r2;\n')
        else:
            lines.append(call(name, '%r2', 32, f'%r{10 + j}', 32))
        lines.append(f'    cvt.u64.u32 %rd{10 + j}, %r{10 + j};\n')
        lines.append(f'    st.global.u64 [%rd7+{8 * j}], %rd{10 + j};\n')
    return ''.join(lines)


HEADER = '.version 7.0\n.target sm_80\n.address_size 64\n'
MODULES = {
    'f32_to_int': HEADER + ''.join(declaration(name, 32, bits) for name, bits, _, _ in F32_ROUTES) +
    kernel('f32_to_int', 32, len(F32_ROUTES), to_int_body(F32_ROUTES, '%r2', 32)),
    'f32_round': HEADER + ''.join(declaration(name, 32, 32) for name, _, _ in F32_ROUNDINGS
                                  if not name.startswith('cvt.')) +
    kernel('f32_round', 32, len(F32_ROUNDINGS), round_body()),
    'f64_to_int': HEADER + ''.join(declaration(name, 64, bits) for name, bits, _, _ in F64_ROUTES) +
    kernel('f64_to_int', 64, len(F64_ROUTES), to_int_body(F64_ROUTES, '%rd5', 64)),
}


def signed(value, bits):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def f32_bits(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def bits_f32(bits):
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def f64_bits(value):
    return struct.unpack('<Q', struct.pack('<d', value))[0]


def bits_f64(bits):
    return struct.unpack('<d', struct.pack('<Q', bits))[0]


def round_integer(value, mode):
    return {'rni': round, 'rzi': math.trunc, 'rmi': math.floor, 'rpi': math.ceil}[mode](value)


def to_int(value, mode, bits, is_signed, f64_source):
    """PTX cvt.{mode}.{s,u}{bits}.{f32,f64}: rounded to an integer and saturated to the range; NaN gives 0, but
    1 << (bits - 1) for an f64 source or a 64-bit destination."""
    if math.isnan(value):
        if bits == 64 or f64_source:
            return -(1 << (bits - 1)) if is_signed else 1 << (bits - 1)
        return 0
    low, high = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if is_signed else (0, (1 << bits) - 1)
    if math.isinf(value):
        return high if value > 0 else low
    return min(max(round_integer(value, mode), low), high)


def round_f32(bits, mode, flush):
    """The f32 bits of the integral value that `mode` rounds the f32 `bits` to; a zero has the operand's sign. None
    for a NaN, whose result may be any NaN."""
    value = bits_f32(bits)
    if math.isnan(value):
        return None
    if flush and (bits & 0x7fffffff) < 0x00800000:
        value = math.copysign(0.0, value)
    if math.isinf(value) or abs(value) >= 2.0**23:
        return f32_bits(value)
    rounded = float(round_integer(value, mode))
    return f32_bits(math.copysign(0.0, value) if rounded == 0 else rounded)


def f32_inputs():
    values = [0.0, -0.0, 0.3, 0.5, 0.7, 1.0, 1.5, 2.5, 3.5, -0.3, -0.5, -0.7, -1.0, -1.5, -2.5, 2.0**23 - 0.5,
              -2.0**23 + 0.5, 2.0**23, 2.0**31 - 128, 2.0**31, -2.0**31, -2.0**31 - 256, 2.0**32 - 256, 2.0**32,
              2.0**63 - 2.0**39, 2.0**63, -2.0**63, -2.0**63 - 2.0**40, 2.0**64 - 2.0**40, 2.0**64, 1e20, -1e20,
              3.4028234663852886e38, -3.4028234663852886e38, math.inf, -math.inf, 1.1754943508222875e-38,
              -1.1754943508222875e-38]
    bits = [f32_bits(v) for v in values] + [0x7fc00000, 0xffc00000, 0x7f800001, 0xff800001, 1, 0x80000001, 2,
                                                0x80000002, 0x00400000, 0x80400000, 0x007fffff, 0x807fffff]
    generator = random.Random(20261207)
    for _ in range(100):
        bits.append(f32_bits(generator.uniform(-1.0, 1.0) * 2.0 ** generator.randint(-4, 66)))
    return bits


def f64_inputs():
    values = [0.0, -0.0, 0.3, 0.5, 0.7, 1.0, 1.5, 2.5, 3.5, -0.3, -0.5, -0.7, -1.0, -1.5, -2.5, 2.9999999999,
              -2.9999999999, 0.49999999999999994, -0.49999999999999994, 2147483646.5, 2147483647.0, 2147483647.5,
              2147483648.0, -2147483648.0, -2147483648.5, -2147483649.0, 4294967295.0, 4294967295.5, 4294967296.0,
              2.0**53, 2.0**53 + 2, 2.0**63 - 1024, 2.0**63, -2.0**63, -2.0**63 - 2048, 2.0**64 - 2048, 2.0**64,
              1e300, -1e300, math.inf, -math.inf, 5e-324, -5e-324, 2.2250738585072014e-308, -2.2250738585072014e-308]
    bits = [f64_bits(v) for v in values] + [0x7ff8000000000000, 0xfff8000000000000, 0x7ff0000000000001,
                                                0xfff4000000000000]
    generator = random.Random(1207)
    for _ in range(100):
        bits.append(f64_bits(generator.uniform(-1.0, 1.0) * 2.0 ** generator.randint(-4, 66)))
    return bits


lib = None


def api(name, types, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = types, c.c_int
    status = fn(*args)
    if status != SUCCESS:
        raise AssertionError(f'{name} -> {status}')


def run(module, kernel_name, inputs, input_bytes, per_input):
    count = len(inputs)
    host_in = ((c.c_uint32 if input_bytes == 4 else c.c_uint64) * count)(*inputs)
    host_out = (c.c_uint64 * (count * per_input))()
    device_in, device_out = u64(), u64()
    api('cuMemAlloc', [c.POINTER(u64), c.c_size_t], c.byref(device_in), input_bytes * count)
    api('cuMemAlloc', [c.POINTER(u64), c.c_size_t], c.byref(device_out), 8 * count * per_input)
    api('cuMemcpyHtoD', [u64, ptr, c.c_size_t], device_in, c.cast(host_in, ptr), input_bytes * count)
    handle = ptr()
    api('cuModuleGetFunction', [c.POINTER(ptr), ptr, c.c_char_p], c.byref(handle), module, kernel_name.encode())
    arguments = (u64 * 2)(device_in.value, device_out.value)
    params = (c.c_void_p * 2)(c.cast(c.byref(arguments, 0), c.c_void_p), c.cast(c.byref(arguments, 8), c.c_void_p))
    api('cuLaunchKernel', [ptr, u32, u32, u32, u32, u32, u32, u32, ptr, c.POINTER(c.c_void_p), c.POINTER(c.c_void_p)],
        handle, 1, 1, 1, count, 1, 1, 0, None, params, None)
    api('cuCtxSynchronize', [])
    api('cuMemcpyDtoH', [ptr, u64, c.c_size_t], c.cast(host_out, ptr), device_out, 8 * count * per_input)
    api('cuMemFree', [u64], device_in)
    api('cuMemFree', [u64], device_out)
    return list(host_out)


def check_to_int(module, kernel_name, label):
    f64_source = kernel_name == 'f64_to_int'
    inputs, routes = (f64_inputs(), F64_ROUTES) if f64_source else (f32_inputs(), F32_ROUTES)
    out = run(module, kernel_name, inputs, 8 if f64_source else 4, len(routes))
    failures = []
    for i, bits_in in enumerate(inputs):
        value = bits_f64(bits_in) if f64_source else bits_f32(bits_in)
        for j, (name, bits, is_signed, mode) in enumerate(routes):
            expected = to_int(value, mode, bits, is_signed, f64_source)
            got = out[len(routes) * i + j]
            got = signed(got, 64) if is_signed else got
            if got != expected:
                failures.append(f'{label}: {name}({value!r}) ({bits_in:#x}): got {got:#x}, expected {expected:#x}')
    return failures


def check_round(module, label):
    inputs = f32_inputs()
    out = run(module, 'f32_round', inputs, 4, len(F32_ROUNDINGS))
    failures = []
    for i, bits_in in enumerate(inputs):
        for j, (name, mode, flush) in enumerate(F32_ROUNDINGS):
            expected = round_f32(bits_in, mode, flush)
            got = out[len(F32_ROUNDINGS) * i + j]
            wrong = not math.isnan(bits_f32(got & 0xffffffff)) if expected is None else got != expected
            if wrong:
                shown = 'a NaN' if expected is None else f'{bits_f32(expected)!r} ({expected:#010x})'
                failures.append(f'{label}: {name} of {bits_f32(bits_in)!r} ({bits_in:#010x}): got '
                                f'{bits_f32(got & 0xffffffff)!r} ({got:#010x}), expected {shown}')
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
        for kernel_name in ('f32_to_int', 'f32_round', 'f64_to_int'):
            for mode in ('fast48', 'wide48', 'ieee64') if kernel_name == 'f64_to_int' else ('fast48',):
                os.environ['CUMETAL_FP64_MODE'] = mode
                label = f'{backend}/{kernel_name}' + (f'/{mode}' if kernel_name == 'f64_to_int' else '')
                module = ptr()
                # The comment makes each module's text, and with it any cache key, its own.
                text = f'// {label}\n{MODULES[kernel_name]}'.encode() + b'\0'
                fn = lib.cuModuleLoadData
                fn.argtypes, fn.restype = [c.POINTER(ptr), c.c_char_p], c.c_int
                status = fn(c.byref(module), text)
                if status != SUCCESS:
                    unloaded.append(f'{label}: the module did not load ({status})')
                    continue
                failures += (check_round(module, label) if kernel_name == 'f32_round'
                             else check_to_int(module, kernel_name, label))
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
    print('PTX_LIBDEVICE_CONVERSIONS_OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
