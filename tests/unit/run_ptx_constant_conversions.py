#!/usr/bin/env python3
"""Verify the stored result of constant PTX conversions after LLVM optimization."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def main(lower, opt):
    # Each entry stores one i32 so that an optimizer may fold the cast but not discard its observable result.
    cases = [
        ("cvt.rzi.s8.f32 %h, %f; cvt.s32.s16 %r, %h;", 0x43000000, 127),
        ("cvt.rzi.u16.f32 %h, %f; cvt.u32.u16 %r, %h;", 0xbf800000, 0),
        ("cvt.rzi.s32.f32 %r, %f;", 0x4f000000, 2147483647),
        ("cvt.rzi.u32.f32 %r, %f;", 0x7f800000, -1),
        ("cvt.rzi.s32.f32 %r, %f;", 0x7fc00000, 0),
        ("mov.b16 %h, 0xfc00; cvt.rzi.s16.f16 %h, %h; cvt.s32.s16 %r, %h;", 0, -32768),
    ]
    for function, bits, expected in (("__nv_float2int_rn", 0x4f000000, 2147483647),
                                     ("__nv_float2uint_rz", 0x7f800000, -1),
                                     ("__nv_float2int_ru", 0x7fc00000, 0)):
        cases.append(("{ .param .b32 a; .param .b32 b; st.param.b32 [a], %f; "
                      f"call.uni (b), {function}, (a); ld.param.b32 %r, [b]; }}", bits, expected))
    with tempfile.TemporaryDirectory() as work:
        ptx, ir = Path(work) / "constant.ptx", Path(work) / "constant.ll"
        failed = False
        for conversion, bits, expected in cases:
            ptx.write_text(f""".version 7.0
.target sm_80
.address_size 64
.visible .entry constant(.param .u64 out) {{
    .reg .b64 %p;
    .reg .b32 %f, %r;
    .reg .b16 %h;
    ld.param.u64 %p, [out];
    mov.b32 %f, {bits};
    {conversion}
    st.global.u32 [%p], %r;
    ret;
}}
""")
            subprocess.run([lower, str(ptx), "-o", str(ir), "--overwrite", "--strict"], check=True)
            folded = subprocess.check_output([opt, "-mtriple=arm64-apple-darwin", "-O2", "-S", str(ir), "-o", "-"],
                                             text=True)
            stores = re.findall(r"\bstore i32 ([^,]+),", folded)
            if stores != [str(expected)]:
                print(f"{conversion} ({bits:#x}): optimized stores {stores}; expected {expected}")
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
