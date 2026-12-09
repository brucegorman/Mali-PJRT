"""Experimental FP32 static ResNet conv import on the phone, scoped to this probe."""
from pathlib import Path
import os
import re
import subprocess
import sys

CONV = re.compile(
    r"(\s*)(%[\w]+) = stablehlo\.convolution\((%[\w]+), (%[\w]+)\) dim_numbers = "
    r"\[([^]]+)\]x\[([^]]+)\]->\[([^]]+)\], window = \{(.*?)\} \{(.*?)\}"
    r" : \((tensor<[^>]+>), (tensor<[^>]+>)\) -> (tensor<[^>]+>)(?: loc\(.*\))?"
)
NHWC = ("b", "0", "1", "f")
HWIO = ("0", "1", "i", "o")

def array(xs):
    return "array<i64: " + ", ".join(map(str, xs)) + ">"

def shape(ty):
    sizes, dtype = ty[7:-1].rsplit("x", 1)
    assert dtype == "f32", ty
    return tuple(map(int, sizes.split("x")))

def ty(shape):
    return "tensor<" + "x".join(map(str, shape)) + "xf32>"

def conv_lines(match, seq):
    indent, out, x, w, x_dims, w_dims, out_dims, window, attrs, xt, wt, ot = match.groups()
    assert "batch_group_count = 1 : i64" in attrs and "feature_group_count = 1 : i64" in attrs
    assert "reverse = [false, false]" in window and "precision HIGH" not in attrs and "precision HIGHEST" not in attrs
    prefix = f"%resnetconv{seq}"
    result = []

    def wrap(operand, operand_shape, axes, name):
        if axes == (0, 1, 2, 3):
            return operand, operand_shape
        dest = prefix + name
        out_shape = tuple(operand_shape[i] for i in axes)
        result.append(f'{dest} = "stablehlo.transpose"({operand}) <{{permutation = {array(axes)}}}>'
                      f' : ({ty(operand_shape)}) -> {ty(out_shape)}')
        return dest, out_shape

    x_dims, w_dims, out_dims = (tuple(v.split(", ")) for v in (x_dims, w_dims, out_dims))
    input, xs = wrap(x, shape(xt), tuple(x_dims.index(i) for i in NHWC), "_x")
    kernel, ws = wrap(w, shape(wt), tuple(w_dims.index(i) for i in HWIO), "_w")
    os_ = shape(ot)
    canonical_os = tuple(os_[out_dims.index(i)] for i in NHWC)
    assert xs[3] == ws[2] and canonical_os[0] == xs[0] and canonical_os[3] == ws[3]

    def get_pair(key):
        found = re.search(rf"\b{key} = \[(-?\d+), (-?\d+)\]", window)
        return tuple(map(int, found.groups()))
    padding = tuple(map(int, re.search(r"pad = \[\[(-?\d+), (-?\d+)\], \[(-?\d+), (-?\d+)\]\]", window).groups()))
    lh, hh, lw, hw = padding
    lhs = get_pair("lhs_dilate")
    rhs = get_pair("rhs_dilate")
    strides = get_pair("stride")
    padded = (xs[0], (xs[1] - 1)*lhs[0]+1+lh+hh, (xs[2] - 1)*lhs[1]+1+lw+hw, xs[3])
    result.append(f"{prefix}_zero = arith.constant 0.0 : f32")
    if lhs != (1, 1) or any(padding):
        result.append(f'{prefix}_zero_tensor = "stablehlo.constant"() <{{value = dense<0.0> : tensor<f32>}}>'
                      ' : () -> tensor<f32>')
        result.append(f'{prefix}_pad = "stablehlo.pad"({input}, {prefix}_zero_tensor) <{{'
                      f'edge_padding_low = {array((0,lh,lw,0))}, edge_padding_high = {array((0,hh,hw,0))}, '
                      f'interior_padding = {array((0,lhs[0]-1,lhs[1]-1,0))}}}> : ({ty(xs)}, tensor<f32>) -> {ty(padded)}')
        input = f"{prefix}_pad"
    for i in range(2):
        assert ((padded[i+1] - ((ws[i]-1)*rhs[i]+1)) // strides[i] + 1) == canonical_os[i+1], match.group()
    ct = ty(canonical_os)
    result.append(f"{prefix}_empty = tensor.empty() : {ct}")
    result.append(f"{prefix}_init = linalg.fill ins({prefix}_zero : f32) outs({prefix}_empty : {ct}) -> {ct}")
    conv_out = out if out_dims == NHWC else f"{prefix}_result"
    result.append(f"{conv_out} = linalg.conv_2d_nhwc_hwcf {{dilations = dense<[{rhs[0]}, {rhs[1]}]> : tensor<2xi64>, "
                  f"strides = dense<[{strides[0]}, {strides[1]}]> : tensor<2xi64>}} "
                  f"ins({input}, {kernel} : {ty(padded)}, {ty(ws)}) outs({prefix}_init : {ct}) -> {ct}")
    if out_dims != NHWC:
        result.append(f'{out} = "stablehlo.transpose"({conv_out}) <{{permutation = '
                      f'{array(tuple(NHWC.index(i) for i in out_dims))}}}> : ({ct}) -> {ot}')
    return [indent + line for line in result]

def rewrite(text):
    result = []
    count = 0
    for line in text.splitlines():
        if "stablehlo.convolution(" not in line:
            result.append(line)
            continue
        match = CONV.fullmatch(line)
        if not match:
            raise ValueError(f"Unhandled convolution syntax: {line}")
        result.extend(conv_lines(match, count))
        count += 1
    if count not in (7, 20):
        raise ValueError(f"Expected 7 inference convolutions or 20 training convolutions, got {count}")
    return "\n".join(result) + "\n", count

if __name__ == "__main__":
    _, input, *flags = sys.argv
    text = Path(os.environ["RESNET_COMPILE_TEXT"])
    output = text.with_name(text.stem + "-explicit-linalg.mlir")
    rewritten, count = rewrite(text.read_text())
    output.write_text(rewritten)
    print(f"RESNET_REWRITE {count} {text.name}", file=sys.stderr, flush=True)
    raise SystemExit(subprocess.run([
        os.environ["MALI_GLIBC_LOADER"], "--library-path", os.environ["MALI_GLIBC_LIBRARIES"],
        os.environ["RESNET_REAL_IREE_COMPILER"], str(output), *flags], check=False, env={**os.environ, "MALI_IREE_COMPILER": os.environ["RESNET_REAL_IREE_COMPILER"]}).returncode)
