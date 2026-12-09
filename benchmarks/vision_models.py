"""Small CIFAR-10 vision models and the arithmetic used in the phone sweep."""

import math

import jax
import jax.numpy as jnp
import numpy as np


MODELS = ("tiny-vit", "mobilenet-v2-small", "resnet-8")


def dot(x, w, dtype):
    return jnp.matmul(x.astype(dtype), w.astype(dtype), preferred_element_type=jnp.float32)


def conv(x, w, dtype, *, stride=1, groups=1, split_standard=False):
    if w.shape[:2] == (1, 1):
        if stride != 1:
            x = jax.lax.slice(x, (0, 0, 0, 0), x.shape, (1, stride, stride, 1))
        return dot(x, w[0, 0], dtype)
    if split_standard and groups == 1:
        # Each group sees the whole input and produces half the output channels.
        # This bypasses the pinned StableHLO named convolution conversion.
        x = jnp.concatenate((x, x), axis=-1)
        groups = 2
    y = jax.lax.conv_general_dilated(
        x.astype(dtype), w.astype(dtype), (stride, stride), "SAME",
        dimension_numbers=("NHWC", "HWIO", "NHWC"), feature_group_count=groups,
    )
    return y.astype(jnp.float32)


def im2col_conv(x, w, dtype, *, stride=1):
    batch, height, width, channels = x.shape
    out_h = (height + stride - 1) // stride
    out_w = (width + stride - 1) // stride
    pad_h = max((out_h - 1) * stride + 3 - height, 0)
    pad_w = max((out_w - 1) * stride + 3 - width, 0)
    padded = jax.lax.pad(x, jnp.zeros((), x.dtype), ((0, 0, 0),
                         (pad_h // 2, pad_h - pad_h // 2, 0),
                         (pad_w // 2, pad_w - pad_w // 2, 0), (0, 0, 0)))
    patches = [jax.lax.slice(padded, (0, h, v, 0),
                             (batch, h + (out_h - 1) * stride + 1, v + (out_w - 1) * stride + 1, channels),
                             (1, stride, stride, 1))
               for h in range(3) for v in range(3)]
    columns = jnp.concatenate(patches, axis=-1).reshape(batch * out_h * out_w, 9 * channels)
    return dot(columns, w.reshape(9 * channels, w.shape[-1]), dtype).reshape(batch, out_h, out_w, w.shape[-1])


def normalize(x):
    centered = x - x.mean(axis=-1, keepdims=True)
    return centered * jax.lax.rsqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True) + 1e-5)


def tiny_vit(weights, images, dtype, *, pack_dx=False):
    batch = images.shape[0]
    patches = images.reshape(batch, 8, 4, 8, 4, 3).transpose(0, 1, 3, 2, 4, 5)
    x = dot(patches.reshape(batch, 64, 48), weights[0], dtype) + weights[1]
    width = x.shape[-1]
    heads = 4
    head_width = width // heads
    linear = packed_vit_dot if pack_dx else dot
    for i in range(2, len(weights) - 1, 4):
        qkv, projection, expand, contract = weights[i:i + 4]
        q, k, v = linear(normalize(x), qkv, dtype).reshape(batch, 64, 3, heads, head_width).transpose(2, 0, 3, 1, 4)
        attention = jax.nn.softmax(dot(q, k.swapaxes(-2, -1), dtype) / math.sqrt(head_width), axis=-1)
        context = dot(attention, v, dtype).transpose(0, 2, 1, 3).reshape(batch, 64, width)
        x = x + linear(context, projection, dtype)
        x = x + linear(jax.nn.gelu(linear(normalize(x), expand, dtype)), contract, dtype)
    return linear(normalize(x).mean(axis=1), weights[-1], dtype)


def packed_vit_dot(x, weights, dtype):
    return _packed_vit_dot(x.astype(dtype), weights.astype(dtype))


@jax.custom_vjp
def _packed_vit_dot(x, weights):
    return jnp.matmul(x, weights, preferred_element_type=jnp.float32)


def _packed_vit_dot_forward(x, weights):
    return _packed_vit_dot(x, weights), (x, weights)


def _packed_vit_dot_backward(saved, cotangent):
    x, weights = saved
    # Preserve the original operand rounding and FP32 backward contraction.
    # The barrier materializes Wᵀ before the cast and dX contraction.
    transposed = jax.lax.optimization_barrier(weights.T)
    dx = jnp.matmul(cotangent, transposed.astype(jnp.float32), preferred_element_type=jnp.float32)
    batch_axes = tuple(range(x.ndim - 1))
    dw = jax.lax.dot_general(cotangent, x.astype(jnp.float32), ((batch_axes, batch_axes), ((), ())))
    return dx.astype(x.dtype), dw.T.astype(weights.dtype)


_packed_vit_dot.defvjp(_packed_vit_dot_forward, _packed_vit_dot_backward)


VIT_WIDTH = 64
VIT_DEPTH = 3
MOBILE_STAGES = ((2, 12, 1), (4, 16, 2), (4, 16, 1), (4, 24, 2),
                 (4, 24, 1), (4, 32, 2), (4, 32, 1))
RESNET_WIDTHS = (16, 32, 64)


def mobile_net(weights, images, dtype, split_standard):
    x = jax.nn.relu6(conv(images, weights[0], dtype, stride=2, split_standard=split_standard))
    for i, (_, channels, stride) in enumerate(MOBILE_STAGES):
        expand, depthwise, project = weights[1 + 3 * i:4 + 3 * i]
        y = jax.nn.relu6(conv(x, expand, dtype))
        y = jax.nn.relu6(conv(y, depthwise, dtype, stride=stride, groups=depthwise.shape[-1]))
        y = conv(y, project, dtype)
        x = x + y if stride == 1 and x.shape[-1] == channels else y
    x = jax.nn.relu6(conv(x, weights[-2], dtype))
    return dot(x.mean(axis=(1, 2)), weights[-1], dtype)


def resnet(weights, images, dtype, split_standard, *, im2col=False):
    def spatial(x, w, stride=1):
        if im2col:
            return im2col_conv(x, w, dtype, stride=stride)
        return conv(x, w, dtype, stride=stride, split_standard=split_standard)

    if im2col and weights[0].shape[2] == 4:
        images = jax.lax.pad(images, jnp.zeros((), images.dtype), ((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 1, 0)))
    x = jax.nn.relu(spatial(images, weights[0]))
    i = 1
    for stage, _ in enumerate(RESNET_WIDTHS):
        stride = 1 if stage == 0 else 2
        shortcut = x if stride == 1 else conv(x, weights[i + 2], dtype, stride=stride)
        y = jax.nn.relu(spatial(x, weights[i], stride))
        y = spatial(y, weights[i + 1])
        x = jax.nn.relu(shortcut + y)
        i += 2 if stride == 1 else 3
    return dot(x.mean(axis=(1, 2)), weights[-1], dtype)


def parameter_shapes(model):
    if model == "tiny-vit":
        w = VIT_WIDTH
        return ([(48, w), (64, w)] + [(w, 3 * w), (w, w), (w, 2 * w), (2 * w, w)] * VIT_DEPTH
                + [(w, 10)])
    if model == "mobilenet-v2-small":
        shapes = [(3, 3, 3, 12)]
        old = 12
        for expansion, channels, _ in MOBILE_STAGES:
            expanded = old * expansion
            shapes.extend(((1, 1, old, expanded), (3, 3, 1, expanded), (1, 1, expanded, channels)))
            old = channels
        return shapes + [(1, 1, old, 64), (64, 10)]
    if model == "resnet-8":
        old = RESNET_WIDTHS[0]
        shapes = [(3, 3, 3, old)]
        for channels in RESNET_WIDTHS:
            shapes.extend(((3, 3, old, channels), (3, 3, channels, channels)))
            if old != channels:
                shapes.append((1, 1, old, channels))
            old = channels
        return shapes + [(old, 10)]
    raise ValueError(f"Unknown model: {model}")


def parameters(model, seed, *, resnet_pad_stem=False):
    rng = np.random.default_rng(seed)
    params = []
    for i, shape in enumerate(parameter_shapes(model)):
        fan_in = math.prod(shape[:-1])
        scale = 0.02 if model == "tiny-vit" and i == 1 else math.sqrt(1 / fan_in)
        params.append(rng.standard_normal(shape, dtype=np.float32) * np.float32(scale))
    if resnet_pad_stem:
        if model != "resnet-8":
            raise ValueError("Stem channel padding applies only to ResNet-8")
        params[0] = np.pad(params[0], ((0, 0), (0, 0), (0, 1), (0, 0)))
    return tuple(params)


def predict(model, weights, pixels, dtype, split_standard, *, im2col=False, vit_pack_dx=False):
    images = pixels.astype(jnp.float32) * (2 / 255) - 1
    if model == "tiny-vit":
        return tiny_vit(weights, images, dtype, pack_dx=vit_pack_dx)
    if model == "mobilenet-v2-small":
        return mobile_net(weights, images, dtype, split_standard)
    return resnet(weights, images, dtype, split_standard, im2col=im2col)
