"""Save source locations for attribution while using the original training entry point."""

import vision_trial


original_compile = vision_trial.compile_function


def compile_with_locations(function, *operands, stablehlo=None, conv_free=False):
    if stablehlo is not None:
        lowered = vision_trial.jax.jit(function).lower(*operands)
        debug = stablehlo.with_name(f"{stablehlo.stem}-debug.mlir")
        debug.write_text(lowered.as_text(debug_info=True), encoding="utf-8")
    return original_compile(function, *operands, stablehlo=stablehlo, conv_free=conv_free)


if __name__ == "__main__":
    vision_trial.compile_function = compile_with_locations
    vision_trial.main()
