module @jit_step attributes {stream.affinity.default = #hal.device.affinity<@__device_0>} {
  util.global private @__device_0 = #hal.device.target<"vulkan", [#hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>]> : !hal.device
  util.global private @__hoisted_tensor_f32 {stream.affinity.default = #hal.device.affinity<@__device_0>} = dense<-6.250000e-02> : tensor<f32>
  flow.executable private @main_dispatch_0 {
    flow.executable.export public @main_dispatch_0_elementwise_49152_i8xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_0_elementwise_49152_i8xf32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<49152xi8>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<49152xf32>>) {
        %cst = arith.constant 0.00784313772 : f32
        %cst_0 = arith.constant 1.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [49152], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<49152xi8>> -> tensor<49152xi8>
        %1 = tensor.empty() : tensor<49152xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%0 : tensor<49152xi8>) outs(%1 : tensor<49152xf32>) {
        ^bb0(%in: i8, %out: f32):
          %3 = arith.uitofp %in : i8 to f32
          %4 = arith.mulf %3, %cst : f32
          %5 = arith.subf %4, %cst_0 : f32
          linalg.yield %5 : f32
        } -> tensor<49152xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0], sizes = [49152], strides = [1] : tensor<49152xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<49152xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_1 {
    flow.executable.export public @main_dispatch_1_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_1_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x3xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x3xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x3xf32>> -> tensor<16x32x32x3xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 1, 0], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : tensor<16x32x32x3xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x3xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_2 {
    flow.executable.export public @main_dispatch_2_conv_16x32x32x16x3x3x3_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_2_conv_16x32x32x16x3x3x3_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x3x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 3], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>> -> tensor<16x34x34x3xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [3, 3, 3, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x3x16xf32>> -> tensor<3x3x3x16xf32>
        %2 = tensor.empty() : tensor<16x32x32x16xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x34x34x3xf32>, tensor<3x3x3x16xf32>) outs(%3 : tensor<16x32x32x16xf32>) attrs =  {linalg.memoized_indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]} {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %5 = arith.mulf %in, %in_0 : f32
          %6 = arith.addf %out, %5 : f32
          linalg.yield %6 : f32
        } -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_3 {
    flow.executable.export public @main_dispatch_3_elementwise_262144_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_3_elementwise_262144_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [262144], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>> -> tensor<262144xf32>
        %1 = tensor.empty() : tensor<262144xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%0 : tensor<262144xf32>) outs(%1 : tensor<262144xf32>) {
        ^bb0(%in: f32, %out: f32):
          %3 = arith.maximumf %in, %cst : f32
          linalg.yield %3 : f32
        } -> tensor<262144xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0], sizes = [262144], strides = [1] : tensor<262144xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_4 {
    flow.executable.export public @main_dispatch_4_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_4_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 1, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_5 {
    flow.executable.export public @main_dispatch_5_conv_16x32x32x16x3x3x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_5_conv_16x32x32x16x3x3x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x16x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x34x34x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [3, 3, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x16x16xf32>> -> tensor<3x3x16x16xf32>
        %2 = tensor.empty() : tensor<16x32x32x16xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x34x34x16xf32>, tensor<3x3x16x16xf32>) outs(%3 : tensor<16x32x32x16xf32>) attrs =  {linalg.memoized_indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]} {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %5 = arith.mulf %in, %in_0 : f32
          %6 = arith.addf %out, %5 : f32
          linalg.yield %6 : f32
        } -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_8 {
    flow.executable.export public @main_dispatch_8_conv_16x32x32x16x3x3x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_8_conv_16x32x32x16x3x3x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x16x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>, %arg4: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x34x34x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [3, 3, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x16x16xf32>> -> tensor<3x3x16x16xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x32x32x16xf32>
        %3 = tensor.empty() : tensor<16x32x32x16xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x34x34x16xf32>, tensor<3x3x16x16xf32>) outs(%4 : tensor<16x32x32x16xf32>) attrs =  {linalg.memoized_indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]} {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.mulf %in, %in_0 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<16x32x32x16xf32>
        %6:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2, %5 : tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) outs(%3, %3 : tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32, %out_1: f32):
          %7 = arith.addf %in, %in_0 : f32
          %8 = arith.maximumf %7, %cst : f32
          linalg.yield %7, %8 : f32, f32
        } -> (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>)
        iree_tensor_ext.dispatch.tensor.store %6#0, %arg3, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %6#1, %arg4, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_9 {
    flow.executable.export public @main_dispatch_9_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_9_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_10 {
    flow.executable.export public @main_dispatch_10_matmul_4096x32x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_10_matmul_4096x32x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [4096, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x16xf32>> -> tensor<4096x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [16, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32xf32>> -> tensor<16x32xf32>
        %2 = tensor.empty() : tensor<4096x32xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<4096x32xf32>) -> tensor<4096x32xf32>
        %4 = linalg.matmul ins(%0, %1 : tensor<4096x16xf32>, tensor<16x32xf32>) outs(%3 : tensor<4096x32xf32>) -> tensor<4096x32xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [4096, 32], strides = [1, 1] : tensor<4096x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_11 {
    flow.executable.export public @main_dispatch_11_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_11_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_12 {
    flow.executable.export public @main_dispatch_12_conv_16x16x16x32x3x3x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_12_conv_16x16x16x32x3x3x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x16x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 33, 33, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x33x33x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [3, 3, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x16x32xf32>> -> tensor<3x3x16x32xf32>
        %2 = tensor.empty() : tensor<16x16x16x32xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 * 2 + d4, d2 * 2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x33x33x16xf32>, tensor<3x3x16x32xf32>) outs(%3 : tensor<16x16x16x32xf32>) attrs =  {linalg.memoized_indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 * 2 + d4, d2 * 2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]} {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %5 = arith.mulf %in, %in_0 : f32
          %6 = arith.addf %out, %5 : f32
          linalg.yield %6 : f32
        } -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_13 {
    flow.executable.export public @main_dispatch_13_elementwise_131072_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_13_elementwise_131072_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [131072], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>> -> tensor<131072xf32>
        %1 = tensor.empty() : tensor<131072xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%0 : tensor<131072xf32>) outs(%1 : tensor<131072xf32>) {
        ^bb0(%in: f32, %out: f32):
          %3 = arith.maximumf %in, %cst : f32
          linalg.yield %3 : f32
        } -> tensor<131072xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0], sizes = [131072], strides = [1] : tensor<131072xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_14 {
    flow.executable.export public @main_dispatch_14_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_14_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 1, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_15 {
    flow.executable.export public @main_dispatch_15_conv_16x16x16x32x3x3x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_15_conv_16x16x16x32x3x3x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x32x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x32xf32>>, %arg4: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 18, 18, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x18x18x32xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [3, 3, 32, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x32x32xf32>> -> tensor<3x3x32x32xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x16x16x32xf32>
        %3 = tensor.empty() : tensor<16x16x16x32xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x18x18x32xf32>, tensor<3x3x32x32xf32>) outs(%4 : tensor<16x16x16x32xf32>) attrs =  {linalg.memoized_indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]} {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.mulf %in, %in_0 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<16x16x16x32xf32>
        %6:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2, %5 : tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>) outs(%3, %3 : tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32, %out_1: f32):
          %7 = arith.addf %in, %in_0 : f32
          %8 = arith.maximumf %7, %cst : f32
          linalg.yield %7, %8 : f32, f32
        } -> (tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>)
        iree_tensor_ext.dispatch.tensor.store %6#0, %arg3, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x32xf32>>
        iree_tensor_ext.dispatch.tensor.store %6#1, %arg4, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_16 {
    flow.executable.export public @main_dispatch_16_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_16_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x8x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x8x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_17 {
    flow.executable.export public @main_dispatch_17_matmul_1024x64x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_17_matmul_1024x64x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [1024, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x32xf32>> -> tensor<1024x32xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>> -> tensor<32x64xf32>
        %2 = tensor.empty() : tensor<1024x64xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<1024x64xf32>) -> tensor<1024x64xf32>
        %4 = linalg.matmul ins(%0, %1 : tensor<1024x32xf32>, tensor<32x64xf32>) outs(%3 : tensor<1024x64xf32>) -> tensor<1024x64xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_18 {
    flow.executable.export public @main_dispatch_18_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_18_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_19 {
    flow.executable.export public @main_dispatch_19_conv_16x8x8x64x3x3x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_19_conv_16x8x8x64x3x3x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x32x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x8x64xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 17, 17, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x17x17x32xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [3, 3, 32, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x32x64xf32>> -> tensor<3x3x32x64xf32>
        %2 = tensor.empty() : tensor<16x8x8x64xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 * 2 + d4, d2 * 2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x17x17x32xf32>, tensor<3x3x32x64xf32>) outs(%3 : tensor<16x8x8x64xf32>) attrs =  {linalg.memoized_indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 * 2 + d4, d2 * 2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]} {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %5 = arith.mulf %in, %in_0 : f32
          %6 = arith.addf %out, %5 : f32
          linalg.yield %6 : f32
        } -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x8x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_20 {
    flow.executable.export public @main_dispatch_20_elementwise_65536_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_20_elementwise_65536_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<65536xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<65536xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [65536], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<65536xf32>> -> tensor<65536xf32>
        %1 = tensor.empty() : tensor<65536xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%0 : tensor<65536xf32>) outs(%1 : tensor<65536xf32>) {
        ^bb0(%in: f32, %out: f32):
          %3 = arith.maximumf %in, %cst : f32
          linalg.yield %3 : f32
        } -> tensor<65536xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0], sizes = [65536], strides = [1] : tensor<65536xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<65536xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_21 {
    flow.executable.export public @main_dispatch_21_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_21_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 1, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_22 {
    flow.executable.export public @main_dispatch_22_conv_16x8x8x64x3x3x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_22_conv_16x8x8x64x3x3x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x64x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x8x64xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 10, 10, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x10x10x64xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [3, 3, 64, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x64x64xf32>> -> tensor<3x3x64x64xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>> -> tensor<16x8x8x64xf32>
        %3 = tensor.empty() : tensor<16x8x8x64xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x10x10x64xf32>, tensor<3x3x64x64xf32>) outs(%4 : tensor<16x8x8x64xf32>) attrs =  {linalg.memoized_indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]} {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.mulf %in, %in_0 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<16x8x8x64xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2, %5 : tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>) outs(%3 : tensor<16x8x8x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.addf %in, %in_0 : f32
          linalg.yield %7 : f32
        } -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg3, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x8x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_23 {
    flow.executable.export public @main_dispatch_23_reduction_16x64x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_23_reduction_16x64x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 6.400000e+01 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [16, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x64xf32>> -> tensor<16x64x64xf32>
        %1 = tensor.empty() : tensor<16x64xf32>
        %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<16x64xf32>) -> tensor<16x64xf32>
        %3 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%0 : tensor<16x64x64xf32>) outs(%2 : tensor<16x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          %5 = arith.maximumf %in, %cst : f32
          %6 = arith.addf %out, %5 : f32
          linalg.yield %6 : f32
        } -> tensor<16x64xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3 : tensor<16x64xf32>) outs(%1 : tensor<16x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          %5 = arith.divf %in, %cst_0 : f32
          linalg.yield %5 : f32
        } -> tensor<16x64xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg1, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : tensor<16x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_24 {
    flow.executable.export public @main_dispatch_24_matmul_16x10x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_24_matmul_16x10x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>> -> tensor<16x64xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
        %2 = tensor.empty() : tensor<16x10xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16x10xf32>) -> tensor<16x10xf32>
        %4 = linalg.matmul ins(%0, %1 : tensor<16x64xf32>, tensor<64x10xf32>) outs(%3 : tensor<16x10xf32>) -> tensor<16x10xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : tensor<16x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_25 {
    flow.executable.export public @main_dispatch_25_reduction_16x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_25_reduction_16x10_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>) {
        %cst = arith.constant 0xFF800000 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
        %1 = tensor.empty() : tensor<16x10xf32>
        %2 = tensor.empty() : tensor<16xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%0 : tensor<16x10xf32>) outs(%3 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %6 = arith.maximumf %out, %in : f32
          linalg.yield %6 : f32
        } -> tensor<16xf32>
        %5:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%0, %4 : tensor<16x10xf32>, tensor<16xf32>) outs(%1, %1 : tensor<16x10xf32>, tensor<16x10xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32, %out_1: f32):
          %6 = arith.subf %in, %in_0 : f32
          %7 = math.exp %6 : f32
          linalg.yield %6, %7 : f32, f32
        } -> (tensor<16x10xf32>, tensor<16x10xf32>)
        iree_tensor_ext.dispatch.tensor.store %5#0, %arg1, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : tensor<16x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
        iree_tensor_ext.dispatch.tensor.store %5#1, %arg2, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : tensor<16x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_26 {
    flow.executable.export public @main_dispatch_26_reduction_16x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_26_reduction_16x10_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
        %1 = tensor.empty() : tensor<16xf32>
        %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<16xf32>) -> tensor<16xf32>
        %3 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%0 : tensor<16x10xf32>) outs(%2 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %4 = arith.addf %out, %in : f32
          linalg.yield %4 : f32
        } -> tensor<16xf32>
        iree_tensor_ext.dispatch.tensor.store %3, %arg1, offsets = [0], sizes = [16], strides = [1] : tensor<16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_27 {
    flow.executable.export public @main_dispatch_27_elementwise_16x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_27_elementwise_16x10_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %2 = tensor.empty() : tensor<16x10xf32>
        %3 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%0, %1 : tensor<16x10xf32>, tensor<16xf32>) outs(%2 : tensor<16x10xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %4 = math.log %in_0 : f32
          %5 = arith.subf %in, %4 : f32
          linalg.yield %5 : f32
        } -> tensor<16x10xf32>
        iree_tensor_ext.dispatch.tensor.store %3, %arg2, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : tensor<16x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_28 {
    flow.executable.export public @main_dispatch_28_elementwise_broadcast_16x10_i32xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_28_elementwise_broadcast_16x10_i32xf32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi32>> -> tensor<16xi32>
        %1 = tensor.empty() : tensor<16x10xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%0 : tensor<16xi32>) outs(%1 : tensor<16x10xf32>) {
        ^bb0(%in: i32, %out: f32):
          %3 = linalg.index 1 : index
          %4 = arith.index_cast %3 : index to i32
          %5 = arith.cmpi eq, %in, %4 : i32
          %6 = arith.uitofp %5 : i1 to f32
          linalg.yield %6 : f32
        } -> tensor<16x10xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : tensor<16x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_29 {
    flow.executable.export public @main_dispatch_29_matvec_like_16x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_29_matvec_like_16x10_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
        %2 = tensor.empty() : tensor<16xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%0, %1 : tensor<16x10xf32>, tensor<16x10xf32>) outs(%3 : tensor<16xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %5 = arith.mulf %in, %in_0 : f32
          %6 = arith.addf %out, %5 : f32
          linalg.yield %6 : f32
        } -> tensor<16xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0], sizes = [16], strides = [1] : tensor<16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_30 {
    flow.executable.export public @main_dispatch_30_reduction_16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_30_reduction_16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %1 = tensor.empty() : tensor<f32>
        %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<f32>) -> tensor<f32>
        %3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%0 : tensor<16xf32>) outs(%2 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %4 = arith.negf %in : f32
          %5 = arith.addf %out, %4 : f32
          linalg.yield %5 : f32
        } -> tensor<f32>
        iree_tensor_ext.dispatch.tensor.store %3, %arg1, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_31 {
    flow.executable.export public @main_dispatch_31_elementwise workgroups() -> (index, index, index) {
      %c1 = arith.constant 1 : index
      flow.return %c1, %c1, %c1 : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_31_elementwise(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>) {
        %cst = arith.constant 1.600000e+01 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %1 = tensor.empty() : tensor<f32>
        %2 = linalg.generic {indexing_maps = [affine_map<() -> ()>, affine_map<() -> ()>], iterator_types = []} ins(%0 : tensor<f32>) outs(%1 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %3 = arith.divf %in, %cst : f32
          linalg.yield %3 : f32
        } -> tensor<f32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_32 {
    flow.executable.export public @main_dispatch_32_elementwise_160_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_32_elementwise_160_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<160xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<160xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0], sizes = [160], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160xf32>> -> tensor<160xf32>
        %2 = tensor.empty() : tensor<160xf32>
        %3 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%0, %1 : tensor<f32>, tensor<160xf32>) outs(%2 : tensor<160xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %4 = arith.mulf %in, %in_0 : f32
          linalg.yield %4 : f32
        } -> tensor<160xf32>
        iree_tensor_ext.dispatch.tensor.store %3, %arg2, offsets = [0], sizes = [160], strides = [1] : tensor<160xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<160xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_33 {
    flow.executable.export public @main_dispatch_33_reduction_16x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_33_reduction_16x10_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
        %3 = tensor.empty() : tensor<16x10xf32>
        %4 = tensor.empty() : tensor<16xf32>
        %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<16xf32>) -> tensor<16xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%0 : tensor<16x10xf32>) outs(%5 : tensor<16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %8 = arith.negf %in : f32
          %9 = arith.addf %out, %8 : f32
          linalg.yield %9 : f32
        } -> tensor<16xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%0, %6, %1, %2 : tensor<16x10xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16x10xf32>) outs(%3 : tensor<16x10xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %in_2: f32, %out: f32):
          %8 = arith.divf %in_0, %in_1 : f32
          %9 = arith.addf %8, %cst : f32
          %10 = arith.mulf %9, %in_2 : f32
          %11 = arith.addf %in, %10 : f32
          linalg.yield %11 : f32
        } -> tensor<16x10xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %arg3, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : tensor<16x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_34 {
    flow.executable.export public @main_dispatch_34_matmul_10x64x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_34_matmul_10x64x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>> -> tensor<16x64xf32>
        %2 = tensor.empty() : tensor<64x10xf32>
        %3 = tensor.empty() : tensor<10x64xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<10x64xf32>) -> tensor<10x64xf32>
        %5 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<16x10xf32>, tensor<16x64xf32>) outs(%4 : tensor<10x64xf32>) -> tensor<10x64xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<10x64xf32>) outs(%2 : tensor<64x10xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<64x10xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : tensor<64x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_35 {
    flow.executable.export public @main_dispatch_35_matmul_16x64x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_35_matmul_16x64x10_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
        %2 = tensor.empty() : tensor<16x64xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16x64xf32>) -> tensor<16x64xf32>
        %4 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<16x10xf32>, tensor<64x10xf32>) outs(%3 : tensor<16x64xf32>) -> tensor<16x64xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : tensor<16x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_36 {
    flow.executable.export public @main_dispatch_36_elementwise_16x64x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_36_elementwise_16x64x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64x64xf32>>) {
        %cst = arith.constant 6.400000e+01 : f32
        %cst_0 = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0], sizes = [16, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x64xf32>> -> tensor<16x64x64xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>> -> tensor<16x64xf32>
        %2 = tensor.empty() : tensor<16x64x64xf32>
        %3 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%0, %1 : tensor<16x64x64xf32>, tensor<16x64xf32>) outs(%2 : tensor<16x64x64xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %4 = arith.divf %in_1, %cst : f32
          %5 = arith.cmpf ogt, %in, %cst_0 : f32
          %6 = arith.select %5, %4, %cst_0 : f32
          linalg.yield %6 : f32
        } -> tensor<16x64x64xf32>
        iree_tensor_ext.dispatch.tensor.store %3, %arg2, offsets = [0, 0, 0], sizes = [16, 64, 64], strides = [1, 1, 1] : tensor<16x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_37 {
    flow.executable.export public @main_dispatch_37_transpose_16x8x8x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_37_transpose_16x8x8x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<64x10x10x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>> -> tensor<16x8x8x64xf32>
        %1 = tensor.empty() : tensor<64x8x8x16xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d3, d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%0 : tensor<16x8x8x64xf32>) outs(%1 : tensor<64x8x8x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<64x8x8x16xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0, 1, 1, 0], sizes = [64, 8, 8, 16], strides = [1, 1, 1, 1] : tensor<64x8x8x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<64x10x10x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_38 {
    flow.executable.export public @main_dispatch_38_conv_64x3x3x64x16x8x8_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_38_conv_64x3x3x64x16x8x8_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10x10x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x3x64x64xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [64, 10, 10, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10x10x16xf32>> -> tensor<64x10x10x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>> -> tensor<16x8x8x64xf32>
        %2 = tensor.empty() : tensor<3x3x64x64xf32>
        %3 = tensor.empty() : tensor<64x3x3x64xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<64x3x3x64xf32>) -> tensor<64x3x3x64xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d5, d2 + d6, d4)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<64x10x10x16xf32>, tensor<16x8x8x64xf32>) outs(%4 : tensor<64x3x3x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.mulf %in, %in_0 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<64x3x3x64xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d2, d0, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%5 : tensor<64x3x3x64xf32>) outs(%2 : tensor<3x3x64x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<3x3x64x64xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0, 0, 0], sizes = [3, 3, 64, 64], strides = [1, 1, 1, 1] : tensor<3x3x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x3x64x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_39 {
    flow.executable.export public @main_dispatch_39_elementwise_broadcast_36864_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_39_elementwise_broadcast_36864_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x64x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<36864xf32>>) {
        %c3 = arith.constant 3 : index
        %c64 = arith.constant 64 : index
        %c2 = arith.constant 2 : index
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [3, 3, 64, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x64x64xf32>> -> tensor<3x3x64x64xf32>
        %1 = tensor.empty() : tensor<36864xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%1 : tensor<36864xf32>) {
        ^bb0(%out: f32):
          %3 = linalg.index 0 : index
          %4 = arith.remsi %3, %c64 : index
          %5 = arith.divsi %3, %c64 : index
          %6 = arith.remsi %5, %c64 : index
          %7 = arith.divsi %5, %c64 : index
          %8 = arith.remsi %7, %c3 : index
          %9 = arith.divsi %7, %c3 : index
          %10 = arith.subi %c2, %9 : index
          %11 = arith.subi %c2, %8 : index
          %extracted = tensor.extract %0[%10, %11, %4, %6] : tensor<3x3x64x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<36864xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0], sizes = [36864], strides = [1] : tensor<36864xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<36864xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_41 {
    flow.executable.export public @main_dispatch_41_conv_16x8x8x64x3x3x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_41_conv_16x8x8x64x3x3x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x64x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x8x64xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 10, 10, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x10x10x64xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [3, 3, 64, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x64x64xf32>> -> tensor<3x3x64x64xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>> -> tensor<16x8x8x64xf32>
        %3 = tensor.empty() : tensor<16x8x8x64xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x10x10x64xf32>, tensor<3x3x64x64xf32>) outs(%4 : tensor<16x8x8x64xf32>) attrs =  {linalg.memoized_indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]} {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.mulf %in, %in_0 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<16x8x8x64xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2, %5 : tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>) outs(%3 : tensor<16x8x8x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.cmpf ogt, %in, %cst : f32
          %8 = arith.select %7, %in_0, %cst : f32
          linalg.yield %8 : f32
        } -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg3, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x8x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_42 {
    flow.executable.export public @main_dispatch_42_transpose_16x16x16x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_42_transpose_16x16x16x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<32x17x17x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x16x16x32xf32>
        %1 = tensor.empty() : tensor<32x16x16x16xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d3, d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%0 : tensor<16x16x16x32xf32>) outs(%1 : tensor<32x16x16x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<32x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0, 0, 0, 0], sizes = [32, 16, 16, 16], strides = [1, 1, 1, 1] : tensor<32x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<32x17x17x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_43 {
    flow.executable.export public @main_dispatch_43_conv_32x3x3x64x16x8x8_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_43_conv_32x3x3x64x16x8x8_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x17x17x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x3x32x64xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [32, 17, 17, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x17x17x16xf32>> -> tensor<32x17x17x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>> -> tensor<16x8x8x64xf32>
        %2 = tensor.empty() : tensor<3x3x32x64xf32>
        %3 = tensor.empty() : tensor<32x3x3x64xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<32x3x3x64xf32>) -> tensor<32x3x3x64xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d5 * 2, d2 + d6 * 2, d4)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<32x17x17x16xf32>, tensor<16x8x8x64xf32>) outs(%4 : tensor<32x3x3x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.mulf %in, %in_0 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<32x3x3x64xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d2, d0, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%5 : tensor<32x3x3x64xf32>) outs(%2 : tensor<3x3x32x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<3x3x32x64xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0, 0, 0], sizes = [3, 3, 32, 64], strides = [1, 1, 1, 1] : tensor<3x3x32x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x3x32x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_44 {
    flow.executable.export public @main_dispatch_44_elementwise_broadcast_18432_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_44_elementwise_broadcast_18432_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x32x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<18432xf32>>) {
        %c3 = arith.constant 3 : index
        %c64 = arith.constant 64 : index
        %c32 = arith.constant 32 : index
        %c2 = arith.constant 2 : index
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [3, 3, 32, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x32x64xf32>> -> tensor<3x3x32x64xf32>
        %1 = tensor.empty() : tensor<18432xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%1 : tensor<18432xf32>) {
        ^bb0(%out: f32):
          %3 = linalg.index 0 : index
          %4 = arith.remsi %3, %c32 : index
          %5 = arith.divsi %3, %c32 : index
          %6 = arith.remsi %5, %c64 : index
          %7 = arith.divsi %5, %c64 : index
          %8 = arith.remsi %7, %c3 : index
          %9 = arith.divsi %7, %c3 : index
          %10 = arith.subi %c2, %9 : index
          %11 = arith.subi %c2, %8 : index
          %extracted = tensor.extract %0[%10, %11, %4, %6] : tensor<3x3x32x64xf32>
          linalg.yield %extracted : f32
        } -> tensor<18432xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0], sizes = [18432], strides = [1] : tensor<18432xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<18432xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_45 {
    flow.executable.export public @main_dispatch_45_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_45_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x64xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 2, 0], sizes = [16, 8, 8, 64], strides = [1, 2, 2, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_46 {
    flow.executable.export public @main_dispatch_46_matmul_1024x32x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_46_matmul_1024x32x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>> -> tensor<32x64xf32>
        %2 = tensor.empty() : tensor<1024x32xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<1024x32xf32>) -> tensor<1024x32xf32>
        %4 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<1024x64xf32>, tensor<32x64xf32>) outs(%3 : tensor<1024x32xf32>) -> tensor<1024x32xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [1024, 32], strides = [1, 1] : tensor<1024x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_47 {
    flow.executable.export public @main_dispatch_47_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_47_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x32xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_48 {
    flow.executable.export public @main_dispatch_48_conv_16x16x16x32x3x3x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_48_conv_16x16x16x32x3x3x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x64x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg4: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 18, 18, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x64xf32>> -> tensor<16x18x18x64xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [3, 3, 64, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x64x32xf32>> -> tensor<3x3x64x32xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x16x16x32xf32>
        %3 = iree_tensor_ext.dispatch.tensor.load %arg3, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x16x16x32xf32>
        %4 = tensor.empty() : tensor<16x16x16x32xf32>
        %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x18x18x64xf32>, tensor<3x3x64x32xf32>) outs(%5 : tensor<16x16x16x32xf32>) attrs =  {linalg.memoized_indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]} {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %8 = arith.mulf %in, %in_0 : f32
          %9 = arith.addf %out, %8 : f32
          linalg.yield %9 : f32
        } -> tensor<16x16x16x32xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2, %6, %3 : tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>) outs(%4 : tensor<16x16x16x32xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
          %8 = arith.addf %in_0, %in_1 : f32
          %9 = arith.cmpf ogt, %in, %cst : f32
          %10 = arith.select %9, %8, %cst : f32
          linalg.yield %10 : f32
        } -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %arg4, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_49 {
    flow.executable.export public @main_dispatch_49_transpose_1024x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_49_transpose_1024x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x1024xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
        %1 = tensor.empty() : tensor<64x1024xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%0 : tensor<1024x64xf32>) outs(%1 : tensor<64x1024xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<64x1024xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0, 0], sizes = [64, 1024], strides = [1, 1] : tensor<64x1024xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x1024xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_50 {
    flow.executable.export public @main_dispatch_50_matmul_64x32x1024_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_50_matmul_64x32x1024_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x1024xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [64, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x1024xf32>> -> tensor<64x1024xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [1024, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x32xf32>> -> tensor<1024x32xf32>
        %2 = tensor.empty() : tensor<32x64xf32>
        %3 = tensor.empty() : tensor<64x32xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<64x32xf32>) -> tensor<64x32xf32>
        %5 = linalg.matmul ins(%0, %1 : tensor<64x1024xf32>, tensor<1024x32xf32>) outs(%4 : tensor<64x32xf32>) -> tensor<64x32xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<64x32xf32>) outs(%2 : tensor<32x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<32x64xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : tensor<32x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_51 {
    flow.executable.export public @main_dispatch_51_transpose_16x16x16x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_51_transpose_16x16x16x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<32x18x18x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x16x16x32xf32>
        %1 = tensor.empty() : tensor<32x16x16x16xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d3, d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%0 : tensor<16x16x16x32xf32>) outs(%1 : tensor<32x16x16x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<32x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0, 1, 1, 0], sizes = [32, 16, 16, 16], strides = [1, 1, 1, 1] : tensor<32x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<32x18x18x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_52 {
    flow.executable.export public @main_dispatch_52_conv_32x3x3x32x16x16x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_52_conv_32x3x3x32x16x16x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x18x18x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x3x32x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [32, 18, 18, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x18x18x16xf32>> -> tensor<32x18x18x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x16x16x32xf32>
        %2 = tensor.empty() : tensor<3x3x32x32xf32>
        %3 = tensor.empty() : tensor<32x3x3x32xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<32x3x3x32xf32>) -> tensor<32x3x3x32xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d5, d2 + d6, d4)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<32x18x18x16xf32>, tensor<16x16x16x32xf32>) outs(%4 : tensor<32x3x3x32xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.mulf %in, %in_0 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<32x3x3x32xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d2, d0, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%5 : tensor<32x3x3x32xf32>) outs(%2 : tensor<3x3x32x32xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<3x3x32x32xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0, 0, 0], sizes = [3, 3, 32, 32], strides = [1, 1, 1, 1] : tensor<3x3x32x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x3x32x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_53 {
    flow.executable.export public @main_dispatch_53_elementwise_broadcast_9216_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_53_elementwise_broadcast_9216_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x32x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<9216xf32>>) {
        %c3 = arith.constant 3 : index
        %c32 = arith.constant 32 : index
        %c2 = arith.constant 2 : index
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [3, 3, 32, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x32x32xf32>> -> tensor<3x3x32x32xf32>
        %1 = tensor.empty() : tensor<9216xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%1 : tensor<9216xf32>) {
        ^bb0(%out: f32):
          %3 = linalg.index 0 : index
          %4 = arith.remsi %3, %c32 : index
          %5 = arith.divsi %3, %c32 : index
          %6 = arith.remsi %5, %c32 : index
          %7 = arith.divsi %5, %c32 : index
          %8 = arith.remsi %7, %c3 : index
          %9 = arith.divsi %7, %c3 : index
          %10 = arith.subi %c2, %9 : index
          %11 = arith.subi %c2, %8 : index
          %extracted = tensor.extract %0[%10, %11, %4, %6] : tensor<3x3x32x32xf32>
          linalg.yield %extracted : f32
        } -> tensor<9216xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0], sizes = [9216], strides = [1] : tensor<9216xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<9216xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_55 {
    flow.executable.export public @main_dispatch_55_conv_16x16x16x32x3x3x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_55_conv_16x16x16x32x3x3x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x32x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 18, 18, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x18x18x32xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [3, 3, 32, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x32x32xf32>> -> tensor<3x3x32x32xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x16x16x32xf32>
        %3 = tensor.empty() : tensor<16x16x16x32xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x18x18x32xf32>, tensor<3x3x32x32xf32>) outs(%4 : tensor<16x16x16x32xf32>) attrs =  {linalg.memoized_indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]} {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.mulf %in, %in_0 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<16x16x16x32xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2, %5 : tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>) outs(%3 : tensor<16x16x16x32xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.cmpf ogt, %in, %cst : f32
          %8 = arith.select %7, %in_0, %cst : f32
          linalg.yield %8 : f32
        } -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg3, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_56 {
    flow.executable.export public @main_dispatch_56_transpose_16x32x32x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_56_transpose_16x32x32x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x32x32x16xf32>
        %1 = tensor.empty() : tensor<16x32x32x16xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d3, d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%0 : tensor<16x32x32x16xf32>) outs(%1 : tensor<16x32x32x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_57 {
    flow.executable.export public @main_dispatch_57_conv_16x3x3x32x16x16x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_57_conv_16x3x3x32x16x16x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x3x16x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 33, 33, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x33x33x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x16x16x32xf32>
        %2 = tensor.empty() : tensor<3x3x16x32xf32>
        %3 = tensor.empty() : tensor<16x3x3x32xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<16x3x3x32xf32>) -> tensor<16x3x3x32xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d5 * 2, d2 + d6 * 2, d4)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x33x33x16xf32>, tensor<16x16x16x32xf32>) outs(%4 : tensor<16x3x3x32xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.mulf %in, %in_0 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<16x3x3x32xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d2, d0, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%5 : tensor<16x3x3x32xf32>) outs(%2 : tensor<3x3x16x32xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<3x3x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0, 0, 0], sizes = [3, 3, 16, 32], strides = [1, 1, 1, 1] : tensor<3x3x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x3x16x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_58 {
    flow.executable.export public @main_dispatch_58_elementwise_broadcast_4608_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_58_elementwise_broadcast_4608_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x16x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4608xf32>>) {
        %c3 = arith.constant 3 : index
        %c32 = arith.constant 32 : index
        %c16 = arith.constant 16 : index
        %c2 = arith.constant 2 : index
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [3, 3, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x16x32xf32>> -> tensor<3x3x16x32xf32>
        %1 = tensor.empty() : tensor<4608xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%1 : tensor<4608xf32>) {
        ^bb0(%out: f32):
          %3 = linalg.index 0 : index
          %4 = arith.remsi %3, %c16 : index
          %5 = arith.divsi %3, %c16 : index
          %6 = arith.remsi %5, %c32 : index
          %7 = arith.divsi %5, %c32 : index
          %8 = arith.remsi %7, %c3 : index
          %9 = arith.divsi %7, %c3 : index
          %10 = arith.subi %c2, %9 : index
          %11 = arith.subi %c2, %8 : index
          %extracted = tensor.extract %0[%10, %11, %4, %6] : tensor<3x3x16x32xf32>
          linalg.yield %extracted : f32
        } -> tensor<4608xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0], sizes = [4608], strides = [1] : tensor<4608xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4608xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_59 {
    flow.executable.export public @main_dispatch_59_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_59_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 2, 0], sizes = [16, 16, 16, 32], strides = [1, 2, 2, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_60 {
    flow.executable.export public @main_dispatch_60_matmul_4096x16x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_60_matmul_4096x16x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [4096, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>> -> tensor<4096x32xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [16, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32xf32>> -> tensor<16x32xf32>
        %2 = tensor.empty() : tensor<4096x16xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<4096x16xf32>) -> tensor<4096x16xf32>
        %4 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<4096x32xf32>, tensor<16x32xf32>) outs(%3 : tensor<4096x16xf32>) -> tensor<4096x16xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [4096, 16], strides = [1, 1] : tensor<4096x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_61 {
    flow.executable.export public @main_dispatch_61_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_61_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x16xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_62 {
    flow.executable.export public @main_dispatch_62_conv_16x32x32x16x3x3x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_62_conv_16x32x32x16x3x3x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x32x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg4: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x32xf32>> -> tensor<16x34x34x32xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [3, 3, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x32x16xf32>> -> tensor<3x3x32x16xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x32x32x16xf32>
        %3 = iree_tensor_ext.dispatch.tensor.load %arg3, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x32x32x16xf32>
        %4 = tensor.empty() : tensor<16x32x32x16xf32>
        %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x34x34x32xf32>, tensor<3x3x32x16xf32>) outs(%5 : tensor<16x32x32x16xf32>) attrs =  {linalg.memoized_indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]} {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %8 = arith.mulf %in, %in_0 : f32
          %9 = arith.addf %out, %8 : f32
          linalg.yield %9 : f32
        } -> tensor<16x32x32x16xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2, %6, %3 : tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) outs(%4 : tensor<16x32x32x16xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
          %8 = arith.addf %in_0, %in_1 : f32
          %9 = arith.cmpf ogt, %in, %cst : f32
          %10 = arith.select %9, %8, %cst : f32
          linalg.yield %10 : f32
        } -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %arg4, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_63 {
    flow.executable.export public @main_dispatch_63_transpose_4096x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_63_transpose_4096x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4096xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [4096, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>> -> tensor<4096x32xf32>
        %1 = tensor.empty() : tensor<32x4096xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%0 : tensor<4096x32xf32>) outs(%1 : tensor<32x4096xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<32x4096xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0, 0], sizes = [32, 4096], strides = [1, 1] : tensor<32x4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4096xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_64 {
    flow.executable.export public @main_dispatch_64_matmul_32x16x4096_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_64_matmul_32x16x4096_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x4096xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [32, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x4096xf32>> -> tensor<32x4096xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [4096, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x16xf32>> -> tensor<4096x16xf32>
        %2 = tensor.empty() : tensor<16x32xf32>
        %3 = tensor.empty() : tensor<32x16xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<32x16xf32>) -> tensor<32x16xf32>
        %5 = linalg.matmul ins(%0, %1 : tensor<32x4096xf32>, tensor<4096x16xf32>) outs(%4 : tensor<32x16xf32>) -> tensor<32x16xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<32x16xf32>) outs(%2 : tensor<16x32xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0], sizes = [16, 32], strides = [1, 1] : tensor<16x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_65 {
    flow.executable.export public @main_dispatch_65_transpose_16x32x32x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_65_transpose_16x32x32x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x32x32x16xf32>
        %1 = tensor.empty() : tensor<16x32x32x16xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d3, d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%0 : tensor<16x32x32x16xf32>) outs(%1 : tensor<16x32x32x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0, 1, 1, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_66 {
    flow.executable.export public @main_dispatch_66_conv_16x3x3x16x16x32x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_66_conv_16x3x3x16x16x32x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x3x16x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x34x34x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x32x32x16xf32>
        %2 = tensor.empty() : tensor<3x3x16x16xf32>
        %3 = tensor.empty() : tensor<16x3x3x16xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<16x3x3x16xf32>) -> tensor<16x3x3x16xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d5, d2 + d6, d4)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x34x34x16xf32>, tensor<16x32x32x16xf32>) outs(%4 : tensor<16x3x3x16xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.mulf %in, %in_0 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<16x3x3x16xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d2, d0, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%5 : tensor<16x3x3x16xf32>) outs(%2 : tensor<3x3x16x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<3x3x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0, 0, 0], sizes = [3, 3, 16, 16], strides = [1, 1, 1, 1] : tensor<3x3x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x3x16x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_67 {
    flow.executable.export public @main_dispatch_67_elementwise_broadcast_2304_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_67_elementwise_broadcast_2304_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x16x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2304xf32>>) {
        %c3 = arith.constant 3 : index
        %c16 = arith.constant 16 : index
        %c2 = arith.constant 2 : index
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [3, 3, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x16x16xf32>> -> tensor<3x3x16x16xf32>
        %1 = tensor.empty() : tensor<2304xf32>
        %2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%1 : tensor<2304xf32>) {
        ^bb0(%out: f32):
          %3 = linalg.index 0 : index
          %4 = arith.remsi %3, %c16 : index
          %5 = arith.divsi %3, %c16 : index
          %6 = arith.remsi %5, %c16 : index
          %7 = arith.divsi %5, %c16 : index
          %8 = arith.remsi %7, %c3 : index
          %9 = arith.divsi %7, %c3 : index
          %10 = arith.subi %c2, %9 : index
          %11 = arith.subi %c2, %8 : index
          %extracted = tensor.extract %0[%10, %11, %4, %6] : tensor<3x3x16x16xf32>
          linalg.yield %extracted : f32
        } -> tensor<2304xf32>
        iree_tensor_ext.dispatch.tensor.store %2, %arg1, offsets = [0], sizes = [2304], strides = [1] : tensor<2304xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2304xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_69 {
    flow.executable.export public @main_dispatch_69_conv_16x32x32x16x3x3x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_69_conv_16x32x32x16x3x3x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x16x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x34x34x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [3, 3, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x16x16xf32>> -> tensor<3x3x16x16xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x32x32x16xf32>
        %3 = tensor.empty() : tensor<16x32x32x16xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x34x34x16xf32>, tensor<3x3x16x16xf32>) outs(%4 : tensor<16x32x32x16xf32>) attrs =  {linalg.memoized_indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]} {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.mulf %in, %in_0 : f32
          %8 = arith.addf %out, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<16x32x32x16xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2, %5 : tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) outs(%3 : tensor<16x32x32x16xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.cmpf ogt, %in, %cst : f32
          %8 = arith.select %7, %in_0, %cst : f32
          linalg.yield %8 : f32
        } -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg3, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_74 {
    flow.executable.export public @main_dispatch_74_conv_16x32x32x16x3x3x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_74_conv_16x32x32x16x3x3x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x16x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg4: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x32x16x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x34x34x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [3, 3, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x3x16x16xf32>> -> tensor<3x3x16x16xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x32x32x16xf32>
        %3 = iree_tensor_ext.dispatch.tensor.load %arg3, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x32x32x16xf32>
        %4 = tensor.empty() : tensor<32x32x16x16xf32>
        %5 = tensor.empty() : tensor<16x32x32x16xf32>
        %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<16x34x34x16xf32>, tensor<3x3x16x16xf32>) outs(%6 : tensor<16x32x32x16xf32>) attrs =  {linalg.memoized_indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]} {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %9 = arith.mulf %in, %in_0 : f32
          %10 = arith.addf %out, %9 : f32
          linalg.yield %10 : f32
        } -> tensor<16x32x32x16xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d2, d0, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2, %3, %7 : tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) outs(%4 : tensor<32x32x16x16xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
          %9 = arith.addf %in_0, %in_1 : f32
          %10 = arith.cmpf ogt, %in, %cst : f32
          %11 = arith.select %10, %9, %cst : f32
          linalg.yield %11 : f32
        } -> tensor<32x32x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %8, %arg4, offsets = [0, 0, 0, 0], sizes = [32, 32, 16, 16], strides = [1, 1, 1, 1] : tensor<32x32x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x32x16x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_75 {
    flow.executable.export public @main_dispatch_75_transpose_16x32x32x3_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_75_transpose_16x32x32x3_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x3xi8>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<3x34x34x16xf32>>) {
        %cst = arith.constant 0.00784313772 : f32
        %cst_0 = arith.constant 1.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x3xi8>> -> tensor<16x32x32x3xi8>
        %1 = tensor.empty() : tensor<3x32x32x16xf32>
        %2 = tensor.empty() : tensor<16x32x32x3xf32>
        %3 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%0 : tensor<16x32x32x3xi8>) outs(%2 : tensor<16x32x32x3xf32>) {
        ^bb0(%in: i8, %out: f32):
          %5 = arith.uitofp %in : i8 to f32
          %6 = arith.mulf %5, %cst : f32
          %7 = arith.subf %6, %cst_0 : f32
          linalg.yield %7 : f32
        } -> tensor<16x32x32x3xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d3, d1, d2, d0)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%3 : tensor<16x32x32x3xf32>) outs(%1 : tensor<3x32x32x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<3x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg1, offsets = [0, 1, 1, 0], sizes = [3, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<3x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<3x34x34x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_76 {
    flow.executable.export public @main_dispatch_76_conv_3x3x3x16x32x32x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_76_conv_3x3x3x16x32x32x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x16x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x3x3x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [3, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x34x34x16xf32>> -> tensor<3x34x34x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [32, 32, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x32x16x16xf32>> -> tensor<32x32x16x16xf32>
        %2 = tensor.empty() : tensor<3x3x3x16xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<3x3x3x16xf32>) -> tensor<3x3x3x16xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%0, %1 : tensor<3x34x34x16xf32>, tensor<32x32x16x16xf32>) outs(%3 : tensor<3x3x3x16xf32>) attrs =  {linalg.memoized_indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>, affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>]} {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %6 = arith.mulf %in, %in_0 : f32
          %7 = arith.addf %out, %6 : f32
          linalg.yield %7 : f32
        } -> tensor<3x3x3x16xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d1, d2, d0, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%4 : tensor<3x3x3x16xf32>) outs(%2 : tensor<3x3x3x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<3x3x3x16xf32>
        iree_tensor_ext.dispatch.tensor.store %5, %arg2, offsets = [0, 0, 0, 0], sizes = [3, 3, 3, 16], strides = [1, 1, 1, 1] : tensor<3x3x3x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x3x3x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_77 {
    flow.executable.export public @main_dispatch_77_elementwise_77360_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_77_elementwise_77360_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg4: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg5: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg6: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg7: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg8: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg9: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg10: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg11: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg12: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<77360xf32>>, %arg13: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<77360xf32>>) {
        %cst = arith.constant 0.899999976 : f32
        %cst_0 = arith.constant 0.00999999977 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [77360], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>> -> tensor<77360xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0], sizes = [77360], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>> -> tensor<77360xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0], sizes = [77360], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>> -> tensor<77360xf32>
        %3 = iree_tensor_ext.dispatch.tensor.load %arg3, offsets = [0], sizes = [77360], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>> -> tensor<77360xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %arg4, offsets = [0], sizes = [77360], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>> -> tensor<77360xf32>
        %5 = iree_tensor_ext.dispatch.tensor.load %arg5, offsets = [0], sizes = [77360], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>> -> tensor<77360xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %arg6, offsets = [0], sizes = [77360], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>> -> tensor<77360xf32>
        %7 = iree_tensor_ext.dispatch.tensor.load %arg7, offsets = [0], sizes = [77360], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>> -> tensor<77360xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %arg8, offsets = [0], sizes = [77360], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>> -> tensor<77360xf32>
        %9 = iree_tensor_ext.dispatch.tensor.load %arg9, offsets = [0], sizes = [77360], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>> -> tensor<77360xf32>
        %10 = iree_tensor_ext.dispatch.tensor.load %arg10, offsets = [0], sizes = [77360], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>> -> tensor<77360xf32>
        %11 = iree_tensor_ext.dispatch.tensor.load %arg11, offsets = [0], sizes = [77360], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>> -> tensor<77360xf32>
        %12 = tensor.empty() : tensor<77360xf32>
        %13:2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11 : tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>) outs(%12, %12 : tensor<77360xf32>, tensor<77360xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %in_3: f32, %in_4: f32, %in_5: f32, %in_6: f32, %in_7: f32, %in_8: f32, %in_9: f32, %in_10: f32, %in_11: f32, %out: f32, %out_12: f32):
          %14 = arith.addf %in_2, %in_3 : f32
          %15 = arith.addf %14, %in_4 : f32
          %16 = arith.addf %15, %in_5 : f32
          %17 = arith.addf %16, %in_6 : f32
          %18 = arith.addf %17, %in_7 : f32
          %19 = arith.addf %18, %in_8 : f32
          %20 = arith.addf %19, %in_9 : f32
          %21 = arith.addf %20, %in_10 : f32
          %22 = arith.addf %21, %in_11 : f32
          %23 = arith.mulf %in_1, %cst : f32
          %24 = arith.addf %23, %22 : f32
          %25 = arith.mulf %24, %cst_0 : f32
          %26 = arith.subf %in, %25 : f32
          linalg.yield %24, %26 : f32, f32
        } -> (tensor<77360xf32>, tensor<77360xf32>)
        iree_tensor_ext.dispatch.tensor.store %13#0, %arg12, offsets = [0], sizes = [77360], strides = [1] : tensor<77360xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<77360xf32>>
        iree_tensor_ext.dispatch.tensor.store %13#1, %arg13, offsets = [0], sizes = [77360], strides = [1] : tensor<77360xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<77360xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view, %arg2: !hal.buffer_view, %arg3: !hal.buffer_view) -> (!hal.buffer_view, !hal.buffer_view, !hal.buffer_view) attributes {iree.abi.stub, iree.reflection = {iree.abi.declaration = "sync func @main(%input0: tensor<77360xf32>, %input1: tensor<77360xf32>, %input2: tensor<16x32x32x3xi8> {iree.abi.encoding = tensor<16x32x32x3xui8>}, %input3: tensor<16xi32>) -> (%output0: tensor<77360xf32>, %output1: tensor<77360xf32>, %output2: tensor<f32>)"}} {
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c432 = arith.constant 432 : index
    %c2304 = arith.constant 2304 : index
    %c2736 = arith.constant 2736 : index
    %c5040 = arith.constant 5040 : index
    %c4608 = arith.constant 4608 : index
    %c9648 = arith.constant 9648 : index
    %c9216 = arith.constant 9216 : index
    %c18864 = arith.constant 18864 : index
    %c512 = arith.constant 512 : index
    %c19376 = arith.constant 19376 : index
    %c18432 = arith.constant 18432 : index
    %c37808 = arith.constant 37808 : index
    %c36864 = arith.constant 36864 : index
    %c74672 = arith.constant 74672 : index
    %c2048 = arith.constant 2048 : index
    %c76720 = arith.constant 76720 : index
    %c640 = arith.constant 640 : index
    %__hoisted_tensor_f32 = util.global.load immutable @__hoisted_tensor_f32 : tensor<f32>
    %0 = hal.tensor.import %arg0 "input0" : !hal.buffer_view -> tensor<77360xf32>
    %1 = hal.tensor.import %arg1 "input1" : !hal.buffer_view -> tensor<77360xf32>
    %2 = hal.tensor.import %arg2 "input2" : !hal.buffer_view -> tensor<16x32x32x3xui8> as tensor<16x32x32x3xi8>
    %3 = hal.tensor.import %arg3 "input3" : !hal.buffer_view -> tensor<16xi32>
    %4 = flow.tensor.slice %0[%c0 for %c432] : tensor<77360xf32> -> tensor<432xf32>
    %5 = flow.tensor.reshape %4 : tensor<432xf32> -> tensor<3x3x3x16xf32>
    %6 = flow.tensor.slice %0[%c432 for %c2304] : tensor<77360xf32> -> tensor<2304xf32>
    %7 = flow.tensor.reshape %6 : tensor<2304xf32> -> tensor<3x3x16x16xf32>
    %8 = flow.tensor.slice %0[%c2736 for %c2304] : tensor<77360xf32> -> tensor<2304xf32>
    %9 = flow.tensor.reshape %8 : tensor<2304xf32> -> tensor<3x3x16x16xf32>
    %10 = flow.tensor.slice %0[%c5040 for %c4608] : tensor<77360xf32> -> tensor<4608xf32>
    %11 = flow.tensor.reshape %10 : tensor<4608xf32> -> tensor<3x3x16x32xf32>
    %12 = flow.tensor.slice %0[%c9648 for %c9216] : tensor<77360xf32> -> tensor<9216xf32>
    %13 = flow.tensor.reshape %12 : tensor<9216xf32> -> tensor<3x3x32x32xf32>
    %14 = flow.tensor.slice %0[%c18864 for %c512] : tensor<77360xf32> -> tensor<512xf32>
    %15 = flow.tensor.slice %0[%c19376 for %c18432] : tensor<77360xf32> -> tensor<18432xf32>
    %16 = flow.tensor.reshape %15 : tensor<18432xf32> -> tensor<3x3x32x64xf32>
    %17 = flow.tensor.slice %0[%c37808 for %c36864] : tensor<77360xf32> -> tensor<36864xf32>
    %18 = flow.tensor.reshape %17 : tensor<36864xf32> -> tensor<3x3x64x64xf32>
    %19 = flow.tensor.slice %0[%c74672 for %c2048] : tensor<77360xf32> -> tensor<2048xf32>
    %20 = flow.tensor.slice %0[%c76720 for %c640] : tensor<77360xf32> -> tensor<640xf32>
    %21 = flow.tensor.reshape %20 : tensor<640xf32> -> tensor<64x10xf32>
    %22 = flow.tensor.reshape %2 : tensor<16x32x32x3xi8> -> tensor<49152xi8>
    %23 = flow.dispatch @main_dispatch_0::@main_dispatch_0_elementwise_49152_i8xf32(%22) : (tensor<49152xi8>) -> tensor<49152xf32>
    %24 = flow.tensor.reshape %23 : tensor<49152xf32> -> tensor<16x32x32x3xf32>
    %25 = flow.tensor.splat %cst : tensor<16x34x34x3xf32>
    %26 = flow.dispatch @main_dispatch_1::@main_dispatch_1_slow_memcpy(%24, %25) : (tensor<16x32x32x3xf32>, tensor<16x34x34x3xf32>) -> %25
    %27 = flow.tensor.splat %cst : tensor<16x32x32x16xf32>
    %28 = flow.dispatch @main_dispatch_2::@main_dispatch_2_conv_16x32x32x16x3x3x3_f32(%26, %5) : (tensor<16x34x34x3xf32>, tensor<3x3x3x16xf32>) -> tensor<16x32x32x16xf32>
    %29 = flow.tensor.reshape %28 : tensor<16x32x32x16xf32> -> tensor<262144xf32>
    %30 = flow.dispatch @main_dispatch_3::@main_dispatch_3_elementwise_262144_f32(%29) : (tensor<262144xf32>) -> tensor<262144xf32>
    %31 = flow.tensor.reshape %30 : tensor<262144xf32> -> tensor<16x32x32x16xf32>
    %32 = flow.tensor.splat %cst : tensor<16x34x34x16xf32>
    %33 = flow.dispatch @main_dispatch_4::@main_dispatch_4_slow_memcpy(%31, %32) : (tensor<16x32x32x16xf32>, tensor<16x34x34x16xf32>) -> %32
    %34 = flow.dispatch @main_dispatch_5::@main_dispatch_5_conv_16x32x32x16x3x3x16_f32(%33, %7) : (tensor<16x34x34x16xf32>, tensor<3x3x16x16xf32>) -> tensor<16x32x32x16xf32>
    %35 = flow.tensor.reshape %34 : tensor<16x32x32x16xf32> -> tensor<262144xf32>
    %36 = flow.dispatch @main_dispatch_3::@main_dispatch_3_elementwise_262144_f32(%35) : (tensor<262144xf32>) -> tensor<262144xf32>
    %37 = flow.tensor.reshape %36 : tensor<262144xf32> -> tensor<16x32x32x16xf32>
    %38 = flow.dispatch @main_dispatch_4::@main_dispatch_4_slow_memcpy(%37, %32) : (tensor<16x32x32x16xf32>, tensor<16x34x34x16xf32>) -> %32
    %39:2 = flow.dispatch @main_dispatch_8::@main_dispatch_8_conv_16x32x32x16x3x3x16_f32(%38, %9, %31) : (tensor<16x34x34x16xf32>, tensor<3x3x16x16xf32>, tensor<16x32x32x16xf32>) -> (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>)
    %40 = flow.dispatch @main_dispatch_9::@main_dispatch_9_slow_memcpy(%39#1) : (tensor<16x32x32x16xf32>) -> tensor<16x16x16x16xf32>
    %41 = flow.tensor.reshape %14 : tensor<512xf32> -> tensor<16x32xf32>
    %42 = flow.tensor.reshape %40 : tensor<16x16x16x16xf32> -> tensor<4096x16xf32>
    %43 = flow.dispatch @main_dispatch_10::@main_dispatch_10_matmul_4096x32x16_f32(%42, %41) : (tensor<4096x16xf32>, tensor<16x32xf32>) -> tensor<4096x32xf32>
    %44 = flow.tensor.reshape %43 : tensor<4096x32xf32> -> tensor<16x16x16x32xf32>
    %45 = flow.tensor.splat %cst : tensor<16x33x33x16xf32>
    %46 = flow.dispatch @main_dispatch_11::@main_dispatch_11_slow_memcpy(%39#1, %45) : (tensor<16x32x32x16xf32>, tensor<16x33x33x16xf32>) -> %45
    %47 = flow.tensor.splat %cst : tensor<16x16x16x32xf32>
    %48 = flow.dispatch @main_dispatch_12::@main_dispatch_12_conv_16x16x16x32x3x3x16_f32(%46, %11) : (tensor<16x33x33x16xf32>, tensor<3x3x16x32xf32>) -> tensor<16x16x16x32xf32>
    %49 = flow.tensor.reshape %48 : tensor<16x16x16x32xf32> -> tensor<131072xf32>
    %50 = flow.dispatch @main_dispatch_13::@main_dispatch_13_elementwise_131072_f32(%49) : (tensor<131072xf32>) -> tensor<131072xf32>
    %51 = flow.tensor.reshape %50 : tensor<131072xf32> -> tensor<16x16x16x32xf32>
    %52 = flow.tensor.splat %cst : tensor<16x18x18x32xf32>
    %53 = flow.dispatch @main_dispatch_14::@main_dispatch_14_slow_memcpy(%51, %52) : (tensor<16x16x16x32xf32>, tensor<16x18x18x32xf32>) -> %52
    %54:2 = flow.dispatch @main_dispatch_15::@main_dispatch_15_conv_16x16x16x32x3x3x32_f32(%53, %13, %44) : (tensor<16x18x18x32xf32>, tensor<3x3x32x32xf32>, tensor<16x16x16x32xf32>) -> (tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>)
    %55 = flow.dispatch @main_dispatch_16::@main_dispatch_16_slow_memcpy(%54#1) : (tensor<16x16x16x32xf32>) -> tensor<16x8x8x32xf32>
    %56 = flow.tensor.reshape %19 : tensor<2048xf32> -> tensor<32x64xf32>
    %57 = flow.tensor.reshape %55 : tensor<16x8x8x32xf32> -> tensor<1024x32xf32>
    %58 = flow.dispatch @main_dispatch_17::@main_dispatch_17_matmul_1024x64x32_f32(%57, %56) : (tensor<1024x32xf32>, tensor<32x64xf32>) -> tensor<1024x64xf32>
    %59 = flow.tensor.reshape %58 : tensor<1024x64xf32> -> tensor<16x8x8x64xf32>
    %60 = flow.tensor.splat %cst : tensor<16x17x17x32xf32>
    %61 = flow.dispatch @main_dispatch_18::@main_dispatch_18_slow_memcpy(%54#1, %60) : (tensor<16x16x16x32xf32>, tensor<16x17x17x32xf32>) -> %60
    %62 = flow.dispatch @main_dispatch_19::@main_dispatch_19_conv_16x8x8x64x3x3x32_f32(%61, %16) : (tensor<16x17x17x32xf32>, tensor<3x3x32x64xf32>) -> tensor<16x8x8x64xf32>
    %63 = flow.tensor.reshape %62 : tensor<16x8x8x64xf32> -> tensor<65536xf32>
    %64 = flow.dispatch @main_dispatch_20::@main_dispatch_20_elementwise_65536_f32(%63) : (tensor<65536xf32>) -> tensor<65536xf32>
    %65 = flow.tensor.reshape %64 : tensor<65536xf32> -> tensor<16x8x8x64xf32>
    %66 = flow.tensor.splat %cst : tensor<16x10x10x64xf32>
    %67 = flow.dispatch @main_dispatch_21::@main_dispatch_21_slow_memcpy(%65, %66) : (tensor<16x8x8x64xf32>, tensor<16x10x10x64xf32>) -> %66
    %68 = flow.dispatch @main_dispatch_22::@main_dispatch_22_conv_16x8x8x64x3x3x64_f32(%67, %18, %59) : (tensor<16x10x10x64xf32>, tensor<3x3x64x64xf32>, tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xf32>
    %69 = flow.tensor.reshape %68 : tensor<16x8x8x64xf32> -> tensor<16x64x64xf32>
    %70 = flow.dispatch @main_dispatch_23::@main_dispatch_23_reduction_16x64x64_f32(%69) : (tensor<16x64x64xf32>) -> tensor<16x64xf32>
    %71 = flow.dispatch @main_dispatch_24::@main_dispatch_24_matmul_16x10x64_f32(%70, %21) : (tensor<16x64xf32>, tensor<64x10xf32>) -> tensor<16x10xf32>
    %72:2 = flow.dispatch @main_dispatch_25::@main_dispatch_25_reduction_16x10_f32(%71) : (tensor<16x10xf32>) -> (tensor<16x10xf32>, tensor<16x10xf32>)
    %73 = flow.dispatch @main_dispatch_26::@main_dispatch_26_reduction_16x10_f32(%72#1) : (tensor<16x10xf32>) -> tensor<16xf32>
    %74 = flow.dispatch @main_dispatch_27::@main_dispatch_27_elementwise_16x10_f32(%72#0, %73) : (tensor<16x10xf32>, tensor<16xf32>) -> tensor<16x10xf32>
    %75 = flow.dispatch @main_dispatch_28::@main_dispatch_28_elementwise_broadcast_16x10_i32xf32(%3) : (tensor<16xi32>) -> tensor<16x10xf32>
    %76 = flow.dispatch @main_dispatch_29::@main_dispatch_29_matvec_like_16x10_f32(%74, %75) : (tensor<16x10xf32>, tensor<16x10xf32>) -> tensor<16xf32>
    %77 = flow.dispatch @main_dispatch_30::@main_dispatch_30_reduction_16_f32(%76) : (tensor<16xf32>) -> tensor<f32>
    %78 = flow.dispatch @main_dispatch_31::@main_dispatch_31_elementwise(%77) : (tensor<f32>) -> tensor<f32>
    %79 = flow.tensor.reshape %75 : tensor<16x10xf32> -> tensor<160xf32>
    %80 = flow.dispatch @main_dispatch_32::@main_dispatch_32_elementwise_160_f32(%__hoisted_tensor_f32, %79) : (tensor<f32>, tensor<160xf32>) -> tensor<160xf32>
    %81 = flow.tensor.reshape %80 : tensor<160xf32> -> tensor<16x10xf32>
    %82 = flow.dispatch @main_dispatch_33::@main_dispatch_33_reduction_16x10_f32(%81, %73, %72#1) : (tensor<16x10xf32>, tensor<16xf32>, tensor<16x10xf32>) -> tensor<16x10xf32>
    %83 = flow.dispatch @main_dispatch_34::@main_dispatch_34_matmul_10x64x16_f32(%82, %70) : (tensor<16x10xf32>, tensor<16x64xf32>) -> tensor<64x10xf32>
    %84 = flow.dispatch @main_dispatch_35::@main_dispatch_35_matmul_16x64x10_f32(%82, %21) : (tensor<16x10xf32>, tensor<64x10xf32>) -> tensor<16x64xf32>
    %85 = flow.tensor.reshape %83 : tensor<64x10xf32> -> tensor<640xf32>
    %86 = flow.tensor.splat %cst : tensor<77360xf32>
    %87 = flow.tensor.update %85, %86[%c76720] : tensor<640xf32> -> %86 as tensor<77360xf32>
    %88 = flow.dispatch @main_dispatch_36::@main_dispatch_36_elementwise_16x64x64_f32(%69, %84) : (tensor<16x64x64xf32>, tensor<16x64xf32>) -> tensor<16x64x64xf32>
    %89 = flow.tensor.reshape %88 : tensor<16x64x64xf32> -> tensor<16x8x8x64xf32>
    %90 = flow.tensor.splat %cst : tensor<64x10x10x16xf32>
    %91 = flow.dispatch @main_dispatch_37::@main_dispatch_37_transpose_16x8x8x64_f32(%65, %90) : (tensor<16x8x8x64xf32>, tensor<64x10x10x16xf32>) -> %90
    %92 = flow.dispatch @main_dispatch_38::@main_dispatch_38_conv_64x3x3x64x16x8x8_f32(%91, %89) : (tensor<64x10x10x16xf32>, tensor<16x8x8x64xf32>) -> tensor<3x3x64x64xf32>
    %93 = flow.tensor.reshape %92 : tensor<3x3x64x64xf32> -> tensor<36864xf32>
    %94 = flow.tensor.update %93, %86[%c37808] : tensor<36864xf32> -> %86 as tensor<77360xf32>
    %95 = flow.dispatch @main_dispatch_39::@main_dispatch_39_elementwise_broadcast_36864_f32(%18) : (tensor<3x3x64x64xf32>) -> tensor<36864xf32>
    %96 = flow.tensor.reshape %95 : tensor<36864xf32> -> tensor<3x3x64x64xf32>
    %97 = flow.dispatch @main_dispatch_21::@main_dispatch_21_slow_memcpy(%89, %66) : (tensor<16x8x8x64xf32>, tensor<16x10x10x64xf32>) -> %66
    %98 = flow.dispatch @main_dispatch_41::@main_dispatch_41_conv_16x8x8x64x3x3x64_f32(%97, %96, %62) : (tensor<16x10x10x64xf32>, tensor<3x3x64x64xf32>, tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xf32>
    %99 = flow.tensor.splat %cst : tensor<32x17x17x16xf32>
    %100 = flow.dispatch @main_dispatch_42::@main_dispatch_42_transpose_16x16x16x32_f32(%54#1, %99) : (tensor<16x16x16x32xf32>, tensor<32x17x17x16xf32>) -> %99
    %101 = flow.dispatch @main_dispatch_43::@main_dispatch_43_conv_32x3x3x64x16x8x8_f32(%100, %98) : (tensor<32x17x17x16xf32>, tensor<16x8x8x64xf32>) -> tensor<3x3x32x64xf32>
    %102 = flow.tensor.reshape %101 : tensor<3x3x32x64xf32> -> tensor<18432xf32>
    %103 = flow.tensor.update %102, %86[%c19376] : tensor<18432xf32> -> %86 as tensor<77360xf32>
    %104 = flow.dispatch @main_dispatch_44::@main_dispatch_44_elementwise_broadcast_18432_f32(%16) : (tensor<3x3x32x64xf32>) -> tensor<18432xf32>
    %105 = flow.tensor.reshape %104 : tensor<18432xf32> -> tensor<3x3x64x32xf32>
    %106 = flow.tensor.splat %cst : tensor<16x18x18x64xf32>
    %107 = flow.dispatch @main_dispatch_45::@main_dispatch_45_slow_memcpy(%98, %106) : (tensor<16x8x8x64xf32>, tensor<16x18x18x64xf32>) -> %106
    %108 = flow.tensor.reshape %88 : tensor<16x64x64xf32> -> tensor<1024x64xf32>
    %109 = flow.dispatch @main_dispatch_46::@main_dispatch_46_matmul_1024x32x64_f32(%108, %56) : (tensor<1024x64xf32>, tensor<32x64xf32>) -> tensor<1024x32xf32>
    %110 = flow.tensor.reshape %109 : tensor<1024x32xf32> -> tensor<16x8x8x32xf32>
    %111 = flow.dispatch @main_dispatch_47::@main_dispatch_47_slow_memcpy(%110, %47) : (tensor<16x8x8x32xf32>, tensor<16x16x16x32xf32>) -> %47
    %112 = flow.dispatch @main_dispatch_48::@main_dispatch_48_conv_16x16x16x32x3x3x64_f32(%107, %105, %54#0, %111) : (tensor<16x18x18x64xf32>, tensor<3x3x64x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
    %113 = flow.dispatch @main_dispatch_49::@main_dispatch_49_transpose_1024x64_f32(%108) : (tensor<1024x64xf32>) -> tensor<64x1024xf32>
    %114 = flow.dispatch @main_dispatch_50::@main_dispatch_50_matmul_64x32x1024_f32(%113, %57) : (tensor<64x1024xf32>, tensor<1024x32xf32>) -> tensor<32x64xf32>
    %115 = flow.tensor.reshape %114 : tensor<32x64xf32> -> tensor<2048xf32>
    %116 = flow.tensor.update %115, %86[%c74672] : tensor<2048xf32> -> %86 as tensor<77360xf32>
    %117 = flow.tensor.splat %cst : tensor<32x18x18x16xf32>
    %118 = flow.dispatch @main_dispatch_51::@main_dispatch_51_transpose_16x16x16x32_f32(%51, %117) : (tensor<16x16x16x32xf32>, tensor<32x18x18x16xf32>) -> %117
    %119 = flow.dispatch @main_dispatch_52::@main_dispatch_52_conv_32x3x3x32x16x16x16_f32(%118, %112) : (tensor<32x18x18x16xf32>, tensor<16x16x16x32xf32>) -> tensor<3x3x32x32xf32>
    %120 = flow.tensor.reshape %119 : tensor<3x3x32x32xf32> -> tensor<9216xf32>
    %121 = flow.tensor.update %120, %86[%c9648] : tensor<9216xf32> -> %86 as tensor<77360xf32>
    %122 = flow.dispatch @main_dispatch_53::@main_dispatch_53_elementwise_broadcast_9216_f32(%13) : (tensor<3x3x32x32xf32>) -> tensor<9216xf32>
    %123 = flow.tensor.reshape %122 : tensor<9216xf32> -> tensor<3x3x32x32xf32>
    %124 = flow.dispatch @main_dispatch_14::@main_dispatch_14_slow_memcpy(%112, %52) : (tensor<16x16x16x32xf32>, tensor<16x18x18x32xf32>) -> %52
    %125 = flow.dispatch @main_dispatch_55::@main_dispatch_55_conv_16x16x16x32x3x3x32_f32(%124, %123, %48) : (tensor<16x18x18x32xf32>, tensor<3x3x32x32xf32>, tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
    %126 = flow.dispatch @main_dispatch_56::@main_dispatch_56_transpose_16x32x32x16_f32(%39#1, %45) : (tensor<16x32x32x16xf32>, tensor<16x33x33x16xf32>) -> %45
    %127 = flow.dispatch @main_dispatch_57::@main_dispatch_57_conv_16x3x3x32x16x16x16_f32(%126, %125) : (tensor<16x33x33x16xf32>, tensor<16x16x16x32xf32>) -> tensor<3x3x16x32xf32>
    %128 = flow.tensor.reshape %127 : tensor<3x3x16x32xf32> -> tensor<4608xf32>
    %129 = flow.tensor.update %128, %86[%c5040] : tensor<4608xf32> -> %86 as tensor<77360xf32>
    %130 = flow.dispatch @main_dispatch_58::@main_dispatch_58_elementwise_broadcast_4608_f32(%11) : (tensor<3x3x16x32xf32>) -> tensor<4608xf32>
    %131 = flow.tensor.reshape %130 : tensor<4608xf32> -> tensor<3x3x32x16xf32>
    %132 = flow.tensor.splat %cst : tensor<16x34x34x32xf32>
    %133 = flow.dispatch @main_dispatch_59::@main_dispatch_59_slow_memcpy(%125, %132) : (tensor<16x16x16x32xf32>, tensor<16x34x34x32xf32>) -> %132
    %134 = flow.tensor.reshape %112 : tensor<16x16x16x32xf32> -> tensor<4096x32xf32>
    %135 = flow.dispatch @main_dispatch_60::@main_dispatch_60_matmul_4096x16x32_f32(%134, %41) : (tensor<4096x32xf32>, tensor<16x32xf32>) -> tensor<4096x16xf32>
    %136 = flow.tensor.reshape %135 : tensor<4096x16xf32> -> tensor<16x16x16x16xf32>
    %137 = flow.dispatch @main_dispatch_61::@main_dispatch_61_slow_memcpy(%136, %27) : (tensor<16x16x16x16xf32>, tensor<16x32x32x16xf32>) -> %27
    %138 = flow.dispatch @main_dispatch_62::@main_dispatch_62_conv_16x32x32x16x3x3x32_f32(%133, %131, %39#0, %137) : (tensor<16x34x34x32xf32>, tensor<3x3x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %139 = flow.dispatch @main_dispatch_63::@main_dispatch_63_transpose_4096x32_f32(%134) : (tensor<4096x32xf32>) -> tensor<32x4096xf32>
    %140 = flow.dispatch @main_dispatch_64::@main_dispatch_64_matmul_32x16x4096_f32(%139, %42) : (tensor<32x4096xf32>, tensor<4096x16xf32>) -> tensor<16x32xf32>
    %141 = flow.tensor.reshape %140 : tensor<16x32xf32> -> tensor<512xf32>
    %142 = flow.tensor.update %141, %86[%c18864] : tensor<512xf32> -> %86 as tensor<77360xf32>
    %143 = flow.dispatch @main_dispatch_65::@main_dispatch_65_transpose_16x32x32x16_f32(%37, %32) : (tensor<16x32x32x16xf32>, tensor<16x34x34x16xf32>) -> %32
    %144 = flow.dispatch @main_dispatch_66::@main_dispatch_66_conv_16x3x3x16x16x32x32_f32(%143, %138) : (tensor<16x34x34x16xf32>, tensor<16x32x32x16xf32>) -> tensor<3x3x16x16xf32>
    %145 = flow.tensor.reshape %144 : tensor<3x3x16x16xf32> -> tensor<2304xf32>
    %146 = flow.tensor.update %145, %86[%c2736] : tensor<2304xf32> -> %86 as tensor<77360xf32>
    %147 = flow.dispatch @main_dispatch_67::@main_dispatch_67_elementwise_broadcast_2304_f32(%9) : (tensor<3x3x16x16xf32>) -> tensor<2304xf32>
    %148 = flow.tensor.reshape %147 : tensor<2304xf32> -> tensor<3x3x16x16xf32>
    %149 = flow.dispatch @main_dispatch_4::@main_dispatch_4_slow_memcpy(%138, %32) : (tensor<16x32x32x16xf32>, tensor<16x34x34x16xf32>) -> %32
    %150 = flow.dispatch @main_dispatch_69::@main_dispatch_69_conv_16x32x32x16x3x3x16_f32(%149, %148, %34) : (tensor<16x34x34x16xf32>, tensor<3x3x16x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %151 = flow.dispatch @main_dispatch_65::@main_dispatch_65_transpose_16x32x32x16_f32(%31, %32) : (tensor<16x32x32x16xf32>, tensor<16x34x34x16xf32>) -> %32
    %152 = flow.dispatch @main_dispatch_66::@main_dispatch_66_conv_16x3x3x16x16x32x32_f32(%151, %150) : (tensor<16x34x34x16xf32>, tensor<16x32x32x16xf32>) -> tensor<3x3x16x16xf32>
    %153 = flow.tensor.reshape %152 : tensor<3x3x16x16xf32> -> tensor<2304xf32>
    %154 = flow.tensor.update %153, %86[%c432] : tensor<2304xf32> -> %86 as tensor<77360xf32>
    %155 = flow.dispatch @main_dispatch_67::@main_dispatch_67_elementwise_broadcast_2304_f32(%7) : (tensor<3x3x16x16xf32>) -> tensor<2304xf32>
    %156 = flow.tensor.reshape %155 : tensor<2304xf32> -> tensor<3x3x16x16xf32>
    %157 = flow.dispatch @main_dispatch_4::@main_dispatch_4_slow_memcpy(%150, %32) : (tensor<16x32x32x16xf32>, tensor<16x34x34x16xf32>) -> %32
    %158 = flow.dispatch @main_dispatch_74::@main_dispatch_74_conv_16x32x32x16x3x3x16_f32(%157, %156, %28, %138) : (tensor<16x34x34x16xf32>, tensor<3x3x16x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<32x32x16x16xf32>
    %159 = flow.tensor.splat %cst : tensor<3x34x34x16xf32>
    %160 = flow.dispatch @main_dispatch_75::@main_dispatch_75_transpose_16x32x32x3_f32(%2, %159) : (tensor<16x32x32x3xi8>, tensor<3x34x34x16xf32>) -> %159
    %161 = flow.dispatch @main_dispatch_76::@main_dispatch_76_conv_3x3x3x16x32x32x16_f32(%160, %158) : (tensor<3x34x34x16xf32>, tensor<32x32x16x16xf32>) -> tensor<3x3x3x16xf32>
    %162 = flow.tensor.reshape %161 : tensor<3x3x3x16xf32> -> tensor<432xf32>
    %163 = flow.tensor.update %162, %86[%c0] : tensor<432xf32> -> %86 as tensor<77360xf32>
    %164:2 = flow.dispatch @main_dispatch_77::@main_dispatch_77_elementwise_77360_f32(%0, %1, %87, %94, %103, %116, %121, %129, %142, %146, %154, %163) : (tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>) -> (tensor<77360xf32>, tensor<77360xf32>)
    %165 = hal.tensor.export %164#1 "output0" : tensor<77360xf32> -> !hal.buffer_view
    %166 = hal.tensor.export %164#0 "output1" : tensor<77360xf32> -> !hal.buffer_view
    %167 = hal.tensor.export %78 "output2" : tensor<f32> -> !hal.buffer_view
    util.return %165, %166, %167 : !hal.buffer_view, !hal.buffer_view, !hal.buffer_view
  }
}