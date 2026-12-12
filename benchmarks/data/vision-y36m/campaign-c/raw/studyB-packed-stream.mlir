module @jit_step attributes {stream.affinity.default = #hal.device.affinity<@__device_0>} {
  util.global private @__device_0 = #hal.device.target<"vulkan", [#hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>]> : !hal.device
  util.global private @__hoisted_tensor_f32 : !stream.resource<constant>
  util.initializer {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c-1132462080_i32 = arith.constant -1132462080 : i32
    %result, %result_timepoint = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<constant>{%c4} => !stream.timepoint
    %0 = stream.cmd.execute once on(#hal.device.affinity<@__device_0>) await(%result_timepoint) => with(%result as %arg0: !stream.resource<constant>{%c4}) {
      stream.cmd.fill %c-1132462080_i32, %arg0[%c0 for %c4] : i32 -> !stream.resource<constant>{%c4}
    } => !stream.timepoint
    %1 = stream.timepoint.await sync %0 => %result : !stream.resource<constant>{%c4}
    util.global.store %1, @__hoisted_tensor_f32 : !stream.resource<constant>
    util.return
  }
  stream.executable private @main_dispatch_0 {
    stream.executable.export public @main_dispatch_0_elementwise_3072_f32xf16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_0_elementwise_3072_f32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c0 = arith.constant 0 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072xf32>>
        %1 = stream.binding.subspan %arg1[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3072xf16>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [3072], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072xf32>> -> tensor<3072xf32>
        %3 = tensor.empty() : tensor<3072xf16>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%2 : tensor<3072xf32>) outs(%3 : tensor<3072xf16>) {
        ^bb0(%in: f32, %out: f16):
          %5 = arith.truncf %in : f32 to f16
          linalg.yield %5 : f16
        } -> tensor<3072xf16>
        iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0], sizes = [3072], strides = [1] : tensor<3072xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3072xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_1 {
    stream.executable.export public @main_dispatch_1_elementwise_12288_f32xf16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_1_elementwise_12288_f32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 28672, umax = 28672, udiv = 28672>, <umin = 159744, umax = 159744, udiv = 159744>, <umin = 290816, umax = 290816, udiv = 290816>], 
            %1[<umin = 0, umax = 0>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 131072, umax = 131072, udiv = 131072>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<12288xf32>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<12288xf16>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0], sizes = [12288], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12288xf32>> -> tensor<12288xf32>
        %6 = tensor.empty() : tensor<12288xf16>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%5 : tensor<12288xf32>) outs(%6 : tensor<12288xf16>) {
        ^bb0(%in: f32, %out: f16):
          %8 = arith.truncf %in : f32 to f16
          linalg.yield %8 : f16
        } -> tensor<12288xf16>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0], sizes = [12288], strides = [1] : tensor<12288xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<12288xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_2 {
    stream.executable.export public @main_dispatch_2_elementwise_4096_f32xf16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_2_elementwise_4096_f32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 77824, umax = 77824, udiv = 77824>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 339968, umax = 339968, udiv = 339968>], 
            %1[<umin = 24576, umax = 24576, udiv = 24576>, <umin = 90112, umax = 90112, udiv = 90112>, <umin = 155648, umax = 155648, udiv = 155648>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf16>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
        %6 = tensor.empty() : tensor<4096xf16>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%5 : tensor<4096xf32>) outs(%6 : tensor<4096xf16>) {
        ^bb0(%in: f32, %out: f16):
          %8 = arith.truncf %in : f32 to f16
          linalg.yield %8 : f16
        } -> tensor<4096xf16>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0], sizes = [4096], strides = [1] : tensor<4096xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_3 {
    stream.executable.export public @main_dispatch_3_elementwise_8192_f32xf16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_3_elementwise_8192_f32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 94208, umax = 94208, udiv = 94208>, <umin = 126976, umax = 126976, udiv = 126976>, <umin = 225280, umax = 225280, udiv = 225280>, <umin = 258048, umax = 258048, udiv = 258048>, <umin = 356352, umax = 356352, udiv = 356352>, <umin = 389120, umax = 389120, udiv = 389120>], 
            %1[<umin = 32768, umax = 32768, udiv = 32768>, <umin = 49152, umax = 49152, udiv = 49152>, <umin = 98304, umax = 98304, udiv = 98304>, <umin = 114688, umax = 114688, udiv = 114688>, <umin = 163840, umax = 163840, udiv = 163840>, <umin = 180224, umax = 180224, udiv = 180224>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192xf16>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0], sizes = [8192], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>> -> tensor<8192xf32>
        %6 = tensor.empty() : tensor<8192xf16>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%5 : tensor<8192xf32>) outs(%6 : tensor<8192xf16>) {
        ^bb0(%in: f32, %out: f16):
          %8 = arith.truncf %in : f32 to f16
          linalg.yield %8 : f16
        } -> tensor<8192xf16>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0], sizes = [8192], strides = [1] : tensor<8192xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_13 {
    stream.executable.export public @main_dispatch_13_elementwise_640_f32xf16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_13_elementwise_640_f32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c421888 = arith.constant 421888 : index
        %c6144 = arith.constant 6144 : index
        %0 = stream.binding.subspan %arg0[%c421888] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>>
        %1 = stream.binding.subspan %arg1[%c6144] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<640xf16>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [640], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>> -> tensor<640xf32>
        %3 = tensor.empty() : tensor<640xf16>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%2 : tensor<640xf32>) outs(%3 : tensor<640xf16>) {
        ^bb0(%in: f32, %out: f16):
          %5 = arith.truncf %in : f32 to f16
          linalg.yield %5 : f16
        } -> tensor<640xf16>
        iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0], sizes = [640], strides = [1] : tensor<640xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<640xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_14 {
    stream.executable.export public @main_dispatch_14_elementwise_transpose_512x4x8x12_i8xf16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_14_elementwise_transpose_512x4x8x12_i8xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.00784313772 : f32
        %cst_0 = arith.constant 1.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %c196608 = arith.constant 196608 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x4x8x12xi8>>
        %1 = stream.binding.subspan %arg1[%c196608] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x8x4x12xf16>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0, 0], sizes = [512, 4, 8, 12], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x4x8x12xi8>> -> tensor<512x4x8x12xi8>
        %3 = tensor.empty() : tensor<512x8x4x12xf16>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2 : tensor<512x4x8x12xi8>) outs(%3 : tensor<512x8x4x12xf16>) {
        ^bb0(%in: i8, %out: f16):
          %5 = arith.uitofp %in : i8 to f32
          %6 = arith.mulf %5, %cst : f32
          %7 = arith.subf %6, %cst_0 : f32
          %8 = arith.truncf %7 : f32 to f16
          linalg.yield %8 : f16
        } -> tensor<512x8x4x12xf16>
        iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0, 0, 0], sizes = [512, 8, 4, 12], strides = [1, 1, 1, 1] : tensor<512x8x4x12xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x8x4x12xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_15 {
    stream.executable.export public @main_dispatch_15_matmul_4096x64x48_f16xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_15_matmul_4096x64x48_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c196608 = arith.constant 196608 : index
        %c0 = arith.constant 0 : index
        %c7424 = arith.constant 7424 : index
        %0 = stream.binding.subspan %arg0[%c196608] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x48xf16>>
        %1 = stream.binding.subspan %arg1[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<48x64xf16>>
        %2 = stream.binding.subspan %arg2[%c7424] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [4096, 48], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x48xf16>> -> tensor<4096x48xf16>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [48, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<48x64xf16>> -> tensor<48x64xf16>
        %5 = tensor.empty() : tensor<4096x64xf32>
        %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %7 = linalg.matmul ins(%3, %4 : tensor<4096x48xf16>, tensor<48x64xf16>) outs(%6 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_16 {
    stream.executable.export public @main_dispatch_16_elementwise_64x4096_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_16_elementwise_64x4096_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}) {
        %c7424 = arith.constant 7424 : index
        %c12288 = arith.constant 12288 : index
        %c1056000 = arith.constant 1056000 : index
        %0 = stream.binding.subspan %arg0[%c7424] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
        %1 = stream.binding.subspan %arg1[%c12288] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
        %2 = stream.binding.subspan %arg2[%c1056000] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4096xf32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>> -> tensor<64x4096xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
        %5 = tensor.empty() : tensor<64x4096xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %4 : tensor<64x4096xf32>, tensor<4096xf32>) outs(%5 : tensor<64x4096xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.addf %in, %in_0 : f32
          linalg.yield %7 : f32
        } -> tensor<64x4096xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : tensor<64x4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4096xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_17 {
    stream.executable.export public @main_dispatch_17_reduction_4096x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_17_reduction_4096x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 6.400000e+01 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 1056000, umax = 1056000, udiv = 1056000>, <umin = 7424, umax = 7424, udiv = 7424>, <umin = 1056000, umax = 1056000, udiv = 1056000>, <umin = 7424, umax = 7424, udiv = 7424>, <umin = 1056000, umax = 1056000, udiv = 1056000>, <umin = 7424, umax = 7424, udiv = 7424>, <umin = 1056000, umax = 1056000, udiv = 1056000>], 
            %1[<umin = 589824, umax = 589824, udiv = 589824>, <umin = 10649600, umax = 10649600, udiv = 10649600>, <umin = 21692416, umax = 21692416, udiv = 21692416>, <umin = 31752192, umax = 31752192, udiv = 31752192>, <umin = 42795008, umax = 42795008, udiv = 42795008>, <umin = 52854784, umax = 52854784, udiv = 52854784>, <umin = 63897600, umax = 63897600, udiv = 63897600>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %6 = tensor.empty() : tensor<4096xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<4096xf32>) -> tensor<4096xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%5 : tensor<4096x64xf32>) outs(%7 : tensor<4096xf32>) {
        ^bb0(%in: f32, %out: f32):
          %11 = arith.addf %out, %in : f32
          linalg.yield %11 : f32
        } -> tensor<4096xf32>
        %9 = tensor.empty() : tensor<4096x64xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%5, %8 : tensor<4096x64xf32>, tensor<4096xf32>) outs(%9 : tensor<4096x64xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %11 = arith.divf %in_1, %cst_0 : f32
          %12 = arith.subf %in, %11 : f32
          linalg.yield %12 : f32
        } -> tensor<4096x64xf32>
        iree_tensor_ext.dispatch.tensor.store %10, %4, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_18 {
    stream.executable.export public @main_dispatch_18_reduction_4096x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_18_reduction_4096x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32, %arg4: i32, %arg5: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 6.400000e+01 : f32
        %cst_1 = arith.constant 9.99999974E-6 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = arith.index_castui %arg4 : i32 to index
        %2 = arith.index_castui %arg5 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 589824, umax = 589824, udiv = 589824>, <umin = 10649600, umax = 10649600, udiv = 10649600>, <umin = 21692416, umax = 21692416, udiv = 21692416>, <umin = 31752192, umax = 31752192, udiv = 31752192>, <umin = 42795008, umax = 42795008, udiv = 42795008>, <umin = 52854784, umax = 52854784, udiv = 52854784>, <umin = 63897600, umax = 63897600, udiv = 63897600>], 
            %1[<umin = 1638400, umax = 1638400, udiv = 1638400>, <umin = 11698176, umax = 11698176, udiv = 11698176>, <umin = 22740992, umax = 22740992, udiv = 22740992>, <umin = 32800768, umax = 32800768, udiv = 32800768>, <umin = 43843584, umax = 43843584, udiv = 43843584>, <umin = 53903360, umax = 53903360, udiv = 53903360>, <umin = 64946176, umax = 64946176, udiv = 64946176>], 
            %2[<umin = 1654784, umax = 1654784, udiv = 1654784>, <umin = 11714560, umax = 11714560, udiv = 11714560>, <umin = 22757376, umax = 22757376, udiv = 22757376>, <umin = 32817152, umax = 32817152, udiv = 32817152>, <umin = 43859968, umax = 43859968, udiv = 43859968>, <umin = 53919744, umax = 53919744, udiv = 53919744>, <umin = 64962560, umax = 64962560, udiv = 64962560>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %5 = stream.binding.subspan %arg1[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
        %6 = stream.binding.subspan %arg2[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %8 = tensor.empty() : tensor<4096xf32>
        %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<4096xf32>) -> tensor<4096xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<4096x64xf32>) outs(%9 : tensor<4096xf32>) {
        ^bb0(%in: f32, %out: f32):
          %12 = arith.mulf %in, %in : f32
          %13 = arith.addf %out, %12 : f32
          linalg.yield %13 : f32
        } -> tensor<4096xf32>
        %11:2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%10 : tensor<4096xf32>) outs(%8, %8 : tensor<4096xf32>, tensor<4096xf32>) {
        ^bb0(%in: f32, %out: f32, %out_2: f32):
          %12 = arith.divf %in, %cst_0 : f32
          %13 = arith.addf %12, %cst_1 : f32
          %14 = math.rsqrt %13 : f32
          linalg.yield %13, %14 : f32, f32
        } -> (tensor<4096xf32>, tensor<4096xf32>)
        iree_tensor_ext.dispatch.tensor.store %11#0, %5, offsets = [0], sizes = [4096], strides = [1] : tensor<4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
        iree_tensor_ext.dispatch.tensor.store %11#1, %6, offsets = [0], sizes = [4096], strides = [1] : tensor<4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_19 {
    stream.executable.export public @main_dispatch_19_elementwise_4096x64_f32xf32xf16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_19_elementwise_4096x64_f32xf32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 589824, umax = 589824, udiv = 589824>, <umin = 10649600, umax = 10649600, udiv = 10649600>, <umin = 21692416, umax = 21692416, udiv = 21692416>, <umin = 31752192, umax = 31752192, udiv = 31752192>, <umin = 42795008, umax = 42795008, udiv = 42795008>, <umin = 52854784, umax = 52854784, udiv = 52854784>], 
            %1[<umin = 1654784, umax = 1654784, udiv = 1654784>, <umin = 11714560, umax = 11714560, udiv = 11714560>, <umin = 22757376, umax = 22757376, udiv = 22757376>, <umin = 32817152, umax = 32817152, udiv = 32817152>, <umin = 43859968, umax = 43859968, udiv = 43859968>, <umin = 53919744, umax = 53919744, udiv = 53919744>], 
            %2[<umin = 1671168, umax = 1671168, udiv = 1671168>, <umin = 11730944, umax = 11730944, udiv = 11730944>, <umin = 22773760, umax = 22773760, udiv = 22773760>, <umin = 32833536, umax = 32833536, udiv = 32833536>, <umin = 43876352, umax = 43876352, udiv = 43876352>, <umin = 53936128, umax = 53936128, udiv = 53936128>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
        %9 = tensor.empty() : tensor<4096x64xf16>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7, %8 : tensor<4096x64xf32>, tensor<4096xf32>) outs(%9 : tensor<4096x64xf16>) {
        ^bb0(%in: f32, %in_0: f32, %out: f16):
          %11 = arith.mulf %in, %in_0 : f32
          %12 = arith.truncf %11 : f32 to f16
          linalg.yield %12 : f16
        } -> tensor<4096x64xf16>
        iree_tensor_ext.dispatch.tensor.store %10, %6, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_20 {
    stream.executable.export public @main_dispatch_20_matmul_4096x192x64_f16xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_20_matmul_4096x192x64_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %c2104576 = arith.constant 2104576 : index
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 1671168, umax = 1671168, udiv = 1671168>, <umin = 22773760, umax = 22773760, udiv = 22773760>, <umin = 43876352, umax = 43876352, udiv = 43876352>], 
            %1[<umin = 0, umax = 0>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 131072, umax = 131072, udiv = 131072>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
        %4 = stream.binding.subspan %arg0[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>>
        %5 = stream.binding.subspan %arg1[%c2104576] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x192xf32>>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>> -> tensor<64x192xf16>
        %8 = tensor.empty() : tensor<4096x192xf32>
        %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<4096x192xf32>) -> tensor<4096x192xf32>
        %10 = linalg.matmul ins(%6, %7 : tensor<4096x64xf16>, tensor<64x192xf16>) outs(%9 : tensor<4096x192xf32>) -> tensor<4096x192xf32>
        iree_tensor_ext.dispatch.tensor.store %10, %5, offsets = [0, 0], sizes = [4096, 192], strides = [1, 1] : tensor<4096x192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x192xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_21 {
    stream.executable.export public @main_dispatch_21_transpose_64x64x3x4x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_21_transpose_64x64x3x4x16_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c2104576 = arith.constant 2104576 : index
        %c5250304 = arith.constant 5250304 : index
        %0 = stream.binding.subspan %arg0[%c2104576] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x3x4x16xf32>>
        %1 = stream.binding.subspan %arg1[%c5250304] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x64x4x64x16xf32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0, 0, 0], sizes = [64, 64, 3, 4, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x3x4x16xf32>> -> tensor<64x64x3x4x16xf32>
        %3 = tensor.empty() : tensor<3x64x4x64x16xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d2, d0, d3, d1, d4)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%2 : tensor<64x64x3x4x16xf32>) outs(%3 : tensor<3x64x4x64x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<3x64x4x64x16xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0, 0, 0, 0], sizes = [3, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : tensor<3x64x4x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x64x4x64x16xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_22 {
    stream.executable.export public @main_dispatch_22_elementwise_64x4x64x16_f32xf16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_22_elementwise_64x4x64x16_f32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32) {
        %c5250304 = arith.constant 5250304 : index
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = util.assume.int %0[<umin = 2195456, umax = 2195456, udiv = 2195456>, <umin = 23298048, umax = 23298048, udiv = 23298048>, <umin = 44400640, umax = 44400640, udiv = 44400640>] : index
        %2 = stream.binding.subspan %arg0[%c5250304] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
        %4 = tensor.empty() : tensor<64x4x64x16xf16>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0, 0, 0, 0], sizes = [1, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<64x4x64x16xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%5 : tensor<64x4x64x16xf32>) outs(%4 : tensor<64x4x64x16xf16>) {
        ^bb0(%in: f32, %out: f16):
          %7 = arith.truncf %in : f32 to f16
          linalg.yield %7 : f16
        } -> tensor<64x4x64x16xf16>
        iree_tensor_ext.dispatch.tensor.store %6, %3, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<64x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_23 {
    stream.executable.export public @main_dispatch_23_elementwise_64x4x64x16_f32xf16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_23_elementwise_64x4x64x16_f32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32) {
        %c5250304 = arith.constant 5250304 : index
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = util.assume.int %0[<umin = 2719744, umax = 2719744, udiv = 2719744>, <umin = 23822336, umax = 23822336, udiv = 23822336>, <umin = 44924928, umax = 44924928, udiv = 44924928>] : index
        %2 = stream.binding.subspan %arg0[%c5250304] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
        %4 = tensor.empty() : tensor<64x4x64x16xf16>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [1, 0, 0, 0, 0], sizes = [1, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<64x4x64x16xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%5 : tensor<64x4x64x16xf32>) outs(%4 : tensor<64x4x64x16xf16>) {
        ^bb0(%in: f32, %out: f16):
          %7 = arith.truncf %in : f32 to f16
          linalg.yield %7 : f16
        } -> tensor<64x4x64x16xf16>
        iree_tensor_ext.dispatch.tensor.store %6, %3, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<64x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_24 {
    stream.executable.export public @main_dispatch_24_elementwise_64x4x64x16_f32xf16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_24_elementwise_64x4x64x16_f32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32) {
        %c5250304 = arith.constant 5250304 : index
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = util.assume.int %0[<umin = 3244032, umax = 3244032, udiv = 3244032>, <umin = 24346624, umax = 24346624, udiv = 24346624>, <umin = 45449216, umax = 45449216, udiv = 45449216>] : index
        %2 = stream.binding.subspan %arg0[%c5250304] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
        %4 = tensor.empty() : tensor<64x4x64x16xf16>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [2, 0, 0, 0, 0], sizes = [1, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<64x4x64x16xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%5 : tensor<64x4x64x16xf32>) outs(%4 : tensor<64x4x64x16xf16>) {
        ^bb0(%in: f32, %out: f16):
          %7 = arith.truncf %in : f32 to f16
          linalg.yield %7 : f16
        } -> tensor<64x4x64x16xf16>
        iree_tensor_ext.dispatch.tensor.store %6, %3, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<64x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_25 {
    stream.executable.export public @main_dispatch_25_transpose_256x64x16_f16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_25_transpose_256x64x16_f16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 2719744, umax = 2719744, udiv = 2719744>, <umin = 23822336, umax = 23822336, udiv = 23822336>, <umin = 44924928, umax = 44924928, udiv = 44924928>, <umin = 45449216, umax = 45449216, udiv = 45449216>, <umin = 24346624, umax = 24346624, udiv = 24346624>, <umin = 3244032, umax = 3244032, udiv = 3244032>], 
            %1[<umin = 7424, umax = 7424, udiv = 7424>, <umin = 7424, umax = 7424, udiv = 7424>, <umin = 7424, umax = 7424, udiv = 7424>, <umin = 2629632, umax = 2629632, udiv = 2629632>, <umin = 2629632, umax = 2629632, udiv = 2629632>, <umin = 2629632, umax = 2629632, udiv = 2629632>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x16x64xf16>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>> -> tensor<256x64x16xf16>
        %6 = tensor.empty() : tensor<256x16x64xf16>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%5 : tensor<256x64x16xf16>) outs(%6 : tensor<256x16x64xf16>) {
        ^bb0(%in: f16, %out: f16):
          linalg.yield %in : f16
        } -> tensor<256x16x64xf16>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : tensor<256x16x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x16x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_26 {
    stream.executable.export public @main_dispatch_26_batch_matmul_256x64x64x16_f16xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_26_batch_matmul_256x64x64x16_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32) {
        %c2104576 = arith.constant 2104576 : index
        %c7424 = arith.constant 7424 : index
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 4.000000e+00 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = util.assume.int %0[<umin = 2195456, umax = 2195456, udiv = 2195456>, <umin = 23298048, umax = 23298048, udiv = 23298048>, <umin = 44400640, umax = 44400640, udiv = 44400640>] : index
        %2 = stream.binding.subspan %arg0[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>>
        %3 = stream.binding.subspan %arg1[%c7424] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>>
        %4 = stream.binding.subspan %arg2[%c2104576] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>> -> tensor<256x64x16xf16>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>> -> tensor<256x16x64xf16>
        %7 = tensor.empty() : tensor<256x64x64xf32>
        %8 = linalg.fill ins(%cst : f32) outs(%7 : tensor<256x64x64xf32>) -> tensor<256x64x64xf32>
        %9 = linalg.batch_matmul ins(%5, %6 : tensor<256x64x16xf16>, tensor<256x16x64xf16>) outs(%8 : tensor<256x64x64xf32>) -> tensor<256x64x64xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%9 : tensor<256x64x64xf32>) outs(%7 : tensor<256x64x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          %11 = arith.divf %in, %cst_0 : f32
          linalg.yield %11 : f32
        } -> tensor<256x64x64xf32>
        iree_tensor_ext.dispatch.tensor.store %10, %4, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : tensor<256x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_27 {
    stream.executable.export public @main_dispatch_27_reduction_16384x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_27_reduction_16384x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32) {
        %c2104576 = arith.constant 2104576 : index
        %cst = arith.constant 0xFF800000 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = util.assume.int %0[<umin = 3768320, umax = 3768320, udiv = 3768320>, <umin = 24870912, umax = 24870912, udiv = 24870912>, <umin = 45973504, umax = 45973504, udiv = 45973504>] : index
        %2 = stream.binding.subspan %arg0[%c2104576] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf32>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x64xf32>>
        %4 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [16384, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf32>> -> tensor<16384x64xf32>
        %5 = tensor.empty() : tensor<16384xf32>
        %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<16384xf32>) -> tensor<16384xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%4 : tensor<16384x64xf32>) outs(%6 : tensor<16384xf32>) {
        ^bb0(%in: f32, %out: f32):
          %10 = arith.maximumf %out, %in : f32
          linalg.yield %10 : f32
        } -> tensor<16384xf32>
        %8 = tensor.empty() : tensor<16384x64xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4, %7 : tensor<16384x64xf32>, tensor<16384xf32>) outs(%8 : tensor<16384x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %10 = arith.subf %in, %in_0 : f32
          %11 = math.exp %10 : f32
          linalg.yield %11 : f32
        } -> tensor<16384x64xf32>
        iree_tensor_ext.dispatch.tensor.store %9, %3, offsets = [0, 0], sizes = [16384, 64], strides = [1, 1] : tensor<16384x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_28 {
    stream.executable.export public @main_dispatch_28_reduction_16384x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_28_reduction_16384x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 3768320, umax = 3768320, udiv = 3768320>, <umin = 24870912, umax = 24870912, udiv = 24870912>, <umin = 45973504, umax = 45973504, udiv = 45973504>], 
            %1[<umin = 7962624, umax = 7962624, udiv = 7962624>, <umin = 29065216, umax = 29065216, udiv = 29065216>, <umin = 50167808, umax = 50167808, udiv = 50167808>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf32>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [16384, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf32>> -> tensor<16384x64xf32>
        %6 = tensor.empty() : tensor<16384xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<16384xf32>) -> tensor<16384xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%5 : tensor<16384x64xf32>) outs(%7 : tensor<16384xf32>) {
        ^bb0(%in: f32, %out: f32):
          %9 = arith.addf %out, %in : f32
          linalg.yield %9 : f32
        } -> tensor<16384xf32>
        iree_tensor_ext.dispatch.tensor.store %8, %4, offsets = [0], sizes = [16384], strides = [1] : tensor<16384xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_29 {
    stream.executable.export public @main_dispatch_29_softmax_64x4x64x64xf32_generic workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_29_softmax_64x4x64x64xf32_generic(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32) {
        %c2104576 = arith.constant 2104576 : index
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = util.assume.int %0[<umin = 8028160, umax = 8028160, udiv = 8028160>, <umin = 29130752, umax = 29130752, udiv = 29130752>, <umin = 50233344, umax = 50233344, udiv = 50233344>] : index
        %2 = stream.binding.subspan %arg0[%c2104576] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4x64x64xf32>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x64xf16>>
        %4 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4x64x64xf32>> -> tensor<64x4x64x64xf32>
        %5 = tensor.empty() : tensor<64x4x64x64xf16>
        %6 = tensor.empty() : tensor<64x4x64x64xf32>
        %7 = linalg.softmax dimension(3) ins(%4 : tensor<64x4x64x64xf32>) outs(%6 : tensor<64x4x64x64xf32>) -> tensor<64x4x64x64xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<64x4x64x64xf32>) outs(%5 : tensor<64x4x64x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %9 = arith.truncf %in : f32 to f16
          linalg.yield %9 : f16
        } -> tensor<64x4x64x64xf16>
        iree_tensor_ext.dispatch.tensor.store %8, %3, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 64], strides = [1, 1, 1, 1] : tensor<64x4x64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_30 {
    stream.executable.export public @main_dispatch_30_batch_matmul_256x64x16x64_f16xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_30_batch_matmul_256x64x16x64_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %c7424 = arith.constant 7424 : index
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 8028160, umax = 8028160, udiv = 8028160>, <umin = 29130752, umax = 29130752, udiv = 29130752>, <umin = 50233344, umax = 50233344, udiv = 50233344>], 
            %1[<umin = 3244032, umax = 3244032, udiv = 3244032>, <umin = 24346624, umax = 24346624, udiv = 24346624>, <umin = 45449216, umax = 45449216, udiv = 45449216>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>>
        %4 = stream.binding.subspan %arg0[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>>
        %5 = stream.binding.subspan %arg1[%c7424] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf32>>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>> -> tensor<256x64x64xf16>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>> -> tensor<256x64x16xf16>
        %8 = tensor.empty() : tensor<256x64x16xf32>
        %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<256x64x16xf32>) -> tensor<256x64x16xf32>
        %10 = linalg.batch_matmul ins(%6, %7 : tensor<256x64x64xf16>, tensor<256x64x16xf16>) outs(%9 : tensor<256x64x16xf32>) -> tensor<256x64x16xf32>
        iree_tensor_ext.dispatch.tensor.store %10, %5, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : tensor<256x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_31 {
    stream.executable.export public @main_dispatch_31_elementwise_transpose_64x4x64x16_f32xf16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_31_elementwise_transpose_64x4x64x16_f32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32) {
        %c7424 = arith.constant 7424 : index
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = util.assume.int %0[<umin = 10125312, umax = 10125312, udiv = 10125312>, <umin = 31227904, umax = 31227904, udiv = 31227904>, <umin = 52330496, umax = 52330496, udiv = 52330496>] : index
        %2 = stream.binding.subspan %arg0[%c7424] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4x64x16xf32>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x4x16xf16>>
        %4 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4x64x16xf32>> -> tensor<64x4x64x16xf32>
        %5 = tensor.empty() : tensor<64x64x4x16xf16>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%4 : tensor<64x4x64x16xf32>) outs(%5 : tensor<64x64x4x16xf16>) {
        ^bb0(%in: f32, %out: f16):
          %7 = arith.truncf %in : f32 to f16
          linalg.yield %7 : f16
        } -> tensor<64x64x4x16xf16>
        iree_tensor_ext.dispatch.tensor.store %6, %3, offsets = [0, 0, 0, 0], sizes = [64, 64, 4, 16], strides = [1, 1, 1, 1] : tensor<64x64x4x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x4x16xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_32 {
    stream.executable.export public @main_dispatch_32_matmul_4096x64x64_f16xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_32_matmul_4096x64x64_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32, %arg4: i32) {
        %c7424 = arith.constant 7424 : index
        %c1056000 = arith.constant 1056000 : index
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = arith.index_castui %arg4 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 10125312, umax = 10125312, udiv = 10125312>, <umin = 31227904, umax = 31227904, udiv = 31227904>, <umin = 52330496, umax = 52330496, udiv = 52330496>], 
            %1[<umin = 24576, umax = 24576, udiv = 24576>, <umin = 90112, umax = 90112, udiv = 90112>, <umin = 155648, umax = 155648, udiv = 155648>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
        %4 = stream.binding.subspan %arg0[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
        %5 = stream.binding.subspan %arg1[%c1056000] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %6 = stream.binding.subspan %arg2[%c7424] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        %7 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
        %8 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
        %9 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %10 = tensor.empty() : tensor<4096x64xf32>
        %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %12 = linalg.matmul ins(%7, %8 : tensor<4096x64xf16>, tensor<64x64xf16>) outs(%11 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%9, %12 : tensor<4096x64xf32>, tensor<4096x64xf32>) outs(%10 : tensor<4096x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %14 = arith.addf %in, %in_0 : f32
          linalg.yield %14 : f32
        } -> tensor<4096x64xf32>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_36 {
    stream.executable.export public @main_dispatch_36_matmul_4096x128x64_f16xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_36_matmul_4096x128x64_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 11730944, umax = 11730944, udiv = 11730944>, <umin = 32833536, umax = 32833536, udiv = 32833536>, <umin = 53936128, umax = 53936128, udiv = 53936128>], 
            %1[<umin = 32768, umax = 32768, udiv = 32768>, <umin = 98304, umax = 98304, udiv = 98304>, <umin = 163840, umax = 163840, udiv = 163840>], 
            %2[<umin = 12255232, umax = 12255232, udiv = 12255232>, <umin = 33357824, umax = 33357824, udiv = 33357824>, <umin = 54460416, umax = 54460416, udiv = 54460416>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x128xf32>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
        %9 = tensor.empty() : tensor<4096x128xf32>
        %10 = linalg.fill ins(%cst : f32) outs(%9 : tensor<4096x128xf32>) -> tensor<4096x128xf32>
        %11 = linalg.matmul ins(%7, %8 : tensor<4096x64xf16>, tensor<64x128xf16>) outs(%10 : tensor<4096x128xf32>) -> tensor<4096x128xf32>
        iree_tensor_ext.dispatch.tensor.store %11, %6, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : tensor<4096x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x128xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_37 {
    stream.executable.export public @main_dispatch_37_elementwise_524288_f32xf32xf32xf32xf16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_37_elementwise_524288_f32xf32xf32xf32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: !stream.binding {stream.alignment = 64 : index}, %arg4: !stream.binding {stream.alignment = 64 : index}, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) {
        %cst = arith.constant 4.471500e-02 : f32
        %cst_0 = arith.constant 0.797884583 : f32
        %cst_1 = arith.constant 1.000000e+00 : f32
        %cst_2 = arith.constant 5.000000e-01 : f32
        %0 = arith.index_castui %arg5 : i32 to index
        %1 = arith.index_castui %arg6 : i32 to index
        %2 = arith.index_castui %arg7 : i32 to index
        %3 = arith.index_castui %arg8 : i32 to index
        %4 = arith.index_castui %arg9 : i32 to index
        %5:5 = util.assume.int 
            %0[<umin = 12255232, umax = 12255232, udiv = 12255232>, <umin = 33357824, umax = 33357824, udiv = 33357824>, <umin = 54460416, umax = 54460416, udiv = 54460416>], 
            %1[<umin = 14352384, umax = 14352384, udiv = 14352384>, <umin = 35454976, umax = 35454976, udiv = 35454976>, <umin = 56557568, umax = 56557568, udiv = 56557568>], 
            %2[<umin = 16449536, umax = 16449536, udiv = 16449536>, <umin = 37552128, umax = 37552128, udiv = 37552128>, <umin = 58654720, umax = 58654720, udiv = 58654720>], 
            %3[<umin = 18546688, umax = 18546688, udiv = 18546688>, <umin = 39649280, umax = 39649280, udiv = 39649280>, <umin = 60751872, umax = 60751872, udiv = 60751872>], 
            %4[<umin = 20643840, umax = 20643840, udiv = 20643840>, <umin = 41746432, umax = 41746432, udiv = 41746432>, <umin = 62849024, umax = 62849024, udiv = 62849024>]
          : index, index, index, index, index
        %6 = stream.binding.subspan %arg0[%5#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<524288xf32>>
        %7 = stream.binding.subspan %arg1[%5#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf32>>
        %8 = stream.binding.subspan %arg2[%5#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf32>>
        %9 = stream.binding.subspan %arg3[%5#3] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf32>>
        %10 = stream.binding.subspan %arg4[%5#4] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf16>>
        %11 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0], sizes = [524288], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<524288xf32>> -> tensor<524288xf32>
        %12 = tensor.empty() : tensor<524288xf32>
        %13 = tensor.empty() : tensor<524288xf16>
        %14:4 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%11 : tensor<524288xf32>) outs(%12, %12, %12, %13 : tensor<524288xf32>, tensor<524288xf32>, tensor<524288xf32>, tensor<524288xf16>) {
        ^bb0(%in: f32, %out: f32, %out_3: f32, %out_4: f32, %out_5: f16):
          %15 = arith.mulf %in, %in : f32
          %16 = arith.mulf %15, %in : f32
          %17 = arith.mulf %16, %cst : f32
          %18 = arith.addf %in, %17 : f32
          %19 = arith.mulf %18, %cst_0 : f32
          %20 = math.tanh %19 : f32
          %21 = arith.addf %20, %cst_1 : f32
          %22 = arith.mulf %21, %cst_2 : f32
          %23 = arith.mulf %in, %22 : f32
          %24 = arith.truncf %23 : f32 to f16
          linalg.yield %15, %20, %22, %24 : f32, f32, f32, f16
        } -> (tensor<524288xf32>, tensor<524288xf32>, tensor<524288xf32>, tensor<524288xf16>)
        iree_tensor_ext.dispatch.tensor.store %14#0, %7, offsets = [0], sizes = [524288], strides = [1] : tensor<524288xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf32>>
        iree_tensor_ext.dispatch.tensor.store %14#1, %8, offsets = [0], sizes = [524288], strides = [1] : tensor<524288xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf32>>
        iree_tensor_ext.dispatch.tensor.store %14#2, %9, offsets = [0], sizes = [524288], strides = [1] : tensor<524288xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf32>>
        iree_tensor_ext.dispatch.tensor.store %14#3, %10, offsets = [0], sizes = [524288], strides = [1] : tensor<524288xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_38 {
    stream.executable.export public @main_dispatch_38_matmul_4096x64x128_f16xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_38_matmul_4096x64x128_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32, %arg4: i32) {
        %c1056000 = arith.constant 1056000 : index
        %c7424 = arith.constant 7424 : index
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = arith.index_castui %arg4 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 20643840, umax = 20643840, udiv = 20643840>, <umin = 41746432, umax = 41746432, udiv = 41746432>, <umin = 62849024, umax = 62849024, udiv = 62849024>], 
            %1[<umin = 49152, umax = 49152, udiv = 49152>, <umin = 114688, umax = 114688, udiv = 114688>, <umin = 180224, umax = 180224, udiv = 180224>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf16>>
        %4 = stream.binding.subspan %arg0[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
        %5 = stream.binding.subspan %arg1[%c7424] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %6 = stream.binding.subspan %arg2[%c1056000] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        %7 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf16>> -> tensor<4096x128xf16>
        %8 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
        %9 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %10 = tensor.empty() : tensor<4096x64xf32>
        %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %12 = linalg.matmul ins(%7, %8 : tensor<4096x128xf16>, tensor<128x64xf16>) outs(%11 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%9, %12 : tensor<4096x64xf32>, tensor<4096x64xf32>) outs(%10 : tensor<4096x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %14 = arith.addf %in, %in_0 : f32
          linalg.yield %14 : f32
        } -> tensor<4096x64xf32>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_85 {
    stream.executable.export public @main_dispatch_85_matvec_like_64x64x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_85_matvec_like_64x64x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 6.400000e+01 : f32
        %c63897600 = arith.constant 63897600 : index
        %c64962560 = arith.constant 64962560 : index
        %c64978944 = arith.constant 64978944 : index
        %0 = stream.binding.subspan %arg0[%c63897600] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
        %1 = stream.binding.subspan %arg0[%c64962560] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
        %2 = stream.binding.subspan %arg1[%c64978944] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>> -> tensor<64x64x64xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
        %5 = tensor.empty() : tensor<64x64xf16>
        %6 = tensor.empty() : tensor<64x64xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<64x64xf32>) -> tensor<64x64xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<64x64x64xf32>, tensor<64x64xf32>) outs(%7 : tensor<64x64xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %10 = arith.mulf %in, %in_1 : f32
          %11 = arith.addf %out, %10 : f32
          linalg.yield %11 : f32
        } -> tensor<64x64xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<64x64xf32>) outs(%5 : tensor<64x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %10 = arith.divf %in, %cst_0 : f32
          %11 = arith.truncf %10 : f32 to f16
          linalg.yield %11 : f16
        } -> tensor<64x64xf16>
        iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : tensor<64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_86 {
    stream.executable.export public @main_dispatch_86_matmul_64x10x64_f16xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_86_matmul_64x10x64_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c64978944 = arith.constant 64978944 : index
        %c6144 = arith.constant 6144 : index
        %c0 = arith.constant 0 : index
        %0 = stream.binding.subspan %arg0[%c64978944] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
        %1 = stream.binding.subspan %arg1[%c6144] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>>
        %2 = stream.binding.subspan %arg2[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>> -> tensor<64x10xf16>
        %5 = tensor.empty() : tensor<64x10xf32>
        %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<64x10xf32>) -> tensor<64x10xf32>
        %7 = linalg.matmul ins(%3, %4 : tensor<64x64xf16>, tensor<64x10xf16>) outs(%6 : tensor<64x10xf32>) -> tensor<64x10xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : tensor<64x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_87 {
    stream.executable.export public @main_dispatch_87_reduction_64x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_87_reduction_64x10_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0xFF800000 : f32
        %c0 = arith.constant 0 : index
        %c2560 = arith.constant 2560 : index
        %c7424 = arith.constant 7424 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %1 = stream.binding.subspan %arg1[%c2560] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        %2 = stream.binding.subspan %arg2[%c7424] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
        %4 = tensor.empty() : tensor<64x10xf32>
        %5 = tensor.empty() : tensor<64xf32>
        %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<64xf32>) -> tensor<64xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3 : tensor<64x10xf32>) outs(%6 : tensor<64xf32>) {
        ^bb0(%in: f32, %out: f32):
          %9 = arith.maximumf %out, %in : f32
          linalg.yield %9 : f32
        } -> tensor<64xf32>
        %8:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %7 : tensor<64x10xf32>, tensor<64xf32>) outs(%4, %4 : tensor<64x10xf32>, tensor<64x10xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32, %out_1: f32):
          %9 = arith.subf %in, %in_0 : f32
          %10 = math.exp %9 : f32
          linalg.yield %9, %10 : f32, f32
        } -> (tensor<64x10xf32>, tensor<64x10xf32>)
        iree_tensor_ext.dispatch.tensor.store %8#0, %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : tensor<64x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        iree_tensor_ext.dispatch.tensor.store %8#1, %2, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : tensor<64x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_88 {
    stream.executable.export public @main_dispatch_88_reduction_64x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_88_reduction_64x10_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c7424 = arith.constant 7424 : index
        %c5120 = arith.constant 5120 : index
        %0 = stream.binding.subspan %arg0[%c7424] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %1 = stream.binding.subspan %arg1[%c5120] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64xf32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
        %3 = tensor.empty() : tensor<64xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<64xf32>) -> tensor<64xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%2 : tensor<64x10xf32>) outs(%4 : tensor<64xf32>) {
        ^bb0(%in: f32, %out: f32):
          %6 = arith.addf %out, %in : f32
          linalg.yield %6 : f32
        } -> tensor<64xf32>
        iree_tensor_ext.dispatch.tensor.store %5, %1, offsets = [0], sizes = [64], strides = [1] : tensor<64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_89 {
    stream.executable.export public @main_dispatch_89_elementwise_64x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_89_elementwise_64x10_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c2560 = arith.constant 2560 : index
        %c5120 = arith.constant 5120 : index
        %c0 = arith.constant 0 : index
        %0 = stream.binding.subspan %arg0[%c2560] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %1 = stream.binding.subspan %arg0[%c5120] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %2 = stream.binding.subspan %arg1[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %5 = tensor.empty() : tensor<64x10xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %4 : tensor<64x10xf32>, tensor<64xf32>) outs(%5 : tensor<64x10xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = math.log %in_0 : f32
          %8 = arith.subf %in, %7 : f32
          linalg.yield %8 : f32
        } -> tensor<64x10xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : tensor<64x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_90 {
    stream.executable.export public @main_dispatch_90_elementwise_broadcast_64x10_i32xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_90_elementwise_broadcast_64x10_i32xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c0 = arith.constant 0 : index
        %c9984 = arith.constant 9984 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xi32>>
        %1 = stream.binding.subspan %arg1[%c9984] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xi32>> -> tensor<64xi32>
        %3 = tensor.empty() : tensor<64x10xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<64xi32>) outs(%3 : tensor<64x10xf32>) {
        ^bb0(%in: i32, %out: f32):
          %5 = linalg.index 1 : index
          %6 = arith.index_cast %5 : index to i32
          %7 = arith.cmpi eq, %in, %6 : i32
          %8 = arith.uitofp %7 : i1 to f32
          linalg.yield %8 : f32
        } -> tensor<64x10xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : tensor<64x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_91 {
    stream.executable.export public @main_dispatch_91_matvec_like_64x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_91_matvec_like_64x10_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %c9984 = arith.constant 9984 : index
        %c5376 = arith.constant 5376 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %1 = stream.binding.subspan %arg0[%c9984] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %2 = stream.binding.subspan %arg1[%c5376] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64xf32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
        %5 = tensor.empty() : tensor<64xf32>
        %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<64xf32>) -> tensor<64xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3, %4 : tensor<64x10xf32>, tensor<64x10xf32>) outs(%6 : tensor<64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %8 = arith.mulf %in, %in_0 : f32
          %9 = arith.addf %out, %8 : f32
          linalg.yield %9 : f32
        } -> tensor<64xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0], sizes = [64], strides = [1] : tensor<64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_92 {
    stream.executable.export public @main_dispatch_92_reduction_64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_92_reduction_64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c5376 = arith.constant 5376 : index
        %c5632 = arith.constant 5632 : index
        %0 = stream.binding.subspan %arg0[%c5376] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %1 = stream.binding.subspan %arg1[%c5632] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %3 = tensor.empty() : tensor<f32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<f32>) -> tensor<f32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%2 : tensor<64xf32>) outs(%4 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %6 = arith.negf %in : f32
          %7 = arith.addf %out, %6 : f32
          linalg.yield %7 : f32
        } -> tensor<f32>
        iree_tensor_ext.dispatch.tensor.store %5, %1, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_93 {
    stream.executable.export public @main_dispatch_93_elementwise workgroups() -> (index, index, index) {
      %c1 = arith.constant 1 : index
      stream.return %c1, %c1, %c1 : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_93_elementwise(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 6.400000e+01 : f32
        %c5632 = arith.constant 5632 : index
        %c0 = arith.constant 0 : index
        %0 = stream.binding.subspan %arg0[%c5632] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %1 = stream.binding.subspan %arg1[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %3 = tensor.empty() : tensor<f32>
        %4 = linalg.generic {indexing_maps = [affine_map<() -> ()>, affine_map<() -> ()>], iterator_types = []} ins(%2 : tensor<f32>) outs(%3 : tensor<f32>) {
        ^bb0(%in: f32, %out: f32):
          %5 = arith.divf %in, %cst : f32
          linalg.yield %5 : f32
        } -> tensor<f32>
        iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [], sizes = [], strides = [] : tensor<f32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_94 {
    stream.executable.export public @main_dispatch_94_elementwise_640_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_94_elementwise_640_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}) {
        %c0 = arith.constant 0 : index
        %c9984 = arith.constant 9984 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %1 = stream.binding.subspan %arg1[%c9984] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>>
        %2 = stream.binding.subspan %arg2[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<640xf32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [640], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>> -> tensor<640xf32>
        %5 = tensor.empty() : tensor<640xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%3, %4 : tensor<f32>, tensor<640xf32>) outs(%5 : tensor<640xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.mulf %in, %in_0 : f32
          linalg.yield %7 : f32
        } -> tensor<640xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0], sizes = [640], strides = [1] : tensor<640xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<640xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_95 {
    stream.executable.export public @main_dispatch_95_reduction_64x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_95_reduction_64x10_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %c5120 = arith.constant 5120 : index
        %c7424 = arith.constant 7424 : index
        %c64987136 = arith.constant 64987136 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %1 = stream.binding.subspan %arg0[%c5120] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %2 = stream.binding.subspan %arg0[%c7424] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %3 = stream.binding.subspan %arg1[%c64987136] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        %4 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
        %5 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
        %7 = tensor.empty() : tensor<64x10xf32>
        %8 = tensor.empty() : tensor<64xf32>
        %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<64xf32>) -> tensor<64xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%4 : tensor<64x10xf32>) outs(%9 : tensor<64xf32>) {
        ^bb0(%in: f32, %out: f32):
          %12 = arith.negf %in : f32
          %13 = arith.addf %out, %12 : f32
          linalg.yield %13 : f32
        } -> tensor<64xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4, %10, %5, %6 : tensor<64x10xf32>, tensor<64xf32>, tensor<64xf32>, tensor<64x10xf32>) outs(%7 : tensor<64x10xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %in_2: f32, %out: f32):
          %12 = arith.divf %in_0, %in_1 : f32
          %13 = arith.addf %12, %cst : f32
          %14 = arith.mulf %13, %in_2 : f32
          %15 = arith.addf %in, %14 : f32
          linalg.yield %15 : f32
        } -> tensor<64x10xf32>
        iree_tensor_ext.dispatch.tensor.store %11, %3, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : tensor<64x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_96 {
    stream.executable.export public @main_dispatch_96_transpose_64x10_f16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_96_transpose_64x10_f16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c6144 = arith.constant 6144 : index
        %c64989696 = arith.constant 64989696 : index
        %0 = stream.binding.subspan %arg0[%c6144] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>>
        %1 = stream.binding.subspan %arg1[%c64989696] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<10x64xf16>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>> -> tensor<64x10xf16>
        %3 = tensor.empty() : tensor<10x64xf16>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<64x10xf16>) outs(%3 : tensor<10x64xf16>) {
        ^bb0(%in: f16, %out: f16):
          linalg.yield %in : f16
        } -> tensor<10x64xf16>
        iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [10, 64], strides = [1, 1] : tensor<10x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<10x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_97 {
    stream.executable.export public @main_dispatch_97_matmul_64x64x10_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_97_matmul_64x64x10_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c64987136 = arith.constant 64987136 : index
        %c0 = arith.constant 0 : index
        %0 = stream.binding.subspan %arg0[%c64987136] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %1 = stream.binding.subspan %arg1[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x64xf16>>
        %2 = stream.binding.subspan %arg2[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [10, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x64xf16>> -> tensor<10x64xf16>
        %5 = tensor.empty() : tensor<64x64xf16>
        %6 = tensor.empty() : tensor<64x64xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<64x64xf32>) -> tensor<64x64xf32>
        %8 = linalg.matmul ins(%3, %4 : tensor<64x10xf32>, tensor<10x64xf16>) outs(%7 : tensor<64x64xf32>) -> tensor<64x64xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<64x64xf32>) outs(%5 : tensor<64x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %10 = arith.truncf %in : f32 to f16
          linalg.yield %10 : f16
        } -> tensor<64x64xf16>
        iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : tensor<64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_98 {
    stream.executable.export public @main_dispatch_98_matmul_10x64x64_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_98_matmul_10x64x64_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c64987136 = arith.constant 64987136 : index
        %c64978944 = arith.constant 64978944 : index
        %c8192 = arith.constant 8192 : index
        %0 = stream.binding.subspan %arg0[%c64987136] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %1 = stream.binding.subspan %arg0[%c64978944] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
        %2 = stream.binding.subspan %arg1[%c8192] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<10x64xf16>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
        %5 = tensor.empty() : tensor<10x64xf16>
        %6 = tensor.empty() : tensor<10x64xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<10x64xf32>) -> tensor<10x64xf32>
        %8 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%3, %4 : tensor<64x10xf32>, tensor<64x64xf16>) outs(%7 : tensor<10x64xf32>) -> tensor<10x64xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<10x64xf32>) outs(%5 : tensor<10x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %10 = arith.truncf %in : f32 to f16
          linalg.yield %10 : f16
        } -> tensor<10x64xf16>
        iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [10, 64], strides = [1, 1] : tensor<10x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<10x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_99 {
    stream.executable.export public @main_dispatch_99_elementwise_transpose_10x64_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_99_elementwise_transpose_10x64_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c8192 = arith.constant 8192 : index
        %c421888 = arith.constant 421888 : index
        %0 = stream.binding.subspan %arg0[%c8192] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x64xf16>>
        %1 = stream.binding.subspan %arg1[%c421888] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [10, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x64xf16>> -> tensor<10x64xf16>
        %3 = tensor.empty() : tensor<64x10xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<10x64xf16>) outs(%3 : tensor<64x10xf32>) {
        ^bb0(%in: f16, %out: f32):
          %5 = arith.extf %in : f16 to f32
          linalg.yield %5 : f32
        } -> tensor<64x10xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : tensor<64x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_100 {
    stream.executable.export public @main_dispatch_100_matvec_like_64x64x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_100_matvec_like_64x64x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant -5.000000e-01 : f32
        %cst_0 = arith.constant 2.000000e+00 : f32
        %cst_1 = arith.constant 6.400000e+01 : f32
        %cst_2 = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %c63897600 = arith.constant 63897600 : index
        %c64962560 = arith.constant 64962560 : index
        %c64946176 = arith.constant 64946176 : index
        %c9472 = arith.constant 9472 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
        %1 = stream.binding.subspan %arg1[%c63897600] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
        %2 = stream.binding.subspan %arg1[%c64962560] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
        %3 = stream.binding.subspan %arg1[%c64946176] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
        %4 = stream.binding.subspan %arg2[%c9472] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
        %6 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>> -> tensor<64x64x64xf32>
        %7 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
        %9 = tensor.empty() : tensor<64x64x64xf32>
        %10 = tensor.empty() : tensor<64x64xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<64x64xf16>) outs(%10 : tensor<64x64xf32>) {
        ^bb0(%in: f16, %out: f32):
          %15 = arith.extf %in : f16 to f32
          %16 = arith.divf %15, %cst_1 : f32
          linalg.yield %16 : f32
        } -> tensor<64x64xf32>
        %12 = linalg.fill ins(%cst_2 : f32) outs(%10 : tensor<64x64xf32>) -> tensor<64x64xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%6, %11 : tensor<64x64x64xf32>, tensor<64x64xf32>) outs(%12 : tensor<64x64xf32>) {
        ^bb0(%in: f32, %in_3: f32, %out: f32):
          %15 = arith.mulf %in, %in_3 : f32
          %16 = arith.addf %out, %15 : f32
          linalg.yield %16 : f32
        } -> tensor<64x64xf32>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%11, %7, %13, %8, %6 : tensor<64x64xf32>, tensor<64x64xf32>, tensor<64x64xf32>, tensor<64x64xf32>, tensor<64x64x64xf32>) outs(%9 : tensor<64x64x64xf32>) {
        ^bb0(%in: f32, %in_3: f32, %in_4: f32, %in_5: f32, %in_6: f32, %out: f32):
          %15 = arith.divf %in_3, %in_5 : f32
          %16 = arith.mulf %15, %cst : f32
          %17 = arith.mulf %in_4, %16 : f32
          %18 = arith.mulf %in_6, %cst_0 : f32
          %19 = arith.divf %17, %cst_1 : f32
          %20 = arith.addf %19, %cst_2 : f32
          %21 = arith.mulf %20, %18 : f32
          %22 = arith.mulf %in, %in_3 : f32
          %23 = arith.addf %22, %21 : f32
          linalg.yield %23 : f32
        } -> tensor<64x64x64xf32>
        iree_tensor_ext.dispatch.tensor.store %14, %4, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_101 {
    stream.executable.export public @main_dispatch_101_reduction_4096x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_101_reduction_4096x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 6.400000e+01 : f32
        %cst_0 = arith.constant 0.000000e+00 : f32
        %c9472 = arith.constant 9472 : index
        %c424448 = arith.constant 424448 : index
        %0 = stream.binding.subspan %arg0[%c9472] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %1 = stream.binding.subspan %arg1[%c424448] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %3 = tensor.empty() : tensor<4096xf32>
        %4 = linalg.fill ins(%cst_0 : f32) outs(%3 : tensor<4096xf32>) -> tensor<4096xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%2 : tensor<4096x64xf32>) outs(%4 : tensor<4096xf32>) {
        ^bb0(%in: f32, %out: f32):
          %8 = arith.negf %in : f32
          %9 = arith.addf %out, %8 : f32
          linalg.yield %9 : f32
        } -> tensor<4096xf32>
        %6 = tensor.empty() : tensor<4096x64xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%2, %5 : tensor<4096x64xf32>, tensor<4096xf32>) outs(%6 : tensor<4096x64xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %8 = arith.divf %in_1, %cst : f32
          %9 = arith.addf %8, %cst_0 : f32
          %10 = arith.addf %in, %9 : f32
          linalg.yield %10 : f32
        } -> tensor<4096x64xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %1, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_102 {
    stream.executable.export public @main_dispatch_102_transpose_128x64_f16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_102_transpose_128x64_f16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32) {
        %c1473024 = arith.constant 1473024 : index
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = util.assume.int %0[<umin = 180224, umax = 180224, udiv = 180224>, <umin = 114688, umax = 114688, udiv = 114688>, <umin = 49152, umax = 49152, udiv = 49152>] : index
        %2 = stream.binding.subspan %arg0[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
        %3 = stream.binding.subspan %arg1[%c1473024] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf16>>
        %4 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
        %5 = tensor.empty() : tensor<64x128xf16>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<128x64xf16>) outs(%5 : tensor<64x128xf16>) {
        ^bb0(%in: f16, %out: f16):
          linalg.yield %in : f16
        } -> tensor<64x128xf16>
        iree_tensor_ext.dispatch.tensor.store %6, %3, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : tensor<64x128xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_103 {
    stream.executable.export public @main_dispatch_103_matmul_4096x128x64_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_103_matmul_4096x128x64_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: !stream.binding {stream.alignment = 64 : index}, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) {
        %c0 = arith.constant 0 : index
        %c424448 = arith.constant 424448 : index
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 1.000000e+00 : f32
        %cst_1 = arith.constant 5.000000e-01 : f32
        %cst_2 = arith.constant 0.797884583 : f32
        %cst_3 = arith.constant 3.000000e+00 : f32
        %cst_4 = arith.constant 4.471500e-02 : f32
        %0 = arith.index_castui %arg4 : i32 to index
        %1 = arith.index_castui %arg5 : i32 to index
        %2 = arith.index_castui %arg6 : i32 to index
        %3 = arith.index_castui %arg7 : i32 to index
        %4:4 = util.assume.int 
            %0[<umin = 60751872, umax = 60751872, udiv = 60751872>, <umin = 39649280, umax = 39649280, udiv = 39649280>, <umin = 18546688, umax = 18546688, udiv = 18546688>], 
            %1[<umin = 54460416, umax = 54460416, udiv = 54460416>, <umin = 33357824, umax = 33357824, udiv = 33357824>, <umin = 12255232, umax = 12255232, udiv = 12255232>], 
            %2[<umin = 58654720, umax = 58654720, udiv = 58654720>, <umin = 37552128, umax = 37552128, udiv = 37552128>, <umin = 16449536, umax = 16449536, udiv = 16449536>], 
            %3[<umin = 56557568, umax = 56557568, udiv = 56557568>, <umin = 35454976, umax = 35454976, udiv = 35454976>, <umin = 14352384, umax = 14352384, udiv = 14352384>]
          : index, index, index, index
        %5 = stream.binding.subspan %arg0[%c424448] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %6 = stream.binding.subspan %arg1[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
        %7 = stream.binding.subspan %arg2[%4#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
        %8 = stream.binding.subspan %arg2[%4#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
        %9 = stream.binding.subspan %arg2[%4#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
        %10 = stream.binding.subspan %arg2[%4#3] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
        %11 = stream.binding.subspan %arg3[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x128xf32>>
        %12 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %13 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
        %14 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
        %15 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
        %16 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
        %17 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
        %18 = tensor.empty() : tensor<4096x128xf32>
        %19 = linalg.fill ins(%cst : f32) outs(%18 : tensor<4096x128xf32>) -> tensor<4096x128xf32>
        %20 = linalg.matmul ins(%12, %13 : tensor<4096x64xf32>, tensor<64x128xf16>) outs(%19 : tensor<4096x128xf32>) -> tensor<4096x128xf32>
        %21 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%20, %14, %15, %16, %17 : tensor<4096x128xf32>, tensor<4096x128xf32>, tensor<4096x128xf32>, tensor<4096x128xf32>, tensor<4096x128xf32>) outs(%18 : tensor<4096x128xf32>) {
        ^bb0(%in: f32, %in_5: f32, %in_6: f32, %in_7: f32, %in_8: f32, %out: f32):
          %22 = arith.truncf %in : f32 to f16
          %23 = arith.extf %22 : f16 to f32
          %24 = arith.subf %cst_0, %in_7 : f32
          %25 = arith.mulf %in_6, %23 : f32
          %26 = arith.mulf %25, %cst_1 : f32
          %27 = arith.mulf %26, %24 : f32
          %28 = arith.mulf %27, %in_7 : f32
          %29 = arith.addf %27, %28 : f32
          %30 = arith.mulf %29, %cst_2 : f32
          %31 = arith.mulf %in_8, %cst_3 : f32
          %32 = arith.mulf %30, %cst_4 : f32
          %33 = arith.mulf %23, %in_5 : f32
          %34 = arith.mulf %32, %31 : f32
          %35 = arith.addf %33, %30 : f32
          %36 = arith.addf %35, %34 : f32
          linalg.yield %36 : f32
        } -> tensor<4096x128xf32>
        iree_tensor_ext.dispatch.tensor.store %21, %11, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : tensor<4096x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x128xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_104 {
    stream.executable.export public @main_dispatch_104_transpose_4096x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_104_transpose_4096x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 424448, umax = 424448, udiv = 424448>, <umin = 424448, umax = 424448, udiv = 424448>, <umin = 424448, umax = 424448, udiv = 424448>, <umin = 424448, umax = 424448, udiv = 424448>, <umin = 424448, umax = 424448, udiv = 424448>, <umin = 424448, umax = 424448, udiv = 424448>, <umin = 1572864, umax = 1572864, udiv = 1572864>], 
            %1[<umin = 0, umax = 0>, <umin = 524288, umax = 524288, udiv = 524288>, <umin = 0, umax = 0>, <umin = 524288, umax = 524288, udiv = 524288>, <umin = 0, umax = 0>, <umin = 524288, umax = 524288, udiv = 524288>, <umin = 2621440, umax = 2621440, udiv = 2621440>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4096xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %6 = tensor.empty() : tensor<64x4096xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<4096x64xf32>) outs(%6 : tensor<64x4096xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<64x4096xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : tensor<64x4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4096xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_105 {
    stream.executable.export public @main_dispatch_105_matmul_64x128x4096_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_105_matmul_64x128x4096_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32) {
        %c1048576 = arith.constant 1048576 : index
        %c0 = arith.constant 0 : index
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = util.assume.int %0[<umin = 62849024, umax = 62849024, udiv = 62849024>, <umin = 41746432, umax = 41746432, udiv = 41746432>, <umin = 20643840, umax = 20643840, udiv = 20643840>] : index
        %2 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf16>>
        %4 = stream.binding.subspan %arg2[%c1048576] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf16>>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>> -> tensor<64x4096xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf16>> -> tensor<4096x128xf16>
        %7 = tensor.empty() : tensor<64x128xf16>
        %8 = tensor.empty() : tensor<64x128xf32>
        %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<64x128xf32>) -> tensor<64x128xf32>
        %10 = linalg.matmul ins(%5, %6 : tensor<64x4096xf32>, tensor<4096x128xf16>) outs(%9 : tensor<64x128xf32>) -> tensor<64x128xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10 : tensor<64x128xf32>) outs(%7 : tensor<64x128xf16>) {
        ^bb0(%in: f32, %out: f16):
          %12 = arith.truncf %in : f32 to f16
          linalg.yield %12 : f16
        } -> tensor<64x128xf16>
        iree_tensor_ext.dispatch.tensor.store %11, %4, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : tensor<64x128xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_106 {
    stream.executable.export public @main_dispatch_106_elementwise_transpose_64x128_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_106_elementwise_transpose_64x128_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32) {
        %c1048576 = arith.constant 1048576 : index
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = util.assume.int %0[<umin = 2486272, umax = 2486272, udiv = 2486272>, <umin = 2355200, umax = 2355200, udiv = 2355200>, <umin = 2224128, umax = 2224128, udiv = 2224128>] : index
        %2 = stream.binding.subspan %arg0[%c1048576] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf32>>
        %4 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
        %5 = tensor.empty() : tensor<128x64xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<64x128xf16>) outs(%5 : tensor<128x64xf32>) {
        ^bb0(%in: f16, %out: f32):
          %7 = arith.extf %in : f16 to f32
          linalg.yield %7 : f32
        } -> tensor<128x64xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %3, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : tensor<128x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_107 {
    stream.executable.export public @main_dispatch_107_transpose_64x128_f16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_107_transpose_64x128_f16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32) {
        %c2521600 = arith.constant 2521600 : index
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = util.assume.int %0[<umin = 163840, umax = 163840, udiv = 163840>, <umin = 98304, umax = 98304, udiv = 98304>, <umin = 32768, umax = 32768, udiv = 32768>] : index
        %2 = stream.binding.subspan %arg0[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
        %3 = stream.binding.subspan %arg1[%c2521600] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
        %4 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
        %5 = tensor.empty() : tensor<128x64xf16>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<64x128xf16>) outs(%5 : tensor<128x64xf16>) {
        ^bb0(%in: f16, %out: f16):
          linalg.yield %in : f16
        } -> tensor<128x64xf16>
        iree_tensor_ext.dispatch.tensor.store %6, %3, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : tensor<128x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_108 {
    stream.executable.export public @main_dispatch_108_matmul_4096x64x128_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_108_matmul_4096x64x128_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c0 = arith.constant 0 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
        %1 = stream.binding.subspan %arg1[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
        %2 = stream.binding.subspan %arg2[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
        %5 = tensor.empty() : tensor<4096x64xf16>
        %6 = tensor.empty() : tensor<4096x64xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %8 = linalg.matmul ins(%3, %4 : tensor<4096x128xf32>, tensor<128x64xf16>) outs(%7 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<4096x64xf32>) outs(%5 : tensor<4096x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %10 = arith.truncf %in : f32 to f16
          linalg.yield %10 : f16
        } -> tensor<4096x64xf16>
        iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_109 {
    stream.executable.export public @main_dispatch_109_transpose_4096x128_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_109_transpose_4096x128_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c0 = arith.constant 0 : index
        %c524288 = arith.constant 524288 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
        %1 = stream.binding.subspan %arg1[%c524288] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4096xf32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
        %3 = tensor.empty() : tensor<128x4096xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<4096x128xf32>) outs(%3 : tensor<128x4096xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<128x4096xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [128, 4096], strides = [1, 1] : tensor<128x4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4096xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_110 {
    stream.executable.export public @main_dispatch_110_matmul_128x64x4096_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_110_matmul_128x64x4096_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32) {
        %c2621440 = arith.constant 2621440 : index
        %c524288 = arith.constant 524288 : index
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = util.assume.int %0[<umin = 53936128, umax = 53936128, udiv = 53936128>, <umin = 32833536, umax = 32833536, udiv = 32833536>, <umin = 11730944, umax = 11730944, udiv = 11730944>] : index
        %2 = stream.binding.subspan %arg0[%c524288] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4096xf32>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
        %4 = stream.binding.subspan %arg2[%c2621440] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [128, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4096xf32>> -> tensor<128x4096xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
        %7 = tensor.empty() : tensor<128x64xf16>
        %8 = tensor.empty() : tensor<128x64xf32>
        %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<128x64xf32>) -> tensor<128x64xf32>
        %10 = linalg.matmul ins(%5, %6 : tensor<128x4096xf32>, tensor<4096x64xf16>) outs(%9 : tensor<128x64xf32>) -> tensor<128x64xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10 : tensor<128x64xf32>) outs(%7 : tensor<128x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %12 = arith.truncf %in : f32 to f16
          linalg.yield %12 : f16
        } -> tensor<128x64xf16>
        iree_tensor_ext.dispatch.tensor.store %11, %4, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : tensor<128x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_111 {
    stream.executable.export public @main_dispatch_111_elementwise_transpose_128x64_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_111_elementwise_transpose_128x64_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32) {
        %c2621440 = arith.constant 2621440 : index
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = util.assume.int %0[<umin = 356352, umax = 356352, udiv = 356352>, <umin = 225280, umax = 225280, udiv = 225280>, <umin = 94208, umax = 94208, udiv = 94208>] : index
        %2 = stream.binding.subspan %arg0[%c2621440] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf32>>
        %4 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
        %5 = tensor.empty() : tensor<64x128xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<128x64xf16>) outs(%5 : tensor<64x128xf32>) {
        ^bb0(%in: f16, %out: f32):
          %7 = arith.extf %in : f16 to f32
          linalg.yield %7 : f32
        } -> tensor<64x128xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %3, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : tensor<64x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_112 {
    stream.executable.export public @main_dispatch_112_matvec_like_4096x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_112_matvec_like_4096x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32, %arg4: i32, %arg5: i32) {
        %c524288 = arith.constant 524288 : index
        %c0 = arith.constant 0 : index
        %cst = arith.constant -5.000000e-01 : f32
        %cst_0 = arith.constant 2.000000e+00 : f32
        %cst_1 = arith.constant 6.400000e+01 : f32
        %cst_2 = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = arith.index_castui %arg4 : i32 to index
        %2 = arith.index_castui %arg5 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 52854784, umax = 52854784, udiv = 52854784>, <umin = 42795008, umax = 42795008, udiv = 42795008>, <umin = 31752192, umax = 31752192, udiv = 31752192>, <umin = 21692416, umax = 21692416, udiv = 21692416>, <umin = 10649600, umax = 10649600, udiv = 10649600>, <umin = 589824, umax = 589824, udiv = 589824>], 
            %1[<umin = 53919744, umax = 53919744, udiv = 53919744>, <umin = 43859968, umax = 43859968, udiv = 43859968>, <umin = 32817152, umax = 32817152, udiv = 32817152>, <umin = 22757376, umax = 22757376, udiv = 22757376>, <umin = 11714560, umax = 11714560, udiv = 11714560>, <umin = 1654784, umax = 1654784, udiv = 1654784>], 
            %2[<umin = 53903360, umax = 53903360, udiv = 53903360>, <umin = 43843584, umax = 43843584, udiv = 43843584>, <umin = 32800768, umax = 32800768, udiv = 32800768>, <umin = 22740992, umax = 22740992, udiv = 22740992>, <umin = 11698176, umax = 11698176, udiv = 11698176>, <umin = 1638400, umax = 1638400, udiv = 1638400>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
        %5 = stream.binding.subspan %arg1[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %6 = stream.binding.subspan %arg1[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
        %7 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
        %8 = stream.binding.subspan %arg2[%c524288] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        %9 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
        %10 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %11 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
        %12 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
        %13 = tensor.empty() : tensor<4096x64xf32>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%9 : tensor<4096x64xf16>) outs(%13 : tensor<4096x64xf32>) {
        ^bb0(%in: f16, %out: f32):
          %19 = arith.extf %in : f16 to f32
          linalg.yield %19 : f32
        } -> tensor<4096x64xf32>
        %15 = tensor.empty() : tensor<4096xf32>
        %16 = linalg.fill ins(%cst_2 : f32) outs(%15 : tensor<4096xf32>) -> tensor<4096xf32>
        %17 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%10, %14 : tensor<4096x64xf32>, tensor<4096x64xf32>) outs(%16 : tensor<4096xf32>) {
        ^bb0(%in: f32, %in_3: f32, %out: f32):
          %19 = arith.mulf %in, %in_3 : f32
          %20 = arith.addf %out, %19 : f32
          linalg.yield %20 : f32
        } -> tensor<4096xf32>
        %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%14, %11, %17, %12, %10 : tensor<4096x64xf32>, tensor<4096xf32>, tensor<4096xf32>, tensor<4096xf32>, tensor<4096x64xf32>) outs(%13 : tensor<4096x64xf32>) {
        ^bb0(%in: f32, %in_3: f32, %in_4: f32, %in_5: f32, %in_6: f32, %out: f32):
          %19 = arith.divf %in_3, %in_5 : f32
          %20 = arith.mulf %19, %cst : f32
          %21 = arith.mulf %in_4, %20 : f32
          %22 = arith.mulf %in_6, %cst_0 : f32
          %23 = arith.divf %21, %cst_1 : f32
          %24 = arith.addf %23, %cst_2 : f32
          %25 = arith.mulf %24, %22 : f32
          %26 = arith.mulf %in, %in_3 : f32
          %27 = arith.addf %26, %25 : f32
          linalg.yield %27 : f32
        } -> tensor<4096x64xf32>
        iree_tensor_ext.dispatch.tensor.store %18, %8, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_113 {
    stream.executable.export public @main_dispatch_113_reduction_4096x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_113_reduction_4096x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32) {
        %c424448 = arith.constant 424448 : index
        %c524288 = arith.constant 524288 : index
        %cst = arith.constant 6.400000e+01 : f32
        %cst_0 = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = util.assume.int %0[<umin = 424448, umax = 424448, udiv = 424448>, <umin = 424448, umax = 424448, udiv = 424448>, <umin = 424448, umax = 424448, udiv = 424448>, <umin = 424448, umax = 424448, udiv = 424448>, <umin = 424448, umax = 424448, udiv = 424448>, <umin = 1572864, umax = 1572864, udiv = 1572864>] : index
        %2 = stream.binding.subspan %arg0[%c524288] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %3 = stream.binding.subspan %arg1[%c424448] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %4 = stream.binding.subspan %arg2[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %7 = tensor.empty() : tensor<4096xf32>
        %8 = linalg.fill ins(%cst_0 : f32) outs(%7 : tensor<4096xf32>) -> tensor<4096xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%5 : tensor<4096x64xf32>) outs(%8 : tensor<4096xf32>) {
        ^bb0(%in: f32, %out: f32):
          %12 = arith.negf %in : f32
          %13 = arith.addf %out, %12 : f32
          linalg.yield %13 : f32
        } -> tensor<4096xf32>
        %10 = tensor.empty() : tensor<4096x64xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%6, %5, %9 : tensor<4096x64xf32>, tensor<4096x64xf32>, tensor<4096xf32>) outs(%10 : tensor<4096x64xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32):
          %12 = arith.divf %in_2, %cst : f32
          %13 = arith.addf %12, %cst_0 : f32
          %14 = arith.addf %in, %in_1 : f32
          %15 = arith.addf %14, %13 : f32
          linalg.yield %15 : f32
        } -> tensor<4096x64xf32>
        iree_tensor_ext.dispatch.tensor.store %11, %4, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_114 {
    stream.executable.export public @main_dispatch_114_transpose_64x64_f16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_114_transpose_64x64_f16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32) {
        %c1473024 = arith.constant 1473024 : index
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = util.assume.int %0[<umin = 155648, umax = 155648, udiv = 155648>, <umin = 90112, umax = 90112, udiv = 90112>, <umin = 24576, umax = 24576, udiv = 24576>] : index
        %2 = stream.binding.subspan %arg0[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
        %3 = stream.binding.subspan %arg1[%c1473024] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
        %4 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
        %5 = tensor.empty() : tensor<64x64xf16>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<64x64xf16>) outs(%5 : tensor<64x64xf16>) {
        ^bb0(%in: f16, %out: f16):
          linalg.yield %in : f16
        } -> tensor<64x64xf16>
        iree_tensor_ext.dispatch.tensor.store %6, %3, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : tensor<64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_115 {
    stream.executable.export public @main_dispatch_115_matmul_4096x64x64_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_115_matmul_4096x64x64_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c424448 = arith.constant 424448 : index
        %c0 = arith.constant 0 : index
        %0 = stream.binding.subspan %arg0[%c424448] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %1 = stream.binding.subspan %arg1[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
        %2 = stream.binding.subspan %arg2[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
        %5 = tensor.empty() : tensor<4096x64xf16>
        %6 = tensor.empty() : tensor<4096x64xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %8 = linalg.matmul ins(%3, %4 : tensor<4096x64xf32>, tensor<64x64xf16>) outs(%7 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<4096x64xf32>) outs(%5 : tensor<4096x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %10 = arith.truncf %in : f32 to f16
          linalg.yield %10 : f16
        } -> tensor<4096x64xf16>
        iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_117 {
    stream.executable.export public @main_dispatch_117_matmul_64x64x4096_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_117_matmul_64x64x4096_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32) {
        %c1572864 = arith.constant 1572864 : index
        %c524288 = arith.constant 524288 : index
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = util.assume.int %0[<umin = 52330496, umax = 52330496, udiv = 52330496>, <umin = 31227904, umax = 31227904, udiv = 31227904>, <umin = 10125312, umax = 10125312, udiv = 10125312>] : index
        %2 = stream.binding.subspan %arg0[%c524288] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
        %4 = stream.binding.subspan %arg2[%c1572864] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>> -> tensor<64x4096xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
        %7 = tensor.empty() : tensor<64x64xf16>
        %8 = tensor.empty() : tensor<64x64xf32>
        %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<64x64xf32>) -> tensor<64x64xf32>
        %10 = linalg.matmul ins(%5, %6 : tensor<64x4096xf32>, tensor<4096x64xf16>) outs(%9 : tensor<64x64xf32>) -> tensor<64x64xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10 : tensor<64x64xf32>) outs(%7 : tensor<64x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %12 = arith.truncf %in : f32 to f16
          linalg.yield %12 : f16
        } -> tensor<64x64xf16>
        iree_tensor_ext.dispatch.tensor.store %11, %4, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : tensor<64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_118 {
    stream.executable.export public @main_dispatch_118_elementwise_transpose_64x64_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_118_elementwise_transpose_64x64_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32) {
        %c1572864 = arith.constant 1572864 : index
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = util.assume.int %0[<umin = 339968, umax = 339968, udiv = 339968>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 77824, umax = 77824, udiv = 77824>] : index
        %2 = stream.binding.subspan %arg0[%c1572864] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf32>>
        %4 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
        %5 = tensor.empty() : tensor<64x64xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<64x64xf16>) outs(%5 : tensor<64x64xf32>) {
        ^bb0(%in: f16, %out: f32):
          %7 = arith.extf %in : f16 to f32
          linalg.yield %7 : f32
        } -> tensor<64x64xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %3, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : tensor<64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_119 {
    stream.executable.export public @main_dispatch_119_transpose_64x64x4x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_119_transpose_64x64x4x16_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c0 = arith.constant 0 : index
        %c524288 = arith.constant 524288 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x4x16xf16>>
        %1 = stream.binding.subspan %arg1[%c524288] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0, 0], sizes = [64, 64, 4, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x4x16xf16>> -> tensor<64x64x4x16xf16>
        %3 = tensor.empty() : tensor<64x4x64x16xf32>
        %4 = tensor.empty() : tensor<64x64x4x16xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2 : tensor<64x64x4x16xf16>) outs(%4 : tensor<64x64x4x16xf32>) {
        ^bb0(%in: f16, %out: f32):
          %7 = arith.extf %in : f16 to f32
          linalg.yield %7 : f32
        } -> tensor<64x64x4x16xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%5 : tensor<64x64x4x16xf32>) outs(%3 : tensor<64x4x64x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<64x4x64x16xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %1, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<64x4x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_120 {
    stream.executable.export public @main_dispatch_120_transpose_64x64x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_120_transpose_64x64x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c0 = arith.constant 0 : index
        %c1581056 = arith.constant 1581056 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf16>>
        %1 = stream.binding.subspan %arg1[%c1581056] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf16>> -> tensor<64x64x64xf16>
        %3 = tensor.empty() : tensor<64x64x64xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%2 : tensor<64x64x64xf16>) outs(%3 : tensor<64x64x64xf32>) {
        ^bb0(%in: f16, %out: f32):
          %6 = arith.extf %in : f16 to f32
          linalg.yield %6 : f32
        } -> tensor<64x64x64xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%4 : tensor<64x64x64xf32>) outs(%3 : tensor<64x64x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<64x64x64xf32>
        iree_tensor_ext.dispatch.tensor.store %5, %1, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_121 {
    stream.executable.export public @main_dispatch_121_batch_matmul_256x16x64x64_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_121_batch_matmul_256x16x64x64_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32) {
        %c0 = arith.constant 0 : index
        %c1581056 = arith.constant 1581056 : index
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = util.assume.int %0[<umin = 50233344, umax = 50233344, udiv = 50233344>, <umin = 29130752, umax = 29130752, udiv = 29130752>, <umin = 8028160, umax = 8028160, udiv = 8028160>] : index
        %2 = stream.binding.subspan %arg0[%c1581056] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf32>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>>
        %4 = stream.binding.subspan %arg2[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x16x64xf16>>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf32>> -> tensor<256x16x64xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>> -> tensor<256x64x64xf16>
        %7 = tensor.empty() : tensor<256x16x64xf16>
        %8 = tensor.empty() : tensor<256x16x64xf32>
        %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<256x16x64xf32>) -> tensor<256x16x64xf32>
        %10 = linalg.batch_matmul ins(%5, %6 : tensor<256x16x64xf32>, tensor<256x64x64xf16>) outs(%9 : tensor<256x16x64xf32>) -> tensor<256x16x64xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%10 : tensor<256x16x64xf32>) outs(%7 : tensor<256x16x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %12 = arith.truncf %in : f32 to f16
          linalg.yield %12 : f16
        } -> tensor<256x16x64xf16>
        iree_tensor_ext.dispatch.tensor.store %11, %4, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : tensor<256x16x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x16x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_123 {
    stream.executable.export public @main_dispatch_123_batch_matmul_256x64x64x16_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_123_batch_matmul_256x64x64x16_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c524288 = arith.constant 524288 : index
        %c2629632 = arith.constant 2629632 : index
        %c3153920 = arith.constant 3153920 : index
        %0 = stream.binding.subspan %arg0[%c524288] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf32>>
        %1 = stream.binding.subspan %arg0[%c2629632] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>>
        %2 = stream.binding.subspan %arg1[%c3153920] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf16>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf32>> -> tensor<256x64x16xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>> -> tensor<256x16x64xf16>
        %5 = tensor.empty() : tensor<256x64x64xf16>
        %6 = tensor.empty() : tensor<256x64x64xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<256x64x64xf32>) -> tensor<256x64x64xf32>
        %8 = linalg.batch_matmul ins(%3, %4 : tensor<256x64x16xf32>, tensor<256x16x64xf16>) outs(%7 : tensor<256x64x64xf32>) -> tensor<256x64x64xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%8 : tensor<256x64x64xf32>) outs(%5 : tensor<256x64x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %10 = arith.truncf %in : f32 to f16
          linalg.yield %10 : f16
        } -> tensor<256x64x64xf16>
        iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : tensor<256x64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_124 {
    stream.executable.export public @main_dispatch_124_elementwise_transpose_256x16x64_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_124_elementwise_transpose_256x16x64_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c0 = arith.constant 0 : index
        %c7348224 = arith.constant 7348224 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>>
        %1 = stream.binding.subspan %arg1[%c7348224] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>> -> tensor<256x16x64xf16>
        %3 = tensor.empty() : tensor<256x64x16xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%2 : tensor<256x16x64xf16>) outs(%3 : tensor<256x64x16xf32>) {
        ^bb0(%in: f16, %out: f32):
          %5 = arith.extf %in : f16 to f32
          linalg.yield %5 : f32
        } -> tensor<256x64x16xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : tensor<256x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_125 {
    stream.executable.export public @main_dispatch_125_elementwise_16384x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_125_elementwise_16384x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32) {
        %c8396800 = arith.constant 8396800 : index
        %c3153920 = arith.constant 3153920 : index
        %cst = arith.constant 1.000000e+00 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = util.assume.int %0[<umin = 50167808, umax = 50167808, udiv = 50167808>, <umin = 29065216, umax = 29065216, udiv = 29065216>, <umin = 7962624, umax = 7962624, udiv = 7962624>] : index
        %2 = stream.binding.subspan %arg0[%c3153920] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf16>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384xf32>>
        %4 = stream.binding.subspan %arg2[%c8396800] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x64xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [16384, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf16>> -> tensor<16384x64xf16>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0], sizes = [16384], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384xf32>> -> tensor<16384xf32>
        %7 = tensor.empty() : tensor<16384x64xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<16384x64xf16>) outs(%7 : tensor<16384x64xf32>) {
        ^bb0(%in: f16, %out: f32):
          %10 = arith.extf %in : f16 to f32
          linalg.yield %10 : f32
        } -> tensor<16384x64xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8, %6 : tensor<16384x64xf32>, tensor<16384xf32>) outs(%7 : tensor<16384x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %10 = arith.mulf %in_0, %in_0 : f32
          %11 = arith.divf %cst, %10 : f32
          %12 = arith.mulf %in, %11 : f32
          linalg.yield %12 : f32
        } -> tensor<16384x64xf32>
        iree_tensor_ext.dispatch.tensor.store %9, %4, offsets = [0, 0], sizes = [16384, 64], strides = [1, 1] : tensor<16384x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_126 {
    stream.executable.export public @main_dispatch_126_matvec_like_256x64x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_126_matvec_like_256x64x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: !stream.binding {stream.alignment = 64 : index}, %arg4: i32, %arg5: i32) {
        %c16785408 = arith.constant 16785408 : index
        %c12591104 = arith.constant 12591104 : index
        %c8396800 = arith.constant 8396800 : index
        %c3153920 = arith.constant 3153920 : index
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 4.000000e+00 : f32
        %0 = arith.index_castui %arg4 : i32 to index
        %1 = arith.index_castui %arg5 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 45973504, umax = 45973504, udiv = 45973504>, <umin = 24870912, umax = 24870912, udiv = 24870912>, <umin = 3768320, umax = 3768320, udiv = 3768320>], 
            %1[<umin = 50167808, umax = 50167808, udiv = 50167808>, <umin = 29065216, umax = 29065216, udiv = 29065216>, <umin = 7962624, umax = 7962624, udiv = 7962624>]
          : index, index
        %3 = stream.binding.subspan %arg0[%c3153920] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>>
        %4 = stream.binding.subspan %arg0[%c8396800] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>>
        %5 = stream.binding.subspan %arg1[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>>
        %6 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64xf32>>
        %7 = stream.binding.subspan %arg2[%c12591104] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
        %8 = stream.binding.subspan %arg3[%c16785408] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
        %9 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>> -> tensor<256x64x64xf16>
        %10 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>> -> tensor<256x64x64xf32>
        %11 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>> -> tensor<256x64x64xf32>
        %12 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [256, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64xf32>> -> tensor<256x64xf32>
        %13 = tensor.empty() : tensor<256x64x64xf32>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%9 : tensor<256x64x64xf16>) outs(%13 : tensor<256x64x64xf32>) {
        ^bb0(%in: f16, %out: f32):
          %19 = arith.extf %in : f16 to f32
          linalg.yield %19 : f32
        } -> tensor<256x64x64xf32>
        %15 = tensor.empty() : tensor<256x64xf32>
        %16 = linalg.fill ins(%cst : f32) outs(%15 : tensor<256x64xf32>) -> tensor<256x64xf32>
        %17 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<256x64x64xf32>, tensor<256x64x64xf32>) outs(%16 : tensor<256x64xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %19 = arith.mulf %in, %in_1 : f32
          %20 = arith.addf %out, %19 : f32
          linalg.yield %20 : f32
        } -> tensor<256x64xf32>
        %18:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%14, %12, %17, %11 : tensor<256x64x64xf32>, tensor<256x64xf32>, tensor<256x64xf32>, tensor<256x64x64xf32>) outs(%13, %13 : tensor<256x64x64xf32>, tensor<256x64x64xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %in_3: f32, %out: f32, %out_4: f32):
          %19 = arith.negf %in_2 : f32
          %20 = arith.addf %19, %cst : f32
          %21 = arith.divf %in, %in_1 : f32
          %22 = arith.addf %21, %20 : f32
          %23 = arith.mulf %22, %in_3 : f32
          %24 = arith.divf %23, %cst_0 : f32
          linalg.yield %24, %24 : f32, f32
        } -> (tensor<256x64x64xf32>, tensor<256x64x64xf32>)
        iree_tensor_ext.dispatch.tensor.store %18#0, %7, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : tensor<256x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
        iree_tensor_ext.dispatch.tensor.store %18#1, %8, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : tensor<256x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_127 {
    stream.executable.export public @main_dispatch_127_batch_matmul_256x64x16x64_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_127_batch_matmul_256x64x16x64_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32, %arg4: i32, %arg5: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = arith.index_castui %arg4 : i32 to index
        %2 = arith.index_castui %arg5 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 16785408, umax = 16785408, udiv = 16785408>, <umin = 12591104, umax = 12591104, udiv = 12591104>, <umin = 16785408, umax = 16785408, udiv = 16785408>, <umin = 12591104, umax = 12591104, udiv = 12591104>, <umin = 16785408, umax = 16785408, udiv = 16785408>, <umin = 12591104, umax = 12591104, udiv = 12591104>], 
            %1[<umin = 44400640, umax = 44400640, udiv = 44400640>, <umin = 44924928, umax = 44924928, udiv = 44924928>, <umin = 23298048, umax = 23298048, udiv = 23298048>, <umin = 23822336, umax = 23822336, udiv = 23822336>, <umin = 2195456, umax = 2195456, udiv = 2195456>, <umin = 2719744, umax = 2719744, udiv = 2719744>], 
            %2[<umin = 8396800, umax = 8396800, udiv = 8396800>, <umin = 12066816, umax = 12066816, udiv = 12066816>, <umin = 8396800, umax = 8396800, udiv = 8396800>, <umin = 12066816, umax = 12066816, udiv = 12066816>, <umin = 8396800, umax = 8396800, udiv = 8396800>, <umin = 12066816, umax = 12066816, udiv = 12066816>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>>
        %5 = stream.binding.subspan %arg1[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>>
        %6 = stream.binding.subspan %arg2[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf16>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>> -> tensor<256x64x64xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>> -> tensor<256x64x16xf16>
        %9 = tensor.empty() : tensor<256x64x16xf16>
        %10 = tensor.empty() : tensor<256x64x16xf32>
        %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<256x64x16xf32>) -> tensor<256x64x16xf32>
        %12 = linalg.batch_matmul ins(%7, %8 : tensor<256x64x64xf32>, tensor<256x64x16xf16>) outs(%11 : tensor<256x64x16xf32>) -> tensor<256x64x16xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%12 : tensor<256x64x16xf32>) outs(%9 : tensor<256x64x16xf16>) {
        ^bb0(%in: f32, %out: f16):
          %14 = arith.truncf %in : f32 to f16
          linalg.yield %14 : f16
        } -> tensor<256x64x16xf16>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : tensor<256x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_128 {
    stream.executable.export public @main_dispatch_128_elementwise_262144_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_128_elementwise_262144_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 8396800, umax = 8396800, udiv = 8396800>, <umin = 12066816, umax = 12066816, udiv = 12066816>, <umin = 8396800, umax = 8396800, udiv = 8396800>, <umin = 12066816, umax = 12066816, udiv = 12066816>, <umin = 8396800, umax = 8396800, udiv = 8396800>, <umin = 12066816, umax = 12066816, udiv = 12066816>], 
            %1[<umin = 9969664, umax = 9969664, udiv = 9969664>, <umin = 0, umax = 0>, <umin = 9969664, umax = 9969664, udiv = 9969664>, <umin = 0, umax = 0>, <umin = 9969664, umax = 9969664, udiv = 9969664>, <umin = 0, umax = 0>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf16>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0], sizes = [262144], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf16>> -> tensor<262144xf16>
        %6 = tensor.empty() : tensor<262144xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%5 : tensor<262144xf16>) outs(%6 : tensor<262144xf32>) {
        ^bb0(%in: f16, %out: f32):
          %8 = arith.extf %in : f16 to f32
          linalg.yield %8 : f32
        } -> tensor<262144xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0], sizes = [262144], strides = [1] : tensor<262144xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_131 {
    stream.executable.export public @main_dispatch_131_elementwise_transpose_3x64x4x64x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_131_elementwise_transpose_3x64x4x64x16_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}) {
        %c5251072 = arith.constant 5251072 : index
        %c8921088 = arith.constant 8921088 : index
        %c0 = arith.constant 0 : index
        %c424448 = arith.constant 424448 : index
        %c3570176 = arith.constant 3570176 : index
        %0 = stream.binding.subspan %arg0[%c5251072] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
        %1 = stream.binding.subspan %arg0[%c8921088] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
        %2 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
        %3 = stream.binding.subspan %arg1[%c424448] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x64x4x64x16xf32>>
        %4 = stream.binding.subspan %arg2[%c3570176] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x3x4x16xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0, 0, 0], sizes = [3, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<3x64x4x64x16xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0, 0, 0], sizes = [3, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<3x64x4x64x16xf32>
        %7 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0, 0, 0, 0], sizes = [3, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<3x64x4x64x16xf32>
        %8 = tensor.empty() : tensor<64x64x3x4x16xf32>
        %9 = tensor.empty() : tensor<3x64x4x64x16xf32>
        %10:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d1, d3, d0, d2, d4)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%5, %6, %7 : tensor<3x64x4x64x16xf32>, tensor<3x64x4x64x16xf32>, tensor<3x64x4x64x16xf32>) outs(%9, %8 : tensor<3x64x4x64x16xf32>, tensor<64x64x3x4x16xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32, %out_2: f32):
          %11 = arith.addf %in, %in_0 : f32
          %12 = arith.addf %11, %in_1 : f32
          linalg.yield %12, %12 : f32, f32
        } -> (tensor<3x64x4x64x16xf32>, tensor<64x64x3x4x16xf32>)
        iree_tensor_ext.dispatch.tensor.store %10#0, %3, offsets = [0, 0, 0, 0, 0], sizes = [3, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : tensor<3x64x4x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x64x4x64x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %10#1, %4, offsets = [0, 0, 0, 0, 0], sizes = [64, 64, 3, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<64x64x3x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x3x4x16xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_132 {
    stream.executable.export public @main_dispatch_132_transpose_64x192_f16 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_132_transpose_64x192_f16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32) {
        %c6715904 = arith.constant 6715904 : index
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = util.assume.int %0[<umin = 131072, umax = 131072, udiv = 131072>, <umin = 65536, umax = 65536, udiv = 65536>, <umin = 0, umax = 0>] : index
        %2 = stream.binding.subspan %arg0[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>>
        %3 = stream.binding.subspan %arg1[%c6715904] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192x64xf16>>
        %4 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>> -> tensor<64x192xf16>
        %5 = tensor.empty() : tensor<192x64xf16>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<64x192xf16>) outs(%5 : tensor<192x64xf16>) {
        ^bb0(%in: f16, %out: f16):
          linalg.yield %in : f16
        } -> tensor<192x64xf16>
        iree_tensor_ext.dispatch.tensor.store %6, %3, offsets = [0, 0], sizes = [192, 64], strides = [1, 1] : tensor<192x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_133 {
    stream.executable.export public @main_dispatch_133_matmul_4096x64x192_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_133_matmul_4096x64x192_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c3570176 = arith.constant 3570176 : index
        %c0 = arith.constant 0 : index
        %0 = stream.binding.subspan %arg0[%c3570176] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x192xf32>>
        %1 = stream.binding.subspan %arg1[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x64xf16>>
        %2 = stream.binding.subspan %arg2[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [4096, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x192xf32>> -> tensor<4096x192xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x64xf16>> -> tensor<192x64xf16>
        %5 = tensor.empty() : tensor<4096x64xf16>
        %6 = tensor.empty() : tensor<4096x64xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %8 = linalg.matmul ins(%3, %4 : tensor<4096x192xf32>, tensor<192x64xf16>) outs(%7 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<4096x64xf32>) outs(%5 : tensor<4096x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %10 = arith.truncf %in : f32 to f16
          linalg.yield %10 : f16
        } -> tensor<4096x64xf16>
        iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_134 {
    stream.executable.export public @main_dispatch_134_transpose_3x64x4x64x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_134_transpose_3x64x4x64x16_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c424448 = arith.constant 424448 : index
        %c524288 = arith.constant 524288 : index
        %0 = stream.binding.subspan %arg0[%c424448] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
        %1 = stream.binding.subspan %arg1[%c524288] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x4x16x64x64xf32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0, 0, 0], sizes = [3, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<3x64x4x64x16xf32>
        %3 = tensor.empty() : tensor<3x4x16x64x64xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%2 : tensor<3x64x4x64x16xf32>) outs(%3 : tensor<3x4x16x64x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<3x4x16x64x64xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0, 0, 0, 0], sizes = [3, 4, 16, 64, 64], strides = [1, 1, 1, 1, 1] : tensor<3x4x16x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x4x16x64x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_135 {
    stream.executable.export public @main_dispatch_135_matmul_192x64x4096_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_135_matmul_192x64x4096_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32) {
        %c3670016 = arith.constant 3670016 : index
        %c524288 = arith.constant 524288 : index
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = util.assume.int %0[<umin = 43876352, umax = 43876352, udiv = 43876352>, <umin = 22773760, umax = 22773760, udiv = 22773760>, <umin = 1671168, umax = 1671168, udiv = 1671168>] : index
        %2 = stream.binding.subspan %arg0[%c524288] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x4096xf32>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
        %4 = stream.binding.subspan %arg2[%c3670016] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192x64xf16>>
        %5 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [192, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x4096xf32>> -> tensor<192x4096xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
        %7 = tensor.empty() : tensor<192x64xf16>
        %8 = tensor.empty() : tensor<192x64xf32>
        %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<192x64xf32>) -> tensor<192x64xf32>
        %10 = linalg.matmul ins(%5, %6 : tensor<192x4096xf32>, tensor<4096x64xf16>) outs(%9 : tensor<192x64xf32>) -> tensor<192x64xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10 : tensor<192x64xf32>) outs(%7 : tensor<192x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %12 = arith.truncf %in : f32 to f16
          linalg.yield %12 : f16
        } -> tensor<192x64xf16>
        iree_tensor_ext.dispatch.tensor.store %11, %4, offsets = [0, 0], sizes = [192, 64], strides = [1, 1] : tensor<192x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_136 {
    stream.executable.export public @main_dispatch_136_elementwise_transpose_192x64_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_136_elementwise_transpose_192x64_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32) {
        %c3670016 = arith.constant 3670016 : index
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = util.assume.int %0[<umin = 290816, umax = 290816, udiv = 290816>, <umin = 159744, umax = 159744, udiv = 159744>, <umin = 3723264, umax = 3723264, udiv = 3723264>] : index
        %2 = stream.binding.subspan %arg0[%c3670016] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x64xf16>>
        %3 = stream.binding.subspan %arg1[%1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x192xf32>>
        %4 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x64xf16>> -> tensor<192x64xf16>
        %5 = tensor.empty() : tensor<64x192xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%4 : tensor<192x64xf16>) outs(%5 : tensor<64x192xf32>) {
        ^bb0(%in: f16, %out: f32):
          %7 = arith.extf %in : f16 to f32
          linalg.yield %7 : f32
        } -> tensor<64x192xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %3, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : tensor<64x192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x192xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_213 {
    stream.executable.export public @main_dispatch_213_reduction_4096x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_213_reduction_4096x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c1572864 = arith.constant 1572864 : index
        %c12288 = arith.constant 12288 : index
        %0 = stream.binding.subspan %arg0[%c1572864] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
        %1 = stream.binding.subspan %arg1[%c12288] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>> -> tensor<64x4096xf32>
        %3 = tensor.empty() : tensor<4096xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<4096xf32>) -> tensor<4096xf32>
        %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%2 : tensor<64x4096xf32>) outs(%4 : tensor<4096xf32>) {
        ^bb0(%in: f32, %out: f32):
          %7 = arith.addf %out, %in : f32
          linalg.yield %7 : f32
        } -> tensor<4096xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%5 : tensor<4096xf32>) outs(%3 : tensor<4096xf32>) {
        ^bb0(%in: f32, %out: f32):
          %7 = arith.addf %in, %cst : f32
          linalg.yield %7 : f32
        } -> tensor<4096xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %1, offsets = [0], sizes = [4096], strides = [1] : tensor<4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_215 {
    stream.executable.export public @main_dispatch_215_matmul_64x48x4096_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_215_matmul_64x48x4096_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c2621440 = arith.constant 2621440 : index
        %c196608 = arith.constant 196608 : index
        %c3670016 = arith.constant 3670016 : index
        %0 = stream.binding.subspan %arg0[%c2621440] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
        %1 = stream.binding.subspan %arg1[%c196608] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x48xf16>>
        %2 = stream.binding.subspan %arg2[%c3670016] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x48xf16>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>> -> tensor<64x4096xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [4096, 48], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x48xf16>> -> tensor<4096x48xf16>
        %5 = tensor.empty() : tensor<64x48xf16>
        %6 = tensor.empty() : tensor<64x48xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<64x48xf32>) -> tensor<64x48xf32>
        %8 = linalg.matmul ins(%3, %4 : tensor<64x4096xf32>, tensor<4096x48xf16>) outs(%7 : tensor<64x48xf32>) -> tensor<64x48xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<64x48xf32>) outs(%5 : tensor<64x48xf16>) {
        ^bb0(%in: f32, %out: f16):
          %10 = arith.truncf %in : f32 to f16
          linalg.yield %10 : f16
        } -> tensor<64x48xf16>
        iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [64, 48], strides = [1, 1] : tensor<64x48xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x48xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_216 {
    stream.executable.export public @main_dispatch_216_elementwise_transpose_64x48_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_216_elementwise_transpose_64x48_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c3670016 = arith.constant 3670016 : index
        %c424448 = arith.constant 424448 : index
        %0 = stream.binding.subspan %arg0[%c3670016] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x48xf16>>
        %1 = stream.binding.subspan %arg1[%c424448] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<48x64xf32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 48], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x48xf16>> -> tensor<64x48xf16>
        %3 = tensor.empty() : tensor<48x64xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<64x48xf16>) outs(%3 : tensor<48x64xf32>) {
        ^bb0(%in: f16, %out: f32):
          %5 = arith.extf %in : f16 to f32
          linalg.yield %5 : f32
        } -> tensor<48x64xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [48, 64], strides = [1, 1] : tensor<48x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<48x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_217 {
    stream.executable.export public @main_dispatch_217_elementwise_106112_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_217_elementwise_106112_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: !stream.binding {stream.alignment = 64 : index}, %arg4: !stream.binding {stream.alignment = 64 : index}, %arg5: !stream.binding {stream.alignment = 64 : index}, %arg6: !stream.binding {stream.alignment = 64 : index}, %arg7: !stream.binding {stream.alignment = 64 : index}, %arg8: !stream.binding {stream.alignment = 64 : index}, %arg9: !stream.binding {stream.alignment = 64 : index}, %arg10: !stream.binding {stream.alignment = 64 : index}, %arg11: !stream.binding {stream.alignment = 64 : index}, %arg12: !stream.binding {stream.alignment = 64 : index}, %arg13: !stream.binding {stream.alignment = 64 : index}, %arg14: !stream.binding {stream.alignment = 64 : index}, %arg15: !stream.binding {stream.alignment = 64 : index}, %arg16: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.899999976 : f32
        %cst_0 = arith.constant 0.00999999977 : f32
        %c0 = arith.constant 0 : index
        %c2097152 = arith.constant 2097152 : index
        %c3694592 = arith.constant 3694592 : index
        %c424448 = arith.constant 424448 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %1 = stream.binding.subspan %arg1[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %2 = stream.binding.subspan %arg2[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %3 = stream.binding.subspan %arg3[%c2097152] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %4 = stream.binding.subspan %arg4[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %5 = stream.binding.subspan %arg5[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %6 = stream.binding.subspan %arg6[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %7 = stream.binding.subspan %arg7[%c2097152] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %8 = stream.binding.subspan %arg8[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %9 = stream.binding.subspan %arg9[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %10 = stream.binding.subspan %arg10[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %11 = stream.binding.subspan %arg11[%c2097152] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %12 = stream.binding.subspan %arg12[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %13 = stream.binding.subspan %arg13[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %14 = stream.binding.subspan %arg14[%c3694592] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %15 = stream.binding.subspan %arg14[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %16 = stream.binding.subspan %arg14[%c424448] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %17 = stream.binding.subspan %arg15[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<106112xf32>>
        %18 = stream.binding.subspan %arg16[%c424448] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<106112xf32>>
        %19 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %20 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %21 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %22 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %23 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %24 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %25 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %26 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %27 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %28 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %29 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %30 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %31 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %32 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %33 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %34 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %35 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [0], sizes = [106112], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>> -> tensor<106112xf32>
        %36 = tensor.empty() : tensor<106112xf32>
        %37:2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35 : tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>) outs(%36, %36 : tensor<106112xf32>, tensor<106112xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %in_3: f32, %in_4: f32, %in_5: f32, %in_6: f32, %in_7: f32, %in_8: f32, %in_9: f32, %in_10: f32, %in_11: f32, %in_12: f32, %in_13: f32, %in_14: f32, %in_15: f32, %in_16: f32, %out: f32, %out_17: f32):
          %38 = arith.addf %in_2, %in_3 : f32
          %39 = arith.addf %38, %in_4 : f32
          %40 = arith.addf %39, %in_5 : f32
          %41 = arith.addf %40, %in_6 : f32
          %42 = arith.addf %41, %in_7 : f32
          %43 = arith.addf %42, %in_8 : f32
          %44 = arith.addf %43, %in_9 : f32
          %45 = arith.addf %44, %in_10 : f32
          %46 = arith.addf %45, %in_11 : f32
          %47 = arith.addf %46, %in_12 : f32
          %48 = arith.addf %47, %in_13 : f32
          %49 = arith.addf %48, %in_14 : f32
          %50 = arith.addf %49, %in_15 : f32
          %51 = arith.addf %50, %in_16 : f32
          %52 = arith.mulf %in_1, %cst : f32
          %53 = arith.addf %52, %51 : f32
          %54 = arith.mulf %53, %cst_0 : f32
          %55 = arith.subf %in, %54 : f32
          linalg.yield %53, %55 : f32, f32
        } -> (tensor<106112xf32>, tensor<106112xf32>)
        iree_tensor_ext.dispatch.tensor.store %37#0, %17, offsets = [0], sizes = [106112], strides = [1] : tensor<106112xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<106112xf32>>
        iree_tensor_ext.dispatch.tensor.store %37#1, %18, offsets = [0], sizes = [106112], strides = [1] : tensor<106112xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<106112xf32>>
        return
      }
    }
  }
  util.func public @main(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view, %arg2: !hal.buffer_view, %arg3: !hal.buffer_view) -> (!hal.buffer_view, !hal.buffer_view, !hal.buffer_view) attributes {iree.abi.stub, iree.reflection = {iree.abi.declaration = "sync func @main(%input0: tensor<106112xf32>, %input1: tensor<106112xf32>, %input2: tensor<64x32x32x3xi8> {iree.abi.encoding = tensor<64x32x32x3xui8>}, %input3: tensor<64xi32>) -> (%output0: tensor<106112xf32>, %output1: tensor<106112xf32>, %output2: tensor<f32>)"}} {
    %c3723264_i32 = arith.constant 3723264 : i32
    %c2224128_i32 = arith.constant 2224128 : i32
    %c2355200_i32 = arith.constant 2355200 : i32
    %c12066816_i32 = arith.constant 12066816 : i32
    %c9969664_i32 = arith.constant 9969664 : i32
    %c16785408_i32 = arith.constant 16785408 : i32
    %c12591104_i32 = arith.constant 12591104 : i32
    %c8396800_i32 = arith.constant 8396800 : i32
    %c2629632_i32 = arith.constant 2629632 : i32
    %c1572864_i32 = arith.constant 1572864 : i32
    %c2621440_i32 = arith.constant 2621440 : i32
    %c524288_i32 = arith.constant 524288 : i32
    %c2486272_i32 = arith.constant 2486272 : i32
    %c424448_i32 = arith.constant 424448 : i32
    %c64962560_i32 = arith.constant 64962560 : i32
    %c64946176_i32 = arith.constant 64946176 : i32
    %c63897600_i32 = arith.constant 63897600 : i32
    %c62849024_i32 = arith.constant 62849024 : i32
    %c60751872_i32 = arith.constant 60751872 : i32
    %c58654720_i32 = arith.constant 58654720 : i32
    %c56557568_i32 = arith.constant 56557568 : i32
    %c54460416_i32 = arith.constant 54460416 : i32
    %c53936128_i32 = arith.constant 53936128 : i32
    %c53919744_i32 = arith.constant 53919744 : i32
    %c53903360_i32 = arith.constant 53903360 : i32
    %c52854784_i32 = arith.constant 52854784 : i32
    %c52330496_i32 = arith.constant 52330496 : i32
    %c50233344_i32 = arith.constant 50233344 : i32
    %c50167808_i32 = arith.constant 50167808 : i32
    %c45973504_i32 = arith.constant 45973504 : i32
    %c45449216_i32 = arith.constant 45449216 : i32
    %c44924928_i32 = arith.constant 44924928 : i32
    %c44400640_i32 = arith.constant 44400640 : i32
    %c43876352_i32 = arith.constant 43876352 : i32
    %c43859968_i32 = arith.constant 43859968 : i32
    %c43843584_i32 = arith.constant 43843584 : i32
    %c42795008_i32 = arith.constant 42795008 : i32
    %c41746432_i32 = arith.constant 41746432 : i32
    %c39649280_i32 = arith.constant 39649280 : i32
    %c37552128_i32 = arith.constant 37552128 : i32
    %c35454976_i32 = arith.constant 35454976 : i32
    %c33357824_i32 = arith.constant 33357824 : i32
    %c32833536_i32 = arith.constant 32833536 : i32
    %c32817152_i32 = arith.constant 32817152 : i32
    %c32800768_i32 = arith.constant 32800768 : i32
    %c31752192_i32 = arith.constant 31752192 : i32
    %c31227904_i32 = arith.constant 31227904 : i32
    %c29130752_i32 = arith.constant 29130752 : i32
    %c29065216_i32 = arith.constant 29065216 : i32
    %c24870912_i32 = arith.constant 24870912 : i32
    %c24346624_i32 = arith.constant 24346624 : i32
    %c23822336_i32 = arith.constant 23822336 : i32
    %c23298048_i32 = arith.constant 23298048 : i32
    %c22773760_i32 = arith.constant 22773760 : i32
    %c22757376_i32 = arith.constant 22757376 : i32
    %c22740992_i32 = arith.constant 22740992 : i32
    %c21692416_i32 = arith.constant 21692416 : i32
    %c20643840_i32 = arith.constant 20643840 : i32
    %c18546688_i32 = arith.constant 18546688 : i32
    %c16449536_i32 = arith.constant 16449536 : i32
    %c14352384_i32 = arith.constant 14352384 : i32
    %c12255232_i32 = arith.constant 12255232 : i32
    %c11730944_i32 = arith.constant 11730944 : i32
    %c11714560_i32 = arith.constant 11714560 : i32
    %c11698176_i32 = arith.constant 11698176 : i32
    %c10649600_i32 = arith.constant 10649600 : i32
    %c10125312_i32 = arith.constant 10125312 : i32
    %c8028160_i32 = arith.constant 8028160 : i32
    %c7962624_i32 = arith.constant 7962624 : i32
    %c3768320_i32 = arith.constant 3768320 : i32
    %c3244032_i32 = arith.constant 3244032 : i32
    %c2719744_i32 = arith.constant 2719744 : i32
    %c2195456_i32 = arith.constant 2195456 : i32
    %c1671168_i32 = arith.constant 1671168 : i32
    %c1654784_i32 = arith.constant 1654784 : i32
    %c1638400_i32 = arith.constant 1638400 : i32
    %c589824_i32 = arith.constant 589824 : i32
    %c1056000_i32 = arith.constant 1056000 : i32
    %c7424_i32 = arith.constant 7424 : i32
    %c180224_i32 = arith.constant 180224 : i32
    %c389120_i32 = arith.constant 389120 : i32
    %c163840_i32 = arith.constant 163840 : i32
    %c356352_i32 = arith.constant 356352 : i32
    %c155648_i32 = arith.constant 155648 : i32
    %c339968_i32 = arith.constant 339968 : i32
    %c131072_i32 = arith.constant 131072 : i32
    %c290816_i32 = arith.constant 290816 : i32
    %c114688_i32 = arith.constant 114688 : i32
    %c258048_i32 = arith.constant 258048 : i32
    %c98304_i32 = arith.constant 98304 : i32
    %c225280_i32 = arith.constant 225280 : i32
    %c90112_i32 = arith.constant 90112 : i32
    %c208896_i32 = arith.constant 208896 : i32
    %c65536_i32 = arith.constant 65536 : i32
    %c159744_i32 = arith.constant 159744 : i32
    %c49152_i32 = arith.constant 49152 : i32
    %c126976_i32 = arith.constant 126976 : i32
    %c32768_i32 = arith.constant 32768 : i32
    %c94208_i32 = arith.constant 94208 : i32
    %c24576_i32 = arith.constant 24576 : i32
    %c77824_i32 = arith.constant 77824 : i32
    %c28672_i32 = arith.constant 28672 : i32
    %c0_i32 = arith.constant 0 : i32
    %c4 = arith.constant 4 : index
    %c2097152 = arith.constant 2097152 : index
    %c3145728 = arith.constant 3145728 : index
    %c1280 = arith.constant 1280 : index
    %c8192 = arith.constant 8192 : index
    %c24576 = arith.constant 24576 : index
    %c16384 = arith.constant 16384 : index
    %c256 = arith.constant 256 : index
    %c196608 = arith.constant 196608 : index
    %c424448 = arith.constant 424448 : index
    %c0_i8 = arith.constant 0 : i8
    %c3 = arith.constant 3 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %c106112 = arith.constant 106112 : index
    %c64989696 = arith.constant 64989696 : index
    %c64990976 = arith.constant 64990976 : index
    %c8396032 = arith.constant 8396032 : index
    %c1473024 = arith.constant 1473024 : index
    %c1489408 = arith.constant 1489408 : index
    %c1058048 = arith.constant 1058048 : index
    %c2521600 = arith.constant 2521600 : index
    %c2537984 = arith.constant 2537984 : index
    %c1064960 = arith.constant 1064960 : index
    %c1481216 = arith.constant 1481216 : index
    %c2637824 = arith.constant 2637824 : index
    %c6715904 = arith.constant 6715904 : index
    %c6740480 = arith.constant 6740480 : index
    %c5251072 = arith.constant 5251072 : index
    %c8921088 = arith.constant 8921088 : index
    %c20979712 = arith.constant 20979712 : index
    %c3694592 = arith.constant 3694592 : index
    %c848896 = arith.constant 848896 : index
    %c4119040 = arith.constant 4119040 : index
    %c0 = arith.constant 0 : index
    %__hoisted_tensor_f32 = util.global.load immutable @__hoisted_tensor_f32 : !stream.resource<constant>
    %element_type_f32 = hal.element_type<f32> : i32
    %dense_row_major = hal.encoding_type<dense_row_major> : i32
    hal.buffer_view.assert<%arg0 : !hal.buffer_view> message("input0") shape([%c106112]) type(%element_type_f32) encoding(%dense_row_major)
    %0 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg0 : !hal.buffer_view -> tensor<106112xf32> in !stream.resource<external>{%c424448}
    hal.buffer_view.assert<%arg1 : !hal.buffer_view> message("input1") shape([%c106112]) type(%element_type_f32) encoding(%dense_row_major)
    %1 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg1 : !hal.buffer_view -> tensor<106112xf32> in !stream.resource<external>{%c424448}
    %element_type_ui8 = hal.element_type<ui8> : i32
    hal.buffer_view.assert<%arg2 : !hal.buffer_view> message("input2") shape([%c64, %c32, %c32, %c3]) type(%element_type_ui8) encoding(%dense_row_major)
    %2 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg2 : !hal.buffer_view -> tensor<64x32x32x3xui8> in !stream.resource<external>{%c196608}
    %element_type_i32 = hal.element_type<i32> : i32
    hal.buffer_view.assert<%arg3 : !hal.buffer_view> message("input3") shape([%c64]) type(%element_type_i32) encoding(%dense_row_major)
    %3 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg3 : !hal.buffer_view -> tensor<64xi32> in !stream.resource<external>{%c256}
    %result, %result_timepoint = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<external>{%c4} => !stream.timepoint
    %result_0, %result_timepoint_1 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<transient>{%c64990976} => !stream.timepoint
    %result_2, %result_timepoint_3 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<transient>{%c8396032} => !stream.timepoint
    %4 = stream.timepoint.join max(%result_timepoint, %result_timepoint_1, %result_timepoint_3) => !stream.timepoint
    %5 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%4) => with(%0 as %arg4: !stream.resource<external>{%c424448}, %2 as %arg5: !stream.resource<external>{%c196608}, %3 as %arg6: !stream.resource<external>{%c256}, %__hoisted_tensor_f32 as %arg7: !stream.resource<constant>{%c4}, %result as %arg8: !stream.resource<external>{%c4}, %result_0 as %arg9: !stream.resource<transient>{%c64990976}, %result_2 as %arg10: !stream.resource<transient>{%c8396032}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_0::@main_dispatch_0_elementwise_3072_f32xf16 {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
        }
        stream.cmd.dispatch @main_dispatch_1::@main_dispatch_1_elementwise_12288_f32xf16(%c28672_i32, %c0_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_2::@main_dispatch_2_elementwise_4096_f32xf16(%c77824_i32, %c24576_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_3::@main_dispatch_3_elementwise_8192_f32xf16(%c94208_i32, %c32768_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_3::@main_dispatch_3_elementwise_8192_f32xf16(%c126976_i32, %c49152_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_1::@main_dispatch_1_elementwise_12288_f32xf16(%c159744_i32, %c65536_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_2::@main_dispatch_2_elementwise_4096_f32xf16(%c208896_i32, %c90112_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_3::@main_dispatch_3_elementwise_8192_f32xf16(%c225280_i32, %c98304_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_3::@main_dispatch_3_elementwise_8192_f32xf16(%c258048_i32, %c114688_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_1::@main_dispatch_1_elementwise_12288_f32xf16(%c290816_i32, %c131072_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_2::@main_dispatch_2_elementwise_4096_f32xf16(%c339968_i32, %c155648_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_3::@main_dispatch_3_elementwise_8192_f32xf16(%c356352_i32, %c163840_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_3::@main_dispatch_3_elementwise_8192_f32xf16(%c389120_i32, %c180224_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_13::@main_dispatch_13_elementwise_640_f32xf16 {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
        }
        stream.cmd.dispatch @main_dispatch_14::@main_dispatch_14_elementwise_transpose_512x4x8x12_i8xf16 {
          ro %arg5[%c0 for %c196608] : !stream.resource<external>{%c196608},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
      }
      stream.cmd.dispatch @main_dispatch_15::@main_dispatch_15_matmul_4096x64x48_f16xf16xf32 {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_16::@main_dispatch_16_elementwise_64x4096_f32 {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_17::@main_dispatch_17_reduction_4096x64_f32(%c1056000_i32, %c589824_i32 : i32, i32) {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_18::@main_dispatch_18_reduction_4096x64_f32(%c589824_i32, %c1638400_i32, %c1654784_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_19::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c589824_i32, %c1654784_i32, %c1671168_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_20::@main_dispatch_20_matmul_4096x192x64_f16xf16xf32(%c1671168_i32, %c0_i32 : i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_21::@main_dispatch_21_transpose_64x64x3x4x16_f32 {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@main_dispatch_22_elementwise_64x4x64x16_f32xf16(%c2195456_i32 : i32) {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_23::@main_dispatch_23_elementwise_64x4x64x16_f32xf16(%c2719744_i32 : i32) {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@main_dispatch_24_elementwise_64x4x64x16_f32xf16(%c3244032_i32 : i32) {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_25::@main_dispatch_25_transpose_256x64x16_f16(%c2719744_i32, %c7424_i32 : i32, i32) {
          ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@main_dispatch_26_batch_matmul_256x64x64x16_f16xf16xf32(%c2195456_i32 : i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_27::@main_dispatch_27_reduction_16384x64_f32(%c3768320_i32 : i32) {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@main_dispatch_28_reduction_16384x64_f32(%c3768320_i32, %c7962624_i32 : i32, i32) {
          ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_29::@main_dispatch_29_softmax_64x4x64x64xf32_generic(%c8028160_i32 : i32) {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@main_dispatch_30_batch_matmul_256x64x16x64_f16xf16xf32(%c8028160_i32, %c3244032_i32 : i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_31::@main_dispatch_31_elementwise_transpose_64x4x64x16_f32xf16(%c10125312_i32 : i32) {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_32::@main_dispatch_32_matmul_4096x64x64_f16xf16xf32(%c10125312_i32, %c24576_i32 : i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_17::@main_dispatch_17_reduction_4096x64_f32(%c7424_i32, %c10649600_i32 : i32, i32) {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_18::@main_dispatch_18_reduction_4096x64_f32(%c10649600_i32, %c11698176_i32, %c11714560_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_19::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c10649600_i32, %c11714560_i32, %c11730944_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_36::@main_dispatch_36_matmul_4096x128x64_f16xf16xf32(%c11730944_i32, %c32768_i32, %c12255232_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_37::@main_dispatch_37_elementwise_524288_f32xf32xf32xf32xf16(%c12255232_i32, %c14352384_i32, %c16449536_i32, %c18546688_i32, %c20643840_i32 : i32, i32, i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_38::@main_dispatch_38_matmul_4096x64x128_f16xf16xf32(%c20643840_i32, %c49152_i32 : i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_17::@main_dispatch_17_reduction_4096x64_f32(%c1056000_i32, %c21692416_i32 : i32, i32) {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_18::@main_dispatch_18_reduction_4096x64_f32(%c21692416_i32, %c22740992_i32, %c22757376_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_19::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c21692416_i32, %c22757376_i32, %c22773760_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_20::@main_dispatch_20_matmul_4096x192x64_f16xf16xf32(%c22773760_i32, %c65536_i32 : i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_21::@main_dispatch_21_transpose_64x64x3x4x16_f32 {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@main_dispatch_22_elementwise_64x4x64x16_f32xf16(%c23298048_i32 : i32) {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_23::@main_dispatch_23_elementwise_64x4x64x16_f32xf16(%c23822336_i32 : i32) {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@main_dispatch_24_elementwise_64x4x64x16_f32xf16(%c24346624_i32 : i32) {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_25::@main_dispatch_25_transpose_256x64x16_f16(%c23822336_i32, %c7424_i32 : i32, i32) {
          ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@main_dispatch_26_batch_matmul_256x64x64x16_f16xf16xf32(%c23298048_i32 : i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_27::@main_dispatch_27_reduction_16384x64_f32(%c24870912_i32 : i32) {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@main_dispatch_28_reduction_16384x64_f32(%c24870912_i32, %c29065216_i32 : i32, i32) {
          ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_29::@main_dispatch_29_softmax_64x4x64x64xf32_generic(%c29130752_i32 : i32) {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@main_dispatch_30_batch_matmul_256x64x16x64_f16xf16xf32(%c29130752_i32, %c24346624_i32 : i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_31::@main_dispatch_31_elementwise_transpose_64x4x64x16_f32xf16(%c31227904_i32 : i32) {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_32::@main_dispatch_32_matmul_4096x64x64_f16xf16xf32(%c31227904_i32, %c90112_i32 : i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_17::@main_dispatch_17_reduction_4096x64_f32(%c7424_i32, %c31752192_i32 : i32, i32) {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_18::@main_dispatch_18_reduction_4096x64_f32(%c31752192_i32, %c32800768_i32, %c32817152_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_19::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c31752192_i32, %c32817152_i32, %c32833536_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_36::@main_dispatch_36_matmul_4096x128x64_f16xf16xf32(%c32833536_i32, %c98304_i32, %c33357824_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_37::@main_dispatch_37_elementwise_524288_f32xf32xf32xf32xf16(%c33357824_i32, %c35454976_i32, %c37552128_i32, %c39649280_i32, %c41746432_i32 : i32, i32, i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_38::@main_dispatch_38_matmul_4096x64x128_f16xf16xf32(%c41746432_i32, %c114688_i32 : i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_17::@main_dispatch_17_reduction_4096x64_f32(%c1056000_i32, %c42795008_i32 : i32, i32) {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_18::@main_dispatch_18_reduction_4096x64_f32(%c42795008_i32, %c43843584_i32, %c43859968_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_19::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c42795008_i32, %c43859968_i32, %c43876352_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_20::@main_dispatch_20_matmul_4096x192x64_f16xf16xf32(%c43876352_i32, %c131072_i32 : i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_21::@main_dispatch_21_transpose_64x64x3x4x16_f32 {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@main_dispatch_22_elementwise_64x4x64x16_f32xf16(%c44400640_i32 : i32) {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_23::@main_dispatch_23_elementwise_64x4x64x16_f32xf16(%c44924928_i32 : i32) {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@main_dispatch_24_elementwise_64x4x64x16_f32xf16(%c45449216_i32 : i32) {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_25::@main_dispatch_25_transpose_256x64x16_f16(%c44924928_i32, %c7424_i32 : i32, i32) {
          ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@main_dispatch_26_batch_matmul_256x64x64x16_f16xf16xf32(%c44400640_i32 : i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_27::@main_dispatch_27_reduction_16384x64_f32(%c45973504_i32 : i32) {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@main_dispatch_28_reduction_16384x64_f32(%c45973504_i32, %c50167808_i32 : i32, i32) {
          ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_29::@main_dispatch_29_softmax_64x4x64x64xf32_generic(%c50233344_i32 : i32) {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@main_dispatch_30_batch_matmul_256x64x16x64_f16xf16xf32(%c50233344_i32, %c45449216_i32 : i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_31::@main_dispatch_31_elementwise_transpose_64x4x64x16_f32xf16(%c52330496_i32 : i32) {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_32::@main_dispatch_32_matmul_4096x64x64_f16xf16xf32(%c52330496_i32, %c155648_i32 : i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_17::@main_dispatch_17_reduction_4096x64_f32(%c7424_i32, %c52854784_i32 : i32, i32) {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_18::@main_dispatch_18_reduction_4096x64_f32(%c52854784_i32, %c53903360_i32, %c53919744_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_19::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c52854784_i32, %c53919744_i32, %c53936128_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_36::@main_dispatch_36_matmul_4096x128x64_f16xf16xf32(%c53936128_i32, %c163840_i32, %c54460416_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_37::@main_dispatch_37_elementwise_524288_f32xf32xf32xf32xf16(%c54460416_i32, %c56557568_i32, %c58654720_i32, %c60751872_i32, %c62849024_i32 : i32, i32, i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_38::@main_dispatch_38_matmul_4096x64x128_f16xf16xf32(%c62849024_i32, %c180224_i32 : i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_17::@main_dispatch_17_reduction_4096x64_f32(%c1056000_i32, %c63897600_i32 : i32, i32) {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_18::@main_dispatch_18_reduction_4096x64_f32(%c63897600_i32, %c64946176_i32, %c64962560_i32 : i32, i32, i32) {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_85::@main_dispatch_85_matvec_like_64x64x64_f32 {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
      }
      stream.cmd.dispatch @main_dispatch_86::@main_dispatch_86_matmul_64x10x64_f16xf16xf32 {
        ro %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_87::@main_dispatch_87_reduction_64x10_f32 {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_88::@main_dispatch_88_reduction_64x10_f32 {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_89::@main_dispatch_89_elementwise_64x10_f32 {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
        }
        stream.cmd.dispatch @main_dispatch_90::@main_dispatch_90_elementwise_broadcast_64x10_i32xf32 {
          ro %arg6[%c0 for %c256] : !stream.resource<external>{%c256},
          wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
        }
      }
      stream.cmd.dispatch @main_dispatch_91::@main_dispatch_91_matvec_like_64x10_f32 {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.dispatch @main_dispatch_92::@main_dispatch_92_reduction_64_f32 {
        ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
        wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_93::@main_dispatch_93_elementwise {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg8[%c0 for %c4] : !stream.resource<external>{%c4}
        }
        stream.cmd.dispatch @main_dispatch_94::@main_dispatch_94_elementwise_640_f32 {
          ro %arg7[%c0 for %c4] : !stream.resource<constant>{%c4},
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_95::@main_dispatch_95_reduction_64x10_f32 {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
        stream.cmd.dispatch @main_dispatch_96::@main_dispatch_96_transpose_64x10_f16 {
          ro %arg10[%c0 for %c8396032] : !stream.resource<transient>{%c8396032},
          wo %arg9[%c0 for %c64990976] : !stream.resource<transient>{%c64990976}
        }
      }
    } => !stream.timepoint
    %6 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%5) => %result_2 : !stream.resource<transient>{%c8396032} => !stream.timepoint
    %7:2 = stream.timepoint.await %6 => %result_0, %result : !stream.resource<transient>{%c64990976}, !stream.resource<external>{%c4}
    %8 = stream.resource.subview %7#0[%c64989696] : !stream.resource<transient>{%c64990976} -> !stream.resource<transient>{%c1280}
    %9 = util.optimization_barrier %8 : !stream.resource<transient>
    %result_4, %result_timepoint_5 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%6) => !stream.resource<transient>{%c1489408} => !stream.timepoint
    %result_6, %result_timepoint_7 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%6) => !stream.resource<transient>{%c1058048} => !stream.timepoint
    %10 = stream.timepoint.join max(%result_timepoint_5, %result_timepoint_7) => !stream.timepoint
    %11 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%10) => with(%result_0 as %arg4: !stream.resource<transient>{%c64990976}, %9 as %arg5: !stream.resource<transient>{%c1280}, %result_4 as %arg6: !stream.resource<transient>{%c1489408}, %result_6 as %arg7: !stream.resource<transient>{%c1058048}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_97::@main_dispatch_97_matmul_64x64x10_f32xf16xf32 {
          ro %arg4[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          ro %arg5[%c0 for %c1280] : !stream.resource<transient>{%c1280},
          wo %arg7[%c0 for %c1058048] : !stream.resource<transient>{%c1058048}
        }
        stream.cmd.dispatch @main_dispatch_98::@main_dispatch_98_matmul_10x64x64_f32xf16xf32 {
          ro %arg4[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg7[%c0 for %c1058048] : !stream.resource<transient>{%c1058048}
        }
        stream.cmd.fill %c0_i8, %arg6[%c0 for %c424448] : i8 -> !stream.resource<transient>{%c1489408}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_99::@main_dispatch_99_elementwise_transpose_10x64_f16xf32 {
          ro %arg7[%c0 for %c1058048] : !stream.resource<transient>{%c1058048},
          rw %arg6[%c0 for %c1489408] : !stream.resource<transient>{%c1489408}
        }
        stream.cmd.dispatch @main_dispatch_100::@main_dispatch_100_matvec_like_64x64x64_f32 {
          ro %arg7[%c0 for %c1058048] : !stream.resource<transient>{%c1058048},
          ro %arg4[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg7[%c0 for %c1058048] : !stream.resource<transient>{%c1058048}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@main_dispatch_101_reduction_4096x64_f32 {
          ro %arg7[%c0 for %c1058048] : !stream.resource<transient>{%c1058048},
          wo %arg6[%c0 for %c1489408] : !stream.resource<transient>{%c1489408}
        }
        stream.cmd.dispatch @main_dispatch_102::@main_dispatch_102_transpose_128x64_f16(%c180224_i32 : i32) {
          ro %arg4[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg6[%c0 for %c1489408] : !stream.resource<transient>{%c1489408}
        }
      }
    } => !stream.timepoint
    %12 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%11) => %result_6 : !stream.resource<transient>{%c1058048} => !stream.timepoint
    %13 = stream.timepoint.await %12 => %result_4 : !stream.resource<transient>{%c1489408}
    %14 = stream.resource.subview %13[%c1473024] : !stream.resource<transient>{%c1489408} -> !stream.resource<transient>{%c16384}
    %15 = util.optimization_barrier %14 : !stream.resource<transient>
    %result_8, %result_timepoint_9 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%12) => !stream.resource<transient>{%c2537984} => !stream.timepoint
    %result_10, %result_timepoint_11 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%12) => !stream.resource<transient>{%c1064960} => !stream.timepoint
    %16 = stream.timepoint.join max(%result_timepoint_9, %result_timepoint_11) => !stream.timepoint
    %17 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%16) => with(%result_4 as %arg4: !stream.resource<transient>{%c1489408}, %15 as %arg5: !stream.resource<transient>{%c16384}, %result_0 as %arg6: !stream.resource<transient>{%c64990976}, %result_8 as %arg7: !stream.resource<transient>{%c2537984}, %result_10 as %arg8: !stream.resource<transient>{%c1064960}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_103::@main_dispatch_103_matmul_4096x128x64_f32xf16xf32(%c60751872_i32, %c54460416_i32, %c58654720_i32, %c56557568_i32 : i32, i32, i32, i32) {
          ro %arg4[%c0 for %c1489408] : !stream.resource<transient>{%c1489408},
          ro %arg5[%c0 for %c16384] : !stream.resource<transient>{%c16384},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg7[%c0 for %c2537984] : !stream.resource<transient>{%c2537984}
        }
        stream.cmd.dispatch @main_dispatch_104::@main_dispatch_104_transpose_4096x64_f32(%c424448_i32, %c0_i32 : i32, i32) {
          ro %arg4[%c0 for %c1489408] : !stream.resource<transient>{%c1489408},
          wo %arg8[%c0 for %c1064960] : !stream.resource<transient>{%c1064960}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@main_dispatch_105_matmul_64x128x4096_f32xf16xf32(%c62849024_i32 : i32) {
          ro %arg8[%c0 for %c1064960] : !stream.resource<transient>{%c1064960},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c1064960] : !stream.resource<transient>{%c1064960}
        }
        stream.cmd.fill %c0_i8, %arg7[%c2097152 for %c424448] : i8 -> !stream.resource<transient>{%c2537984}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_106::@main_dispatch_106_elementwise_transpose_64x128_f16xf32(%c2486272_i32 : i32) {
          ro %arg8[%c0 for %c1064960] : !stream.resource<transient>{%c1064960},
          rw %arg7[%c0 for %c2537984] : !stream.resource<transient>{%c2537984}
        }
        stream.cmd.dispatch @main_dispatch_107::@main_dispatch_107_transpose_64x128_f16(%c163840_i32 : i32) {
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg7[%c0 for %c2537984] : !stream.resource<transient>{%c2537984}
        }
      }
    } => !stream.timepoint
    %18 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%17) => %result_10 : !stream.resource<transient>{%c1064960} => !stream.timepoint
    %19 = stream.timepoint.await %18 => %result_8 : !stream.resource<transient>{%c2537984}
    %20 = stream.resource.subview %19[%c2521600] : !stream.resource<transient>{%c2537984} -> !stream.resource<transient>{%c16384}
    %21 = util.optimization_barrier %20 : !stream.resource<transient>
    %result_12, %result_timepoint_13 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%18) => !stream.resource<transient>{%c1481216} => !stream.timepoint
    %result_14, %result_timepoint_15 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%18) => !stream.resource<transient>{%c2637824} => !stream.timepoint
    %22 = stream.timepoint.join max(%result_timepoint_13, %result_timepoint_15) => !stream.timepoint
    %23 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%22) => with(%result_8 as %arg4: !stream.resource<transient>{%c2537984}, %21 as %arg5: !stream.resource<transient>{%c16384}, %result_0 as %arg6: !stream.resource<transient>{%c64990976}, %result_4 as %arg7: !stream.resource<transient>{%c1489408}, %result_12 as %arg8: !stream.resource<transient>{%c1481216}, %result_14 as %arg9: !stream.resource<transient>{%c2637824}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_108::@main_dispatch_108_matmul_4096x64x128_f32xf16xf32 {
          ro %arg4[%c0 for %c2537984] : !stream.resource<transient>{%c2537984},
          ro %arg5[%c0 for %c16384] : !stream.resource<transient>{%c16384},
          wo %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824}
        }
        stream.cmd.dispatch @main_dispatch_109::@main_dispatch_109_transpose_4096x128_f32 {
          ro %arg4[%c0 for %c2537984] : !stream.resource<transient>{%c2537984},
          wo %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@main_dispatch_110_matmul_128x64x4096_f32xf16xf32(%c53936128_i32 : i32) {
          ro %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824}
        }
        stream.cmd.fill %c0_i8, %arg8[%c0 for %c424448] : i8 -> !stream.resource<transient>{%c1481216}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_111::@main_dispatch_111_elementwise_transpose_128x64_f16xf32(%c356352_i32 : i32) {
          ro %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824},
          rw %arg8[%c0 for %c1481216] : !stream.resource<transient>{%c1481216}
        }
        stream.cmd.dispatch @main_dispatch_112::@main_dispatch_112_matvec_like_4096x64_f32(%c52854784_i32, %c53919744_i32, %c53903360_i32 : i32, i32, i32) {
          ro %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_113::@main_dispatch_113_reduction_4096x64_f32(%c424448_i32 : i32) {
          ro %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824},
          ro %arg7[%c0 for %c1489408] : !stream.resource<transient>{%c1489408},
          wo %arg8[%c0 for %c1481216] : !stream.resource<transient>{%c1481216}
        }
        stream.cmd.dispatch @main_dispatch_114::@main_dispatch_114_transpose_64x64_f16(%c155648_i32 : i32) {
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c1481216] : !stream.resource<transient>{%c1481216}
        }
      }
    } => !stream.timepoint
    %24 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%23) => %result_14 : !stream.resource<transient>{%c2637824} => !stream.timepoint
    %25 = stream.timepoint.await %24 => %result_12 : !stream.resource<transient>{%c1481216}
    %26 = stream.resource.subview %25[%c1473024] : !stream.resource<transient>{%c1481216} -> !stream.resource<transient>{%c8192}
    %27 = util.optimization_barrier %26 : !stream.resource<transient>
    %result_16, %result_timepoint_17 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%24) => !stream.resource<transient>{%c6740480} => !stream.timepoint
    %result_18, %result_timepoint_19 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%24) => !stream.resource<transient>{%c20979712} => !stream.timepoint
    %28 = stream.timepoint.join max(%result_timepoint_17, %result_timepoint_19) => !stream.timepoint
    %29 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%28) => with(%result_12 as %arg4: !stream.resource<transient>{%c1481216}, %27 as %arg5: !stream.resource<transient>{%c8192}, %result_0 as %arg6: !stream.resource<transient>{%c64990976}, %result_16 as %arg7: !stream.resource<transient>{%c6740480}, %result_18 as %arg8: !stream.resource<transient>{%c20979712}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_115::@main_dispatch_115_matmul_4096x64x64_f32xf16xf32 {
          ro %arg4[%c0 for %c1481216] : !stream.resource<transient>{%c1481216},
          ro %arg5[%c0 for %c8192] : !stream.resource<transient>{%c8192},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_104::@main_dispatch_104_transpose_4096x64_f32(%c424448_i32, %c524288_i32 : i32, i32) {
          ro %arg4[%c0 for %c1481216] : !stream.resource<transient>{%c1481216},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@main_dispatch_117_matmul_64x64x4096_f32xf16xf32(%c52330496_i32 : i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.fill %c0_i8, %arg7[%c0 for %c424448] : i8 -> !stream.resource<transient>{%c6740480}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_118::@main_dispatch_118_elementwise_transpose_64x64_f16xf32(%c339968_i32 : i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          rw %arg7[%c0 for %c6740480] : !stream.resource<transient>{%c6740480}
        }
        stream.cmd.dispatch @main_dispatch_119::@main_dispatch_119_transpose_64x64x4x16_f32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_120::@main_dispatch_120_transpose_64x64x64_f32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@main_dispatch_121_batch_matmul_256x16x64x64_f32xf16xf32(%c50233344_i32 : i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_25::@main_dispatch_25_transpose_256x64x16_f16(%c45449216_i32, %c2629632_i32 : i32, i32) {
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_123::@main_dispatch_123_batch_matmul_256x64x64x16_f32xf16xf32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.fill %c0_i8, %arg8[%c5251072 for %c3145728] : i8 -> !stream.resource<transient>{%c20979712}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_124::@main_dispatch_124_elementwise_transpose_256x16x64_f16xf32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          rw %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_125::@main_dispatch_125_elementwise_16384x64_f32(%c50167808_i32 : i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
      }
      stream.cmd.dispatch @main_dispatch_126::@main_dispatch_126_matvec_like_256x64x64_f32(%c45973504_i32, %c50167808_i32 : i32, i32) {
        ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
        ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
        wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_127::@main_dispatch_127_batch_matmul_256x64x16x64_f32xf16xf32(%c16785408_i32, %c44400640_i32, %c8396800_i32 : i32, i32, i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.fill %c0_i8, %arg8[%c8921088 for %c3145728] : i8 -> !stream.resource<transient>{%c20979712}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_128::@main_dispatch_128_elementwise_262144_f16xf32(%c8396800_i32, %c9969664_i32 : i32, i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          rw %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_127::@main_dispatch_127_batch_matmul_256x64x16x64_f32xf16xf32(%c12591104_i32, %c44924928_i32, %c12066816_i32 : i32, i32, i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.fill %c0_i8, %arg8[%c0 for %c3145728] : i8 -> !stream.resource<transient>{%c20979712}
      }
      stream.cmd.dispatch @main_dispatch_128::@main_dispatch_128_elementwise_262144_f16xf32(%c12066816_i32, %c0_i32 : i32, i32) {
        ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
        rw %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_131::@main_dispatch_131_elementwise_transpose_3x64x4x64x16_f32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          wo %arg7[%c0 for %c6740480] : !stream.resource<transient>{%c6740480},
          wo %arg7[%c0 for %c6740480] : !stream.resource<transient>{%c6740480}
        }
        stream.cmd.dispatch @main_dispatch_132::@main_dispatch_132_transpose_64x192_f16(%c131072_i32 : i32) {
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg7[%c0 for %c6740480] : !stream.resource<transient>{%c6740480}
        }
      }
    } => !stream.timepoint
    %30 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%29) => %result_18 : !stream.resource<transient>{%c20979712} => !stream.timepoint
    %31 = stream.timepoint.await %30 => %result_16 : !stream.resource<transient>{%c6740480}
    %32 = stream.resource.subview %31[%c6715904] : !stream.resource<transient>{%c6740480} -> !stream.resource<transient>{%c24576}
    %33 = util.optimization_barrier %32 : !stream.resource<transient>
    %result_20, %result_timepoint_21 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%30) => !stream.resource<transient>{%c1489408} => !stream.timepoint
    %result_22, %result_timepoint_23 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%30) => !stream.resource<transient>{%c3694592} => !stream.timepoint
    %34 = stream.timepoint.join max(%result_timepoint_21, %result_timepoint_23) => !stream.timepoint
    %35 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%34) => with(%result_16 as %arg4: !stream.resource<transient>{%c6740480}, %33 as %arg5: !stream.resource<transient>{%c24576}, %result_0 as %arg6: !stream.resource<transient>{%c64990976}, %result_12 as %arg7: !stream.resource<transient>{%c1481216}, %result_20 as %arg8: !stream.resource<transient>{%c1489408}, %result_22 as %arg9: !stream.resource<transient>{%c3694592}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_133::@main_dispatch_133_matmul_4096x64x192_f32xf16xf32 {
          ro %arg4[%c0 for %c6740480] : !stream.resource<transient>{%c6740480},
          ro %arg5[%c0 for %c24576] : !stream.resource<transient>{%c24576},
          wo %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592}
        }
        stream.cmd.dispatch @main_dispatch_134::@main_dispatch_134_transpose_3x64x4x64x16_f32 {
          ro %arg4[%c0 for %c6740480] : !stream.resource<transient>{%c6740480},
          wo %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_135::@main_dispatch_135_matmul_192x64x4096_f32xf16xf32(%c43876352_i32 : i32) {
          ro %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592}
        }
        stream.cmd.fill %c0_i8, %arg8[%c0 for %c424448] : i8 -> !stream.resource<transient>{%c1489408}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_136::@main_dispatch_136_elementwise_transpose_192x64_f16xf32(%c290816_i32 : i32) {
          ro %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592},
          rw %arg8[%c0 for %c1489408] : !stream.resource<transient>{%c1489408}
        }
        stream.cmd.dispatch @main_dispatch_112::@main_dispatch_112_matvec_like_4096x64_f32(%c42795008_i32, %c43859968_i32, %c43843584_i32 : i32, i32, i32) {
          ro %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_113::@main_dispatch_113_reduction_4096x64_f32(%c424448_i32 : i32) {
          ro %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592},
          ro %arg7[%c0 for %c1481216] : !stream.resource<transient>{%c1481216},
          wo %arg8[%c0 for %c1489408] : !stream.resource<transient>{%c1489408}
        }
        stream.cmd.dispatch @main_dispatch_102::@main_dispatch_102_transpose_128x64_f16(%c114688_i32 : i32) {
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c1489408] : !stream.resource<transient>{%c1489408}
        }
      }
    } => !stream.timepoint
    %36 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%35) => %result_22 : !stream.resource<transient>{%c3694592} => !stream.timepoint
    %37 = stream.timepoint.await %36 => %result_20 : !stream.resource<transient>{%c1489408}
    %38 = stream.resource.subview %37[%c1473024] : !stream.resource<transient>{%c1489408} -> !stream.resource<transient>{%c16384}
    %39 = util.optimization_barrier %38 : !stream.resource<transient>
    %result_24, %result_timepoint_25 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%36) => !stream.resource<transient>{%c2537984} => !stream.timepoint
    %result_26, %result_timepoint_27 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%36) => !stream.resource<transient>{%c1064960} => !stream.timepoint
    %40 = stream.timepoint.join max(%result_timepoint_25, %result_timepoint_27) => !stream.timepoint
    %41 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%40) => with(%result_20 as %arg4: !stream.resource<transient>{%c1489408}, %39 as %arg5: !stream.resource<transient>{%c16384}, %result_0 as %arg6: !stream.resource<transient>{%c64990976}, %result_24 as %arg7: !stream.resource<transient>{%c2537984}, %result_26 as %arg8: !stream.resource<transient>{%c1064960}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_103::@main_dispatch_103_matmul_4096x128x64_f32xf16xf32(%c39649280_i32, %c33357824_i32, %c37552128_i32, %c35454976_i32 : i32, i32, i32, i32) {
          ro %arg4[%c0 for %c1489408] : !stream.resource<transient>{%c1489408},
          ro %arg5[%c0 for %c16384] : !stream.resource<transient>{%c16384},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg7[%c0 for %c2537984] : !stream.resource<transient>{%c2537984}
        }
        stream.cmd.dispatch @main_dispatch_104::@main_dispatch_104_transpose_4096x64_f32(%c424448_i32, %c0_i32 : i32, i32) {
          ro %arg4[%c0 for %c1489408] : !stream.resource<transient>{%c1489408},
          wo %arg8[%c0 for %c1064960] : !stream.resource<transient>{%c1064960}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@main_dispatch_105_matmul_64x128x4096_f32xf16xf32(%c41746432_i32 : i32) {
          ro %arg8[%c0 for %c1064960] : !stream.resource<transient>{%c1064960},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c1064960] : !stream.resource<transient>{%c1064960}
        }
        stream.cmd.fill %c0_i8, %arg7[%c2097152 for %c424448] : i8 -> !stream.resource<transient>{%c2537984}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_106::@main_dispatch_106_elementwise_transpose_64x128_f16xf32(%c2355200_i32 : i32) {
          ro %arg8[%c0 for %c1064960] : !stream.resource<transient>{%c1064960},
          rw %arg7[%c0 for %c2537984] : !stream.resource<transient>{%c2537984}
        }
        stream.cmd.dispatch @main_dispatch_107::@main_dispatch_107_transpose_64x128_f16(%c98304_i32 : i32) {
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg7[%c0 for %c2537984] : !stream.resource<transient>{%c2537984}
        }
      }
    } => !stream.timepoint
    %42 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%41) => %result_26 : !stream.resource<transient>{%c1064960} => !stream.timepoint
    %43 = stream.timepoint.await %42 => %result_24 : !stream.resource<transient>{%c2537984}
    %44 = stream.resource.subview %43[%c2521600] : !stream.resource<transient>{%c2537984} -> !stream.resource<transient>{%c16384}
    %45 = util.optimization_barrier %44 : !stream.resource<transient>
    %result_28, %result_timepoint_29 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%42) => !stream.resource<transient>{%c1481216} => !stream.timepoint
    %result_30, %result_timepoint_31 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%42) => !stream.resource<transient>{%c2637824} => !stream.timepoint
    %46 = stream.timepoint.join max(%result_timepoint_29, %result_timepoint_31) => !stream.timepoint
    %47 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%46) => with(%result_24 as %arg4: !stream.resource<transient>{%c2537984}, %45 as %arg5: !stream.resource<transient>{%c16384}, %result_0 as %arg6: !stream.resource<transient>{%c64990976}, %result_20 as %arg7: !stream.resource<transient>{%c1489408}, %result_28 as %arg8: !stream.resource<transient>{%c1481216}, %result_30 as %arg9: !stream.resource<transient>{%c2637824}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_108::@main_dispatch_108_matmul_4096x64x128_f32xf16xf32 {
          ro %arg4[%c0 for %c2537984] : !stream.resource<transient>{%c2537984},
          ro %arg5[%c0 for %c16384] : !stream.resource<transient>{%c16384},
          wo %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824}
        }
        stream.cmd.dispatch @main_dispatch_109::@main_dispatch_109_transpose_4096x128_f32 {
          ro %arg4[%c0 for %c2537984] : !stream.resource<transient>{%c2537984},
          wo %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@main_dispatch_110_matmul_128x64x4096_f32xf16xf32(%c32833536_i32 : i32) {
          ro %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824}
        }
        stream.cmd.fill %c0_i8, %arg8[%c0 for %c424448] : i8 -> !stream.resource<transient>{%c1481216}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_111::@main_dispatch_111_elementwise_transpose_128x64_f16xf32(%c225280_i32 : i32) {
          ro %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824},
          rw %arg8[%c0 for %c1481216] : !stream.resource<transient>{%c1481216}
        }
        stream.cmd.dispatch @main_dispatch_112::@main_dispatch_112_matvec_like_4096x64_f32(%c31752192_i32, %c32817152_i32, %c32800768_i32 : i32, i32, i32) {
          ro %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_113::@main_dispatch_113_reduction_4096x64_f32(%c424448_i32 : i32) {
          ro %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824},
          ro %arg7[%c0 for %c1489408] : !stream.resource<transient>{%c1489408},
          wo %arg8[%c0 for %c1481216] : !stream.resource<transient>{%c1481216}
        }
        stream.cmd.dispatch @main_dispatch_114::@main_dispatch_114_transpose_64x64_f16(%c90112_i32 : i32) {
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c1481216] : !stream.resource<transient>{%c1481216}
        }
      }
    } => !stream.timepoint
    %48 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%47) => %result_30 : !stream.resource<transient>{%c2637824} => !stream.timepoint
    %49 = stream.timepoint.await %48 => %result_28 : !stream.resource<transient>{%c1481216}
    %50 = stream.resource.subview %49[%c1473024] : !stream.resource<transient>{%c1481216} -> !stream.resource<transient>{%c8192}
    %51 = util.optimization_barrier %50 : !stream.resource<transient>
    %result_32, %result_timepoint_33 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%48) => !stream.resource<transient>{%c6740480} => !stream.timepoint
    %result_34, %result_timepoint_35 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%48) => !stream.resource<transient>{%c20979712} => !stream.timepoint
    %52 = stream.timepoint.join max(%result_timepoint_33, %result_timepoint_35) => !stream.timepoint
    %53 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%52) => with(%result_28 as %arg4: !stream.resource<transient>{%c1481216}, %51 as %arg5: !stream.resource<transient>{%c8192}, %result_0 as %arg6: !stream.resource<transient>{%c64990976}, %result_32 as %arg7: !stream.resource<transient>{%c6740480}, %result_34 as %arg8: !stream.resource<transient>{%c20979712}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_115::@main_dispatch_115_matmul_4096x64x64_f32xf16xf32 {
          ro %arg4[%c0 for %c1481216] : !stream.resource<transient>{%c1481216},
          ro %arg5[%c0 for %c8192] : !stream.resource<transient>{%c8192},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_104::@main_dispatch_104_transpose_4096x64_f32(%c424448_i32, %c524288_i32 : i32, i32) {
          ro %arg4[%c0 for %c1481216] : !stream.resource<transient>{%c1481216},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@main_dispatch_117_matmul_64x64x4096_f32xf16xf32(%c31227904_i32 : i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.fill %c0_i8, %arg7[%c0 for %c424448] : i8 -> !stream.resource<transient>{%c6740480}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_118::@main_dispatch_118_elementwise_transpose_64x64_f16xf32(%c208896_i32 : i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          rw %arg7[%c0 for %c6740480] : !stream.resource<transient>{%c6740480}
        }
        stream.cmd.dispatch @main_dispatch_119::@main_dispatch_119_transpose_64x64x4x16_f32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_120::@main_dispatch_120_transpose_64x64x64_f32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@main_dispatch_121_batch_matmul_256x16x64x64_f32xf16xf32(%c29130752_i32 : i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_25::@main_dispatch_25_transpose_256x64x16_f16(%c24346624_i32, %c2629632_i32 : i32, i32) {
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_123::@main_dispatch_123_batch_matmul_256x64x64x16_f32xf16xf32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.fill %c0_i8, %arg8[%c5251072 for %c3145728] : i8 -> !stream.resource<transient>{%c20979712}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_124::@main_dispatch_124_elementwise_transpose_256x16x64_f16xf32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          rw %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_125::@main_dispatch_125_elementwise_16384x64_f32(%c29065216_i32 : i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
      }
      stream.cmd.dispatch @main_dispatch_126::@main_dispatch_126_matvec_like_256x64x64_f32(%c24870912_i32, %c29065216_i32 : i32, i32) {
        ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
        ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
        wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_127::@main_dispatch_127_batch_matmul_256x64x16x64_f32xf16xf32(%c16785408_i32, %c23298048_i32, %c8396800_i32 : i32, i32, i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.fill %c0_i8, %arg8[%c8921088 for %c3145728] : i8 -> !stream.resource<transient>{%c20979712}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_128::@main_dispatch_128_elementwise_262144_f16xf32(%c8396800_i32, %c9969664_i32 : i32, i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          rw %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_127::@main_dispatch_127_batch_matmul_256x64x16x64_f32xf16xf32(%c12591104_i32, %c23822336_i32, %c12066816_i32 : i32, i32, i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.fill %c0_i8, %arg8[%c0 for %c3145728] : i8 -> !stream.resource<transient>{%c20979712}
      }
      stream.cmd.dispatch @main_dispatch_128::@main_dispatch_128_elementwise_262144_f16xf32(%c12066816_i32, %c0_i32 : i32, i32) {
        ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
        rw %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_131::@main_dispatch_131_elementwise_transpose_3x64x4x64x16_f32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          wo %arg7[%c0 for %c6740480] : !stream.resource<transient>{%c6740480},
          wo %arg7[%c0 for %c6740480] : !stream.resource<transient>{%c6740480}
        }
        stream.cmd.dispatch @main_dispatch_132::@main_dispatch_132_transpose_64x192_f16(%c65536_i32 : i32) {
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg7[%c0 for %c6740480] : !stream.resource<transient>{%c6740480}
        }
      }
    } => !stream.timepoint
    %54 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%53) => %result_34 : !stream.resource<transient>{%c20979712} => !stream.timepoint
    %55 = stream.timepoint.await %54 => %result_32 : !stream.resource<transient>{%c6740480}
    %56 = stream.resource.subview %55[%c6715904] : !stream.resource<transient>{%c6740480} -> !stream.resource<transient>{%c24576}
    %57 = util.optimization_barrier %56 : !stream.resource<transient>
    %result_36, %result_timepoint_37 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%54) => !stream.resource<transient>{%c1489408} => !stream.timepoint
    %result_38, %result_timepoint_39 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%54) => !stream.resource<transient>{%c3694592} => !stream.timepoint
    %58 = stream.timepoint.join max(%result_timepoint_37, %result_timepoint_39) => !stream.timepoint
    %59 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%58) => with(%result_32 as %arg4: !stream.resource<transient>{%c6740480}, %57 as %arg5: !stream.resource<transient>{%c24576}, %result_0 as %arg6: !stream.resource<transient>{%c64990976}, %result_28 as %arg7: !stream.resource<transient>{%c1481216}, %result_36 as %arg8: !stream.resource<transient>{%c1489408}, %result_38 as %arg9: !stream.resource<transient>{%c3694592}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_133::@main_dispatch_133_matmul_4096x64x192_f32xf16xf32 {
          ro %arg4[%c0 for %c6740480] : !stream.resource<transient>{%c6740480},
          ro %arg5[%c0 for %c24576] : !stream.resource<transient>{%c24576},
          wo %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592}
        }
        stream.cmd.dispatch @main_dispatch_134::@main_dispatch_134_transpose_3x64x4x64x16_f32 {
          ro %arg4[%c0 for %c6740480] : !stream.resource<transient>{%c6740480},
          wo %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_135::@main_dispatch_135_matmul_192x64x4096_f32xf16xf32(%c22773760_i32 : i32) {
          ro %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592}
        }
        stream.cmd.fill %c0_i8, %arg8[%c0 for %c424448] : i8 -> !stream.resource<transient>{%c1489408}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_136::@main_dispatch_136_elementwise_transpose_192x64_f16xf32(%c159744_i32 : i32) {
          ro %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592},
          rw %arg8[%c0 for %c1489408] : !stream.resource<transient>{%c1489408}
        }
        stream.cmd.dispatch @main_dispatch_112::@main_dispatch_112_matvec_like_4096x64_f32(%c21692416_i32, %c22757376_i32, %c22740992_i32 : i32, i32, i32) {
          ro %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_113::@main_dispatch_113_reduction_4096x64_f32(%c424448_i32 : i32) {
          ro %arg9[%c0 for %c3694592] : !stream.resource<transient>{%c3694592},
          ro %arg7[%c0 for %c1481216] : !stream.resource<transient>{%c1481216},
          wo %arg8[%c0 for %c1489408] : !stream.resource<transient>{%c1489408}
        }
        stream.cmd.dispatch @main_dispatch_102::@main_dispatch_102_transpose_128x64_f16(%c49152_i32 : i32) {
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c1489408] : !stream.resource<transient>{%c1489408}
        }
      }
    } => !stream.timepoint
    %60 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%59) => %result_38 : !stream.resource<transient>{%c3694592} => !stream.timepoint
    %61 = stream.timepoint.await %60 => %result_36 : !stream.resource<transient>{%c1489408}
    %62 = stream.resource.subview %61[%c1473024] : !stream.resource<transient>{%c1489408} -> !stream.resource<transient>{%c16384}
    %63 = util.optimization_barrier %62 : !stream.resource<transient>
    %result_40, %result_timepoint_41 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%60) => !stream.resource<transient>{%c2537984} => !stream.timepoint
    %result_42, %result_timepoint_43 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%60) => !stream.resource<transient>{%c1064960} => !stream.timepoint
    %64 = stream.timepoint.join max(%result_timepoint_41, %result_timepoint_43) => !stream.timepoint
    %65 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%64) => with(%result_36 as %arg4: !stream.resource<transient>{%c1489408}, %63 as %arg5: !stream.resource<transient>{%c16384}, %result_0 as %arg6: !stream.resource<transient>{%c64990976}, %result_40 as %arg7: !stream.resource<transient>{%c2537984}, %result_42 as %arg8: !stream.resource<transient>{%c1064960}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_103::@main_dispatch_103_matmul_4096x128x64_f32xf16xf32(%c18546688_i32, %c12255232_i32, %c16449536_i32, %c14352384_i32 : i32, i32, i32, i32) {
          ro %arg4[%c0 for %c1489408] : !stream.resource<transient>{%c1489408},
          ro %arg5[%c0 for %c16384] : !stream.resource<transient>{%c16384},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg7[%c0 for %c2537984] : !stream.resource<transient>{%c2537984}
        }
        stream.cmd.dispatch @main_dispatch_104::@main_dispatch_104_transpose_4096x64_f32(%c424448_i32, %c0_i32 : i32, i32) {
          ro %arg4[%c0 for %c1489408] : !stream.resource<transient>{%c1489408},
          wo %arg8[%c0 for %c1064960] : !stream.resource<transient>{%c1064960}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@main_dispatch_105_matmul_64x128x4096_f32xf16xf32(%c20643840_i32 : i32) {
          ro %arg8[%c0 for %c1064960] : !stream.resource<transient>{%c1064960},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c1064960] : !stream.resource<transient>{%c1064960}
        }
        stream.cmd.fill %c0_i8, %arg7[%c2097152 for %c424448] : i8 -> !stream.resource<transient>{%c2537984}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_106::@main_dispatch_106_elementwise_transpose_64x128_f16xf32(%c2224128_i32 : i32) {
          ro %arg8[%c0 for %c1064960] : !stream.resource<transient>{%c1064960},
          rw %arg7[%c0 for %c2537984] : !stream.resource<transient>{%c2537984}
        }
        stream.cmd.dispatch @main_dispatch_107::@main_dispatch_107_transpose_64x128_f16(%c32768_i32 : i32) {
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg7[%c0 for %c2537984] : !stream.resource<transient>{%c2537984}
        }
      }
    } => !stream.timepoint
    %66 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%65) => %result_42 : !stream.resource<transient>{%c1064960} => !stream.timepoint
    %67 = stream.timepoint.await %66 => %result_40 : !stream.resource<transient>{%c2537984}
    %68 = stream.resource.subview %67[%c2521600] : !stream.resource<transient>{%c2537984} -> !stream.resource<transient>{%c16384}
    %69 = util.optimization_barrier %68 : !stream.resource<transient>
    %result_44, %result_timepoint_45 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%66) => !stream.resource<transient>{%c1481216} => !stream.timepoint
    %result_46, %result_timepoint_47 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%66) => !stream.resource<transient>{%c2637824} => !stream.timepoint
    %70 = stream.timepoint.join max(%result_timepoint_45, %result_timepoint_47) => !stream.timepoint
    %71 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%70) => with(%result_40 as %arg4: !stream.resource<transient>{%c2537984}, %69 as %arg5: !stream.resource<transient>{%c16384}, %result_0 as %arg6: !stream.resource<transient>{%c64990976}, %result_36 as %arg7: !stream.resource<transient>{%c1489408}, %result_44 as %arg8: !stream.resource<transient>{%c1481216}, %result_46 as %arg9: !stream.resource<transient>{%c2637824}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_108::@main_dispatch_108_matmul_4096x64x128_f32xf16xf32 {
          ro %arg4[%c0 for %c2537984] : !stream.resource<transient>{%c2537984},
          ro %arg5[%c0 for %c16384] : !stream.resource<transient>{%c16384},
          wo %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824}
        }
        stream.cmd.dispatch @main_dispatch_109::@main_dispatch_109_transpose_4096x128_f32 {
          ro %arg4[%c0 for %c2537984] : !stream.resource<transient>{%c2537984},
          wo %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@main_dispatch_110_matmul_128x64x4096_f32xf16xf32(%c11730944_i32 : i32) {
          ro %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824}
        }
        stream.cmd.fill %c0_i8, %arg8[%c0 for %c424448] : i8 -> !stream.resource<transient>{%c1481216}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_111::@main_dispatch_111_elementwise_transpose_128x64_f16xf32(%c94208_i32 : i32) {
          ro %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824},
          rw %arg8[%c0 for %c1481216] : !stream.resource<transient>{%c1481216}
        }
        stream.cmd.dispatch @main_dispatch_112::@main_dispatch_112_matvec_like_4096x64_f32(%c10649600_i32, %c11714560_i32, %c11698176_i32 : i32, i32, i32) {
          ro %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_113::@main_dispatch_113_reduction_4096x64_f32(%c424448_i32 : i32) {
          ro %arg9[%c0 for %c2637824] : !stream.resource<transient>{%c2637824},
          ro %arg7[%c0 for %c1489408] : !stream.resource<transient>{%c1489408},
          wo %arg8[%c0 for %c1481216] : !stream.resource<transient>{%c1481216}
        }
        stream.cmd.dispatch @main_dispatch_114::@main_dispatch_114_transpose_64x64_f16(%c24576_i32 : i32) {
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c1481216] : !stream.resource<transient>{%c1481216}
        }
      }
    } => !stream.timepoint
    %72 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%71) => %result_46 : !stream.resource<transient>{%c2637824} => !stream.timepoint
    %73 = stream.timepoint.await %72 => %result_44 : !stream.resource<transient>{%c1481216}
    %74 = stream.resource.subview %73[%c1473024] : !stream.resource<transient>{%c1481216} -> !stream.resource<transient>{%c8192}
    %75 = util.optimization_barrier %74 : !stream.resource<transient>
    %result_48, %result_timepoint_49 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%72) => !stream.resource<transient>{%c6740480} => !stream.timepoint
    %result_50, %result_timepoint_51 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%72) => !stream.resource<transient>{%c20979712} => !stream.timepoint
    %76 = stream.timepoint.join max(%result_timepoint_49, %result_timepoint_51) => !stream.timepoint
    %77 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%76) => with(%result_44 as %arg4: !stream.resource<transient>{%c1481216}, %75 as %arg5: !stream.resource<transient>{%c8192}, %result_0 as %arg6: !stream.resource<transient>{%c64990976}, %result_48 as %arg7: !stream.resource<transient>{%c6740480}, %result_50 as %arg8: !stream.resource<transient>{%c20979712}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_115::@main_dispatch_115_matmul_4096x64x64_f32xf16xf32 {
          ro %arg4[%c0 for %c1481216] : !stream.resource<transient>{%c1481216},
          ro %arg5[%c0 for %c8192] : !stream.resource<transient>{%c8192},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_104::@main_dispatch_104_transpose_4096x64_f32(%c424448_i32, %c524288_i32 : i32, i32) {
          ro %arg4[%c0 for %c1481216] : !stream.resource<transient>{%c1481216},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@main_dispatch_117_matmul_64x64x4096_f32xf16xf32(%c10125312_i32 : i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.fill %c0_i8, %arg7[%c0 for %c424448] : i8 -> !stream.resource<transient>{%c6740480}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_118::@main_dispatch_118_elementwise_transpose_64x64_f16xf32(%c77824_i32 : i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          rw %arg7[%c0 for %c6740480] : !stream.resource<transient>{%c6740480}
        }
        stream.cmd.dispatch @main_dispatch_119::@main_dispatch_119_transpose_64x64x4x16_f32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_120::@main_dispatch_120_transpose_64x64x64_f32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@main_dispatch_121_batch_matmul_256x16x64x64_f32xf16xf32(%c8028160_i32 : i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_25::@main_dispatch_25_transpose_256x64x16_f16(%c3244032_i32, %c2629632_i32 : i32, i32) {
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_123::@main_dispatch_123_batch_matmul_256x64x64x16_f32xf16xf32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.fill %c0_i8, %arg8[%c5251072 for %c3145728] : i8 -> !stream.resource<transient>{%c20979712}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_124::@main_dispatch_124_elementwise_transpose_256x16x64_f16xf32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          rw %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_125::@main_dispatch_125_elementwise_16384x64_f32(%c7962624_i32 : i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
      }
      stream.cmd.dispatch @main_dispatch_126::@main_dispatch_126_matvec_like_256x64x64_f32(%c3768320_i32, %c7962624_i32 : i32, i32) {
        ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
        ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
        wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
        wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_127::@main_dispatch_127_batch_matmul_256x64x16x64_f32xf16xf32(%c16785408_i32, %c2195456_i32, %c8396800_i32 : i32, i32, i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.fill %c0_i8, %arg8[%c8921088 for %c3145728] : i8 -> !stream.resource<transient>{%c20979712}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_128::@main_dispatch_128_elementwise_262144_f16xf32(%c8396800_i32, %c9969664_i32 : i32, i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          rw %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.dispatch @main_dispatch_127::@main_dispatch_127_batch_matmul_256x64x16x64_f32xf16xf32(%c12591104_i32, %c2719744_i32, %c12066816_i32 : i32, i32, i32) {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
        }
        stream.cmd.fill %c0_i8, %arg8[%c0 for %c3145728] : i8 -> !stream.resource<transient>{%c20979712}
      }
      stream.cmd.dispatch @main_dispatch_128::@main_dispatch_128_elementwise_262144_f16xf32(%c12066816_i32, %c0_i32 : i32, i32) {
        ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
        rw %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_131::@main_dispatch_131_elementwise_transpose_3x64x4x64x16_f32 {
          ro %arg8[%c0 for %c20979712] : !stream.resource<transient>{%c20979712},
          wo %arg7[%c0 for %c6740480] : !stream.resource<transient>{%c6740480},
          wo %arg7[%c0 for %c6740480] : !stream.resource<transient>{%c6740480}
        }
        stream.cmd.dispatch @main_dispatch_132::@main_dispatch_132_transpose_64x192_f16(%c0_i32 : i32) {
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg7[%c0 for %c6740480] : !stream.resource<transient>{%c6740480}
        }
      }
    } => !stream.timepoint
    %78 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%77) => %result_50 : !stream.resource<transient>{%c20979712} => !stream.timepoint
    %79 = stream.timepoint.await %78 => %result_48 : !stream.resource<transient>{%c6740480}
    %80 = stream.resource.subview %79[%c6715904] : !stream.resource<transient>{%c6740480} -> !stream.resource<transient>{%c24576}
    %81 = util.optimization_barrier %80 : !stream.resource<transient>
    %result_52, %result_timepoint_53 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%78) => !stream.resource<external>{%c848896} => !stream.timepoint
    %result_54, %result_timepoint_55 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) await(%78) => !stream.resource<transient>{%c4119040} => !stream.timepoint
    %82 = stream.timepoint.join max(%result_timepoint_53, %result_timepoint_55) => !stream.timepoint
    %83 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%82) => with(%result_48 as %arg4: !stream.resource<transient>{%c6740480}, %81 as %arg5: !stream.resource<transient>{%c24576}, %result_0 as %arg6: !stream.resource<transient>{%c64990976}, %result_44 as %arg7: !stream.resource<transient>{%c1481216}, %0 as %arg8: !stream.resource<external>{%c424448}, %1 as %arg9: !stream.resource<external>{%c424448}, %result_4 as %arg10: !stream.resource<transient>{%c1489408}, %result_8 as %arg11: !stream.resource<transient>{%c2537984}, %result_12 as %arg12: !stream.resource<transient>{%c1481216}, %result_16 as %arg13: !stream.resource<transient>{%c6740480}, %result_20 as %arg14: !stream.resource<transient>{%c1489408}, %result_24 as %arg15: !stream.resource<transient>{%c2537984}, %result_28 as %arg16: !stream.resource<transient>{%c1481216}, %result_32 as %arg17: !stream.resource<transient>{%c6740480}, %result_36 as %arg18: !stream.resource<transient>{%c1489408}, %result_40 as %arg19: !stream.resource<transient>{%c2537984}, %result_52 as %arg20: !stream.resource<external>{%c848896}, %result_54 as %arg21: !stream.resource<transient>{%c4119040}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_133::@main_dispatch_133_matmul_4096x64x192_f32xf16xf32 {
          ro %arg4[%c0 for %c6740480] : !stream.resource<transient>{%c6740480},
          ro %arg5[%c0 for %c24576] : !stream.resource<transient>{%c24576},
          wo %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040}
        }
        stream.cmd.dispatch @main_dispatch_134::@main_dispatch_134_transpose_3x64x4x64x16_f32 {
          ro %arg4[%c0 for %c6740480] : !stream.resource<transient>{%c6740480},
          wo %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_135::@main_dispatch_135_matmul_192x64x4096_f32xf16xf32(%c1671168_i32 : i32) {
          ro %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040}
        }
        stream.cmd.fill %c0_i8, %arg21[%c3694592 for %c424448] : i8 -> !stream.resource<transient>{%c4119040}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_136::@main_dispatch_136_elementwise_transpose_192x64_f16xf32(%c3723264_i32 : i32) {
          ro %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040},
          rw %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040}
        }
        stream.cmd.dispatch @main_dispatch_112::@main_dispatch_112_matvec_like_4096x64_f32(%c589824_i32, %c1654784_i32, %c1638400_i32 : i32, i32, i32) {
          ro %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_113::@main_dispatch_113_reduction_4096x64_f32(%c1572864_i32 : i32) {
          ro %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040},
          ro %arg7[%c0 for %c1481216] : !stream.resource<transient>{%c1481216},
          wo %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040}
        }
        stream.cmd.fill %c0_i8, %arg21[%c0 for %c424448] : i8 -> !stream.resource<transient>{%c4119040}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_213::@main_dispatch_213_reduction_4096x64_f32 {
          ro %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040},
          rw %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040}
        }
        stream.cmd.dispatch @main_dispatch_104::@main_dispatch_104_transpose_4096x64_f32(%c1572864_i32, %c2621440_i32 : i32, i32) {
          ro %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040},
          wo %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_215::@main_dispatch_215_matmul_64x48x4096_f32xf16xf32 {
          ro %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040},
          ro %arg6[%c0 for %c64990976] : !stream.resource<transient>{%c64990976},
          wo %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040}
        }
        stream.cmd.fill %c0_i8, %arg21[%c424448 for %c424448] : i8 -> !stream.resource<transient>{%c4119040}
      }
      stream.cmd.dispatch @main_dispatch_216::@main_dispatch_216_elementwise_transpose_64x48_f16xf32 {
        ro %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040},
        rw %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040}
      }
      stream.cmd.dispatch @main_dispatch_217::@main_dispatch_217_elementwise_106112_f32 {
        ro %arg8[%c0 for %c424448] : !stream.resource<external>{%c424448},
        ro %arg9[%c0 for %c424448] : !stream.resource<external>{%c424448},
        ro %arg10[%c0 for %c1489408] : !stream.resource<transient>{%c1489408},
        ro %arg11[%c0 for %c2537984] : !stream.resource<transient>{%c2537984},
        ro %arg12[%c0 for %c1481216] : !stream.resource<transient>{%c1481216},
        ro %arg13[%c0 for %c6740480] : !stream.resource<transient>{%c6740480},
        ro %arg14[%c0 for %c1489408] : !stream.resource<transient>{%c1489408},
        ro %arg15[%c0 for %c2537984] : !stream.resource<transient>{%c2537984},
        ro %arg16[%c0 for %c1481216] : !stream.resource<transient>{%c1481216},
        ro %arg17[%c0 for %c6740480] : !stream.resource<transient>{%c6740480},
        ro %arg18[%c0 for %c1489408] : !stream.resource<transient>{%c1489408},
        ro %arg19[%c0 for %c2537984] : !stream.resource<transient>{%c2537984},
        ro %arg7[%c0 for %c1481216] : !stream.resource<transient>{%c1481216},
        ro %arg4[%c0 for %c6740480] : !stream.resource<transient>{%c6740480},
        ro %arg21[%c0 for %c4119040] : !stream.resource<transient>{%c4119040},
        wo %arg20[%c0 for %c848896] : !stream.resource<external>{%c848896},
        wo %arg20[%c0 for %c848896] : !stream.resource<external>{%c848896}
      }
    } => !stream.timepoint
    %84 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%83) => %result_54 : !stream.resource<transient>{%c4119040} => !stream.timepoint
    %85 = stream.timepoint.await %84 => %result_52 : !stream.resource<external>{%c848896}
    %86 = stream.resource.subview %85[%c424448] : !stream.resource<external>{%c848896} -> !stream.resource<external>{%c424448}
    %87 = stream.resource.subview %85[%c0] : !stream.resource<external>{%c848896} -> !stream.resource<external>{%c424448}
    %88 = stream.tensor.export on(#hal.device.affinity<@__device_0>) %86 : tensor<106112xf32> in !stream.resource<external>{%c424448} -> !hal.buffer_view
    %89 = stream.tensor.export on(#hal.device.affinity<@__device_0>) %87 : tensor<106112xf32> in !stream.resource<external>{%c424448} -> !hal.buffer_view
    %90 = stream.tensor.export on(#hal.device.affinity<@__device_0>) %7#1 : tensor<f32> in !stream.resource<external>{%c4} -> !hal.buffer_view
    util.return %88, %89, %90 : !hal.buffer_view, !hal.buffer_view, !hal.buffer_view
  }
}