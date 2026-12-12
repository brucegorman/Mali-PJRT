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
            %1[<umin = 6144, umax = 6144, udiv = 6144>, <umin = 71680, umax = 71680, udiv = 71680>, <umin = 137216, umax = 137216, udiv = 137216>]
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
            %1[<umin = 30720, umax = 30720, udiv = 30720>, <umin = 96256, umax = 96256, udiv = 96256>, <umin = 161792, umax = 161792, udiv = 161792>]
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
            %1[<umin = 38912, umax = 38912, udiv = 38912>, <umin = 55296, umax = 55296, udiv = 55296>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 169984, umax = 169984, udiv = 169984>, <umin = 186368, umax = 186368, udiv = 186368>]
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
        %c202752 = arith.constant 202752 : index
        %0 = stream.binding.subspan %arg0[%c421888] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>>
        %1 = stream.binding.subspan %arg1[%c202752] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<640xf16>>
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
        %c204032 = arith.constant 204032 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x4x8x12xi8>>
        %1 = stream.binding.subspan %arg1[%c204032] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x8x4x12xf16>>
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
      func.func @main_dispatch_15_matmul_4096x64x48_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c204032 = arith.constant 204032 : index
        %c0 = arith.constant 0 : index
        %c597248 = arith.constant 597248 : index
        %0 = stream.binding.subspan %arg0[%c204032] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x48xf16>>
        %1 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<48x64xf16>>
        %2 = stream.binding.subspan %arg1[%c597248] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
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
        %c597248 = arith.constant 597248 : index
        %c12288 = arith.constant 12288 : index
        %c1645824 = arith.constant 1645824 : index
        %0 = stream.binding.subspan %arg0[%c597248] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
        %1 = stream.binding.subspan %arg1[%c12288] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
        %2 = stream.binding.subspan %arg2[%c1645824] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4096xf32>>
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
            %0[<umin = 1645824, umax = 1645824, udiv = 1645824>, <umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 65641728, umax = 65641728, udiv = 65641728>], 
            %1[<umin = 597248, umax = 597248, udiv = 597248>, <umin = 1645824, umax = 1645824, udiv = 1645824>, <umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 47291648, umax = 47291648, udiv = 47291648>]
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
            %0[<umin = 597248, umax = 597248, udiv = 597248>, <umin = 1645824, umax = 1645824, udiv = 1645824>, <umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 47291648, umax = 47291648, udiv = 47291648>], 
            %1[<umin = 2694400, umax = 2694400, udiv = 2694400>, <umin = 6462720, umax = 6462720, udiv = 6462720>, <umin = 9116928, umax = 9116928, udiv = 9116928>, <umin = 9215232, umax = 9215232, udiv = 9215232>, <umin = 9248000, umax = 9248000, udiv = 9248000>, <umin = 9346304, umax = 9346304, udiv = 9346304>, <umin = 9379072, umax = 9379072, udiv = 9379072>], 
            %2[<umin = 2710784, umax = 2710784, udiv = 2710784>, <umin = 6479104, umax = 6479104, udiv = 6479104>, <umin = 9133312, umax = 9133312, udiv = 9133312>, <umin = 9231616, umax = 9231616, udiv = 9231616>, <umin = 9264384, umax = 9264384, udiv = 9264384>, <umin = 9362688, umax = 9362688, udiv = 9362688>, <umin = 9395456, umax = 9395456, udiv = 9395456>]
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
            %0[<umin = 597248, umax = 597248, udiv = 597248>, <umin = 1645824, umax = 1645824, udiv = 1645824>, <umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 44670208, umax = 44670208, udiv = 44670208>], 
            %1[<umin = 2710784, umax = 2710784, udiv = 2710784>, <umin = 6479104, umax = 6479104, udiv = 6479104>, <umin = 9133312, umax = 9133312, udiv = 9133312>, <umin = 9231616, umax = 9231616, udiv = 9231616>, <umin = 9264384, umax = 9264384, udiv = 9264384>, <umin = 9362688, umax = 9362688, udiv = 9362688>], 
            %2[<umin = 2727168, umax = 2727168, udiv = 2727168>, <umin = 6495488, umax = 6495488, udiv = 6495488>, <umin = 24222976, umax = 24222976, udiv = 24222976>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 30514432, umax = 30514432, udiv = 30514432>, <umin = 48864512, umax = 48864512, udiv = 48864512>]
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
      func.func @main_dispatch_20_matmul_4096x192x64_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 2727168, umax = 2727168, udiv = 2727168>, <umin = 24222976, umax = 24222976, udiv = 24222976>, <umin = 30514432, umax = 30514432, udiv = 30514432>], 
            %1[<umin = 6144, umax = 6144, udiv = 6144>, <umin = 71680, umax = 71680, udiv = 71680>, <umin = 137216, umax = 137216, udiv = 137216>], 
            %2[<umin = 3251456, umax = 3251456, udiv = 3251456>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 45718784, umax = 45718784, udiv = 45718784>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x192xf32>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>> -> tensor<64x192xf16>
        %9 = tensor.empty() : tensor<4096x192xf32>
        %10 = linalg.fill ins(%cst : f32) outs(%9 : tensor<4096x192xf32>) -> tensor<4096x192xf32>
        %11 = linalg.matmul ins(%7, %8 : tensor<4096x64xf16>, tensor<64x192xf16>) outs(%10 : tensor<4096x192xf32>) -> tensor<4096x192xf32>
        iree_tensor_ext.dispatch.tensor.store %11, %6, offsets = [0, 0], sizes = [4096, 192], strides = [1, 1] : tensor<4096x192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x192xf32>>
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
      func.func @main_dispatch_21_transpose_64x64x3x4x16_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 3251456, umax = 3251456, udiv = 3251456>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 45718784, umax = 45718784, udiv = 45718784>], 
            %1[<umin = 6397184, umax = 6397184, udiv = 6397184>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 48864512, umax = 48864512, udiv = 48864512>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x3x4x16xf32>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x64x4x64x16xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0, 0, 0, 0], sizes = [64, 64, 3, 4, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x3x4x16xf32>> -> tensor<64x64x3x4x16xf32>
        %6 = tensor.empty() : tensor<3x64x4x64x16xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d2, d0, d3, d1, d4)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%5 : tensor<64x64x3x4x16xf32>) outs(%6 : tensor<3x64x4x64x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<3x64x4x64x16xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0, 0, 0, 0, 0], sizes = [3, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : tensor<3x64x4x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x64x4x64x16xf32>>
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
      func.func @main_dispatch_22_elementwise_64x4x64x16_f32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 6397184, umax = 6397184, udiv = 6397184>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 48864512, umax = 48864512, udiv = 48864512>], 
            %1[<umin = 3251456, umax = 3251456, udiv = 3251456>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 45718784, umax = 45718784, udiv = 45718784>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
        %5 = tensor.empty() : tensor<64x4x64x16xf16>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0, 0, 0, 0], sizes = [1, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<64x4x64x16xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%6 : tensor<64x4x64x16xf32>) outs(%5 : tensor<64x4x64x16xf16>) {
        ^bb0(%in: f32, %out: f16):
          %8 = arith.truncf %in : f32 to f16
          linalg.yield %8 : f16
        } -> tensor<64x4x64x16xf16>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<64x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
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
      func.func @main_dispatch_23_elementwise_64x4x64x16_f32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 6397184, umax = 6397184, udiv = 6397184>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 48864512, umax = 48864512, udiv = 48864512>], 
            %1[<umin = 3775744, umax = 3775744, udiv = 3775744>, <umin = 25271552, umax = 25271552, udiv = 25271552>, <umin = 46243072, umax = 46243072, udiv = 46243072>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
        %5 = tensor.empty() : tensor<64x4x64x16xf16>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [1, 0, 0, 0, 0], sizes = [1, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<64x4x64x16xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%6 : tensor<64x4x64x16xf32>) outs(%5 : tensor<64x4x64x16xf16>) {
        ^bb0(%in: f32, %out: f16):
          %8 = arith.truncf %in : f32 to f16
          linalg.yield %8 : f16
        } -> tensor<64x4x64x16xf16>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<64x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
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
      func.func @main_dispatch_24_elementwise_64x4x64x16_f32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 6397184, umax = 6397184, udiv = 6397184>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 48864512, umax = 48864512, udiv = 48864512>], 
            %1[<umin = 4300032, umax = 4300032, udiv = 4300032>, <umin = 25795840, umax = 25795840, udiv = 25795840>, <umin = 46767360, umax = 46767360, udiv = 46767360>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
        %5 = tensor.empty() : tensor<64x4x64x16xf16>
        %6 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [2, 0, 0, 0, 0], sizes = [1, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<64x4x64x16xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%6 : tensor<64x4x64x16xf32>) outs(%5 : tensor<64x4x64x16xf16>) {
        ^bb0(%in: f32, %out: f16):
          %8 = arith.truncf %in : f32 to f16
          linalg.yield %8 : f16
        } -> tensor<64x4x64x16xf16>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<64x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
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
            %0[<umin = 3775744, umax = 3775744, udiv = 3775744>, <umin = 25271552, umax = 25271552, udiv = 25271552>, <umin = 46243072, umax = 46243072, udiv = 46243072>, <umin = 46767360, umax = 46767360, udiv = 46767360>, <umin = 25795840, umax = 25795840, udiv = 25795840>, <umin = 4300032, umax = 4300032, udiv = 4300032>], 
            %1[<umin = 4824320, umax = 4824320, udiv = 4824320>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 50861824, umax = 50861824, udiv = 50861824>, <umin = 50761984, umax = 50761984, udiv = 50761984>, <umin = 7935744, umax = 7935744, udiv = 7935744>]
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
      func.func @main_dispatch_26_batch_matmul_256x64x64x16_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 4.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 3251456, umax = 3251456, udiv = 3251456>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 45718784, umax = 45718784, udiv = 45718784>], 
            %1[<umin = 4824320, umax = 4824320, udiv = 4824320>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 47291648, umax = 47291648, udiv = 47291648>], 
            %2[<umin = 5348608, umax = 5348608, udiv = 5348608>, <umin = 26844416, umax = 26844416, udiv = 26844416>, <umin = 47815936, umax = 47815936, udiv = 47815936>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>> -> tensor<256x64x16xf16>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>> -> tensor<256x16x64xf16>
        %9 = tensor.empty() : tensor<256x64x64xf32>
        %10 = linalg.fill ins(%cst : f32) outs(%9 : tensor<256x64x64xf32>) -> tensor<256x64x64xf32>
        %11 = linalg.batch_matmul ins(%7, %8 : tensor<256x64x16xf16>, tensor<256x16x64xf16>) outs(%10 : tensor<256x64x64xf32>) -> tensor<256x64x64xf32>
        %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%11 : tensor<256x64x64xf32>) outs(%9 : tensor<256x64x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          %13 = arith.divf %in, %cst_0 : f32
          linalg.yield %13 : f32
        } -> tensor<256x64x64xf32>
        iree_tensor_ext.dispatch.tensor.store %12, %6, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : tensor<256x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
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
      func.func @main_dispatch_27_reduction_16384x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %cst = arith.constant 0xFF800000 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 5348608, umax = 5348608, udiv = 5348608>, <umin = 26844416, umax = 26844416, udiv = 26844416>, <umin = 47815936, umax = 47815936, udiv = 47815936>], 
            %1[<umin = 9542912, umax = 9542912, udiv = 9542912>, <umin = 31038720, umax = 31038720, udiv = 31038720>, <umin = 52010240, umax = 52010240, udiv = 52010240>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf32>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x64xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [16384, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf32>> -> tensor<16384x64xf32>
        %6 = tensor.empty() : tensor<16384xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<16384xf32>) -> tensor<16384xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%5 : tensor<16384x64xf32>) outs(%7 : tensor<16384xf32>) {
        ^bb0(%in: f32, %out: f32):
          %11 = arith.maximumf %out, %in : f32
          linalg.yield %11 : f32
        } -> tensor<16384xf32>
        %9 = tensor.empty() : tensor<16384x64xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%5, %8 : tensor<16384x64xf32>, tensor<16384xf32>) outs(%9 : tensor<16384x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %11 = arith.subf %in, %in_0 : f32
          %12 = math.exp %11 : f32
          linalg.yield %12 : f32
        } -> tensor<16384x64xf32>
        iree_tensor_ext.dispatch.tensor.store %10, %4, offsets = [0, 0], sizes = [16384, 64], strides = [1, 1] : tensor<16384x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x64xf32>>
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
            %0[<umin = 9542912, umax = 9542912, udiv = 9542912>, <umin = 31038720, umax = 31038720, udiv = 31038720>, <umin = 52010240, umax = 52010240, udiv = 52010240>], 
            %1[<umin = 4824320, umax = 4824320, udiv = 4824320>, <umin = 9149696, umax = 9149696, udiv = 9149696>, <umin = 9280768, umax = 9280768, udiv = 9280768>]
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
      func.func @main_dispatch_29_softmax_64x4x64x64xf32_generic(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 5348608, umax = 5348608, udiv = 5348608>, <umin = 26844416, umax = 26844416, udiv = 26844416>, <umin = 47815936, umax = 47815936, udiv = 47815936>], 
            %1[<umin = 13737216, umax = 13737216, udiv = 13737216>, <umin = 35233024, umax = 35233024, udiv = 35233024>, <umin = 56204544, umax = 56204544, udiv = 56204544>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4x64x64xf32>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x64xf16>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4x64x64xf32>> -> tensor<64x4x64x64xf32>
        %6 = tensor.empty() : tensor<64x4x64x64xf16>
        %7 = tensor.empty() : tensor<64x4x64x64xf32>
        %8 = linalg.softmax dimension(3) ins(%5 : tensor<64x4x64x64xf32>) outs(%7 : tensor<64x4x64x64xf32>) -> tensor<64x4x64x64xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<64x4x64x64xf32>) outs(%6 : tensor<64x4x64x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %10 = arith.truncf %in : f32 to f16
          linalg.yield %10 : f16
        } -> tensor<64x4x64x64xf16>
        iree_tensor_ext.dispatch.tensor.store %9, %4, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 64], strides = [1, 1, 1, 1] : tensor<64x4x64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x64xf16>>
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
      func.func @main_dispatch_30_batch_matmul_256x64x16x64_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 13737216, umax = 13737216, udiv = 13737216>, <umin = 35233024, umax = 35233024, udiv = 35233024>, <umin = 56204544, umax = 56204544, udiv = 56204544>], 
            %1[<umin = 4300032, umax = 4300032, udiv = 4300032>, <umin = 25795840, umax = 25795840, udiv = 25795840>, <umin = 46767360, umax = 46767360, udiv = 46767360>], 
            %2[<umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 47291648, umax = 47291648, udiv = 47291648>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf32>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>> -> tensor<256x64x64xf16>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>> -> tensor<256x64x16xf16>
        %9 = tensor.empty() : tensor<256x64x16xf32>
        %10 = linalg.fill ins(%cst : f32) outs(%9 : tensor<256x64x16xf32>) -> tensor<256x64x16xf32>
        %11 = linalg.batch_matmul ins(%7, %8 : tensor<256x64x64xf16>, tensor<256x64x16xf16>) outs(%10 : tensor<256x64x16xf32>) -> tensor<256x64x16xf32>
        iree_tensor_ext.dispatch.tensor.store %11, %6, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : tensor<256x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf32>>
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
      func.func @main_dispatch_31_elementwise_transpose_64x4x64x16_f32xf16(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 47291648, umax = 47291648, udiv = 47291648>], 
            %1[<umin = 5938432, umax = 5938432, udiv = 5938432>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 48340224, umax = 48340224, udiv = 48340224>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4x64x16xf32>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x4x16xf16>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4x64x16xf32>> -> tensor<64x4x64x16xf32>
        %6 = tensor.empty() : tensor<64x64x4x16xf16>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%5 : tensor<64x4x64x16xf32>) outs(%6 : tensor<64x64x4x16xf16>) {
        ^bb0(%in: f32, %out: f16):
          %8 = arith.truncf %in : f32 to f16
          linalg.yield %8 : f16
        } -> tensor<64x64x4x16xf16>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0, 0, 0, 0], sizes = [64, 64, 4, 16], strides = [1, 1, 1, 1] : tensor<64x64x4x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x4x16xf16>>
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
      func.func @main_dispatch_32_matmul_4096x64x64_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3 = arith.index_castui %arg5 : i32 to index
        %4:4 = util.assume.int 
            %0[<umin = 5938432, umax = 5938432, udiv = 5938432>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 48340224, umax = 48340224, udiv = 48340224>], 
            %1[<umin = 30720, umax = 30720, udiv = 30720>, <umin = 96256, umax = 96256, udiv = 96256>, <umin = 161792, umax = 161792, udiv = 161792>], 
            %2[<umin = 1645824, umax = 1645824, udiv = 1645824>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 44670208, umax = 44670208, udiv = 44670208>], 
            %3[<umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 47291648, umax = 47291648, udiv = 47291648>]
          : index, index, index, index
        %5 = stream.binding.subspan %arg0[%4#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
        %6 = stream.binding.subspan %arg0[%4#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
        %7 = stream.binding.subspan %arg0[%4#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %8 = stream.binding.subspan %arg1[%4#3] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        %9 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
        %10 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
        %11 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %12 = tensor.empty() : tensor<4096x64xf32>
        %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %14 = linalg.matmul ins(%9, %10 : tensor<4096x64xf16>, tensor<64x64xf16>) outs(%13 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%11, %14 : tensor<4096x64xf32>, tensor<4096x64xf32>) outs(%12 : tensor<4096x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %16 = arith.addf %in, %in_0 : f32
          linalg.yield %16 : f32
        } -> tensor<4096x64xf32>
        iree_tensor_ext.dispatch.tensor.store %15, %8, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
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
            %0[<umin = 6495488, umax = 6495488, udiv = 6495488>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 48864512, umax = 48864512, udiv = 48864512>], 
            %1[<umin = 38912, umax = 38912, udiv = 38912>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 169984, umax = 169984, udiv = 169984>], 
            %2[<umin = 7019776, umax = 7019776, udiv = 7019776>, <umin = 28417280, umax = 28417280, udiv = 28417280>, <umin = 49388800, umax = 49388800, udiv = 49388800>]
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
            %0[<umin = 7019776, umax = 7019776, udiv = 7019776>, <umin = 28417280, umax = 28417280, udiv = 28417280>, <umin = 49388800, umax = 49388800, udiv = 49388800>], 
            %1[<umin = 15834368, umax = 15834368, udiv = 15834368>, <umin = 37330176, umax = 37330176, udiv = 37330176>, <umin = 58301696, umax = 58301696, udiv = 58301696>], 
            %2[<umin = 17931520, umax = 17931520, udiv = 17931520>, <umin = 39427328, umax = 39427328, udiv = 39427328>, <umin = 60398848, umax = 60398848, udiv = 60398848>], 
            %3[<umin = 20028672, umax = 20028672, udiv = 20028672>, <umin = 41524480, umax = 41524480, udiv = 41524480>, <umin = 62496000, umax = 62496000, udiv = 62496000>], 
            %4[<umin = 22125824, umax = 22125824, udiv = 22125824>, <umin = 43621632, umax = 43621632, udiv = 43621632>, <umin = 64593152, umax = 64593152, udiv = 64593152>]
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
      func.func @main_dispatch_38_matmul_4096x64x128_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3 = arith.index_castui %arg5 : i32 to index
        %4:4 = util.assume.int 
            %0[<umin = 22125824, umax = 22125824, udiv = 22125824>, <umin = 43621632, umax = 43621632, udiv = 43621632>, <umin = 64593152, umax = 64593152, udiv = 64593152>], 
            %1[<umin = 55296, umax = 55296, udiv = 55296>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 186368, umax = 186368, udiv = 186368>], 
            %2[<umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 47291648, umax = 47291648, udiv = 47291648>], 
            %3[<umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 65641728, umax = 65641728, udiv = 65641728>]
          : index, index, index, index
        %5 = stream.binding.subspan %arg0[%4#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf16>>
        %6 = stream.binding.subspan %arg0[%4#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
        %7 = stream.binding.subspan %arg0[%4#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %8 = stream.binding.subspan %arg1[%4#3] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        %9 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf16>> -> tensor<4096x128xf16>
        %10 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
        %11 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %12 = tensor.empty() : tensor<4096x64xf32>
        %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %14 = linalg.matmul ins(%9, %10 : tensor<4096x128xf16>, tensor<128x64xf16>) outs(%13 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%11, %14 : tensor<4096x64xf32>, tensor<4096x64xf32>) outs(%12 : tensor<4096x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %16 = arith.addf %in, %in_0 : f32
          linalg.yield %16 : f32
        } -> tensor<4096x64xf32>
        iree_tensor_ext.dispatch.tensor.store %15, %8, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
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
        %c47291648 = arith.constant 47291648 : index
        %c9395456 = arith.constant 9395456 : index
        %c9411840 = arith.constant 9411840 : index
        %0 = stream.binding.subspan %arg0[%c47291648] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
        %1 = stream.binding.subspan %arg0[%c9395456] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
        %2 = stream.binding.subspan %arg1[%c9411840] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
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
      func.func @main_dispatch_86_matmul_64x10x64_f16xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c9411840 = arith.constant 9411840 : index
        %c202752 = arith.constant 202752 : index
        %c0 = arith.constant 0 : index
        %0 = stream.binding.subspan %arg0[%c9411840] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
        %1 = stream.binding.subspan %arg0[%c202752] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>>
        %2 = stream.binding.subspan %arg1[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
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
        %c9420032 = arith.constant 9420032 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %1 = stream.binding.subspan %arg1[%c2560] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
        %2 = stream.binding.subspan %arg2[%c9420032] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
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
        %c9420032 = arith.constant 9420032 : index
        %c5120 = arith.constant 5120 : index
        %0 = stream.binding.subspan %arg0[%c9420032] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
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
        %c9422592 = arith.constant 9422592 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xi32>>
        %1 = stream.binding.subspan %arg1[%c9422592] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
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
        %c9422592 = arith.constant 9422592 : index
        %c5376 = arith.constant 5376 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %1 = stream.binding.subspan %arg0[%c9422592] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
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
        %c9422592 = arith.constant 9422592 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
        %1 = stream.binding.subspan %arg1[%c9422592] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>>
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
        %c9420032 = arith.constant 9420032 : index
        %c2560 = arith.constant 2560 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %1 = stream.binding.subspan %arg0[%c5120] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
        %2 = stream.binding.subspan %arg0[%c9420032] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %3 = stream.binding.subspan %arg1[%c2560] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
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
    stream.executable.export public @main_dispatch_96_matmul_10x64x64_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_96_matmul_10x64x64_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c2560 = arith.constant 2560 : index
        %c9411840 = arith.constant 9411840 : index
        %c0 = arith.constant 0 : index
        %0 = stream.binding.subspan %arg0[%c2560] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %1 = stream.binding.subspan %arg0[%c9411840] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
        %2 = stream.binding.subspan %arg1[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<10x64xf16>>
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
  stream.executable private @main_dispatch_97 {
    stream.executable.export public @main_dispatch_97_elementwise_transpose_10x64_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_97_elementwise_transpose_10x64_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c0 = arith.constant 0 : index
        %c51907840 = arith.constant 51907840 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x64xf16>>
        %1 = stream.binding.subspan %arg1[%c51907840] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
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
  stream.executable private @main_dispatch_98 {
    stream.executable.export public @main_dispatch_98_matmul_64x64x10_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_98_matmul_64x64x10_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c2560 = arith.constant 2560 : index
        %c202752 = arith.constant 202752 : index
        %c51910400 = arith.constant 51910400 : index
        %0 = stream.binding.subspan %arg0[%c2560] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
        %1 = stream.binding.subspan %arg0[%c202752] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>>
        %2 = stream.binding.subspan %arg1[%c51910400] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>> -> tensor<64x10xf16>
        %5 = tensor.empty() : tensor<64x64xf16>
        %6 = tensor.empty() : tensor<64x64xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<64x64xf32>) -> tensor<64x64xf32>
        %8 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%3, %4 : tensor<64x10xf32>, tensor<64x10xf16>) outs(%7 : tensor<64x64xf32>) -> tensor<64x64xf32>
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
  stream.executable private @main_dispatch_99 {
    stream.executable.export public @main_dispatch_99_matvec_like_64x64x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_99_matvec_like_64x64x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant -5.000000e-01 : f32
        %cst_0 = arith.constant 2.000000e+00 : f32
        %cst_1 = arith.constant 6.400000e+01 : f32
        %cst_2 = arith.constant 0.000000e+00 : f32
        %c51910400 = arith.constant 51910400 : index
        %c47291648 = arith.constant 47291648 : index
        %c9395456 = arith.constant 9395456 : index
        %c9379072 = arith.constant 9379072 : index
        %c65641728 = arith.constant 65641728 : index
        %0 = stream.binding.subspan %arg0[%c51910400] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
        %1 = stream.binding.subspan %arg0[%c47291648] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
        %2 = stream.binding.subspan %arg0[%c9395456] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
        %3 = stream.binding.subspan %arg0[%c9379072] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
        %4 = stream.binding.subspan %arg1[%c65641728] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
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
  stream.executable private @main_dispatch_100 {
    stream.executable.export public @main_dispatch_100_reduction_64x64x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_100_reduction_64x64x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 6.400000e+01 : f32
        %cst_0 = arith.constant 0.000000e+00 : f32
        %c65641728 = arith.constant 65641728 : index
        %c47291648 = arith.constant 47291648 : index
        %c66690304 = arith.constant 66690304 : index
        %0 = stream.binding.subspan %arg0[%c65641728] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
        %1 = stream.binding.subspan %arg1[%c47291648] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
        %2 = stream.binding.subspan %arg2[%c66690304] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>> -> tensor<64x64x64xf32>
        %4 = tensor.empty() : tensor<64x64x64xf32>
        %5 = tensor.empty() : tensor<64x64xf32>
        %6 = linalg.fill ins(%cst_0 : f32) outs(%5 : tensor<64x64xf32>) -> tensor<64x64xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3 : tensor<64x64x64xf32>) outs(%6 : tensor<64x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          %9 = arith.negf %in : f32
          %10 = arith.addf %out, %9 : f32
          linalg.yield %10 : f32
        } -> tensor<64x64xf32>
        %8:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2, d0, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%3, %7 : tensor<64x64x64xf32>, tensor<64x64xf32>) outs(%4, %4 : tensor<64x64x64xf32>, tensor<64x64x64xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32, %out_2: f32):
          %9 = arith.divf %in_1, %cst : f32
          %10 = arith.addf %9, %cst_0 : f32
          %11 = arith.addf %in, %10 : f32
          linalg.yield %11, %11 : f32, f32
        } -> (tensor<64x64x64xf32>, tensor<64x64x64xf32>)
        iree_tensor_ext.dispatch.tensor.store %8#0, %1, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
        iree_tensor_ext.dispatch.tensor.store %8#1, %2, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_101 {
    stream.executable.export public @main_dispatch_101_matmul_64x128x4096_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_101_matmul_64x128x4096_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 66690304, umax = 66690304, udiv = 66690304>, <umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 25795840, umax = 25795840, udiv = 25795840>], 
            %1[<umin = 64593152, umax = 64593152, udiv = 64593152>, <umin = 43621632, umax = 43621632, udiv = 43621632>, <umin = 22125824, umax = 22125824, udiv = 22125824>], 
            %2[<umin = 51910400, umax = 51910400, udiv = 51910400>, <umin = 137216, umax = 137216, udiv = 137216>, <umin = 49288960, umax = 49288960, udiv = 49288960>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf16>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf16>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>> -> tensor<64x4096xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf16>> -> tensor<4096x128xf16>
        %9 = tensor.empty() : tensor<64x128xf16>
        %10 = tensor.empty() : tensor<64x128xf32>
        %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<64x128xf32>) -> tensor<64x128xf32>
        %12 = linalg.matmul ins(%7, %8 : tensor<64x4096xf32>, tensor<4096x128xf16>) outs(%11 : tensor<64x128xf32>) -> tensor<64x128xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%12 : tensor<64x128xf32>) outs(%9 : tensor<64x128xf16>) {
        ^bb0(%in: f32, %out: f16):
          %14 = arith.truncf %in : f32 to f16
          linalg.yield %14 : f16
        } -> tensor<64x128xf16>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : tensor<64x128xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_102 {
    stream.executable.export public @main_dispatch_102_elementwise_transpose_64x128_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_102_elementwise_transpose_64x128_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 51910400, umax = 51910400, udiv = 51910400>, <umin = 137216, umax = 137216, udiv = 137216>, <umin = 49288960, umax = 49288960, udiv = 49288960>], 
            %1[<umin = 66030848, umax = 66030848, udiv = 66030848>, <umin = 30772480, umax = 30772480, udiv = 30772480>, <umin = 9243904, umax = 9243904, udiv = 9243904>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
        %6 = tensor.empty() : tensor<128x64xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<64x128xf16>) outs(%6 : tensor<128x64xf32>) {
        ^bb0(%in: f16, %out: f32):
          %8 = arith.extf %in : f16 to f32
          linalg.yield %8 : f32
        } -> tensor<128x64xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : tensor<128x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf32>>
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
      func.func @main_dispatch_103_matmul_4096x128x64_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 1.000000e+00 : f32
        %cst_1 = arith.constant 5.000000e-01 : f32
        %cst_2 = arith.constant 0.797884583 : f32
        %cst_3 = arith.constant 3.000000e+00 : f32
        %cst_4 = arith.constant 4.471500e-02 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = arith.index_castui %arg4 : i32 to index
        %2 = arith.index_castui %arg5 : i32 to index
        %3 = arith.index_castui %arg6 : i32 to index
        %4 = arith.index_castui %arg7 : i32 to index
        %5 = arith.index_castui %arg8 : i32 to index
        %6 = arith.index_castui %arg9 : i32 to index
        %7 = arith.index_castui %arg10 : i32 to index
        %8:8 = util.assume.int 
            %0[<umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 4889856, umax = 4889856, udiv = 4889856>], 
            %1[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 55296, umax = 55296, udiv = 55296>], 
            %2[<umin = 62496000, umax = 62496000, udiv = 62496000>, <umin = 41524480, umax = 41524480, udiv = 41524480>, <umin = 20028672, umax = 20028672, udiv = 20028672>], 
            %3[<umin = 49388800, umax = 49388800, udiv = 49388800>, <umin = 28417280, umax = 28417280, udiv = 28417280>, <umin = 7019776, umax = 7019776, udiv = 7019776>], 
            %4[<umin = 60398848, umax = 60398848, udiv = 60398848>, <umin = 39427328, umax = 39427328, udiv = 39427328>, <umin = 17931520, umax = 17931520, udiv = 17931520>], 
            %5[<umin = 58301696, umax = 58301696, udiv = 58301696>, <umin = 37330176, umax = 37330176, udiv = 37330176>, <umin = 15834368, umax = 15834368, udiv = 15834368>], 
            %6[<umin = 66066176, umax = 66066176, udiv = 66066176>, <umin = 43621632, umax = 43621632, udiv = 43621632>, <umin = 22125824, umax = 22125824, udiv = 22125824>], 
            %7[<umin = 68163328, umax = 68163328, udiv = 68163328>, <umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 24222976, umax = 24222976, udiv = 24222976>]
          : index, index, index, index, index, index, index, index
        %9 = stream.binding.subspan %arg0[%8#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %10 = stream.binding.subspan %arg0[%8#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
        %11 = stream.binding.subspan %arg0[%8#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
        %12 = stream.binding.subspan %arg0[%8#3] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
        %13 = stream.binding.subspan %arg0[%8#4] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
        %14 = stream.binding.subspan %arg0[%8#5] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
        %15 = stream.binding.subspan %arg1[%8#6] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x128xf32>>
        %16 = stream.binding.subspan %arg2[%8#7] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4096xf32>>
        %17 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %18 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
        %19 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
        %20 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
        %21 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
        %22 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
        %23 = tensor.empty() : tensor<128x4096xf32>
        %24 = tensor.empty() : tensor<4096x128xf32>
        %25 = linalg.fill ins(%cst : f32) outs(%24 : tensor<4096x128xf32>) -> tensor<4096x128xf32>
        %26 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%17, %18 : tensor<4096x64xf32>, tensor<128x64xf16>) outs(%25 : tensor<4096x128xf32>) -> tensor<4096x128xf32>
        %27:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%26, %19, %20, %21, %22 : tensor<4096x128xf32>, tensor<4096x128xf32>, tensor<4096x128xf32>, tensor<4096x128xf32>, tensor<4096x128xf32>) outs(%24, %23 : tensor<4096x128xf32>, tensor<128x4096xf32>) {
        ^bb0(%in: f32, %in_5: f32, %in_6: f32, %in_7: f32, %in_8: f32, %out: f32, %out_9: f32):
          %28 = arith.truncf %in : f32 to f16
          %29 = arith.extf %28 : f16 to f32
          %30 = arith.subf %cst_0, %in_7 : f32
          %31 = arith.mulf %in_6, %29 : f32
          %32 = arith.mulf %31, %cst_1 : f32
          %33 = arith.mulf %32, %30 : f32
          %34 = arith.mulf %33, %in_7 : f32
          %35 = arith.addf %33, %34 : f32
          %36 = arith.mulf %35, %cst_2 : f32
          %37 = arith.mulf %in_8, %cst_3 : f32
          %38 = arith.mulf %36, %cst_4 : f32
          %39 = arith.mulf %29, %in_5 : f32
          %40 = arith.mulf %38, %37 : f32
          %41 = arith.addf %39, %36 : f32
          %42 = arith.addf %41, %40 : f32
          linalg.yield %42, %42 : f32, f32
        } -> (tensor<4096x128xf32>, tensor<128x4096xf32>)
        iree_tensor_ext.dispatch.tensor.store %27#0, %15, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : tensor<4096x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x128xf32>>
        iree_tensor_ext.dispatch.tensor.store %27#1, %16, offsets = [0, 0], sizes = [128, 4096], strides = [1, 1] : tensor<128x4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4096xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_104 {
    stream.executable.export public @main_dispatch_104_matmul_128x64x4096_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_104_matmul_128x64x4096_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 68163328, umax = 68163328, udiv = 68163328>, <umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 24222976, umax = 24222976, udiv = 24222976>], 
            %1[<umin = 48864512, umax = 48864512, udiv = 48864512>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 6495488, umax = 6495488, udiv = 6495488>], 
            %2[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 49288960, umax = 49288960, udiv = 49288960>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4096xf32>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [128, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4096xf32>> -> tensor<128x4096xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
        %9 = tensor.empty() : tensor<128x64xf16>
        %10 = tensor.empty() : tensor<128x64xf32>
        %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<128x64xf32>) -> tensor<128x64xf32>
        %12 = linalg.matmul ins(%7, %8 : tensor<128x4096xf32>, tensor<4096x64xf16>) outs(%11 : tensor<128x64xf32>) -> tensor<128x64xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%12 : tensor<128x64xf32>) outs(%9 : tensor<128x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %14 = arith.truncf %in : f32 to f16
          linalg.yield %14 : f16
        } -> tensor<128x64xf16>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : tensor<128x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_105 {
    stream.executable.export public @main_dispatch_105_elementwise_transpose_128x64_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_105_elementwise_transpose_128x64_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 49288960, umax = 49288960, udiv = 49288960>], 
            %1[<umin = 49745152, umax = 49745152, udiv = 49745152>, <umin = 48041216, umax = 48041216, udiv = 48041216>, <umin = 50756352, umax = 50756352, udiv = 50756352>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
        %6 = tensor.empty() : tensor<64x128xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<128x64xf16>) outs(%6 : tensor<64x128xf32>) {
        ^bb0(%in: f16, %out: f32):
          %8 = arith.extf %in : f16 to f32
          linalg.yield %8 : f32
        } -> tensor<64x128xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : tensor<64x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_106 {
    stream.executable.export public @main_dispatch_106_matmul_4096x64x128_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_106_matmul_4096x64x128_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 66066176, umax = 66066176, udiv = 66066176>, <umin = 43621632, umax = 43621632, udiv = 43621632>, <umin = 22125824, umax = 22125824, udiv = 22125824>], 
            %1[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 38912, umax = 38912, udiv = 38912>], 
            %2[<umin = 48864512, umax = 48864512, udiv = 48864512>, <umin = 48240384, umax = 48240384, udiv = 48240384>, <umin = 6495488, umax = 6495488, udiv = 6495488>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
        %9 = tensor.empty() : tensor<4096x64xf16>
        %10 = tensor.empty() : tensor<4096x64xf32>
        %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %12 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%7, %8 : tensor<4096x128xf32>, tensor<64x128xf16>) outs(%11 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%12 : tensor<4096x64xf32>) outs(%9 : tensor<4096x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %14 = arith.truncf %in : f32 to f16
          linalg.yield %14 : f16
        } -> tensor<4096x64xf16>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_107 {
    stream.executable.export public @main_dispatch_107_matvec_like_4096x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_107_matvec_like_4096x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) {
        %cst = arith.constant -5.000000e-01 : f32
        %cst_0 = arith.constant 2.000000e+00 : f32
        %cst_1 = arith.constant 6.400000e+01 : f32
        %cst_2 = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3 = arith.index_castui %arg5 : i32 to index
        %4 = arith.index_castui %arg6 : i32 to index
        %5:5 = util.assume.int 
            %0[<umin = 48864512, umax = 48864512, udiv = 48864512>, <umin = 30514432, umax = 30514432, udiv = 30514432>, <umin = 48240384, umax = 48240384, udiv = 48240384>, <umin = 24222976, umax = 24222976, udiv = 24222976>, <umin = 6495488, umax = 6495488, udiv = 6495488>, <umin = 2727168, umax = 2727168, udiv = 2727168>], 
            %1[<umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 1645824, umax = 1645824, udiv = 1645824>, <umin = 597248, umax = 597248, udiv = 597248>], 
            %2[<umin = 9362688, umax = 9362688, udiv = 9362688>, <umin = 9264384, umax = 9264384, udiv = 9264384>, <umin = 9231616, umax = 9231616, udiv = 9231616>, <umin = 9133312, umax = 9133312, udiv = 9133312>, <umin = 6479104, umax = 6479104, udiv = 6479104>, <umin = 2710784, umax = 2710784, udiv = 2710784>], 
            %3[<umin = 9346304, umax = 9346304, udiv = 9346304>, <umin = 9248000, umax = 9248000, udiv = 9248000>, <umin = 9215232, umax = 9215232, udiv = 9215232>, <umin = 9116928, umax = 9116928, udiv = 9116928>, <umin = 6462720, umax = 6462720, udiv = 6462720>, <umin = 2694400, umax = 2694400, udiv = 2694400>], 
            %4[<umin = 49813248, umax = 49813248, udiv = 49813248>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 7019776, umax = 7019776, udiv = 7019776>, <umin = 3675904, umax = 3675904, udiv = 3675904>]
          : index, index, index, index, index
        %6 = stream.binding.subspan %arg0[%5#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
        %7 = stream.binding.subspan %arg0[%5#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %8 = stream.binding.subspan %arg0[%5#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
        %9 = stream.binding.subspan %arg0[%5#3] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
        %10 = stream.binding.subspan %arg1[%5#4] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        %11 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
        %12 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %13 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
        %14 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
        %15 = tensor.empty() : tensor<4096x64xf32>
        %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%11 : tensor<4096x64xf16>) outs(%15 : tensor<4096x64xf32>) {
        ^bb0(%in: f16, %out: f32):
          %21 = arith.extf %in : f16 to f32
          linalg.yield %21 : f32
        } -> tensor<4096x64xf32>
        %17 = tensor.empty() : tensor<4096xf32>
        %18 = linalg.fill ins(%cst_2 : f32) outs(%17 : tensor<4096xf32>) -> tensor<4096xf32>
        %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%12, %16 : tensor<4096x64xf32>, tensor<4096x64xf32>) outs(%18 : tensor<4096xf32>) {
        ^bb0(%in: f32, %in_3: f32, %out: f32):
          %21 = arith.mulf %in, %in_3 : f32
          %22 = arith.addf %out, %21 : f32
          linalg.yield %22 : f32
        } -> tensor<4096xf32>
        %20 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%16, %13, %19, %14, %12 : tensor<4096x64xf32>, tensor<4096xf32>, tensor<4096xf32>, tensor<4096xf32>, tensor<4096x64xf32>) outs(%15 : tensor<4096x64xf32>) {
        ^bb0(%in: f32, %in_3: f32, %in_4: f32, %in_5: f32, %in_6: f32, %out: f32):
          %21 = arith.divf %in_3, %in_5 : f32
          %22 = arith.mulf %21, %cst : f32
          %23 = arith.mulf %in_4, %22 : f32
          %24 = arith.mulf %in_6, %cst_0 : f32
          %25 = arith.divf %23, %cst_1 : f32
          %26 = arith.addf %25, %cst_2 : f32
          %27 = arith.mulf %26, %24 : f32
          %28 = arith.mulf %in, %in_3 : f32
          %29 = arith.addf %28, %27 : f32
          linalg.yield %29 : f32
        } -> tensor<4096x64xf32>
        iree_tensor_ext.dispatch.tensor.store %20, %10, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_108 {
    stream.executable.export public @main_dispatch_108_reduction_64x64x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_108_reduction_64x64x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32) {
        %cst = arith.constant 6.400000e+01 : f32
        %cst_0 = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = arith.index_castui %arg4 : i32 to index
        %2 = arith.index_castui %arg5 : i32 to index
        %3 = arith.index_castui %arg6 : i32 to index
        %4:4 = util.assume.int 
            %0[<umin = 49813248, umax = 49813248, udiv = 49813248>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 7019776, umax = 7019776, udiv = 7019776>], 
            %1[<umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 4889856, umax = 4889856, udiv = 4889856>], 
            %2[<umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 1645824, umax = 1645824, udiv = 1645824>], 
            %3[<umin = 58301696, umax = 58301696, udiv = 58301696>, <umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 25795840, umax = 25795840, udiv = 25795840>, <umin = 8068352, umax = 8068352, udiv = 8068352>]
          : index, index, index, index
        %5 = stream.binding.subspan %arg0[%4#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
        %6 = stream.binding.subspan %arg0[%4#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
        %7 = stream.binding.subspan %arg1[%4#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
        %8 = stream.binding.subspan %arg2[%4#3] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
        %9 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>> -> tensor<64x64x64xf32>
        %10 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>> -> tensor<64x64x64xf32>
        %11 = tensor.empty() : tensor<64x64x64xf32>
        %12 = tensor.empty() : tensor<64x64xf32>
        %13 = linalg.fill ins(%cst_0 : f32) outs(%12 : tensor<64x64xf32>) -> tensor<64x64xf32>
        %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%9 : tensor<64x64x64xf32>) outs(%13 : tensor<64x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          %16 = arith.negf %in : f32
          %17 = arith.addf %out, %16 : f32
          linalg.yield %17 : f32
        } -> tensor<64x64xf32>
        %15:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2, d0, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%10, %9, %14 : tensor<64x64x64xf32>, tensor<64x64x64xf32>, tensor<64x64xf32>) outs(%11, %11 : tensor<64x64x64xf32>, tensor<64x64x64xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32, %out_3: f32):
          %16 = arith.divf %in_2, %cst : f32
          %17 = arith.addf %16, %cst_0 : f32
          %18 = arith.addf %in, %in_1 : f32
          %19 = arith.addf %18, %17 : f32
          linalg.yield %19, %19 : f32, f32
        } -> (tensor<64x64x64xf32>, tensor<64x64x64xf32>)
        iree_tensor_ext.dispatch.tensor.store %15#0, %7, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
        iree_tensor_ext.dispatch.tensor.store %15#1, %8, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_109 {
    stream.executable.export public @main_dispatch_109_matmul_64x64x4096_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_109_matmul_64x64x4096_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 58301696, umax = 58301696, udiv = 58301696>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 8068352, umax = 8068352, udiv = 8068352>], 
            %1[<umin = 48340224, umax = 48340224, udiv = 48340224>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 5938432, umax = 5938432, udiv = 5938432>], 
            %2[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 49288960, umax = 49288960, udiv = 49288960>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>> -> tensor<64x4096xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
        %9 = tensor.empty() : tensor<64x64xf16>
        %10 = tensor.empty() : tensor<64x64xf32>
        %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<64x64xf32>) -> tensor<64x64xf32>
        %12 = linalg.matmul ins(%7, %8 : tensor<64x4096xf32>, tensor<4096x64xf16>) outs(%11 : tensor<64x64xf32>) -> tensor<64x64xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%12 : tensor<64x64xf32>) outs(%9 : tensor<64x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %14 = arith.truncf %in : f32 to f16
          linalg.yield %14 : f16
        } -> tensor<64x64xf16>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : tensor<64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_110 {
    stream.executable.export public @main_dispatch_110_elementwise_transpose_64x64_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_110_elementwise_transpose_64x64_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 49288960, umax = 49288960, udiv = 49288960>], 
            %1[<umin = 49204480, umax = 49204480, udiv = 49204480>, <umin = 48449280, umax = 48449280, udiv = 48449280>, <umin = 4967680, umax = 4967680, udiv = 4967680>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
        %6 = tensor.empty() : tensor<64x64xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<64x64xf16>) outs(%6 : tensor<64x64xf32>) {
        ^bb0(%in: f16, %out: f32):
          %8 = arith.extf %in : f16 to f32
          linalg.yield %8 : f32
        } -> tensor<64x64xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : tensor<64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_111 {
    stream.executable.export public @main_dispatch_111_matmul_4096x64x64_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_111_matmul_4096x64x64_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 1645824, umax = 1645824, udiv = 1645824>], 
            %1[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 96256, umax = 96256, udiv = 96256>, <umin = 30720, umax = 30720, udiv = 30720>], 
            %2[<umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 5314304, umax = 5314304, udiv = 5314304>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
        %9 = tensor.empty() : tensor<4096x64xf16>
        %10 = tensor.empty() : tensor<4096x64xf32>
        %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %12 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%7, %8 : tensor<4096x64xf32>, tensor<64x64xf16>) outs(%11 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%12 : tensor<4096x64xf32>) outs(%9 : tensor<4096x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %14 = arith.truncf %in : f32 to f16
          linalg.yield %14 : f16
        } -> tensor<4096x64xf16>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_112 {
    stream.executable.export public @main_dispatch_112_transpose_64x64x4x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_112_transpose_64x64x4x16_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 5314304, umax = 5314304, udiv = 5314304>], 
            %1[<umin = 47815936, umax = 47815936, udiv = 47815936>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 5838592, umax = 5838592, udiv = 5838592>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x4x16xf16>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0, 0, 0], sizes = [64, 64, 4, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x4x16xf16>> -> tensor<64x64x4x16xf16>
        %6 = tensor.empty() : tensor<64x4x64x16xf32>
        %7 = tensor.empty() : tensor<64x64x4x16xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%5 : tensor<64x64x4x16xf16>) outs(%7 : tensor<64x64x4x16xf32>) {
        ^bb0(%in: f16, %out: f32):
          %10 = arith.extf %in : f16 to f32
          linalg.yield %10 : f32
        } -> tensor<64x64x4x16xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<64x64x4x16xf32>) outs(%6 : tensor<64x4x64x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<64x4x64x16xf32>
        iree_tensor_ext.dispatch.tensor.store %9, %4, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<64x4x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_113 {
    stream.executable.export public @main_dispatch_113_transpose_64x64x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_113_transpose_64x64x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 5314304, umax = 5314304, udiv = 5314304>], 
            %1[<umin = 49813248, umax = 49813248, udiv = 49813248>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 6887168, umax = 6887168, udiv = 6887168>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf16>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf16>> -> tensor<64x64x64xf16>
        %6 = tensor.empty() : tensor<64x64x64xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%5 : tensor<64x64x64xf16>) outs(%6 : tensor<64x64x64xf32>) {
        ^bb0(%in: f16, %out: f32):
          %9 = arith.extf %in : f16 to f32
          linalg.yield %9 : f32
        } -> tensor<64x64x64xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%7 : tensor<64x64x64xf32>) outs(%6 : tensor<64x64x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<64x64x64xf32>
        iree_tensor_ext.dispatch.tensor.store %8, %4, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_114 {
    stream.executable.export public @main_dispatch_114_batch_matmul_256x16x64x64_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_114_batch_matmul_256x16x64x64_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 49813248, umax = 49813248, udiv = 49813248>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 6887168, umax = 6887168, udiv = 6887168>], 
            %1[<umin = 56204544, umax = 56204544, udiv = 56204544>, <umin = 35233024, umax = 35233024, udiv = 35233024>, <umin = 13737216, umax = 13737216, udiv = 13737216>], 
            %2[<umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 5314304, umax = 5314304, udiv = 5314304>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf32>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x16x64xf16>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf32>> -> tensor<256x16x64xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>> -> tensor<256x64x64xf16>
        %9 = tensor.empty() : tensor<256x16x64xf16>
        %10 = tensor.empty() : tensor<256x16x64xf32>
        %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<256x16x64xf32>) -> tensor<256x16x64xf32>
        %12 = linalg.batch_matmul ins(%7, %8 : tensor<256x16x64xf32>, tensor<256x64x64xf16>) outs(%11 : tensor<256x16x64xf32>) -> tensor<256x16x64xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%12 : tensor<256x16x64xf32>) outs(%9 : tensor<256x16x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %14 = arith.truncf %in : f32 to f16
          linalg.yield %14 : f16
        } -> tensor<256x16x64xf16>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : tensor<256x16x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x16x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_116 {
    stream.executable.export public @main_dispatch_116_batch_matmul_256x64x64x16_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_116_batch_matmul_256x64x64x16_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 47815936, umax = 47815936, udiv = 47815936>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 5838592, umax = 5838592, udiv = 5838592>], 
            %1[<umin = 50861824, umax = 50861824, udiv = 50861824>, <umin = 50761984, umax = 50761984, udiv = 50761984>, <umin = 7935744, umax = 7935744, udiv = 7935744>], 
            %2[<umin = 56204544, umax = 56204544, udiv = 56204544>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 51910400, umax = 51910400, udiv = 51910400>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf32>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf16>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf32>> -> tensor<256x64x16xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>> -> tensor<256x16x64xf16>
        %9 = tensor.empty() : tensor<256x64x64xf16>
        %10 = tensor.empty() : tensor<256x64x64xf32>
        %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<256x64x64xf32>) -> tensor<256x64x64xf32>
        %12 = linalg.batch_matmul ins(%7, %8 : tensor<256x64x16xf32>, tensor<256x16x64xf16>) outs(%11 : tensor<256x64x64xf32>) -> tensor<256x64x64xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%12 : tensor<256x64x64xf32>) outs(%9 : tensor<256x64x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %14 = arith.truncf %in : f32 to f16
          linalg.yield %14 : f16
        } -> tensor<256x64x64xf16>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : tensor<256x64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_117 {
    stream.executable.export public @main_dispatch_117_elementwise_transpose_256x16x64_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_117_elementwise_transpose_256x16x64_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 5314304, umax = 5314304, udiv = 5314304>], 
            %1[<umin = 60398848, umax = 60398848, udiv = 60398848>, <umin = 37330176, umax = 37330176, udiv = 37330176>, <umin = 56104704, umax = 56104704, udiv = 56104704>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>> -> tensor<256x16x64xf16>
        %6 = tensor.empty() : tensor<256x64x16xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%5 : tensor<256x16x64xf16>) outs(%6 : tensor<256x64x16xf32>) {
        ^bb0(%in: f16, %out: f32):
          %8 = arith.extf %in : f16 to f32
          linalg.yield %8 : f32
        } -> tensor<256x64x16xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : tensor<256x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_118 {
    stream.executable.export public @main_dispatch_118_elementwise_16384x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_118_elementwise_16384x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 1.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 56204544, umax = 56204544, udiv = 56204544>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 51910400, umax = 51910400, udiv = 51910400>], 
            %1[<umin = 9280768, umax = 9280768, udiv = 9280768>, <umin = 9149696, umax = 9149696, udiv = 9149696>, <umin = 4824320, umax = 4824320, udiv = 4824320>], 
            %2[<umin = 61447424, umax = 61447424, udiv = 61447424>, <umin = 38378752, umax = 38378752, udiv = 38378752>, <umin = 57153280, umax = 57153280, udiv = 57153280>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf16>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384xf32>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x64xf32>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [16384, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf16>> -> tensor<16384x64xf16>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [16384], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384xf32>> -> tensor<16384xf32>
        %9 = tensor.empty() : tensor<16384x64xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7 : tensor<16384x64xf16>) outs(%9 : tensor<16384x64xf32>) {
        ^bb0(%in: f16, %out: f32):
          %12 = arith.extf %in : f16 to f32
          linalg.yield %12 : f32
        } -> tensor<16384x64xf32>
        %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10, %8 : tensor<16384x64xf32>, tensor<16384xf32>) outs(%9 : tensor<16384x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %12 = arith.mulf %in_0, %in_0 : f32
          %13 = arith.divf %cst, %12 : f32
          %14 = arith.mulf %in, %13 : f32
          linalg.yield %14 : f32
        } -> tensor<16384x64xf32>
        iree_tensor_ext.dispatch.tensor.store %11, %6, offsets = [0, 0], sizes = [16384, 64], strides = [1, 1] : tensor<16384x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_119 {
    stream.executable.export public @main_dispatch_119_matvec_like_256x64x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_119_matvec_like_256x64x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %cst_0 = arith.constant 4.000000e+00 : f32
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = arith.index_castui %arg4 : i32 to index
        %2 = arith.index_castui %arg5 : i32 to index
        %3 = arith.index_castui %arg6 : i32 to index
        %4 = arith.index_castui %arg7 : i32 to index
        %5 = arith.index_castui %arg8 : i32 to index
        %6:6 = util.assume.int 
            %0[<umin = 56204544, umax = 56204544, udiv = 56204544>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 51910400, umax = 51910400, udiv = 51910400>], 
            %1[<umin = 61447424, umax = 61447424, udiv = 61447424>, <umin = 38378752, umax = 38378752, udiv = 38378752>, <umin = 57153280, umax = 57153280, udiv = 57153280>], 
            %2[<umin = 52010240, umax = 52010240, udiv = 52010240>, <umin = 31038720, umax = 31038720, udiv = 31038720>, <umin = 9542912, umax = 9542912, udiv = 9542912>], 
            %3[<umin = 9280768, umax = 9280768, udiv = 9280768>, <umin = 9149696, umax = 9149696, udiv = 9149696>, <umin = 4824320, umax = 4824320, udiv = 4824320>], 
            %4[<umin = 66066176, umax = 66066176, udiv = 66066176>, <umin = 42573056, umax = 42573056, udiv = 42573056>, <umin = 61347584, umax = 61347584, udiv = 61347584>], 
            %5[<umin = 70260480, umax = 70260480, udiv = 70260480>, <umin = 51910400, umax = 51910400, udiv = 51910400>, <umin = 13737216, umax = 13737216, udiv = 13737216>]
          : index, index, index, index, index, index
        %7 = stream.binding.subspan %arg0[%6#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>>
        %8 = stream.binding.subspan %arg0[%6#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>>
        %9 = stream.binding.subspan %arg0[%6#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>>
        %10 = stream.binding.subspan %arg0[%6#3] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64xf32>>
        %11 = stream.binding.subspan %arg1[%6#4] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
        %12 = stream.binding.subspan %arg2[%6#5] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
        %13 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>> -> tensor<256x64x64xf16>
        %14 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>> -> tensor<256x64x64xf32>
        %15 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>> -> tensor<256x64x64xf32>
        %16 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [256, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64xf32>> -> tensor<256x64xf32>
        %17 = tensor.empty() : tensor<256x64x64xf32>
        %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%13 : tensor<256x64x64xf16>) outs(%17 : tensor<256x64x64xf32>) {
        ^bb0(%in: f16, %out: f32):
          %23 = arith.extf %in : f16 to f32
          linalg.yield %23 : f32
        } -> tensor<256x64x64xf32>
        %19 = tensor.empty() : tensor<256x64xf32>
        %20 = linalg.fill ins(%cst : f32) outs(%19 : tensor<256x64xf32>) -> tensor<256x64xf32>
        %21 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%14, %15 : tensor<256x64x64xf32>, tensor<256x64x64xf32>) outs(%20 : tensor<256x64xf32>) {
        ^bb0(%in: f32, %in_1: f32, %out: f32):
          %23 = arith.mulf %in, %in_1 : f32
          %24 = arith.addf %out, %23 : f32
          linalg.yield %24 : f32
        } -> tensor<256x64xf32>
        %22:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%18, %16, %21, %15 : tensor<256x64x64xf32>, tensor<256x64xf32>, tensor<256x64xf32>, tensor<256x64x64xf32>) outs(%17, %17 : tensor<256x64x64xf32>, tensor<256x64x64xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %in_3: f32, %out: f32, %out_4: f32):
          %23 = arith.negf %in_2 : f32
          %24 = arith.addf %23, %cst : f32
          %25 = arith.divf %in, %in_1 : f32
          %26 = arith.addf %25, %24 : f32
          %27 = arith.mulf %26, %in_3 : f32
          %28 = arith.divf %27, %cst_0 : f32
          linalg.yield %28, %28 : f32, f32
        } -> (tensor<256x64x64xf32>, tensor<256x64x64xf32>)
        iree_tensor_ext.dispatch.tensor.store %22#0, %11, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : tensor<256x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
        iree_tensor_ext.dispatch.tensor.store %22#1, %12, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : tensor<256x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_120 {
    stream.executable.export public @main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 70260480, umax = 70260480, udiv = 70260480>, <umin = 66066176, umax = 66066176, udiv = 66066176>, <umin = 51910400, umax = 51910400, udiv = 51910400>, <umin = 42573056, umax = 42573056, udiv = 42573056>, <umin = 13737216, umax = 13737216, udiv = 13737216>, <umin = 61347584, umax = 61347584, udiv = 61347584>], 
            %1[<umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 46243072, umax = 46243072, udiv = 46243072>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 25271552, umax = 25271552, udiv = 25271552>, <umin = 3251456, umax = 3251456, udiv = 3251456>, <umin = 3775744, umax = 3775744, udiv = 3775744>], 
            %2[<umin = 49813248, umax = 49813248, udiv = 49813248>, <umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 46767360, umax = 46767360, udiv = 46767360>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 4300032, umax = 4300032, udiv = 4300032>, <umin = 3251456, umax = 3251456, udiv = 3251456>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf16>>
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
  stream.executable private @main_dispatch_121 {
    stream.executable.export public @main_dispatch_121_elementwise_262144_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_121_elementwise_262144_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 49813248, umax = 49813248, udiv = 49813248>, <umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 46767360, umax = 46767360, udiv = 46767360>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 4300032, umax = 4300032, udiv = 4300032>, <umin = 3251456, umax = 3251456, udiv = 3251456>], 
            %1[<umin = 62496000, umax = 62496000, udiv = 62496000>, <umin = 51910400, umax = 51910400, udiv = 51910400>, <umin = 39427328, umax = 39427328, udiv = 39427328>, <umin = 30938880, umax = 30938880, udiv = 30938880>, <umin = 6362880, umax = 6362880, udiv = 6362880>, <umin = 57153280, umax = 57153280, udiv = 57153280>]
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
  stream.executable private @main_dispatch_124 {
    stream.executable.export public @main_dispatch_124_elementwise_transpose_3x64x4x64x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_124_elementwise_transpose_3x64x4x64x16_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) {
        %0 = arith.index_castui %arg3 : i32 to index
        %1 = arith.index_castui %arg4 : i32 to index
        %2 = arith.index_castui %arg5 : i32 to index
        %3 = arith.index_castui %arg6 : i32 to index
        %4 = arith.index_castui %arg7 : i32 to index
        %5:5 = util.assume.int 
            %0[<umin = 58301696, umax = 58301696, udiv = 58301696>, <umin = 35233024, umax = 35233024, udiv = 35233024>, <umin = 54007552, umax = 54007552, udiv = 54007552>], 
            %1[<umin = 61447424, umax = 61447424, udiv = 61447424>, <umin = 38378752, umax = 38378752, udiv = 38378752>, <umin = 5314304, umax = 5314304, udiv = 5314304>], 
            %2[<umin = 51910400, umax = 51910400, udiv = 51910400>, <umin = 30938880, umax = 30938880, udiv = 30938880>, <umin = 57153280, umax = 57153280, udiv = 57153280>], 
            %3[<umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 60299008, umax = 60299008, udiv = 60299008>], 
            %4[<umin = 55056128, umax = 55056128, udiv = 55056128>, <umin = 41524480, umax = 41524480, udiv = 41524480>, <umin = 30938880, umax = 30938880, udiv = 30938880>]
          : index, index, index, index, index
        %6 = stream.binding.subspan %arg0[%5#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
        %7 = stream.binding.subspan %arg0[%5#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
        %8 = stream.binding.subspan %arg0[%5#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
        %9 = stream.binding.subspan %arg1[%5#3] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x3x4x16xf32>>
        %10 = stream.binding.subspan %arg2[%5#4] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x4x16x64x64xf32>>
        %11 = iree_tensor_ext.dispatch.tensor.load %6, offsets = [0, 0, 0, 0, 0], sizes = [3, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<3x64x4x64x16xf32>
        %12 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0, 0, 0], sizes = [3, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<3x64x4x64x16xf32>
        %13 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0, 0, 0], sizes = [3, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<3x64x4x64x16xf32>
        %14 = tensor.empty() : tensor<3x4x16x64x64xf32>
        %15 = tensor.empty() : tensor<64x64x3x4x16xf32>
        %16:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d1, d3, d0, d2, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%11, %12, %13 : tensor<3x64x4x64x16xf32>, tensor<3x64x4x64x16xf32>, tensor<3x64x4x64x16xf32>) outs(%15, %14 : tensor<64x64x3x4x16xf32>, tensor<3x4x16x64x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32, %out_2: f32):
          %17 = arith.addf %in, %in_0 : f32
          %18 = arith.addf %17, %in_1 : f32
          linalg.yield %18, %18 : f32, f32
        } -> (tensor<64x64x3x4x16xf32>, tensor<3x4x16x64x64xf32>)
        iree_tensor_ext.dispatch.tensor.store %16#0, %9, offsets = [0, 0, 0, 0, 0], sizes = [64, 64, 3, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<64x64x3x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x3x4x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %16#1, %10, offsets = [0, 0, 0, 0, 0], sizes = [3, 4, 16, 64, 64], strides = [1, 1, 1, 1, 1] : tensor<3x4x16x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x4x16x64x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_125 {
    stream.executable.export public @main_dispatch_125_matmul_192x64x4096_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_125_matmul_192x64x4096_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 55056128, umax = 55056128, udiv = 55056128>, <umin = 41524480, umax = 41524480, udiv = 41524480>, <umin = 30938880, umax = 30938880, udiv = 30938880>], 
            %1[<umin = 30514432, umax = 30514432, udiv = 30514432>, <umin = 24222976, umax = 24222976, udiv = 24222976>, <umin = 2727168, umax = 2727168, udiv = 2727168>], 
            %2[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 49288960, umax = 49288960, udiv = 49288960>, <umin = 49288960, umax = 49288960, udiv = 49288960>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x4096xf32>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192x64xf16>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [192, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x4096xf32>> -> tensor<192x4096xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
        %9 = tensor.empty() : tensor<192x64xf16>
        %10 = tensor.empty() : tensor<192x64xf32>
        %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<192x64xf32>) -> tensor<192x64xf32>
        %12 = linalg.matmul ins(%7, %8 : tensor<192x4096xf32>, tensor<4096x64xf16>) outs(%11 : tensor<192x64xf32>) -> tensor<192x64xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%12 : tensor<192x64xf32>) outs(%9 : tensor<192x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %14 = arith.truncf %in : f32 to f16
          linalg.yield %14 : f16
        } -> tensor<192x64xf16>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0], sizes = [192, 64], strides = [1, 1] : tensor<192x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_126 {
    stream.executable.export public @main_dispatch_126_elementwise_transpose_192x64_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_126_elementwise_transpose_192x64_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32) {
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2:2 = util.assume.int 
            %0[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 49288960, umax = 49288960, udiv = 49288960>, <umin = 49288960, umax = 49288960, udiv = 49288960>], 
            %1[<umin = 50104064, umax = 50104064, udiv = 50104064>, <umin = 50397440, umax = 50397440, udiv = 50397440>, <umin = 3280128, umax = 3280128, udiv = 3280128>]
          : index, index
        %3 = stream.binding.subspan %arg0[%2#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x64xf16>>
        %4 = stream.binding.subspan %arg1[%2#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x192xf32>>
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x64xf16>> -> tensor<192x64xf16>
        %6 = tensor.empty() : tensor<64x192xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<192x64xf16>) outs(%6 : tensor<64x192xf32>) {
        ^bb0(%in: f16, %out: f32):
          %8 = arith.extf %in : f16 to f32
          linalg.yield %8 : f32
        } -> tensor<64x192xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %4, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : tensor<64x192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x192xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_127 {
    stream.executable.export public @main_dispatch_127_matmul_4096x64x192_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_127_matmul_4096x64x192_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: i32, %arg3: i32, %arg4: i32) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = arith.index_castui %arg2 : i32 to index
        %1 = arith.index_castui %arg3 : i32 to index
        %2 = arith.index_castui %arg4 : i32 to index
        %3:3 = util.assume.int 
            %0[<umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 60299008, umax = 60299008, udiv = 60299008>], 
            %1[<umin = 137216, umax = 137216, udiv = 137216>, <umin = 71680, umax = 71680, udiv = 71680>, <umin = 6144, umax = 6144, udiv = 6144>], 
            %2[<umin = 30514432, umax = 30514432, udiv = 30514432>, <umin = 24222976, umax = 24222976, udiv = 24222976>, <umin = 2727168, umax = 2727168, udiv = 2727168>]
          : index, index, index
        %4 = stream.binding.subspan %arg0[%3#0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x192xf32>>
        %5 = stream.binding.subspan %arg0[%3#1] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>>
        %6 = stream.binding.subspan %arg1[%3#2] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [4096, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x192xf32>> -> tensor<4096x192xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>> -> tensor<64x192xf16>
        %9 = tensor.empty() : tensor<4096x64xf16>
        %10 = tensor.empty() : tensor<4096x64xf32>
        %11 = linalg.fill ins(%cst : f32) outs(%10 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %12 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%7, %8 : tensor<4096x192xf32>, tensor<64x192xf16>) outs(%11 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
        %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%12 : tensor<4096x64xf32>) outs(%9 : tensor<4096x64xf16>) {
        ^bb0(%in: f32, %out: f16):
          %14 = arith.truncf %in : f32 to f16
          linalg.yield %14 : f16
        } -> tensor<4096x64xf16>
        iree_tensor_ext.dispatch.tensor.store %13, %6, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_187 {
    stream.executable.export public @main_dispatch_187_reduction_4096x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_187_reduction_4096x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 6.400000e+01 : f32
        %cst_0 = arith.constant 0.000000e+00 : f32
        %c3675904 = arith.constant 3675904 : index
        %c1645824 = arith.constant 1645824 : index
        %c597248 = arith.constant 597248 : index
        %0 = stream.binding.subspan %arg0[%c3675904] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %1 = stream.binding.subspan %arg0[%c1645824] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %2 = stream.binding.subspan %arg1[%c597248] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %5 = tensor.empty() : tensor<4096xf32>
        %6 = linalg.fill ins(%cst_0 : f32) outs(%5 : tensor<4096xf32>) -> tensor<4096xf32>
        %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3 : tensor<4096x64xf32>) outs(%6 : tensor<4096xf32>) {
        ^bb0(%in: f32, %out: f32):
          %10 = arith.negf %in : f32
          %11 = arith.addf %out, %10 : f32
          linalg.yield %11 : f32
        } -> tensor<4096xf32>
        %8 = tensor.empty() : tensor<4096x64xf32>
        %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4, %3, %7 : tensor<4096x64xf32>, tensor<4096x64xf32>, tensor<4096xf32>) outs(%8 : tensor<4096x64xf32>) {
        ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32):
          %10 = arith.divf %in_2, %cst : f32
          %11 = arith.addf %10, %cst_0 : f32
          %12 = arith.addf %in, %in_1 : f32
          %13 = arith.addf %12, %11 : f32
          linalg.yield %13 : f32
        } -> tensor<4096x64xf32>
        iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_188 {
    stream.executable.export public @main_dispatch_188_reduction_4096x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_188_reduction_4096x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c597248 = arith.constant 597248 : index
        %c2706688 = arith.constant 2706688 : index
        %0 = stream.binding.subspan %arg0[%c597248] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
        %1 = stream.binding.subspan %arg1[%c2706688] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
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
  stream.executable private @main_dispatch_189 {
    stream.executable.export public @main_dispatch_189_transpose_4096x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_189_transpose_4096x64_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c597248 = arith.constant 597248 : index
        %c1645824 = arith.constant 1645824 : index
        %0 = stream.binding.subspan %arg0[%c597248] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
        %1 = stream.binding.subspan %arg1[%c1645824] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4096xf32>>
        %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
        %3 = tensor.empty() : tensor<64x4096xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<4096x64xf32>) outs(%3 : tensor<64x4096xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<64x4096xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : tensor<64x4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4096xf32>>
        return
      }
    }
  }
  stream.executable private @main_dispatch_190 {
    stream.executable.export public @main_dispatch_190_matmul_64x48x4096_f32xf16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_190_matmul_64x48x4096_f32xf16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.000000e+00 : f32
        %c1645824 = arith.constant 1645824 : index
        %c204032 = arith.constant 204032 : index
        %c49288960 = arith.constant 49288960 : index
        %0 = stream.binding.subspan %arg0[%c1645824] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
        %1 = stream.binding.subspan %arg0[%c204032] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x48xf16>>
        %2 = stream.binding.subspan %arg1[%c49288960] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x48xf16>>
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
  stream.executable private @main_dispatch_191 {
    stream.executable.export public @main_dispatch_191_elementwise_transpose_64x48_f16xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_191_elementwise_transpose_64x48_f16xf32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}) {
        %c49288960 = arith.constant 49288960 : index
        %c597248 = arith.constant 597248 : index
        %0 = stream.binding.subspan %arg0[%c49288960] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x48xf16>>
        %1 = stream.binding.subspan %arg1[%c597248] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<48x64xf32>>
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
  stream.executable private @main_dispatch_192 {
    stream.executable.export public @main_dispatch_192_elementwise_106112_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      stream.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_192_elementwise_106112_f32(%arg0: !stream.binding {stream.alignment = 64 : index}, %arg1: !stream.binding {stream.alignment = 64 : index}, %arg2: !stream.binding {stream.alignment = 64 : index}, %arg3: !stream.binding {stream.alignment = 64 : index}, %arg4: !stream.binding {stream.alignment = 64 : index}) {
        %cst = arith.constant 0.899999976 : f32
        %cst_0 = arith.constant 0.00999999977 : f32
        %c0 = arith.constant 0 : index
        %c51485952 = arith.constant 51485952 : index
        %c65641728 = arith.constant 65641728 : index
        %c49388800 = arith.constant 49388800 : index
        %c48864512 = arith.constant 48864512 : index
        %c49813248 = arith.constant 49813248 : index
        %c30514432 = arith.constant 30514432 : index
        %c47815936 = arith.constant 47815936 : index
        %c48240384 = arith.constant 48240384 : index
        %c50237696 = arith.constant 50237696 : index
        %c9116928 = arith.constant 9116928 : index
        %c50662144 = arith.constant 50662144 : index
        %c4889856 = arith.constant 4889856 : index
        %c3251456 = arith.constant 3251456 : index
        %c2694400 = arith.constant 2694400 : index
        %c597248 = arith.constant 597248 : index
        %c64 = arith.constant 64 : index
        %c424512 = arith.constant 424512 : index
        %0 = stream.binding.subspan %arg0[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %1 = stream.binding.subspan %arg1[%c0] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %2 = stream.binding.subspan %arg2[%c51485952] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %3 = stream.binding.subspan %arg2[%c65641728] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %4 = stream.binding.subspan %arg2[%c49388800] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %5 = stream.binding.subspan %arg2[%c48864512] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %6 = stream.binding.subspan %arg2[%c49813248] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %7 = stream.binding.subspan %arg2[%c30514432] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %8 = stream.binding.subspan %arg2[%c47815936] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %9 = stream.binding.subspan %arg2[%c48240384] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %10 = stream.binding.subspan %arg2[%c50237696] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %11 = stream.binding.subspan %arg2[%c9116928] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %12 = stream.binding.subspan %arg2[%c50662144] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %13 = stream.binding.subspan %arg2[%c4889856] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %14 = stream.binding.subspan %arg2[%c3251456] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %15 = stream.binding.subspan %arg2[%c2694400] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %16 = stream.binding.subspan %arg2[%c597248] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
        %17 = stream.binding.subspan %arg3[%c64] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<106112xf32>>
        %18 = stream.binding.subspan %arg4[%c424512] : !stream.binding -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<106112xf32>>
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
    %c3675904_i32 = arith.constant 3675904 : i32
    %c3280128_i32 = arith.constant 3280128 : i32
    %c60299008_i32 = arith.constant 60299008 : i32
    %c54007552_i32 = arith.constant 54007552 : i32
    %c6362880_i32 = arith.constant 6362880 : i32
    %c61347584_i32 = arith.constant 61347584 : i32
    %c57153280_i32 = arith.constant 57153280 : i32
    %c56104704_i32 = arith.constant 56104704 : i32
    %c7935744_i32 = arith.constant 7935744 : i32
    %c6887168_i32 = arith.constant 6887168 : i32
    %c5838592_i32 = arith.constant 5838592 : i32
    %c5314304_i32 = arith.constant 5314304 : i32
    %c4967680_i32 = arith.constant 4967680 : i32
    %c8068352_i32 = arith.constant 8068352 : i32
    %c50756352_i32 = arith.constant 50756352 : i32
    %c9243904_i32 = arith.constant 9243904 : i32
    %c50397440_i32 = arith.constant 50397440 : i32
    %c49288960_i32 = arith.constant 49288960 : i32
    %c30938880_i32 = arith.constant 30938880 : i32
    %c42573056_i32 = arith.constant 42573056 : i32
    %c38378752_i32 = arith.constant 38378752 : i32
    %c50761984_i32 = arith.constant 50761984 : i32
    %c48449280_i32 = arith.constant 48449280 : i32
    %c48240384_i32 = arith.constant 48240384 : i32
    %c48041216_i32 = arith.constant 48041216 : i32
    %c30772480_i32 = arith.constant 30772480 : i32
    %c50237696_i32 = arith.constant 50237696 : i32
    %c50104064_i32 = arith.constant 50104064 : i32
    %c55056128_i32 = arith.constant 55056128 : i32
    %c70260480_i32 = arith.constant 70260480 : i32
    %c61447424_i32 = arith.constant 61447424 : i32
    %c50861824_i32 = arith.constant 50861824 : i32
    %c49204480_i32 = arith.constant 49204480 : i32
    %c49813248_i32 = arith.constant 49813248 : i32
    %c49745152_i32 = arith.constant 49745152 : i32
    %c68163328_i32 = arith.constant 68163328 : i32
    %c66066176_i32 = arith.constant 66066176 : i32
    %c66030848_i32 = arith.constant 66030848 : i32
    %c66690304_i32 = arith.constant 66690304 : i32
    %c51910400_i32 = arith.constant 51910400 : i32
    %c9395456_i32 = arith.constant 9395456 : i32
    %c9379072_i32 = arith.constant 9379072 : i32
    %c65641728_i32 = arith.constant 65641728 : i32
    %c64593152_i32 = arith.constant 64593152 : i32
    %c62496000_i32 = arith.constant 62496000 : i32
    %c60398848_i32 = arith.constant 60398848 : i32
    %c58301696_i32 = arith.constant 58301696 : i32
    %c49388800_i32 = arith.constant 49388800 : i32
    %c9362688_i32 = arith.constant 9362688 : i32
    %c9346304_i32 = arith.constant 9346304 : i32
    %c48340224_i32 = arith.constant 48340224 : i32
    %c56204544_i32 = arith.constant 56204544 : i32
    %c9280768_i32 = arith.constant 9280768 : i32
    %c52010240_i32 = arith.constant 52010240 : i32
    %c47815936_i32 = arith.constant 47815936 : i32
    %c47291648_i32 = arith.constant 47291648 : i32
    %c46767360_i32 = arith.constant 46767360 : i32
    %c46243072_i32 = arith.constant 46243072 : i32
    %c48864512_i32 = arith.constant 48864512 : i32
    %c45718784_i32 = arith.constant 45718784 : i32
    %c30514432_i32 = arith.constant 30514432 : i32
    %c9264384_i32 = arith.constant 9264384 : i32
    %c9248000_i32 = arith.constant 9248000 : i32
    %c44670208_i32 = arith.constant 44670208 : i32
    %c43621632_i32 = arith.constant 43621632 : i32
    %c41524480_i32 = arith.constant 41524480 : i32
    %c39427328_i32 = arith.constant 39427328 : i32
    %c37330176_i32 = arith.constant 37330176 : i32
    %c28417280_i32 = arith.constant 28417280 : i32
    %c9231616_i32 = arith.constant 9231616 : i32
    %c9215232_i32 = arith.constant 9215232 : i32
    %c27368704_i32 = arith.constant 27368704 : i32
    %c35233024_i32 = arith.constant 35233024 : i32
    %c9149696_i32 = arith.constant 9149696 : i32
    %c31038720_i32 = arith.constant 31038720 : i32
    %c26844416_i32 = arith.constant 26844416 : i32
    %c26320128_i32 = arith.constant 26320128 : i32
    %c25795840_i32 = arith.constant 25795840 : i32
    %c25271552_i32 = arith.constant 25271552 : i32
    %c27892992_i32 = arith.constant 27892992 : i32
    %c24747264_i32 = arith.constant 24747264 : i32
    %c24222976_i32 = arith.constant 24222976 : i32
    %c9133312_i32 = arith.constant 9133312 : i32
    %c9116928_i32 = arith.constant 9116928 : i32
    %c23174400_i32 = arith.constant 23174400 : i32
    %c22125824_i32 = arith.constant 22125824 : i32
    %c20028672_i32 = arith.constant 20028672 : i32
    %c17931520_i32 = arith.constant 17931520 : i32
    %c15834368_i32 = arith.constant 15834368 : i32
    %c7019776_i32 = arith.constant 7019776 : i32
    %c6495488_i32 = arith.constant 6495488 : i32
    %c6479104_i32 = arith.constant 6479104 : i32
    %c6462720_i32 = arith.constant 6462720 : i32
    %c5938432_i32 = arith.constant 5938432 : i32
    %c4889856_i32 = arith.constant 4889856 : i32
    %c13737216_i32 = arith.constant 13737216 : i32
    %c9542912_i32 = arith.constant 9542912 : i32
    %c5348608_i32 = arith.constant 5348608 : i32
    %c4824320_i32 = arith.constant 4824320 : i32
    %c4300032_i32 = arith.constant 4300032 : i32
    %c3775744_i32 = arith.constant 3775744 : i32
    %c6397184_i32 = arith.constant 6397184 : i32
    %c3251456_i32 = arith.constant 3251456 : i32
    %c2727168_i32 = arith.constant 2727168 : i32
    %c2710784_i32 = arith.constant 2710784 : i32
    %c2694400_i32 = arith.constant 2694400 : i32
    %c1645824_i32 = arith.constant 1645824 : i32
    %c597248_i32 = arith.constant 597248 : i32
    %c186368_i32 = arith.constant 186368 : i32
    %c389120_i32 = arith.constant 389120 : i32
    %c169984_i32 = arith.constant 169984 : i32
    %c356352_i32 = arith.constant 356352 : i32
    %c161792_i32 = arith.constant 161792 : i32
    %c339968_i32 = arith.constant 339968 : i32
    %c137216_i32 = arith.constant 137216 : i32
    %c290816_i32 = arith.constant 290816 : i32
    %c120832_i32 = arith.constant 120832 : i32
    %c258048_i32 = arith.constant 258048 : i32
    %c104448_i32 = arith.constant 104448 : i32
    %c225280_i32 = arith.constant 225280 : i32
    %c96256_i32 = arith.constant 96256 : i32
    %c208896_i32 = arith.constant 208896 : i32
    %c71680_i32 = arith.constant 71680 : i32
    %c159744_i32 = arith.constant 159744 : i32
    %c55296_i32 = arith.constant 55296 : i32
    %c126976_i32 = arith.constant 126976 : i32
    %c38912_i32 = arith.constant 38912 : i32
    %c94208_i32 = arith.constant 94208 : i32
    %c30720_i32 = arith.constant 30720 : i32
    %c77824_i32 = arith.constant 77824 : i32
    %c6144_i32 = arith.constant 6144 : i32
    %c28672_i32 = arith.constant 28672 : i32
    %c4 = arith.constant 4 : index
    %c3145728 = arith.constant 3145728 : index
    %c256 = arith.constant 256 : index
    %c196608 = arith.constant 196608 : index
    %c424448 = arith.constant 424448 : index
    %c0_i8 = arith.constant 0 : i8
    %c3 = arith.constant 3 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %c106112 = arith.constant 106112 : index
    %c424512 = arith.constant 424512 : index
    %c848960 = arith.constant 848960 : index
    %c597248 = arith.constant 597248 : index
    %c2694400 = arith.constant 2694400 : index
    %c3251456 = arith.constant 3251456 : index
    %c4889856 = arith.constant 4889856 : index
    %c9116928 = arith.constant 9116928 : index
    %c35233024 = arith.constant 35233024 : index
    %c30514432 = arith.constant 30514432 : index
    %c48864512 = arith.constant 48864512 : index
    %c47815936 = arith.constant 47815936 : index
    %c49388800 = arith.constant 49388800 : index
    %c58301696 = arith.constant 58301696 : index
    %c65641728 = arith.constant 65641728 : index
    %c51485952 = arith.constant 51485952 : index
    %c51910400 = arith.constant 51910400 : index
    %c49813248 = arith.constant 49813248 : index
    %c61447424 = arith.constant 61447424 : index
    %c50237696 = arith.constant 50237696 : index
    %c48240384 = arith.constant 48240384 : index
    %c38378752 = arith.constant 38378752 : index
    %c30938880 = arith.constant 30938880 : index
    %c50662144 = arith.constant 50662144 : index
    %c5314304 = arith.constant 5314304 : index
    %c54007552 = arith.constant 54007552 : index
    %c57153280 = arith.constant 57153280 : index
    %c74454784 = arith.constant 74454784 : index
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
    %result, %result_timepoint = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<external>{%c848960} => !stream.timepoint
    %result_0, %result_timepoint_1 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<transient>{%c74454784} => !stream.timepoint
    %4 = stream.timepoint.join max(%result_timepoint, %result_timepoint_1) => !stream.timepoint
    %5 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%4) => with(%0 as %arg4: !stream.resource<external>{%c424448}, %2 as %arg5: !stream.resource<external>{%c196608}, %3 as %arg6: !stream.resource<external>{%c256}, %__hoisted_tensor_f32 as %arg7: !stream.resource<constant>{%c4}, %1 as %arg8: !stream.resource<external>{%c424448}, %result as %arg9: !stream.resource<external>{%c848960}, %result_0 as %arg10: !stream.resource<transient>{%c74454784}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_0::@main_dispatch_0_elementwise_3072_f32xf16 {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_1::@main_dispatch_1_elementwise_12288_f32xf16(%c28672_i32, %c6144_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_2::@main_dispatch_2_elementwise_4096_f32xf16(%c77824_i32, %c30720_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_3::@main_dispatch_3_elementwise_8192_f32xf16(%c94208_i32, %c38912_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_3::@main_dispatch_3_elementwise_8192_f32xf16(%c126976_i32, %c55296_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_1::@main_dispatch_1_elementwise_12288_f32xf16(%c159744_i32, %c71680_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_2::@main_dispatch_2_elementwise_4096_f32xf16(%c208896_i32, %c96256_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_3::@main_dispatch_3_elementwise_8192_f32xf16(%c225280_i32, %c104448_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_3::@main_dispatch_3_elementwise_8192_f32xf16(%c258048_i32, %c120832_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_1::@main_dispatch_1_elementwise_12288_f32xf16(%c290816_i32, %c137216_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_2::@main_dispatch_2_elementwise_4096_f32xf16(%c339968_i32, %c161792_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_3::@main_dispatch_3_elementwise_8192_f32xf16(%c356352_i32, %c169984_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_3::@main_dispatch_3_elementwise_8192_f32xf16(%c389120_i32, %c186368_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_13::@main_dispatch_13_elementwise_640_f32xf16 {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_14::@main_dispatch_14_elementwise_transpose_512x4x8x12_i8xf16 {
          ro %arg5[%c0 for %c196608] : !stream.resource<external>{%c196608},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_15::@main_dispatch_15_matmul_4096x64x48_f16xf16xf32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_16::@main_dispatch_16_elementwise_64x4096_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_17::@main_dispatch_17_reduction_4096x64_f32(%c1645824_i32, %c597248_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_18::@main_dispatch_18_reduction_4096x64_f32(%c597248_i32, %c2694400_i32, %c2710784_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_19::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c597248_i32, %c2710784_i32, %c2727168_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_20::@main_dispatch_20_matmul_4096x192x64_f16xf16xf32(%c2727168_i32, %c6144_i32, %c3251456_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_21::@main_dispatch_21_transpose_64x64x3x4x16_f32(%c3251456_i32, %c6397184_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@main_dispatch_22_elementwise_64x4x64x16_f32xf16(%c6397184_i32, %c3251456_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_23::@main_dispatch_23_elementwise_64x4x64x16_f32xf16(%c6397184_i32, %c3775744_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@main_dispatch_24_elementwise_64x4x64x16_f32xf16(%c6397184_i32, %c4300032_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_25::@main_dispatch_25_transpose_256x64x16_f16(%c3775744_i32, %c4824320_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@main_dispatch_26_batch_matmul_256x64x64x16_f16xf16xf32(%c3251456_i32, %c4824320_i32, %c5348608_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_27::@main_dispatch_27_reduction_16384x64_f32(%c5348608_i32, %c9542912_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@main_dispatch_28_reduction_16384x64_f32(%c9542912_i32, %c4824320_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_29::@main_dispatch_29_softmax_64x4x64x64xf32_generic(%c5348608_i32, %c13737216_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@main_dispatch_30_batch_matmul_256x64x16x64_f16xf16xf32(%c13737216_i32, %c4300032_i32, %c4889856_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_31::@main_dispatch_31_elementwise_transpose_64x4x64x16_f32xf16(%c4889856_i32, %c5938432_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_32::@main_dispatch_32_matmul_4096x64x64_f16xf16xf32(%c5938432_i32, %c30720_i32, %c1645824_i32, %c4889856_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_17::@main_dispatch_17_reduction_4096x64_f32(%c4889856_i32, %c1645824_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_18::@main_dispatch_18_reduction_4096x64_f32(%c1645824_i32, %c6462720_i32, %c6479104_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_19::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c1645824_i32, %c6479104_i32, %c6495488_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_36::@main_dispatch_36_matmul_4096x128x64_f16xf16xf32(%c6495488_i32, %c38912_i32, %c7019776_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_37::@main_dispatch_37_elementwise_524288_f32xf32xf32xf32xf16(%c7019776_i32, %c15834368_i32, %c17931520_i32, %c20028672_i32, %c22125824_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_38::@main_dispatch_38_matmul_4096x64x128_f16xf16xf32(%c22125824_i32, %c55296_i32, %c4889856_i32, %c23174400_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_17::@main_dispatch_17_reduction_4096x64_f32(%c23174400_i32, %c4889856_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_18::@main_dispatch_18_reduction_4096x64_f32(%c4889856_i32, %c9116928_i32, %c9133312_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_19::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c4889856_i32, %c9133312_i32, %c24222976_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_20::@main_dispatch_20_matmul_4096x192x64_f16xf16xf32(%c24222976_i32, %c71680_i32, %c24747264_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_21::@main_dispatch_21_transpose_64x64x3x4x16_f32(%c24747264_i32, %c27892992_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@main_dispatch_22_elementwise_64x4x64x16_f32xf16(%c27892992_i32, %c24747264_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_23::@main_dispatch_23_elementwise_64x4x64x16_f32xf16(%c27892992_i32, %c25271552_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@main_dispatch_24_elementwise_64x4x64x16_f32xf16(%c27892992_i32, %c25795840_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_25::@main_dispatch_25_transpose_256x64x16_f16(%c25271552_i32, %c26320128_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@main_dispatch_26_batch_matmul_256x64x64x16_f16xf16xf32(%c24747264_i32, %c26320128_i32, %c26844416_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_27::@main_dispatch_27_reduction_16384x64_f32(%c26844416_i32, %c31038720_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@main_dispatch_28_reduction_16384x64_f32(%c31038720_i32, %c9149696_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_29::@main_dispatch_29_softmax_64x4x64x64xf32_generic(%c26844416_i32, %c35233024_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@main_dispatch_30_batch_matmul_256x64x16x64_f16xf16xf32(%c35233024_i32, %c25795840_i32, %c26320128_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_31::@main_dispatch_31_elementwise_transpose_64x4x64x16_f32xf16(%c26320128_i32, %c27368704_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_32::@main_dispatch_32_matmul_4096x64x64_f16xf16xf32(%c27368704_i32, %c96256_i32, %c23174400_i32, %c26320128_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_17::@main_dispatch_17_reduction_4096x64_f32(%c26320128_i32, %c23174400_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_18::@main_dispatch_18_reduction_4096x64_f32(%c23174400_i32, %c9215232_i32, %c9231616_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_19::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c23174400_i32, %c9231616_i32, %c27892992_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_36::@main_dispatch_36_matmul_4096x128x64_f16xf16xf32(%c27892992_i32, %c104448_i32, %c28417280_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_37::@main_dispatch_37_elementwise_524288_f32xf32xf32xf32xf16(%c28417280_i32, %c37330176_i32, %c39427328_i32, %c41524480_i32, %c43621632_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_38::@main_dispatch_38_matmul_4096x64x128_f16xf16xf32(%c43621632_i32, %c120832_i32, %c26320128_i32, %c44670208_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_17::@main_dispatch_17_reduction_4096x64_f32(%c44670208_i32, %c26320128_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_18::@main_dispatch_18_reduction_4096x64_f32(%c26320128_i32, %c9248000_i32, %c9264384_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_19::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c26320128_i32, %c9264384_i32, %c30514432_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_20::@main_dispatch_20_matmul_4096x192x64_f16xf16xf32(%c30514432_i32, %c137216_i32, %c45718784_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_21::@main_dispatch_21_transpose_64x64x3x4x16_f32(%c45718784_i32, %c48864512_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@main_dispatch_22_elementwise_64x4x64x16_f32xf16(%c48864512_i32, %c45718784_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_23::@main_dispatch_23_elementwise_64x4x64x16_f32xf16(%c48864512_i32, %c46243072_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@main_dispatch_24_elementwise_64x4x64x16_f32xf16(%c48864512_i32, %c46767360_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_25::@main_dispatch_25_transpose_256x64x16_f16(%c46243072_i32, %c47291648_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@main_dispatch_26_batch_matmul_256x64x64x16_f16xf16xf32(%c45718784_i32, %c47291648_i32, %c47815936_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_27::@main_dispatch_27_reduction_16384x64_f32(%c47815936_i32, %c52010240_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@main_dispatch_28_reduction_16384x64_f32(%c52010240_i32, %c9280768_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_29::@main_dispatch_29_softmax_64x4x64x64xf32_generic(%c47815936_i32, %c56204544_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@main_dispatch_30_batch_matmul_256x64x16x64_f16xf16xf32(%c56204544_i32, %c46767360_i32, %c47291648_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_31::@main_dispatch_31_elementwise_transpose_64x4x64x16_f32xf16(%c47291648_i32, %c48340224_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_32::@main_dispatch_32_matmul_4096x64x64_f16xf16xf32(%c48340224_i32, %c161792_i32, %c44670208_i32, %c47291648_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_17::@main_dispatch_17_reduction_4096x64_f32(%c47291648_i32, %c44670208_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_18::@main_dispatch_18_reduction_4096x64_f32(%c44670208_i32, %c9346304_i32, %c9362688_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_19::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c44670208_i32, %c9362688_i32, %c48864512_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_36::@main_dispatch_36_matmul_4096x128x64_f16xf16xf32(%c48864512_i32, %c169984_i32, %c49388800_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_37::@main_dispatch_37_elementwise_524288_f32xf32xf32xf32xf16(%c49388800_i32, %c58301696_i32, %c60398848_i32, %c62496000_i32, %c64593152_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_38::@main_dispatch_38_matmul_4096x64x128_f16xf16xf32(%c64593152_i32, %c186368_i32, %c47291648_i32, %c65641728_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_17::@main_dispatch_17_reduction_4096x64_f32(%c65641728_i32, %c47291648_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_18::@main_dispatch_18_reduction_4096x64_f32(%c47291648_i32, %c9379072_i32, %c9395456_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_85::@main_dispatch_85_matvec_like_64x64x64_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_86::@main_dispatch_86_matmul_64x10x64_f16xf16xf32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_87::@main_dispatch_87_reduction_64x10_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_88::@main_dispatch_88_reduction_64x10_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_89::@main_dispatch_89_elementwise_64x10_f32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_90::@main_dispatch_90_elementwise_broadcast_64x10_i32xf32 {
          ro %arg6[%c0 for %c256] : !stream.resource<external>{%c256},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_91::@main_dispatch_91_matvec_like_64x10_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_92::@main_dispatch_92_reduction_64_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_93::@main_dispatch_93_elementwise {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960}
        }
        stream.cmd.dispatch @main_dispatch_94::@main_dispatch_94_elementwise_640_f32 {
          ro %arg7[%c0 for %c4] : !stream.resource<constant>{%c4},
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_95::@main_dispatch_95_reduction_64x10_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_96::@main_dispatch_96_matmul_10x64x64_f32xf16xf32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c51485952 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_97::@main_dispatch_97_elementwise_transpose_10x64_f16xf32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_98::@main_dispatch_98_matmul_64x64x10_f32xf16xf32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_99::@main_dispatch_99_matvec_like_64x64x64_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_100::@main_dispatch_100_reduction_64x64x64_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@main_dispatch_101_matmul_64x128x4096_f32xf16xf32(%c66690304_i32, %c64593152_i32, %c51910400_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c65641728 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c51910400_i32, %c66030848_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_103::@main_dispatch_103_matmul_4096x128x64_f32xf16xf32(%c47291648_i32, %c186368_i32, %c62496000_i32, %c49388800_i32, %c60398848_i32, %c58301696_i32, %c66066176_i32, %c68163328_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@main_dispatch_104_matmul_128x64x4096_f32xf16xf32(%c68163328_i32, %c48864512_i32, %c186368_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c49388800 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c186368_i32, %c49745152_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_106::@main_dispatch_106_matmul_4096x64x128_f32xf16xf32(%c66066176_i32, %c169984_i32, %c48864512_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@main_dispatch_107_matvec_like_4096x64_f32(%c48864512_i32, %c44670208_i32, %c9362688_i32, %c9346304_i32, %c49813248_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_108::@main_dispatch_108_reduction_64x64x64_f32(%c49813248_i32, %c47291648_i32, %c44670208_i32, %c58301696_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@main_dispatch_109_matmul_64x64x4096_f32xf16xf32(%c58301696_i32, %c48340224_i32, %c169984_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c48864512 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c169984_i32, %c49204480_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_111::@main_dispatch_111_matmul_4096x64x64_f32xf16xf32(%c44670208_i32, %c161792_i32, %c47291648_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@main_dispatch_112_transpose_64x64x4x16_f32(%c47291648_i32, %c47815936_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_113::@main_dispatch_113_transpose_64x64x64_f32(%c47291648_i32, %c49813248_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@main_dispatch_114_batch_matmul_256x16x64x64_f32xf16xf32(%c49813248_i32, %c56204544_i32, %c47291648_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_25::@main_dispatch_25_transpose_256x64x16_f16(%c46767360_i32, %c50861824_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@main_dispatch_116_batch_matmul_256x64x64x16_f32xf16xf32(%c47815936_i32, %c50861824_i32, %c56204544_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c58301696 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@main_dispatch_117_elementwise_transpose_256x16x64_f16xf32(%c47291648_i32, %c60398848_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_118::@main_dispatch_118_elementwise_16384x64_f32(%c56204544_i32, %c9280768_i32, %c61447424_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@main_dispatch_119_matvec_like_256x64x64_f32(%c56204544_i32, %c61447424_i32, %c52010240_i32, %c9280768_i32, %c66066176_i32, %c70260480_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32(%c70260480_i32, %c45718784_i32, %c49813248_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c61447424 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@main_dispatch_121_elementwise_262144_f16xf32(%c49813248_i32, %c62496000_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_120::@main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32(%c66066176_i32, %c46243072_i32, %c45718784_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c51910400 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_121::@main_dispatch_121_elementwise_262144_f16xf32(%c45718784_i32, %c51910400_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_124::@main_dispatch_124_elementwise_transpose_3x64x4x64x16_f32(%c58301696_i32, %c61447424_i32, %c51910400_i32, %c45718784_i32, %c55056128_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@main_dispatch_125_matmul_192x64x4096_f32xf16xf32(%c55056128_i32, %c30514432_i32, %c161792_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c49813248 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c161792_i32, %c50104064_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_127::@main_dispatch_127_matmul_4096x64x192_f32xf16xf32(%c45718784_i32, %c137216_i32, %c30514432_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@main_dispatch_107_matvec_like_4096x64_f32(%c30514432_i32, %c26320128_i32, %c9264384_i32, %c9248000_i32, %c50237696_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_108::@main_dispatch_108_reduction_64x64x64_f32(%c50237696_i32, %c44670208_i32, %c26320128_i32, %c45718784_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@main_dispatch_101_matmul_64x128x4096_f32xf16xf32(%c45718784_i32, %c43621632_i32, %c137216_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c30514432 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c137216_i32, %c30772480_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_103::@main_dispatch_103_matmul_4096x128x64_f32xf16xf32(%c26320128_i32, %c120832_i32, %c41524480_i32, %c28417280_i32, %c39427328_i32, %c37330176_i32, %c43621632_i32, %c45718784_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@main_dispatch_104_matmul_128x64x4096_f32xf16xf32(%c45718784_i32, %c27892992_i32, %c120832_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c47815936 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c120832_i32, %c48041216_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_106::@main_dispatch_106_matmul_4096x64x128_f32xf16xf32(%c43621632_i32, %c104448_i32, %c48240384_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@main_dispatch_107_matvec_like_4096x64_f32(%c48240384_i32, %c23174400_i32, %c9231616_i32, %c9215232_i32, %c50237696_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_108::@main_dispatch_108_reduction_64x64x64_f32(%c50237696_i32, %c26320128_i32, %c23174400_i32, %c27892992_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@main_dispatch_109_matmul_64x64x4096_f32xf16xf32(%c27892992_i32, %c27368704_i32, %c104448_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c48240384 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c104448_i32, %c48449280_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_111::@main_dispatch_111_matmul_4096x64x64_f32xf16xf32(%c23174400_i32, %c96256_i32, %c50237696_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@main_dispatch_112_transpose_64x64x4x16_f32(%c50237696_i32, %c26320128_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_113::@main_dispatch_113_transpose_64x64x64_f32(%c50237696_i32, %c27368704_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@main_dispatch_114_batch_matmul_256x16x64x64_f32xf16xf32(%c27368704_i32, %c35233024_i32, %c50237696_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_25::@main_dispatch_25_transpose_256x64x16_f16(%c25795840_i32, %c50761984_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@main_dispatch_116_batch_matmul_256x64x64x16_f32xf16xf32(%c26320128_i32, %c50761984_i32, %c27368704_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c35233024 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@main_dispatch_117_elementwise_transpose_256x16x64_f16xf32(%c50237696_i32, %c37330176_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_118::@main_dispatch_118_elementwise_16384x64_f32(%c27368704_i32, %c9149696_i32, %c38378752_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@main_dispatch_119_matvec_like_256x64x64_f32(%c27368704_i32, %c38378752_i32, %c31038720_i32, %c9149696_i32, %c42573056_i32, %c51910400_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32(%c51910400_i32, %c24747264_i32, %c46767360_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c38378752 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@main_dispatch_121_elementwise_262144_f16xf32(%c46767360_i32, %c39427328_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_120::@main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32(%c42573056_i32, %c25271552_i32, %c24747264_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c30938880 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_121::@main_dispatch_121_elementwise_262144_f16xf32(%c24747264_i32, %c30938880_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_124::@main_dispatch_124_elementwise_transpose_3x64x4x64x16_f32(%c35233024_i32, %c38378752_i32, %c30938880_i32, %c24747264_i32, %c41524480_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@main_dispatch_125_matmul_192x64x4096_f32xf16xf32(%c41524480_i32, %c24222976_i32, %c49288960_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c50237696 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c49288960_i32, %c50397440_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_127::@main_dispatch_127_matmul_4096x64x192_f32xf16xf32(%c24747264_i32, %c71680_i32, %c24222976_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@main_dispatch_107_matvec_like_4096x64_f32(%c24222976_i32, %c4889856_i32, %c9133312_i32, %c9116928_i32, %c24747264_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_108::@main_dispatch_108_reduction_64x64x64_f32(%c24747264_i32, %c23174400_i32, %c4889856_i32, %c25795840_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@main_dispatch_101_matmul_64x128x4096_f32xf16xf32(%c25795840_i32, %c22125824_i32, %c49288960_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c9116928 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c49288960_i32, %c9243904_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_103::@main_dispatch_103_matmul_4096x128x64_f32xf16xf32(%c4889856_i32, %c55296_i32, %c20028672_i32, %c7019776_i32, %c17931520_i32, %c15834368_i32, %c22125824_i32, %c24222976_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@main_dispatch_104_matmul_128x64x4096_f32xf16xf32(%c24222976_i32, %c6495488_i32, %c49288960_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c50662144 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c49288960_i32, %c50756352_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_106::@main_dispatch_106_matmul_4096x64x128_f32xf16xf32(%c22125824_i32, %c38912_i32, %c6495488_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@main_dispatch_107_matvec_like_4096x64_f32(%c6495488_i32, %c1645824_i32, %c6479104_i32, %c6462720_i32, %c7019776_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_108::@main_dispatch_108_reduction_64x64x64_f32(%c7019776_i32, %c4889856_i32, %c1645824_i32, %c8068352_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@main_dispatch_109_matmul_64x64x4096_f32xf16xf32(%c8068352_i32, %c5938432_i32, %c49288960_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c4889856 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c49288960_i32, %c4967680_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_111::@main_dispatch_111_matmul_4096x64x64_f32xf16xf32(%c1645824_i32, %c30720_i32, %c5314304_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@main_dispatch_112_transpose_64x64x4x16_f32(%c5314304_i32, %c5838592_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_113::@main_dispatch_113_transpose_64x64x64_f32(%c5314304_i32, %c6887168_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@main_dispatch_114_batch_matmul_256x16x64x64_f32xf16xf32(%c6887168_i32, %c13737216_i32, %c5314304_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_25::@main_dispatch_25_transpose_256x64x16_f16(%c4300032_i32, %c7935744_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@main_dispatch_116_batch_matmul_256x64x64x16_f32xf16xf32(%c5838592_i32, %c7935744_i32, %c51910400_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c54007552 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@main_dispatch_117_elementwise_transpose_256x16x64_f16xf32(%c5314304_i32, %c56104704_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_118::@main_dispatch_118_elementwise_16384x64_f32(%c51910400_i32, %c4824320_i32, %c57153280_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@main_dispatch_119_matvec_like_256x64x64_f32(%c51910400_i32, %c57153280_i32, %c9542912_i32, %c4824320_i32, %c61347584_i32, %c13737216_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32(%c13737216_i32, %c3251456_i32, %c4300032_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c5314304 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@main_dispatch_121_elementwise_262144_f16xf32(%c4300032_i32, %c6362880_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_120::@main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32(%c61347584_i32, %c3775744_i32, %c3251456_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c57153280 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_121::@main_dispatch_121_elementwise_262144_f16xf32(%c3251456_i32, %c57153280_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_124::@main_dispatch_124_elementwise_transpose_3x64x4x64x16_f32(%c54007552_i32, %c5314304_i32, %c57153280_i32, %c60299008_i32, %c30938880_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@main_dispatch_125_matmul_192x64x4096_f32xf16xf32(%c30938880_i32, %c2727168_i32, %c49288960_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c3251456 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c49288960_i32, %c3280128_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_127::@main_dispatch_127_matmul_4096x64x192_f32xf16xf32(%c60299008_i32, %c6144_i32, %c2727168_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@main_dispatch_107_matvec_like_4096x64_f32(%c2727168_i32, %c597248_i32, %c2710784_i32, %c2694400_i32, %c3675904_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_187::@main_dispatch_187_reduction_4096x64_f32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c2694400 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_188::@main_dispatch_188_reduction_4096x64_f32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_189::@main_dispatch_189_transpose_4096x64_f32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_190::@main_dispatch_190_matmul_64x48x4096_f32xf16xf32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c597248 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_191::@main_dispatch_191_elementwise_transpose_64x48_f16xf32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_192::@main_dispatch_192_elementwise_106112_f32 {
        ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
        ro %arg8[%c0 for %c424448] : !stream.resource<external>{%c424448},
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960},
        wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960}
      }
    } => !stream.timepoint
    %6 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%5) => %result_0 : !stream.resource<transient>{%c74454784} => !stream.timepoint
    %7 = stream.timepoint.await %6 => %result : !stream.resource<external>{%c848960}
    %8 = stream.resource.subview %7[%c424512] : !stream.resource<external>{%c848960} -> !stream.resource<external>{%c424448}
    %9 = stream.resource.subview %7[%c64] : !stream.resource<external>{%c848960} -> !stream.resource<external>{%c424448}
    %10 = stream.resource.subview %7[%c0] : !stream.resource<external>{%c848960} -> !stream.resource<external>{%c4}
    %11 = stream.tensor.export on(#hal.device.affinity<@__device_0>) %8 : tensor<106112xf32> in !stream.resource<external>{%c424448} -> !hal.buffer_view
    %12 = stream.tensor.export on(#hal.device.affinity<@__device_0>) %9 : tensor<106112xf32> in !stream.resource<external>{%c424448} -> !hal.buffer_view
    %13 = stream.tensor.export on(#hal.device.affinity<@__device_0>) %10 : tensor<f32> in !stream.resource<external>{%c4} -> !hal.buffer_view
    util.return %11, %12, %13 : !hal.buffer_view, !hal.buffer_view, !hal.buffer_view
  }
}