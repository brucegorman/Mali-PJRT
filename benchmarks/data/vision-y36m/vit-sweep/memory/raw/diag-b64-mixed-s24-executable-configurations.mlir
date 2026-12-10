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
  hal.executable private @main_dispatch_0 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_0_elementwise_3072_f32xf16 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_0_elementwise_3072_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c0 = arith.constant 0 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3072xf16>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [3072], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3072xf32>> -> tensor<3072xf32>
          %3 = tensor.empty() : tensor<3072xf16>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%2 : tensor<3072xf32>) outs(%3 : tensor<3072xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[64], [4]]>} {
          ^bb0(%in: f32, %out: f16):
            %5 = arith.truncf %in : f32 to f16
            linalg.yield %5 : f16
          } -> tensor<3072xf16>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0], sizes = [3072], strides = [1] : tensor<3072xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3072xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_1 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_1_elementwise_12288_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_1_elementwise_12288_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 28672, umax = 28672, udiv = 28672>, <umin = 159744, umax = 159744, udiv = 159744>, <umin = 290816, umax = 290816, udiv = 290816>], 
              %3[<umin = 6144, umax = 6144, udiv = 6144>, <umin = 71680, umax = 71680, udiv = 71680>, <umin = 137216, umax = 137216, udiv = 137216>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12288xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<12288xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [12288], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<12288xf32>> -> tensor<12288xf32>
          %8 = tensor.empty() : tensor<12288xf16>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%7 : tensor<12288xf32>) outs(%8 : tensor<12288xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[64], [4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<12288xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0], sizes = [12288], strides = [1] : tensor<12288xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<12288xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_2 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_2_elementwise_4096_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_2_elementwise_4096_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 77824, umax = 77824, udiv = 77824>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 339968, umax = 339968, udiv = 339968>], 
              %3[<umin = 30720, umax = 30720, udiv = 30720>, <umin = 96256, umax = 96256, udiv = 96256>, <umin = 161792, umax = 161792, udiv = 161792>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
          %8 = tensor.empty() : tensor<4096xf16>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%7 : tensor<4096xf32>) outs(%8 : tensor<4096xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[64], [4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<4096xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0], sizes = [4096], strides = [1] : tensor<4096xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_3 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_3_elementwise_8192_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_3_elementwise_8192_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 94208, umax = 94208, udiv = 94208>, <umin = 126976, umax = 126976, udiv = 126976>, <umin = 225280, umax = 225280, udiv = 225280>, <umin = 258048, umax = 258048, udiv = 258048>, <umin = 356352, umax = 356352, udiv = 356352>, <umin = 389120, umax = 389120, udiv = 389120>], 
              %3[<umin = 38912, umax = 38912, udiv = 38912>, <umin = 55296, umax = 55296, udiv = 55296>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 169984, umax = 169984, udiv = 169984>, <umin = 186368, umax = 186368, udiv = 186368>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [8192], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>> -> tensor<8192xf32>
          %8 = tensor.empty() : tensor<8192xf16>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%7 : tensor<8192xf32>) outs(%8 : tensor<8192xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[64], [4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<8192xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0], sizes = [8192], strides = [1] : tensor<8192xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_13 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_13_elementwise_640_f32xf16 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_13_elementwise_640_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c421888 = arith.constant 421888 : index
          %c202752 = arith.constant 202752 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c421888) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c202752) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<640xf16>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [640], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>> -> tensor<640xf32>
          %3 = tensor.empty() : tensor<640xf16>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%2 : tensor<640xf32>) outs(%3 : tensor<640xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[64], [4]]>} {
          ^bb0(%in: f32, %out: f16):
            %5 = arith.truncf %in : f32 to f16
            linalg.yield %5 : f16
          } -> tensor<640xf16>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0], sizes = [640], strides = [1] : tensor<640xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<640xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_14 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_14_elementwise_transpose_512x4x8x12_i8xf16 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_14_elementwise_transpose_512x4x8x12_i8xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [1, 8, 2]>} {
          %cst = arith.constant 0.00784313772 : f32
          %cst_0 = arith.constant 1.000000e+00 : f32
          %c0 = arith.constant 0 : index
          %c204032 = arith.constant 204032 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x4x8x12xi8>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c204032) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x8x4x12xf16>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0, 0], sizes = [512, 4, 8, 12], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x4x8x12xi8>> -> tensor<512x4x8x12xi8>
          %3 = tensor.empty() : tensor<512x8x4x12xf16>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2 : tensor<512x4x8x12xi8>) outs(%3 : tensor<512x8x4x12xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 2, 8, 4], [0, 1, 1, 4]]>} {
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
  }
  hal.executable private @main_dispatch_15 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_15_matmul_4096x64x48_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_15_matmul_4096x64x48_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c204032 = arith.constant 204032 : index
          %c0 = arith.constant 0 : index
          %c597248 = arith.constant 597248 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c204032) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x48xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<48x64xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c597248) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [4096, 48], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x48xf16>> -> tensor<4096x48xf16>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [48, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<48x64xf16>> -> tensor<48x64xf16>
          %5 = tensor.empty() : tensor<4096x64xf32>
          %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<4096x48xf16>, tensor<48x64xf16>) outs(%6 : tensor<4096x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %8 = arith.extf %in : f16 to f32
            %9 = arith.extf %in_0 : f16 to f32
            %10 = arith.mulf %8, %9 : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<4096x64xf32>
          iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_16 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_16_elementwise_64x4096_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_16_elementwise_64x4096_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c597248 = arith.constant 597248 : index
          %c12288 = arith.constant 12288 : index
          %c1645824 = arith.constant 1645824 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c597248) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12288) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c1645824) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4096xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>> -> tensor<64x4096xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
          %5 = tensor.empty() : tensor<64x4096xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %4 : tensor<64x4096xf32>, tensor<4096xf32>) outs(%5 : tensor<64x4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %7 = arith.addf %in, %in_0 : f32
            linalg.yield %7 : f32
          } -> tensor<64x4096xf32>
          iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : tensor<64x4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4096xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_17 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_17_reduction_4096x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_17_reduction_4096x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 1645824, umax = 1645824, udiv = 1645824>, <umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 65641728, umax = 65641728, udiv = 65641728>], 
              %3[<umin = 597248, umax = 597248, udiv = 597248>, <umin = 1645824, umax = 1645824, udiv = 1645824>, <umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 47291648, umax = 47291648, udiv = 47291648>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
          %8 = tensor.empty() : tensor<4096xf32>
          %9 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_0 : f32) outs(%8 : tensor<4096xf32>) -> tensor<4096xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<4096x64xf32>) outs(%9 : tensor<4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %13 = arith.addf %out, %in : f32
            linalg.yield %13 : f32
          } -> tensor<4096xf32>
          %11 = tensor.empty() : tensor<4096x64xf32>
          %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7, %10 : tensor<4096x64xf32>, tensor<4096xf32>) outs(%11 : tensor<4096x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %13 = arith.divf %in_1, %cst : f32
            %14 = arith.subf %in, %13 : f32
            linalg.yield %14 : f32
          } -> tensor<4096x64xf32>
          iree_tensor_ext.dispatch.tensor.store %12, %6, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_18 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_18_reduction_4096x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_18_reduction_4096x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 9.99999974E-6 : f32
          %cst_0 = arith.constant 6.400000e+01 : f32
          %cst_1 = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 597248, umax = 597248, udiv = 597248>, <umin = 1645824, umax = 1645824, udiv = 1645824>, <umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 47291648, umax = 47291648, udiv = 47291648>], 
              %4[<umin = 2694400, umax = 2694400, udiv = 2694400>, <umin = 6462720, umax = 6462720, udiv = 6462720>, <umin = 9116928, umax = 9116928, udiv = 9116928>, <umin = 9215232, umax = 9215232, udiv = 9215232>, <umin = 9248000, umax = 9248000, udiv = 9248000>, <umin = 9346304, umax = 9346304, udiv = 9346304>, <umin = 9379072, umax = 9379072, udiv = 9379072>], 
              %5[<umin = 2710784, umax = 2710784, udiv = 2710784>, <umin = 6479104, umax = 6479104, udiv = 6479104>, <umin = 9133312, umax = 9133312, udiv = 9133312>, <umin = 9231616, umax = 9231616, udiv = 9231616>, <umin = 9264384, umax = 9264384, udiv = 9264384>, <umin = 9362688, umax = 9362688, udiv = 9362688>, <umin = 9395456, umax = 9395456, udiv = 9395456>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
          %11 = tensor.empty() : tensor<4096xf32>
          %12 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_1 : f32) outs(%11 : tensor<4096xf32>) -> tensor<4096xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%10 : tensor<4096x64xf32>) outs(%12 : tensor<4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %15 = arith.mulf %in, %in : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<4096xf32>
          %14:2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%13 : tensor<4096xf32>) outs(%11, %11 : tensor<4096xf32>, tensor<4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32, %out_2: f32):
            %15 = arith.divf %in, %cst_0 : f32
            %16 = arith.addf %15, %cst : f32
            %17 = math.rsqrt %16 : f32
            linalg.yield %16, %17 : f32, f32
          } -> (tensor<4096xf32>, tensor<4096xf32>)
          iree_tensor_ext.dispatch.tensor.store %14#0, %8, offsets = [0], sizes = [4096], strides = [1] : tensor<4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
          iree_tensor_ext.dispatch.tensor.store %14#1, %9, offsets = [0], sizes = [4096], strides = [1] : tensor<4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_19 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_19_elementwise_4096x64_f32xf32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_19_elementwise_4096x64_f32xf32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 597248, umax = 597248, udiv = 597248>, <umin = 1645824, umax = 1645824, udiv = 1645824>, <umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 44670208, umax = 44670208, udiv = 44670208>], 
              %4[<umin = 2710784, umax = 2710784, udiv = 2710784>, <umin = 6479104, umax = 6479104, udiv = 6479104>, <umin = 9133312, umax = 9133312, udiv = 9133312>, <umin = 9231616, umax = 9231616, udiv = 9231616>, <umin = 9264384, umax = 9264384, udiv = 9264384>, <umin = 9362688, umax = 9362688, udiv = 9362688>], 
              %5[<umin = 2727168, umax = 2727168, udiv = 2727168>, <umin = 6495488, umax = 6495488, udiv = 6495488>, <umin = 24222976, umax = 24222976, udiv = 24222976>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 30514432, umax = 30514432, udiv = 30514432>, <umin = 48864512, umax = 48864512, udiv = 48864512>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
          %12 = tensor.empty() : tensor<4096x64xf16>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10, %11 : tensor<4096x64xf32>, tensor<4096xf32>) outs(%12 : tensor<4096x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f16):
            %14 = arith.mulf %in, %in_0 : f32
            %15 = arith.truncf %14 : f32 to f16
            linalg.yield %15 : f16
          } -> tensor<4096x64xf16>
          iree_tensor_ext.dispatch.tensor.store %13, %9, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_20 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_20_matmul_4096x192x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_20_matmul_4096x192x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 2727168, umax = 2727168, udiv = 2727168>, <umin = 24222976, umax = 24222976, udiv = 24222976>, <umin = 30514432, umax = 30514432, udiv = 30514432>], 
              %4[<umin = 6144, umax = 6144, udiv = 6144>, <umin = 71680, umax = 71680, udiv = 71680>, <umin = 137216, umax = 137216, udiv = 137216>], 
              %5[<umin = 3251456, umax = 3251456, udiv = 3251456>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 45718784, umax = 45718784, udiv = 45718784>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x192xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>> -> tensor<64x192xf16>
          %12 = tensor.empty() : tensor<4096x192xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<4096x192xf32>) -> tensor<4096x192xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<4096x64xf16>, tensor<64x192xf16>) outs(%13 : tensor<4096x192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.extf %in_0 : f16 to f32
            %17 = arith.mulf %15, %16 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<4096x192xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [4096, 192], strides = [1, 1] : tensor<4096x192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_21 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_21_transpose_64x64x3x4x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_21_transpose_64x64x3x4x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 3251456, umax = 3251456, udiv = 3251456>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 45718784, umax = 45718784, udiv = 45718784>], 
              %3[<umin = 6397184, umax = 6397184, udiv = 6397184>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 48864512, umax = 48864512, udiv = 48864512>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x3x4x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x64x4x64x16xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0, 0], sizes = [64, 64, 3, 4, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x3x4x16xf32>> -> tensor<64x64x3x4x16xf32>
          %8 = tensor.empty() : tensor<3x64x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d2, d0, d3, d1, d4)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<64x64x3x4x16xf32>) outs(%8 : tensor<3x64x4x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1, 4, 16], [0, 0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<3x64x4x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0, 0], sizes = [3, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : tensor<3x64x4x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x64x4x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_22 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_22_elementwise_64x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_22_elementwise_64x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 6397184, umax = 6397184, udiv = 6397184>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 48864512, umax = 48864512, udiv = 48864512>], 
              %3[<umin = 3251456, umax = 3251456, udiv = 3251456>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 45718784, umax = 45718784, udiv = 45718784>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
          %7 = tensor.empty() : tensor<64x4x64x16xf16>
          %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0, 0], sizes = [1, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<64x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<64x4x64x16xf32>) outs(%7 : tensor<64x4x64x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<64x4x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<64x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_23 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_23_elementwise_64x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_23_elementwise_64x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 6397184, umax = 6397184, udiv = 6397184>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 48864512, umax = 48864512, udiv = 48864512>], 
              %3[<umin = 3775744, umax = 3775744, udiv = 3775744>, <umin = 25271552, umax = 25271552, udiv = 25271552>, <umin = 46243072, umax = 46243072, udiv = 46243072>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
          %7 = tensor.empty() : tensor<64x4x64x16xf16>
          %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [1, 0, 0, 0, 0], sizes = [1, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<64x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<64x4x64x16xf32>) outs(%7 : tensor<64x4x64x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<64x4x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<64x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_24 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_24_elementwise_64x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_24_elementwise_64x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 6397184, umax = 6397184, udiv = 6397184>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 48864512, umax = 48864512, udiv = 48864512>], 
              %3[<umin = 4300032, umax = 4300032, udiv = 4300032>, <umin = 25795840, umax = 25795840, udiv = 25795840>, <umin = 46767360, umax = 46767360, udiv = 46767360>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
          %7 = tensor.empty() : tensor<64x4x64x16xf16>
          %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [2, 0, 0, 0, 0], sizes = [1, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<64x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<64x4x64x16xf32>) outs(%7 : tensor<64x4x64x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<64x4x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<64x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_25 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_25_transpose_256x64x16_f16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_25_transpose_256x64x16_f16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 3775744, umax = 3775744, udiv = 3775744>, <umin = 25271552, umax = 25271552, udiv = 25271552>, <umin = 46243072, umax = 46243072, udiv = 46243072>, <umin = 46767360, umax = 46767360, udiv = 46767360>, <umin = 25795840, umax = 25795840, udiv = 25795840>, <umin = 4300032, umax = 4300032, udiv = 4300032>], 
              %3[<umin = 4824320, umax = 4824320, udiv = 4824320>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 50861824, umax = 50861824, udiv = 50861824>, <umin = 50761984, umax = 50761984, udiv = 50761984>, <umin = 7935744, umax = 7935744, udiv = 7935744>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x16x64xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>> -> tensor<256x64x16xf16>
          %8 = tensor.empty() : tensor<256x16x64xf16>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%7 : tensor<256x64x16xf16>) outs(%8 : tensor<256x16x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 4, 16], [1, 1, 4]]>} {
          ^bb0(%in: f16, %out: f16):
            linalg.yield %in : f16
          } -> tensor<256x16x64xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : tensor<256x16x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x16x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_26 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_26_batch_matmul_256x64x64x16_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_26_batch_matmul_256x64x64x16_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 4.000000e+00 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 3251456, umax = 3251456, udiv = 3251456>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 45718784, umax = 45718784, udiv = 45718784>], 
              %4[<umin = 4824320, umax = 4824320, udiv = 4824320>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 47291648, umax = 47291648, udiv = 47291648>], 
              %5[<umin = 5348608, umax = 5348608, udiv = 5348608>, <umin = 26844416, umax = 26844416, udiv = 26844416>, <umin = 47815936, umax = 47815936, udiv = 47815936>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>> -> tensor<256x64x16xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>> -> tensor<256x16x64xf16>
          %12 = tensor.empty() : tensor<256x64x64xf32>
          %13 = linalg.fill ins(%cst_0 : f32) outs(%12 : tensor<256x64x64xf32>) -> tensor<256x64x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<256x64x16xf16>, tensor<256x16x64xf16>) outs(%13 : tensor<256x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 4, 64], [1, 2, 8], [0, 0, 0, 8]]>} {
          ^bb0(%in: f16, %in_1: f16, %out: f32):
            %16 = arith.extf %in : f16 to f32
            %17 = arith.extf %in_1 : f16 to f32
            %18 = arith.mulf %16, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<256x64x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%14 : tensor<256x64x64xf32>) outs(%12 : tensor<256x64x64xf32>) {
          ^bb0(%in: f32, %out: f32):
            %16 = arith.divf %in, %cst : f32
            linalg.yield %16 : f32
          } -> tensor<256x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %15, %9, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : tensor<256x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_27 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_27_reduction_16384x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_27_reduction_16384x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0xFF800000 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 5348608, umax = 5348608, udiv = 5348608>, <umin = 26844416, umax = 26844416, udiv = 26844416>, <umin = 47815936, umax = 47815936, udiv = 47815936>], 
              %3[<umin = 9542912, umax = 9542912, udiv = 9542912>, <umin = 31038720, umax = 31038720, udiv = 31038720>, <umin = 52010240, umax = 52010240, udiv = 52010240>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [16384, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf32>> -> tensor<16384x64xf32>
          %8 = tensor.empty() : tensor<16384xf32>
          %9 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%8 : tensor<16384xf32>) -> tensor<16384xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<16384x64xf32>) outs(%9 : tensor<16384xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %13 = arith.maximumf %out, %in : f32
            linalg.yield %13 : f32
          } -> tensor<16384xf32>
          %11 = tensor.empty() : tensor<16384x64xf32>
          %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7, %10 : tensor<16384x64xf32>, tensor<16384xf32>) outs(%11 : tensor<16384x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %13 = arith.subf %in, %in_0 : f32
            %14 = math.exp %13 : f32
            linalg.yield %14 : f32
          } -> tensor<16384x64xf32>
          iree_tensor_ext.dispatch.tensor.store %12, %6, offsets = [0, 0], sizes = [16384, 64], strides = [1, 1] : tensor<16384x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_28 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_28_reduction_16384x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_28_reduction_16384x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 9542912, umax = 9542912, udiv = 9542912>, <umin = 31038720, umax = 31038720, udiv = 31038720>, <umin = 52010240, umax = 52010240, udiv = 52010240>], 
              %3[<umin = 4824320, umax = 4824320, udiv = 4824320>, <umin = 9149696, umax = 9149696, udiv = 9149696>, <umin = 9280768, umax = 9280768, udiv = 9280768>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [16384, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf32>> -> tensor<16384x64xf32>
          %8 = tensor.empty() : tensor<16384xf32>
          %9 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%8 : tensor<16384xf32>) -> tensor<16384xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<16384x64xf32>) outs(%9 : tensor<16384xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %11 = arith.addf %out, %in : f32
            linalg.yield %11 : f32
          } -> tensor<16384xf32>
          iree_tensor_ext.dispatch.tensor.store %10, %6, offsets = [0], sizes = [16384], strides = [1] : tensor<16384xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_29 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_29_softmax_64x4x64x64xf32_generic ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_29_softmax_64x4x64x64xf32_generic() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %cst_0 = arith.constant 0xFFC00000 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 5348608, umax = 5348608, udiv = 5348608>, <umin = 26844416, umax = 26844416, udiv = 26844416>, <umin = 47815936, umax = 47815936, udiv = 47815936>], 
              %3[<umin = 13737216, umax = 13737216, udiv = 13737216>, <umin = 35233024, umax = 35233024, udiv = 35233024>, <umin = 56204544, umax = 56204544, udiv = 56204544>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4x64x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x64xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4x64x64xf32>> -> tensor<64x4x64x64xf32>
          %8 = tensor.empty() : tensor<64x4x64x64xf16>
          %9 = tensor.empty() : tensor<64x4x64xf32>
          %10 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} ins(%cst_0 : f32) outs(%9 : tensor<64x4x64xf32>) -> tensor<64x4x64xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%7 : tensor<64x4x64x64xf32>) outs(%10 : tensor<64x4x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %15 = arith.maxnumf %in, %out : f32
            linalg.yield %15 : f32
          } -> tensor<64x4x64xf32>
          %12 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} ins(%cst : f32) outs(%9 : tensor<64x4x64xf32>) -> tensor<64x4x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%7, %11 : tensor<64x4x64x64xf32>, tensor<64x4x64xf32>) outs(%12 : tensor<64x4x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %15 = arith.subf %in, %in_1 : f32
            %16 = math.exp %15 : f32
            %17 = arith.addf %16, %out : f32
            linalg.yield %17 : f32
          } -> tensor<64x4x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7, %11, %13 : tensor<64x4x64x64xf32>, tensor<64x4x64xf32>, tensor<64x4x64xf32>) outs(%8 : tensor<64x4x64x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f16):
            %15 = arith.subf %in, %in_1 : f32
            %16 = math.exp %15 : f32
            %17 = arith.divf %16, %in_2 : f32
            %18 = arith.truncf %17 : f32 to f16
            linalg.yield %18 : f16
          } -> tensor<64x4x64x64xf16>
          iree_tensor_ext.dispatch.tensor.store %14, %6, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 64], strides = [1, 1, 1, 1] : tensor<64x4x64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_30 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_30_batch_matmul_256x64x16x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_30_batch_matmul_256x64x16x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [2, 8, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 13737216, umax = 13737216, udiv = 13737216>, <umin = 35233024, umax = 35233024, udiv = 35233024>, <umin = 56204544, umax = 56204544, udiv = 56204544>], 
              %4[<umin = 4300032, umax = 4300032, udiv = 4300032>, <umin = 25795840, umax = 25795840, udiv = 25795840>, <umin = 46767360, umax = 46767360, udiv = 46767360>], 
              %5[<umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 47291648, umax = 47291648, udiv = 47291648>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>> -> tensor<256x64x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>> -> tensor<256x64x16xf16>
          %12 = tensor.empty() : tensor<256x64x16xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<256x64x16xf32>) -> tensor<256x64x16xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<256x64x64xf16>, tensor<256x64x16xf16>) outs(%13 : tensor<256x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 16, 16], [1, 2, 8], [0, 0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.extf %in_0 : f16 to f32
            %17 = arith.mulf %15, %16 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<256x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : tensor<256x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_31 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_31_elementwise_transpose_64x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_31_elementwise_transpose_64x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 47291648, umax = 47291648, udiv = 47291648>], 
              %3[<umin = 5938432, umax = 5938432, udiv = 5938432>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 48340224, umax = 48340224, udiv = 48340224>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x4x16xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4x64x16xf32>> -> tensor<64x4x64x16xf32>
          %8 = tensor.empty() : tensor<64x64x4x16xf16>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<64x4x64x16xf32>) outs(%8 : tensor<64x64x4x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<64x64x4x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [64, 64, 4, 16], strides = [1, 1, 1, 1] : tensor<64x64x4x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x4x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_32 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_32_matmul_4096x64x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_32_matmul_4096x64x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
          %4 = arith.index_castui %0 : i32 to index
          %5 = arith.index_castui %1 : i32 to index
          %6 = arith.index_castui %2 : i32 to index
          %7 = arith.index_castui %3 : i32 to index
          %8:4 = util.assume.int 
              %4[<umin = 5938432, umax = 5938432, udiv = 5938432>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 48340224, umax = 48340224, udiv = 48340224>], 
              %5[<umin = 30720, umax = 30720, udiv = 30720>, <umin = 96256, umax = 96256, udiv = 96256>, <umin = 161792, umax = 161792, udiv = 161792>], 
              %6[<umin = 1645824, umax = 1645824, udiv = 1645824>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 44670208, umax = 44670208, udiv = 44670208>], 
              %7[<umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 47291648, umax = 47291648, udiv = 47291648>]
            : index, index, index, index
          %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
          %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
          %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
          %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
          %15 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
          %16 = tensor.empty() : tensor<4096x64xf32>
          %17 = linalg.fill ins(%cst : f32) outs(%16 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
          %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%13, %14 : tensor<4096x64xf16>, tensor<64x64xf16>) outs(%17 : tensor<4096x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %20 = arith.extf %in : f16 to f32
            %21 = arith.extf %in_0 : f16 to f32
            %22 = arith.mulf %20, %21 : f32
            %23 = arith.addf %out, %22 : f32
            linalg.yield %23 : f32
          } -> tensor<4096x64xf32>
          %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15, %18 : tensor<4096x64xf32>, tensor<4096x64xf32>) outs(%16 : tensor<4096x64xf32>) {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %20 = arith.addf %in, %in_0 : f32
            linalg.yield %20 : f32
          } -> tensor<4096x64xf32>
          iree_tensor_ext.dispatch.tensor.store %19, %12, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_36 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_36_matmul_4096x128x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_36_matmul_4096x128x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 6495488, umax = 6495488, udiv = 6495488>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 48864512, umax = 48864512, udiv = 48864512>], 
              %4[<umin = 38912, umax = 38912, udiv = 38912>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 169984, umax = 169984, udiv = 169984>], 
              %5[<umin = 7019776, umax = 7019776, udiv = 7019776>, <umin = 28417280, umax = 28417280, udiv = 28417280>, <umin = 49388800, umax = 49388800, udiv = 49388800>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x128xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
          %12 = tensor.empty() : tensor<4096x128xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<4096x128xf32>) -> tensor<4096x128xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<4096x64xf16>, tensor<64x128xf16>) outs(%13 : tensor<4096x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.extf %in_0 : f16 to f32
            %17 = arith.mulf %15, %16 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<4096x128xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : tensor<4096x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x128xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_37 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_37_elementwise_524288_f32xf32xf32xf32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_37_elementwise_524288_f32xf32xf32xf32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 5.000000e-01 : f32
          %cst_0 = arith.constant 1.000000e+00 : f32
          %cst_1 = arith.constant 0.797884583 : f32
          %cst_2 = arith.constant 4.471500e-02 : f32
          %0 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
          %4 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
          %5 = arith.index_castui %0 : i32 to index
          %6 = arith.index_castui %1 : i32 to index
          %7 = arith.index_castui %2 : i32 to index
          %8 = arith.index_castui %3 : i32 to index
          %9 = arith.index_castui %4 : i32 to index
          %10:5 = util.assume.int 
              %5[<umin = 7019776, umax = 7019776, udiv = 7019776>, <umin = 28417280, umax = 28417280, udiv = 28417280>, <umin = 49388800, umax = 49388800, udiv = 49388800>], 
              %6[<umin = 15834368, umax = 15834368, udiv = 15834368>, <umin = 37330176, umax = 37330176, udiv = 37330176>, <umin = 58301696, umax = 58301696, udiv = 58301696>], 
              %7[<umin = 17931520, umax = 17931520, udiv = 17931520>, <umin = 39427328, umax = 39427328, udiv = 39427328>, <umin = 60398848, umax = 60398848, udiv = 60398848>], 
              %8[<umin = 20028672, umax = 20028672, udiv = 20028672>, <umin = 41524480, umax = 41524480, udiv = 41524480>, <umin = 62496000, umax = 62496000, udiv = 62496000>], 
              %9[<umin = 22125824, umax = 22125824, udiv = 22125824>, <umin = 43621632, umax = 43621632, udiv = 43621632>, <umin = 64593152, umax = 64593152, udiv = 64593152>]
            : index, index, index, index, index
          %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<524288xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf32>>
          %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%10#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf16>>
          %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [524288], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<524288xf32>> -> tensor<524288xf32>
          %17 = tensor.empty() : tensor<524288xf32>
          %18 = tensor.empty() : tensor<524288xf16>
          %19:4 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%16 : tensor<524288xf32>) outs(%17, %17, %17, %18 : tensor<524288xf32>, tensor<524288xf32>, tensor<524288xf32>, tensor<524288xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1]]>} {
          ^bb0(%in: f32, %out: f32, %out_3: f32, %out_4: f32, %out_5: f16):
            %20 = arith.mulf %in, %in : f32
            %21 = arith.mulf %20, %in : f32
            %22 = arith.mulf %21, %cst_2 : f32
            %23 = arith.addf %in, %22 : f32
            %24 = arith.mulf %23, %cst_1 : f32
            %25 = math.tanh %24 : f32
            %26 = arith.addf %25, %cst_0 : f32
            %27 = arith.mulf %26, %cst : f32
            %28 = arith.mulf %in, %27 : f32
            %29 = arith.truncf %28 : f32 to f16
            linalg.yield %20, %25, %27, %29 : f32, f32, f32, f16
          } -> (tensor<524288xf32>, tensor<524288xf32>, tensor<524288xf32>, tensor<524288xf16>)
          iree_tensor_ext.dispatch.tensor.store %19#0, %12, offsets = [0], sizes = [524288], strides = [1] : tensor<524288xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf32>>
          iree_tensor_ext.dispatch.tensor.store %19#1, %13, offsets = [0], sizes = [524288], strides = [1] : tensor<524288xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf32>>
          iree_tensor_ext.dispatch.tensor.store %19#2, %14, offsets = [0], sizes = [524288], strides = [1] : tensor<524288xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf32>>
          iree_tensor_ext.dispatch.tensor.store %19#3, %15, offsets = [0], sizes = [524288], strides = [1] : tensor<524288xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_38 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_38_matmul_4096x64x128_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_38_matmul_4096x64x128_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
          %4 = arith.index_castui %0 : i32 to index
          %5 = arith.index_castui %1 : i32 to index
          %6 = arith.index_castui %2 : i32 to index
          %7 = arith.index_castui %3 : i32 to index
          %8:4 = util.assume.int 
              %4[<umin = 22125824, umax = 22125824, udiv = 22125824>, <umin = 43621632, umax = 43621632, udiv = 43621632>, <umin = 64593152, umax = 64593152, udiv = 64593152>], 
              %5[<umin = 55296, umax = 55296, udiv = 55296>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 186368, umax = 186368, udiv = 186368>], 
              %6[<umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 47291648, umax = 47291648, udiv = 47291648>], 
              %7[<umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 65641728, umax = 65641728, udiv = 65641728>]
            : index, index, index, index
          %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf16>>
          %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
          %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf16>> -> tensor<4096x128xf16>
          %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
          %15 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
          %16 = tensor.empty() : tensor<4096x64xf32>
          %17 = linalg.fill ins(%cst : f32) outs(%16 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
          %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%13, %14 : tensor<4096x128xf16>, tensor<128x64xf16>) outs(%17 : tensor<4096x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %20 = arith.extf %in : f16 to f32
            %21 = arith.extf %in_0 : f16 to f32
            %22 = arith.mulf %20, %21 : f32
            %23 = arith.addf %out, %22 : f32
            linalg.yield %23 : f32
          } -> tensor<4096x64xf32>
          %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15, %18 : tensor<4096x64xf32>, tensor<4096x64xf32>) outs(%16 : tensor<4096x64xf32>) {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %20 = arith.addf %in, %in_0 : f32
            linalg.yield %20 : f32
          } -> tensor<4096x64xf32>
          iree_tensor_ext.dispatch.tensor.store %19, %12, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_85 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_85_matvec_like_64x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_85_matvec_like_64x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %cst_0 = arith.constant 6.400000e+01 : f32
          %c47291648 = arith.constant 47291648 : index
          %c9395456 = arith.constant 9395456 : index
          %c9411840 = arith.constant 9411840 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c47291648) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c9395456) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c9411840) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>> -> tensor<64x64x64xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
          %5 = tensor.empty() : tensor<64x64xf16>
          %6 = tensor.empty() : tensor<64x64xf32>
          %7 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst : f32) outs(%6 : tensor<64x64xf32>) -> tensor<64x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<64x64x64xf32>, tensor<64x64xf32>) outs(%7 : tensor<64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %10 = arith.mulf %in, %in_1 : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<64x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<64x64xf32>) outs(%5 : tensor<64x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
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
  }
  hal.executable private @main_dispatch_86 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_86_matmul_64x10x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_86_matmul_64x10x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c9411840 = arith.constant 9411840 : index
          %c202752 = arith.constant 202752 : index
          %c0 = arith.constant 0 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c9411840) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c202752) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>> -> tensor<64x10xf16>
          %5 = tensor.empty() : tensor<64x10xf32>
          %6 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst : f32) outs(%5 : tensor<64x10xf32>) -> tensor<64x10xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<64x64xf16>, tensor<64x10xf16>) outs(%6 : tensor<64x10xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %8 = arith.extf %in : f16 to f32
            %9 = arith.extf %in_0 : f16 to f32
            %10 = arith.mulf %8, %9 : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<64x10xf32>
          iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : tensor<64x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_87 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_87_reduction_64x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_87_reduction_64x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0xFF800000 : f32
          %c0 = arith.constant 0 : index
          %c2560 = arith.constant 2560 : index
          %c9420032 = arith.constant 9420032 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2560) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c9420032) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
          %4 = tensor.empty() : tensor<64x10xf32>
          %5 = tensor.empty() : tensor<64xf32>
          %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<64xf32>) -> tensor<64xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3 : tensor<64x10xf32>) outs(%6 : tensor<64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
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
  }
  hal.executable private @main_dispatch_88 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_88_reduction_64x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_88_reduction_64x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c9420032 = arith.constant 9420032 : index
          %c5120 = arith.constant 5120 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c9420032) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c5120) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
          %3 = tensor.empty() : tensor<64xf32>
          %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<64xf32>) -> tensor<64xf32>
          %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%2 : tensor<64x10xf32>) outs(%4 : tensor<64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
          ^bb0(%in: f32, %out: f32):
            %6 = arith.addf %out, %in : f32
            linalg.yield %6 : f32
          } -> tensor<64xf32>
          iree_tensor_ext.dispatch.tensor.store %5, %1, offsets = [0], sizes = [64], strides = [1] : tensor<64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_89 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_89_elementwise_64x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_89_elementwise_64x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [2, 8, 1]>} {
          %c2560 = arith.constant 2560 : index
          %c5120 = arith.constant 5120 : index
          %c0 = arith.constant 0 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2560) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c5120) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
          %5 = tensor.empty() : tensor<64x10xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %4 : tensor<64x10xf32>, tensor<64xf32>) outs(%5 : tensor<64x10xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 2], [1, 1]]>} {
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
  }
  hal.executable private @main_dispatch_90 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_90_elementwise_broadcast_64x10_i32xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_90_elementwise_broadcast_64x10_i32xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [2, 8, 1]>} {
          %c0 = arith.constant 0 : index
          %c9422592 = arith.constant 9422592 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xi32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c9422592) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xi32>> -> tensor<64xi32>
          %3 = tensor.empty() : tensor<64x10xf32>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<64xi32>) outs(%3 : tensor<64x10xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 2], [1, 1]]>} {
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
  }
  hal.executable private @main_dispatch_91 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_91_matvec_like_64x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_91_matvec_like_64x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c0 = arith.constant 0 : index
          %c9422592 = arith.constant 9422592 : index
          %c5376 = arith.constant 5376 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c9422592) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c5376) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
          %5 = tensor.empty() : tensor<64xf32>
          %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<64xf32>) -> tensor<64xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3, %4 : tensor<64x10xf32>, tensor<64x10xf32>) outs(%6 : tensor<64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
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
  }
  hal.executable private @main_dispatch_92 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_92_reduction_64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_92_reduction_64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c5376 = arith.constant 5376 : index
          %c5632 = arith.constant 5632 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c5376) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c5632) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
          %3 = tensor.empty() : tensor<f32>
          %4 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[], [64]]>} ins(%cst : f32) outs(%3 : tensor<f32>) -> tensor<f32>
          %5 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%2 : tensor<64xf32>) outs(%4 : tensor<f32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[], [64]]>} {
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
  }
  hal.executable private @main_dispatch_93 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_93_elementwise ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_93_elementwise() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseLowering workgroup_size = [1, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %c5632 = arith.constant 5632 : index
          %c0 = arith.constant 0 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c5632) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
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
  }
  hal.executable private @main_dispatch_94 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_94_elementwise_640_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_94_elementwise_640_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c0 = arith.constant 0 : index
          %c9422592 = arith.constant 9422592 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c9422592) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<640xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [640], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<640xf32>> -> tensor<640xf32>
          %5 = tensor.empty() : tensor<640xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%3, %4 : tensor<f32>, tensor<640xf32>) outs(%5 : tensor<640xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[64], [4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %7 = arith.mulf %in, %in_0 : f32
            linalg.yield %7 : f32
          } -> tensor<640xf32>
          iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0], sizes = [640], strides = [1] : tensor<640xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<640xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_95 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_95_reduction_64x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_95_reduction_64x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c0 = arith.constant 0 : index
          %c5120 = arith.constant 5120 : index
          %c9420032 = arith.constant 9420032 : index
          %c2560 = arith.constant 2560 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c5120) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c9420032) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2560) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
          %4 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
          %5 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [64], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64xf32>> -> tensor<64xf32>
          %6 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
          %7 = tensor.empty() : tensor<64x10xf32>
          %8 = tensor.empty() : tensor<64xf32>
          %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<64xf32>) -> tensor<64xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%4 : tensor<64x10xf32>) outs(%9 : tensor<64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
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
  }
  hal.executable private @main_dispatch_96 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_96_matmul_10x64x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_96_matmul_10x64x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c2560 = arith.constant 2560 : index
          %c9411840 = arith.constant 9411840 : index
          %c0 = arith.constant 0 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2560) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c9411840) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<10x64xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
          %5 = tensor.empty() : tensor<10x64xf16>
          %6 = tensor.empty() : tensor<10x64xf32>
          %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<10x64xf32>) -> tensor<10x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<64x10xf32>, tensor<64x64xf16>) outs(%7 : tensor<10x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[10, 32], [5, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %10 = arith.extf %in_0 : f16 to f32
            %11 = arith.mulf %in, %10 : f32
            %12 = arith.addf %out, %11 : f32
            linalg.yield %12 : f32
          } -> tensor<10x64xf32>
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
  }
  hal.executable private @main_dispatch_97 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_97_elementwise_transpose_10x64_f16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_97_elementwise_transpose_10x64_f16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c0 = arith.constant 0 : index
          %c51907840 = arith.constant 51907840 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x64xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c51907840) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [10, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x64xf16>> -> tensor<10x64xf16>
          %3 = tensor.empty() : tensor<64x10xf32>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<10x64xf16>) outs(%3 : tensor<64x10xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f16, %out: f32):
            %5 = arith.extf %in : f16 to f32
            linalg.yield %5 : f32
          } -> tensor<64x10xf32>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : tensor<64x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_98 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_98_matmul_64x64x10_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_98_matmul_64x64x10_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c2560 = arith.constant 2560 : index
          %c202752 = arith.constant 202752 : index
          %c51910400 = arith.constant 51910400 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2560) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c202752) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c51910400) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>> -> tensor<64x10xf16>
          %5 = tensor.empty() : tensor<64x64xf16>
          %6 = tensor.empty() : tensor<64x64xf32>
          %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<64x64xf32>) -> tensor<64x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<64x10xf32>, tensor<64x10xf16>) outs(%7 : tensor<64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 2]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %10 = arith.extf %in_0 : f16 to f32
            %11 = arith.mulf %in, %10 : f32
            %12 = arith.addf %out, %11 : f32
            linalg.yield %12 : f32
          } -> tensor<64x64xf32>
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
  }
  hal.executable private @main_dispatch_99 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_99_matvec_like_64x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_99_matvec_like_64x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant -5.000000e-01 : f32
          %cst_0 = arith.constant 2.000000e+00 : f32
          %cst_1 = arith.constant 6.400000e+01 : f32
          %cst_2 = arith.constant 0.000000e+00 : f32
          %c51910400 = arith.constant 51910400 : index
          %c47291648 = arith.constant 47291648 : index
          %c9395456 = arith.constant 9395456 : index
          %c9379072 = arith.constant 9379072 : index
          %c65641728 = arith.constant 65641728 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c51910400) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c47291648) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c9395456) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c9379072) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
          %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c65641728) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          %5 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
          %6 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>> -> tensor<64x64x64xf32>
          %7 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
          %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
          %9 = tensor.empty() : tensor<64x64x64xf32>
          %10 = tensor.empty() : tensor<64x64xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<64x64xf16>) outs(%10 : tensor<64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.divf %15, %cst_1 : f32
            linalg.yield %16 : f32
          } -> tensor<64x64xf32>
          %12 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst_2 : f32) outs(%10 : tensor<64x64xf32>) -> tensor<64x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%6, %11 : tensor<64x64x64xf32>, tensor<64x64xf32>) outs(%12 : tensor<64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_3: f32, %out: f32):
            %15 = arith.mulf %in, %in_3 : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<64x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%11, %7, %13, %8, %6 : tensor<64x64xf32>, tensor<64x64xf32>, tensor<64x64xf32>, tensor<64x64xf32>, tensor<64x64x64xf32>) outs(%9 : tensor<64x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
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
  }
  hal.executable private @main_dispatch_100 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_100_reduction_64x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_100_reduction_64x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %c65641728 = arith.constant 65641728 : index
          %c47291648 = arith.constant 47291648 : index
          %c66690304 = arith.constant 66690304 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c65641728) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c47291648) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c66690304) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>> -> tensor<64x64x64xf32>
          %4 = tensor.empty() : tensor<64x64x64xf32>
          %5 = tensor.empty() : tensor<64x64xf32>
          %6 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst_0 : f32) outs(%5 : tensor<64x64xf32>) -> tensor<64x64xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3 : tensor<64x64x64xf32>) outs(%6 : tensor<64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %9 = arith.negf %in : f32
            %10 = arith.addf %out, %9 : f32
            linalg.yield %10 : f32
          } -> tensor<64x64xf32>
          %8:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2, d0, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%3, %7 : tensor<64x64x64xf32>, tensor<64x64xf32>) outs(%4, %4 : tensor<64x64x64xf32>, tensor<64x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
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
  }
  hal.executable private @main_dispatch_101 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_101_matmul_64x128x4096_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_101_matmul_64x128x4096_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 66690304, umax = 66690304, udiv = 66690304>, <umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 25795840, umax = 25795840, udiv = 25795840>], 
              %4[<umin = 64593152, umax = 64593152, udiv = 64593152>, <umin = 43621632, umax = 43621632, udiv = 43621632>, <umin = 22125824, umax = 22125824, udiv = 22125824>], 
              %5[<umin = 51910400, umax = 51910400, udiv = 51910400>, <umin = 137216, umax = 137216, udiv = 137216>, <umin = 49288960, umax = 49288960, udiv = 49288960>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>> -> tensor<64x4096xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf16>> -> tensor<4096x128xf16>
          %12 = tensor.empty() : tensor<64x128xf16>
          %13 = tensor.empty() : tensor<64x128xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<64x128xf32>) -> tensor<64x128xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x4096xf32>, tensor<4096x128xf16>) outs(%14 : tensor<64x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<64x128xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<64x128xf32>) outs(%12 : tensor<64x128xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<64x128xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : tensor<64x128xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_102 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_102_elementwise_transpose_64x128_f16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_102_elementwise_transpose_64x128_f16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 51910400, umax = 51910400, udiv = 51910400>, <umin = 137216, umax = 137216, udiv = 137216>, <umin = 49288960, umax = 49288960, udiv = 49288960>], 
              %3[<umin = 66030848, umax = 66030848, udiv = 66030848>, <umin = 30772480, umax = 30772480, udiv = 30772480>, <umin = 9243904, umax = 9243904, udiv = 9243904>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
          %8 = tensor.empty() : tensor<128x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%7 : tensor<64x128xf16>) outs(%8 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f16, %out: f32):
            %10 = arith.extf %in : f16 to f32
            linalg.yield %10 : f32
          } -> tensor<128x64xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : tensor<128x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_103 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_103_matmul_4096x128x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_103_matmul_4096x128x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 4.471500e-02 : f32
          %cst_0 = arith.constant 3.000000e+00 : f32
          %cst_1 = arith.constant 0.797884583 : f32
          %cst_2 = arith.constant 5.000000e-01 : f32
          %cst_3 = arith.constant 1.000000e+00 : f32
          %cst_4 = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
          %4 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
          %5 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
          %6 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
          %7 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
          %8 = arith.index_castui %0 : i32 to index
          %9 = arith.index_castui %1 : i32 to index
          %10 = arith.index_castui %2 : i32 to index
          %11 = arith.index_castui %3 : i32 to index
          %12 = arith.index_castui %4 : i32 to index
          %13 = arith.index_castui %5 : i32 to index
          %14 = arith.index_castui %6 : i32 to index
          %15 = arith.index_castui %7 : i32 to index
          %16:8 = util.assume.int 
              %8[<umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 4889856, umax = 4889856, udiv = 4889856>], 
              %9[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 55296, umax = 55296, udiv = 55296>], 
              %10[<umin = 62496000, umax = 62496000, udiv = 62496000>, <umin = 41524480, umax = 41524480, udiv = 41524480>, <umin = 20028672, umax = 20028672, udiv = 20028672>], 
              %11[<umin = 49388800, umax = 49388800, udiv = 49388800>, <umin = 28417280, umax = 28417280, udiv = 28417280>, <umin = 7019776, umax = 7019776, udiv = 7019776>], 
              %12[<umin = 60398848, umax = 60398848, udiv = 60398848>, <umin = 39427328, umax = 39427328, udiv = 39427328>, <umin = 17931520, umax = 17931520, udiv = 17931520>], 
              %13[<umin = 58301696, umax = 58301696, udiv = 58301696>, <umin = 37330176, umax = 37330176, udiv = 37330176>, <umin = 15834368, umax = 15834368, udiv = 15834368>], 
              %14[<umin = 66066176, umax = 66066176, udiv = 66066176>, <umin = 43621632, umax = 43621632, udiv = 43621632>, <umin = 22125824, umax = 22125824, udiv = 22125824>], 
              %15[<umin = 68163328, umax = 68163328, udiv = 68163328>, <umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 24222976, umax = 24222976, udiv = 24222976>]
            : index, index, index, index, index, index, index, index
          %17 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
          %18 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
          %19 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
          %20 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
          %21 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#4) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
          %22 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#5) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
          %23 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%16#6) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x128xf32>>
          %24 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%16#7) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4096xf32>>
          %25 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
          %26 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
          %27 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
          %28 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
          %29 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
          %30 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
          %31 = tensor.empty() : tensor<128x4096xf32>
          %32 = tensor.empty() : tensor<4096x128xf32>
          %33 = linalg.fill ins(%cst_4 : f32) outs(%32 : tensor<4096x128xf32>) -> tensor<4096x128xf32>
          %34 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%25, %26 : tensor<4096x64xf32>, tensor<128x64xf16>) outs(%33 : tensor<4096x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_5: f16, %out: f32):
            %36 = arith.extf %in_5 : f16 to f32
            %37 = arith.mulf %in, %36 : f32
            %38 = arith.addf %out, %37 : f32
            linalg.yield %38 : f32
          } -> tensor<4096x128xf32>
          %35:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%34, %27, %28, %29, %30 : tensor<4096x128xf32>, tensor<4096x128xf32>, tensor<4096x128xf32>, tensor<4096x128xf32>, tensor<4096x128xf32>) outs(%32, %31 : tensor<4096x128xf32>, tensor<128x4096xf32>) {
          ^bb0(%in: f32, %in_5: f32, %in_6: f32, %in_7: f32, %in_8: f32, %out: f32, %out_9: f32):
            %36 = arith.truncf %in : f32 to f16
            %37 = arith.extf %36 : f16 to f32
            %38 = arith.subf %cst_3, %in_7 : f32
            %39 = arith.mulf %in_6, %37 : f32
            %40 = arith.mulf %39, %cst_2 : f32
            %41 = arith.mulf %40, %38 : f32
            %42 = arith.mulf %41, %in_7 : f32
            %43 = arith.addf %41, %42 : f32
            %44 = arith.mulf %43, %cst_1 : f32
            %45 = arith.mulf %in_8, %cst_0 : f32
            %46 = arith.mulf %44, %cst : f32
            %47 = arith.mulf %37, %in_5 : f32
            %48 = arith.mulf %46, %45 : f32
            %49 = arith.addf %47, %44 : f32
            %50 = arith.addf %49, %48 : f32
            linalg.yield %50, %50 : f32, f32
          } -> (tensor<4096x128xf32>, tensor<128x4096xf32>)
          iree_tensor_ext.dispatch.tensor.store %35#0, %23, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : tensor<4096x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x128xf32>>
          iree_tensor_ext.dispatch.tensor.store %35#1, %24, offsets = [0, 0], sizes = [128, 4096], strides = [1, 1] : tensor<128x4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4096xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_104 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_104_matmul_128x64x4096_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_104_matmul_128x64x4096_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 68163328, umax = 68163328, udiv = 68163328>, <umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 24222976, umax = 24222976, udiv = 24222976>], 
              %4[<umin = 48864512, umax = 48864512, udiv = 48864512>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 6495488, umax = 6495488, udiv = 6495488>], 
              %5[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 49288960, umax = 49288960, udiv = 49288960>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4096xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [128, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4096xf32>> -> tensor<128x4096xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
          %12 = tensor.empty() : tensor<128x64xf16>
          %13 = tensor.empty() : tensor<128x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<128x64xf32>) -> tensor<128x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<128x4096xf32>, tensor<4096x64xf16>) outs(%14 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<128x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<128x64xf32>) outs(%12 : tensor<128x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<128x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : tensor<128x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_105 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_105_elementwise_transpose_128x64_f16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_105_elementwise_transpose_128x64_f16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 49288960, umax = 49288960, udiv = 49288960>], 
              %3[<umin = 49745152, umax = 49745152, udiv = 49745152>, <umin = 48041216, umax = 48041216, udiv = 48041216>, <umin = 50756352, umax = 50756352, udiv = 50756352>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
          %8 = tensor.empty() : tensor<64x128xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%7 : tensor<128x64xf16>) outs(%8 : tensor<64x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f16, %out: f32):
            %10 = arith.extf %in : f16 to f32
            linalg.yield %10 : f32
          } -> tensor<64x128xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : tensor<64x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_106 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_106_matmul_4096x64x128_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_106_matmul_4096x64x128_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 66066176, umax = 66066176, udiv = 66066176>, <umin = 43621632, umax = 43621632, udiv = 43621632>, <umin = 22125824, umax = 22125824, udiv = 22125824>], 
              %4[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 38912, umax = 38912, udiv = 38912>], 
              %5[<umin = 48864512, umax = 48864512, udiv = 48864512>, <umin = 48240384, umax = 48240384, udiv = 48240384>, <umin = 6495488, umax = 6495488, udiv = 6495488>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [4096, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x128xf32>> -> tensor<4096x128xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
          %12 = tensor.empty() : tensor<4096x64xf16>
          %13 = tensor.empty() : tensor<4096x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<4096x128xf32>, tensor<64x128xf16>) outs(%14 : tensor<4096x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<4096x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<4096x64xf32>) outs(%12 : tensor<4096x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<4096x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_107 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_107_matvec_like_4096x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_107_matvec_like_4096x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %cst_0 = arith.constant 6.400000e+01 : f32
          %cst_1 = arith.constant 2.000000e+00 : f32
          %cst_2 = arith.constant -5.000000e-01 : f32
          %0 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
          %4 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
          %5 = arith.index_castui %0 : i32 to index
          %6 = arith.index_castui %1 : i32 to index
          %7 = arith.index_castui %2 : i32 to index
          %8 = arith.index_castui %3 : i32 to index
          %9 = arith.index_castui %4 : i32 to index
          %10:5 = util.assume.int 
              %5[<umin = 48864512, umax = 48864512, udiv = 48864512>, <umin = 30514432, umax = 30514432, udiv = 30514432>, <umin = 48240384, umax = 48240384, udiv = 48240384>, <umin = 24222976, umax = 24222976, udiv = 24222976>, <umin = 6495488, umax = 6495488, udiv = 6495488>, <umin = 2727168, umax = 2727168, udiv = 2727168>], 
              %6[<umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 1645824, umax = 1645824, udiv = 1645824>, <umin = 597248, umax = 597248, udiv = 597248>], 
              %7[<umin = 9362688, umax = 9362688, udiv = 9362688>, <umin = 9264384, umax = 9264384, udiv = 9264384>, <umin = 9231616, umax = 9231616, udiv = 9231616>, <umin = 9133312, umax = 9133312, udiv = 9133312>, <umin = 6479104, umax = 6479104, udiv = 6479104>, <umin = 2710784, umax = 2710784, udiv = 2710784>], 
              %8[<umin = 9346304, umax = 9346304, udiv = 9346304>, <umin = 9248000, umax = 9248000, udiv = 9248000>, <umin = 9215232, umax = 9215232, udiv = 9215232>, <umin = 9116928, umax = 9116928, udiv = 9116928>, <umin = 6462720, umax = 6462720, udiv = 6462720>, <umin = 2694400, umax = 2694400, udiv = 2694400>], 
              %9[<umin = 49813248, umax = 49813248, udiv = 49813248>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 7019776, umax = 7019776, udiv = 7019776>, <umin = 3675904, umax = 3675904, udiv = 3675904>]
            : index, index, index, index, index
          %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
          %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
          %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
          %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
          %18 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
          %19 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
          %20 = tensor.empty() : tensor<4096x64xf32>
          %21 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%16 : tensor<4096x64xf16>) outs(%20 : tensor<4096x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f16, %out: f32):
            %26 = arith.extf %in : f16 to f32
            linalg.yield %26 : f32
          } -> tensor<4096x64xf32>
          %22 = tensor.empty() : tensor<4096xf32>
          %23 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%22 : tensor<4096xf32>) -> tensor<4096xf32>
          %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%17, %21 : tensor<4096x64xf32>, tensor<4096x64xf32>) outs(%23 : tensor<4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_3: f32, %out: f32):
            %26 = arith.mulf %in, %in_3 : f32
            %27 = arith.addf %out, %26 : f32
            linalg.yield %27 : f32
          } -> tensor<4096xf32>
          %25 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%21, %18, %24, %19, %17 : tensor<4096x64xf32>, tensor<4096xf32>, tensor<4096xf32>, tensor<4096xf32>, tensor<4096x64xf32>) outs(%20 : tensor<4096x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_3: f32, %in_4: f32, %in_5: f32, %in_6: f32, %out: f32):
            %26 = arith.divf %in_3, %in_5 : f32
            %27 = arith.mulf %26, %cst_2 : f32
            %28 = arith.mulf %in_4, %27 : f32
            %29 = arith.mulf %in_6, %cst_1 : f32
            %30 = arith.divf %28, %cst_0 : f32
            %31 = arith.addf %30, %cst : f32
            %32 = arith.mulf %31, %29 : f32
            %33 = arith.mulf %in, %in_3 : f32
            %34 = arith.addf %33, %32 : f32
            linalg.yield %34 : f32
          } -> tensor<4096x64xf32>
          iree_tensor_ext.dispatch.tensor.store %25, %15, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_108 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_108_reduction_64x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_108_reduction_64x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %cst_0 = arith.constant 6.400000e+01 : f32
          %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
          %4 = arith.index_castui %0 : i32 to index
          %5 = arith.index_castui %1 : i32 to index
          %6 = arith.index_castui %2 : i32 to index
          %7 = arith.index_castui %3 : i32 to index
          %8:4 = util.assume.int 
              %4[<umin = 49813248, umax = 49813248, udiv = 49813248>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 7019776, umax = 7019776, udiv = 7019776>], 
              %5[<umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 4889856, umax = 4889856, udiv = 4889856>], 
              %6[<umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 4889856, umax = 4889856, udiv = 4889856>, <umin = 1645824, umax = 1645824, udiv = 1645824>], 
              %7[<umin = 58301696, umax = 58301696, udiv = 58301696>, <umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 25795840, umax = 25795840, udiv = 25795840>, <umin = 8068352, umax = 8068352, udiv = 8068352>]
            : index, index, index, index
          %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
          %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
          %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>> -> tensor<64x64x64xf32>
          %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>> -> tensor<64x64x64xf32>
          %15 = tensor.empty() : tensor<64x64x64xf32>
          %16 = tensor.empty() : tensor<64x64xf32>
          %17 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst : f32) outs(%16 : tensor<64x64xf32>) -> tensor<64x64xf32>
          %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%13 : tensor<64x64x64xf32>) outs(%17 : tensor<64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %20 = arith.negf %in : f32
            %21 = arith.addf %out, %20 : f32
            linalg.yield %21 : f32
          } -> tensor<64x64xf32>
          %19:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d2, d0, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%14, %13, %18 : tensor<64x64x64xf32>, tensor<64x64x64xf32>, tensor<64x64xf32>) outs(%15, %15 : tensor<64x64x64xf32>, tensor<64x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32, %out_3: f32):
            %20 = arith.divf %in_2, %cst_0 : f32
            %21 = arith.addf %20, %cst : f32
            %22 = arith.addf %in, %in_1 : f32
            %23 = arith.addf %22, %21 : f32
            linalg.yield %23, %23 : f32, f32
          } -> (tensor<64x64x64xf32>, tensor<64x64x64xf32>)
          iree_tensor_ext.dispatch.tensor.store %19#0, %11, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          iree_tensor_ext.dispatch.tensor.store %19#1, %12, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_109 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_109_matmul_64x64x4096_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_109_matmul_64x64x4096_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 58301696, umax = 58301696, udiv = 58301696>, <umin = 27892992, umax = 27892992, udiv = 27892992>, <umin = 8068352, umax = 8068352, udiv = 8068352>], 
              %4[<umin = 48340224, umax = 48340224, udiv = 48340224>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 5938432, umax = 5938432, udiv = 5938432>], 
              %5[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 49288960, umax = 49288960, udiv = 49288960>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>> -> tensor<64x4096xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
          %12 = tensor.empty() : tensor<64x64xf16>
          %13 = tensor.empty() : tensor<64x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<64x64xf32>) -> tensor<64x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x4096xf32>, tensor<4096x64xf16>) outs(%14 : tensor<64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<64x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<64x64xf32>) outs(%12 : tensor<64x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<64x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : tensor<64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_110 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_110_elementwise_transpose_64x64_f16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_110_elementwise_transpose_64x64_f16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 49288960, umax = 49288960, udiv = 49288960>], 
              %3[<umin = 49204480, umax = 49204480, udiv = 49204480>, <umin = 48449280, umax = 48449280, udiv = 48449280>, <umin = 4967680, umax = 4967680, udiv = 4967680>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
          %8 = tensor.empty() : tensor<64x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%7 : tensor<64x64xf16>) outs(%8 : tensor<64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f16, %out: f32):
            %10 = arith.extf %in : f16 to f32
            linalg.yield %10 : f32
          } -> tensor<64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : tensor<64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_111 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_111_matmul_4096x64x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_111_matmul_4096x64x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 44670208, umax = 44670208, udiv = 44670208>, <umin = 23174400, umax = 23174400, udiv = 23174400>, <umin = 1645824, umax = 1645824, udiv = 1645824>], 
              %4[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 96256, umax = 96256, udiv = 96256>, <umin = 30720, umax = 30720, udiv = 30720>], 
              %5[<umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 5314304, umax = 5314304, udiv = 5314304>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
          %12 = tensor.empty() : tensor<4096x64xf16>
          %13 = tensor.empty() : tensor<4096x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<4096x64xf32>, tensor<64x64xf16>) outs(%14 : tensor<4096x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<4096x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<4096x64xf32>) outs(%12 : tensor<4096x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<4096x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_112 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_112_transpose_64x64x4x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_112_transpose_64x64x4x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 5314304, umax = 5314304, udiv = 5314304>], 
              %3[<umin = 47815936, umax = 47815936, udiv = 47815936>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 5838592, umax = 5838592, udiv = 5838592>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x4x16xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [64, 64, 4, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x4x16xf16>> -> tensor<64x64x4x16xf16>
          %8 = tensor.empty() : tensor<64x4x64x16xf32>
          %9 = tensor.empty() : tensor<64x64x4x16xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<64x64x4x16xf16>) outs(%9 : tensor<64x64x4x16xf32>) {
          ^bb0(%in: f16, %out: f32):
            %12 = arith.extf %in : f16 to f32
            linalg.yield %12 : f32
          } -> tensor<64x64x4x16xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%10 : tensor<64x64x4x16xf32>) outs(%8 : tensor<64x4x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<64x4x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %11, %6, offsets = [0, 0, 0, 0], sizes = [64, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<64x4x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_113 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_113_transpose_64x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_113_transpose_64x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 5314304, umax = 5314304, udiv = 5314304>], 
              %3[<umin = 49813248, umax = 49813248, udiv = 49813248>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 6887168, umax = 6887168, udiv = 6887168>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf16>> -> tensor<64x64x64xf16>
          %8 = tensor.empty() : tensor<64x64x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%7 : tensor<64x64x64xf16>) outs(%8 : tensor<64x64x64xf32>) {
          ^bb0(%in: f16, %out: f32):
            %11 = arith.extf %in : f16 to f32
            linalg.yield %11 : f32
          } -> tensor<64x64x64xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%9 : tensor<64x64x64xf32>) outs(%8 : tensor<64x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 64], [1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<64x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %10, %6, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_114 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_114_batch_matmul_256x16x64x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_114_batch_matmul_256x16x64x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 49813248, umax = 49813248, udiv = 49813248>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 6887168, umax = 6887168, udiv = 6887168>], 
              %4[<umin = 56204544, umax = 56204544, udiv = 56204544>, <umin = 35233024, umax = 35233024, udiv = 35233024>, <umin = 13737216, umax = 13737216, udiv = 13737216>], 
              %5[<umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 5314304, umax = 5314304, udiv = 5314304>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x16x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf32>> -> tensor<256x16x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>> -> tensor<256x64x64xf16>
          %12 = tensor.empty() : tensor<256x16x64xf16>
          %13 = tensor.empty() : tensor<256x16x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<256x16x64xf32>) -> tensor<256x16x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<256x16x64xf32>, tensor<256x64x64xf16>) outs(%14 : tensor<256x16x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 8, 32], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<256x16x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%15 : tensor<256x16x64xf32>) outs(%12 : tensor<256x16x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<256x16x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : tensor<256x16x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x16x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_116 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_116_batch_matmul_256x64x64x16_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_116_batch_matmul_256x64x64x16_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 47815936, umax = 47815936, udiv = 47815936>, <umin = 26320128, umax = 26320128, udiv = 26320128>, <umin = 5838592, umax = 5838592, udiv = 5838592>], 
              %4[<umin = 50861824, umax = 50861824, udiv = 50861824>, <umin = 50761984, umax = 50761984, udiv = 50761984>, <umin = 7935744, umax = 7935744, udiv = 7935744>], 
              %5[<umin = 56204544, umax = 56204544, udiv = 56204544>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 51910400, umax = 51910400, udiv = 51910400>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf32>> -> tensor<256x64x16xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>> -> tensor<256x16x64xf16>
          %12 = tensor.empty() : tensor<256x64x64xf16>
          %13 = tensor.empty() : tensor<256x64x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<256x64x64xf32>) -> tensor<256x64x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<256x64x16xf32>, tensor<256x16x64xf16>) outs(%14 : tensor<256x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 8, 32], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<256x64x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%15 : tensor<256x64x64xf32>) outs(%12 : tensor<256x64x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<256x64x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : tensor<256x64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_117 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_117_elementwise_transpose_256x16x64_f16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_117_elementwise_transpose_256x16x64_f16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 47291648, umax = 47291648, udiv = 47291648>, <umin = 50237696, umax = 50237696, udiv = 50237696>, <umin = 5314304, umax = 5314304, udiv = 5314304>], 
              %3[<umin = 60398848, umax = 60398848, udiv = 60398848>, <umin = 37330176, umax = 37330176, udiv = 37330176>, <umin = 56104704, umax = 56104704, udiv = 56104704>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [256, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x16x64xf16>> -> tensor<256x16x64xf16>
          %8 = tensor.empty() : tensor<256x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%7 : tensor<256x16x64xf16>) outs(%8 : tensor<256x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 64], [1, 1, 4]]>} {
          ^bb0(%in: f16, %out: f32):
            %10 = arith.extf %in : f16 to f32
            linalg.yield %10 : f32
          } -> tensor<256x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : tensor<256x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_118 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_118_elementwise_16384x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_118_elementwise_16384x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 1.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 56204544, umax = 56204544, udiv = 56204544>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 51910400, umax = 51910400, udiv = 51910400>], 
              %4[<umin = 9280768, umax = 9280768, udiv = 9280768>, <umin = 9149696, umax = 9149696, udiv = 9149696>, <umin = 4824320, umax = 4824320, udiv = 4824320>], 
              %5[<umin = 61447424, umax = 61447424, udiv = 61447424>, <umin = 38378752, umax = 38378752, udiv = 38378752>, <umin = 57153280, umax = 57153280, udiv = 57153280>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [16384, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x64xf16>> -> tensor<16384x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [16384], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384xf32>> -> tensor<16384xf32>
          %12 = tensor.empty() : tensor<16384x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10 : tensor<16384x64xf16>) outs(%12 : tensor<16384x64xf32>) {
          ^bb0(%in: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            linalg.yield %15 : f32
          } -> tensor<16384x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%13, %11 : tensor<16384x64xf32>, tensor<16384xf32>) outs(%12 : tensor<16384x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %15 = arith.mulf %in_0, %in_0 : f32
            %16 = arith.divf %cst, %15 : f32
            %17 = arith.mulf %in, %16 : f32
            linalg.yield %17 : f32
          } -> tensor<16384x64xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [16384, 64], strides = [1, 1] : tensor<16384x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_119 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_119_matvec_like_256x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_119_matvec_like_256x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 4.000000e+00 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
          %4 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
          %5 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
          %6 = arith.index_castui %0 : i32 to index
          %7 = arith.index_castui %1 : i32 to index
          %8 = arith.index_castui %2 : i32 to index
          %9 = arith.index_castui %3 : i32 to index
          %10 = arith.index_castui %4 : i32 to index
          %11 = arith.index_castui %5 : i32 to index
          %12:6 = util.assume.int 
              %6[<umin = 56204544, umax = 56204544, udiv = 56204544>, <umin = 27368704, umax = 27368704, udiv = 27368704>, <umin = 51910400, umax = 51910400, udiv = 51910400>], 
              %7[<umin = 61447424, umax = 61447424, udiv = 61447424>, <umin = 38378752, umax = 38378752, udiv = 38378752>, <umin = 57153280, umax = 57153280, udiv = 57153280>], 
              %8[<umin = 52010240, umax = 52010240, udiv = 52010240>, <umin = 31038720, umax = 31038720, udiv = 31038720>, <umin = 9542912, umax = 9542912, udiv = 9542912>], 
              %9[<umin = 9280768, umax = 9280768, udiv = 9280768>, <umin = 9149696, umax = 9149696, udiv = 9149696>, <umin = 4824320, umax = 4824320, udiv = 4824320>], 
              %10[<umin = 66066176, umax = 66066176, udiv = 66066176>, <umin = 42573056, umax = 42573056, udiv = 42573056>, <umin = 61347584, umax = 61347584, udiv = 61347584>], 
              %11[<umin = 70260480, umax = 70260480, udiv = 70260480>, <umin = 51910400, umax = 51910400, udiv = 51910400>, <umin = 13737216, umax = 13737216, udiv = 13737216>]
            : index, index, index, index, index, index
          %13 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>>
          %14 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>>
          %16 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64xf32>>
          %17 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%12#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
          %18 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%12#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
          %19 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf16>> -> tensor<256x64x64xf16>
          %20 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>> -> tensor<256x64x64xf32>
          %21 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>> -> tensor<256x64x64xf32>
          %22 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [0, 0], sizes = [256, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64xf32>> -> tensor<256x64xf32>
          %23 = tensor.empty() : tensor<256x64x64xf32>
          %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%19 : tensor<256x64x64xf16>) outs(%23 : tensor<256x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f16, %out: f32):
            %29 = arith.extf %in : f16 to f32
            linalg.yield %29 : f32
          } -> tensor<256x64x64xf32>
          %25 = tensor.empty() : tensor<256x64xf32>
          %26 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst_0 : f32) outs(%25 : tensor<256x64xf32>) -> tensor<256x64xf32>
          %27 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%20, %21 : tensor<256x64x64xf32>, tensor<256x64x64xf32>) outs(%26 : tensor<256x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %29 = arith.mulf %in, %in_1 : f32
            %30 = arith.addf %out, %29 : f32
            linalg.yield %30 : f32
          } -> tensor<256x64xf32>
          %28:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%24, %22, %27, %21 : tensor<256x64x64xf32>, tensor<256x64xf32>, tensor<256x64xf32>, tensor<256x64x64xf32>) outs(%23, %23 : tensor<256x64x64xf32>, tensor<256x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %in_3: f32, %out: f32, %out_4: f32):
            %29 = arith.negf %in_2 : f32
            %30 = arith.addf %29, %cst_0 : f32
            %31 = arith.divf %in, %in_1 : f32
            %32 = arith.addf %31, %30 : f32
            %33 = arith.mulf %32, %in_3 : f32
            %34 = arith.divf %33, %cst : f32
            linalg.yield %34, %34 : f32, f32
          } -> (tensor<256x64x64xf32>, tensor<256x64x64xf32>)
          iree_tensor_ext.dispatch.tensor.store %28#0, %17, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : tensor<256x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
          iree_tensor_ext.dispatch.tensor.store %28#1, %18, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : tensor<256x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_120 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 70260480, umax = 70260480, udiv = 70260480>, <umin = 66066176, umax = 66066176, udiv = 66066176>, <umin = 51910400, umax = 51910400, udiv = 51910400>, <umin = 42573056, umax = 42573056, udiv = 42573056>, <umin = 13737216, umax = 13737216, udiv = 13737216>, <umin = 61347584, umax = 61347584, udiv = 61347584>], 
              %4[<umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 46243072, umax = 46243072, udiv = 46243072>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 25271552, umax = 25271552, udiv = 25271552>, <umin = 3251456, umax = 3251456, udiv = 3251456>, <umin = 3775744, umax = 3775744, udiv = 3775744>], 
              %5[<umin = 49813248, umax = 49813248, udiv = 49813248>, <umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 46767360, umax = 46767360, udiv = 46767360>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 4300032, umax = 4300032, udiv = 4300032>, <umin = 3251456, umax = 3251456, udiv = 3251456>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [256, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x64xf32>> -> tensor<256x64x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x64x16xf16>> -> tensor<256x64x16xf16>
          %12 = tensor.empty() : tensor<256x64x16xf16>
          %13 = tensor.empty() : tensor<256x64x16xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<256x64x16xf32>) -> tensor<256x64x16xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<256x64x64xf32>, tensor<256x64x16xf16>) outs(%14 : tensor<256x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 16, 16], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<256x64x16xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%15 : tensor<256x64x16xf32>) outs(%12 : tensor<256x64x16xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<256x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0, 0], sizes = [256, 64, 16], strides = [1, 1, 1] : tensor<256x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_121 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_121_elementwise_262144_f16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_121_elementwise_262144_f16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 49813248, umax = 49813248, udiv = 49813248>, <umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 46767360, umax = 46767360, udiv = 46767360>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 4300032, umax = 4300032, udiv = 4300032>, <umin = 3251456, umax = 3251456, udiv = 3251456>], 
              %3[<umin = 62496000, umax = 62496000, udiv = 62496000>, <umin = 51910400, umax = 51910400, udiv = 51910400>, <umin = 39427328, umax = 39427328, udiv = 39427328>, <umin = 30938880, umax = 30938880, udiv = 30938880>, <umin = 6362880, umax = 6362880, udiv = 6362880>, <umin = 57153280, umax = 57153280, udiv = 57153280>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [262144], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf16>> -> tensor<262144xf16>
          %8 = tensor.empty() : tensor<262144xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%7 : tensor<262144xf16>) outs(%8 : tensor<262144xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[64], [4]]>} {
          ^bb0(%in: f16, %out: f32):
            %10 = arith.extf %in : f16 to f32
            linalg.yield %10 : f32
          } -> tensor<262144xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0], sizes = [262144], strides = [1] : tensor<262144xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_124 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_124_elementwise_transpose_3x64x4x64x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_124_elementwise_transpose_3x64x4x64x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
          %4 = hal.interface.constant.load layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
          %5 = arith.index_castui %0 : i32 to index
          %6 = arith.index_castui %1 : i32 to index
          %7 = arith.index_castui %2 : i32 to index
          %8 = arith.index_castui %3 : i32 to index
          %9 = arith.index_castui %4 : i32 to index
          %10:5 = util.assume.int 
              %5[<umin = 58301696, umax = 58301696, udiv = 58301696>, <umin = 35233024, umax = 35233024, udiv = 35233024>, <umin = 54007552, umax = 54007552, udiv = 54007552>], 
              %6[<umin = 61447424, umax = 61447424, udiv = 61447424>, <umin = 38378752, umax = 38378752, udiv = 38378752>, <umin = 5314304, umax = 5314304, udiv = 5314304>], 
              %7[<umin = 51910400, umax = 51910400, udiv = 51910400>, <umin = 30938880, umax = 30938880, udiv = 30938880>, <umin = 57153280, umax = 57153280, udiv = 57153280>], 
              %8[<umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 60299008, umax = 60299008, udiv = 60299008>], 
              %9[<umin = 55056128, umax = 55056128, udiv = 55056128>, <umin = 41524480, umax = 41524480, udiv = 41524480>, <umin = 30938880, umax = 30938880, udiv = 30938880>]
            : index, index, index, index, index
          %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
          %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x3x4x16xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x4x16x64x64xf32>>
          %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0, 0, 0, 0], sizes = [3, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<3x64x4x64x16xf32>
          %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0, 0, 0, 0], sizes = [3, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<3x64x4x64x16xf32>
          %18 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0, 0, 0, 0], sizes = [3, 64, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x64x4x64x16xf32>> -> tensor<3x64x4x64x16xf32>
          %19 = tensor.empty() : tensor<3x4x16x64x64xf32>
          %20 = tensor.empty() : tensor<64x64x3x4x16xf32>
          %21:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d1, d3, d0, d2, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%16, %17, %18 : tensor<3x64x4x64x16xf32>, tensor<3x64x4x64x16xf32>, tensor<3x64x4x64x16xf32>) outs(%20, %19 : tensor<64x64x3x4x16xf32>, tensor<3x4x16x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[0, 0, 1, 1, 16], [0, 0, 1, 1, 1]]>} {
          ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32, %out_2: f32):
            %22 = arith.addf %in, %in_0 : f32
            %23 = arith.addf %22, %in_1 : f32
            linalg.yield %23, %23 : f32, f32
          } -> (tensor<64x64x3x4x16xf32>, tensor<3x4x16x64x64xf32>)
          iree_tensor_ext.dispatch.tensor.store %21#0, %14, offsets = [0, 0, 0, 0, 0], sizes = [64, 64, 3, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<64x64x3x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x3x4x16xf32>>
          iree_tensor_ext.dispatch.tensor.store %21#1, %15, offsets = [0, 0, 0, 0, 0], sizes = [3, 4, 16, 64, 64], strides = [1, 1, 1, 1, 1] : tensor<3x4x16x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x4x16x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_125 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_125_matmul_192x64x4096_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_125_matmul_192x64x4096_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 55056128, umax = 55056128, udiv = 55056128>, <umin = 41524480, umax = 41524480, udiv = 41524480>, <umin = 30938880, umax = 30938880, udiv = 30938880>], 
              %4[<umin = 30514432, umax = 30514432, udiv = 30514432>, <umin = 24222976, umax = 24222976, udiv = 24222976>, <umin = 2727168, umax = 2727168, udiv = 2727168>], 
              %5[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 49288960, umax = 49288960, udiv = 49288960>, <umin = 49288960, umax = 49288960, udiv = 49288960>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x4096xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [192, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x4096xf32>> -> tensor<192x4096xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
          %12 = tensor.empty() : tensor<192x64xf16>
          %13 = tensor.empty() : tensor<192x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<192x64xf32>) -> tensor<192x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<192x4096xf32>, tensor<4096x64xf16>) outs(%14 : tensor<192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[12, 32], [6, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<192x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<192x64xf32>) outs(%12 : tensor<192x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<192x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [192, 64], strides = [1, 1] : tensor<192x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_126 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_126_elementwise_transpose_192x64_f16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_126_elementwise_transpose_192x64_f16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 49288960, umax = 49288960, udiv = 49288960>, <umin = 49288960, umax = 49288960, udiv = 49288960>], 
              %3[<umin = 50104064, umax = 50104064, udiv = 50104064>, <umin = 50397440, umax = 50397440, udiv = 50397440>, <umin = 3280128, umax = 3280128, udiv = 3280128>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x64xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x192xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x64xf16>> -> tensor<192x64xf16>
          %8 = tensor.empty() : tensor<64x192xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%7 : tensor<192x64xf16>) outs(%8 : tensor<64x192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f16, %out: f32):
            %10 = arith.extf %in : f16 to f32
            linalg.yield %10 : f32
          } -> tensor<64x192xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : tensor<64x192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_127 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_127_matmul_4096x64x192_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_127_matmul_4096x64x192_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 45718784, umax = 45718784, udiv = 45718784>, <umin = 24747264, umax = 24747264, udiv = 24747264>, <umin = 60299008, umax = 60299008, udiv = 60299008>], 
              %4[<umin = 137216, umax = 137216, udiv = 137216>, <umin = 71680, umax = 71680, udiv = 71680>, <umin = 6144, umax = 6144, udiv = 6144>], 
              %5[<umin = 30514432, umax = 30514432, udiv = 30514432>, <umin = 24222976, umax = 24222976, udiv = 24222976>, <umin = 2727168, umax = 2727168, udiv = 2727168>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x192xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [4096, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x192xf32>> -> tensor<4096x192xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>> -> tensor<64x192xf16>
          %12 = tensor.empty() : tensor<4096x64xf16>
          %13 = tensor.empty() : tensor<4096x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<4096x64xf32>) -> tensor<4096x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<4096x192xf32>, tensor<64x192xf16>) outs(%14 : tensor<4096x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<4096x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<4096x64xf32>) outs(%12 : tensor<4096x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<4096x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_187 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_187_reduction_4096x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_187_reduction_4096x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %c3675904 = arith.constant 3675904 : index
          %c1645824 = arith.constant 1645824 : index
          %c597248 = arith.constant 597248 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c3675904) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1645824) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c597248) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
          %5 = tensor.empty() : tensor<4096xf32>
          %6 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_0 : f32) outs(%5 : tensor<4096xf32>) -> tensor<4096xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3 : tensor<4096x64xf32>) outs(%6 : tensor<4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %10 = arith.negf %in : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<4096xf32>
          %8 = tensor.empty() : tensor<4096x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4, %3, %7 : tensor<4096x64xf32>, tensor<4096x64xf32>, tensor<4096xf32>) outs(%8 : tensor<4096x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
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
  }
  hal.executable private @main_dispatch_188 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_188_reduction_4096x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_188_reduction_4096x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c597248 = arith.constant 597248 : index
          %c2706688 = arith.constant 2706688 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c597248) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2706688) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>> -> tensor<64x4096xf32>
          %3 = tensor.empty() : tensor<4096xf32>
          %4 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%3 : tensor<4096xf32>) -> tensor<4096xf32>
          %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%2 : tensor<64x4096xf32>) outs(%4 : tensor<4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %7 = arith.addf %out, %in : f32
            linalg.yield %7 : f32
          } -> tensor<4096xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%5 : tensor<4096xf32>) outs(%3 : tensor<4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %7 = arith.addf %in, %cst : f32
            linalg.yield %7 : f32
          } -> tensor<4096xf32>
          iree_tensor_ext.dispatch.tensor.store %6, %1, offsets = [0], sizes = [4096], strides = [1] : tensor<4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_189 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_189_transpose_4096x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_189_transpose_4096x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c597248 = arith.constant 597248 : index
          %c1645824 = arith.constant 1645824 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c597248) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c1645824) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4096xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
          %3 = tensor.empty() : tensor<64x4096xf32>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<4096x64xf32>) outs(%3 : tensor<64x4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<64x4096xf32>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : tensor<64x4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x4096xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_190 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_190_matmul_64x48x4096_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_190_matmul_64x48x4096_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c1645824 = arith.constant 1645824 : index
          %c204032 = arith.constant 204032 : index
          %c49288960 = arith.constant 49288960 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1645824) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c204032) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x48xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c49288960) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x48xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x4096xf32>> -> tensor<64x4096xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [4096, 48], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x48xf16>> -> tensor<4096x48xf16>
          %5 = tensor.empty() : tensor<64x48xf16>
          %6 = tensor.empty() : tensor<64x48xf32>
          %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<64x48xf32>) -> tensor<64x48xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<64x4096xf32>, tensor<4096x48xf16>) outs(%7 : tensor<64x48xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16, 16], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %10 = arith.extf %in_0 : f16 to f32
            %11 = arith.mulf %in, %10 : f32
            %12 = arith.addf %out, %11 : f32
            linalg.yield %12 : f32
          } -> tensor<64x48xf32>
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
  }
  hal.executable private @main_dispatch_191 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_191_elementwise_transpose_64x48_f16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_191_elementwise_transpose_64x48_f16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %c49288960 = arith.constant 49288960 : index
          %c597248 = arith.constant 597248 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c49288960) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x48xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c597248) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<48x64xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 48], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x48xf16>> -> tensor<64x48xf16>
          %3 = tensor.empty() : tensor<48x64xf32>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<64x48xf16>) outs(%3 : tensor<48x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 16], [1, 4]]>} {
          ^bb0(%in: f16, %out: f32):
            %5 = arith.extf %in : f16 to f32
            linalg.yield %5 : f32
          } -> tensor<48x64xf32>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [48, 64], strides = [1, 1] : tensor<48x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<48x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_192 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_192_elementwise_106112_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_192_elementwise_106112_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [16, 1, 1]>} {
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
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c51485952) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c65641728) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c49388800) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %5 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c48864512) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %6 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c49813248) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %7 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c30514432) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %8 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c47815936) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %9 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c48240384) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %10 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c50237696) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %11 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c9116928) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %12 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c50662144) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %13 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c4889856) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %14 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c3251456) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %15 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c2694400) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %16 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c597248) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %17 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%c64) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<106112xf32>>
          %18 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%c424512) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<106112xf32>>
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
          %37:2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35 : tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>, tensor<106112xf32>) outs(%36, %36 : tensor<106112xf32>, tensor<106112xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1]]>} {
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
  }
  util.func public @main(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view, %arg2: !hal.buffer_view, %arg3: !hal.buffer_view) -> (!hal.buffer_view, !hal.buffer_view, !hal.buffer_view) attributes {iree.abi.stub, iree.reflection = {iree.abi.declaration = "sync func @main(%input0: tensor<106112xf32>, %input1: tensor<106112xf32>, %input2: tensor<64x32x32x3xi8> {iree.abi.encoding = tensor<64x32x32x3xui8>}, %input3: tensor<64xi32>) -> (%output0: tensor<106112xf32>, %output1: tensor<106112xf32>, %output2: tensor<f32>)"}} {
    %c0 = arith.constant 0 : index
    %c74454784 = arith.constant 74454784 : index
    %c57153280 = arith.constant 57153280 : index
    %c54007552 = arith.constant 54007552 : index
    %c5314304 = arith.constant 5314304 : index
    %c50662144 = arith.constant 50662144 : index
    %c30938880 = arith.constant 30938880 : index
    %c38378752 = arith.constant 38378752 : index
    %c48240384 = arith.constant 48240384 : index
    %c50237696 = arith.constant 50237696 : index
    %c61447424 = arith.constant 61447424 : index
    %c49813248 = arith.constant 49813248 : index
    %c51910400 = arith.constant 51910400 : index
    %c51485952 = arith.constant 51485952 : index
    %c65641728 = arith.constant 65641728 : index
    %c58301696 = arith.constant 58301696 : index
    %c49388800 = arith.constant 49388800 : index
    %c47815936 = arith.constant 47815936 : index
    %c48864512 = arith.constant 48864512 : index
    %c30514432 = arith.constant 30514432 : index
    %c35233024 = arith.constant 35233024 : index
    %c9116928 = arith.constant 9116928 : index
    %c4889856 = arith.constant 4889856 : index
    %c3251456 = arith.constant 3251456 : index
    %c2694400 = arith.constant 2694400 : index
    %c597248 = arith.constant 597248 : index
    %c848960 = arith.constant 848960 : index
    %c424512 = arith.constant 424512 : index
    %c106112 = arith.constant 106112 : index
    %c64 = arith.constant 64 : index
    %c32 = arith.constant 32 : index
    %c3 = arith.constant 3 : index
    %c0_i8 = arith.constant 0 : i8
    %c424448 = arith.constant 424448 : index
    %c196608 = arith.constant 196608 : index
    %c256 = arith.constant 256 : index
    %c3145728 = arith.constant 3145728 : index
    %c4 = arith.constant 4 : index
    %c28672_i32 = arith.constant 28672 : i32
    %c6144_i32 = arith.constant 6144 : i32
    %c77824_i32 = arith.constant 77824 : i32
    %c30720_i32 = arith.constant 30720 : i32
    %c94208_i32 = arith.constant 94208 : i32
    %c38912_i32 = arith.constant 38912 : i32
    %c126976_i32 = arith.constant 126976 : i32
    %c55296_i32 = arith.constant 55296 : i32
    %c159744_i32 = arith.constant 159744 : i32
    %c71680_i32 = arith.constant 71680 : i32
    %c208896_i32 = arith.constant 208896 : i32
    %c96256_i32 = arith.constant 96256 : i32
    %c225280_i32 = arith.constant 225280 : i32
    %c104448_i32 = arith.constant 104448 : i32
    %c258048_i32 = arith.constant 258048 : i32
    %c120832_i32 = arith.constant 120832 : i32
    %c290816_i32 = arith.constant 290816 : i32
    %c137216_i32 = arith.constant 137216 : i32
    %c339968_i32 = arith.constant 339968 : i32
    %c161792_i32 = arith.constant 161792 : i32
    %c356352_i32 = arith.constant 356352 : i32
    %c169984_i32 = arith.constant 169984 : i32
    %c389120_i32 = arith.constant 389120 : i32
    %c186368_i32 = arith.constant 186368 : i32
    %c597248_i32 = arith.constant 597248 : i32
    %c1645824_i32 = arith.constant 1645824 : i32
    %c2694400_i32 = arith.constant 2694400 : i32
    %c2710784_i32 = arith.constant 2710784 : i32
    %c2727168_i32 = arith.constant 2727168 : i32
    %c3251456_i32 = arith.constant 3251456 : i32
    %c6397184_i32 = arith.constant 6397184 : i32
    %c3775744_i32 = arith.constant 3775744 : i32
    %c4300032_i32 = arith.constant 4300032 : i32
    %c4824320_i32 = arith.constant 4824320 : i32
    %c5348608_i32 = arith.constant 5348608 : i32
    %c9542912_i32 = arith.constant 9542912 : i32
    %c13737216_i32 = arith.constant 13737216 : i32
    %c4889856_i32 = arith.constant 4889856 : i32
    %c5938432_i32 = arith.constant 5938432 : i32
    %c6462720_i32 = arith.constant 6462720 : i32
    %c6479104_i32 = arith.constant 6479104 : i32
    %c6495488_i32 = arith.constant 6495488 : i32
    %c7019776_i32 = arith.constant 7019776 : i32
    %c15834368_i32 = arith.constant 15834368 : i32
    %c17931520_i32 = arith.constant 17931520 : i32
    %c20028672_i32 = arith.constant 20028672 : i32
    %c22125824_i32 = arith.constant 22125824 : i32
    %c23174400_i32 = arith.constant 23174400 : i32
    %c9116928_i32 = arith.constant 9116928 : i32
    %c9133312_i32 = arith.constant 9133312 : i32
    %c24222976_i32 = arith.constant 24222976 : i32
    %c24747264_i32 = arith.constant 24747264 : i32
    %c27892992_i32 = arith.constant 27892992 : i32
    %c25271552_i32 = arith.constant 25271552 : i32
    %c25795840_i32 = arith.constant 25795840 : i32
    %c26320128_i32 = arith.constant 26320128 : i32
    %c26844416_i32 = arith.constant 26844416 : i32
    %c31038720_i32 = arith.constant 31038720 : i32
    %c9149696_i32 = arith.constant 9149696 : i32
    %c35233024_i32 = arith.constant 35233024 : i32
    %c27368704_i32 = arith.constant 27368704 : i32
    %c9215232_i32 = arith.constant 9215232 : i32
    %c9231616_i32 = arith.constant 9231616 : i32
    %c28417280_i32 = arith.constant 28417280 : i32
    %c37330176_i32 = arith.constant 37330176 : i32
    %c39427328_i32 = arith.constant 39427328 : i32
    %c41524480_i32 = arith.constant 41524480 : i32
    %c43621632_i32 = arith.constant 43621632 : i32
    %c44670208_i32 = arith.constant 44670208 : i32
    %c9248000_i32 = arith.constant 9248000 : i32
    %c9264384_i32 = arith.constant 9264384 : i32
    %c30514432_i32 = arith.constant 30514432 : i32
    %c45718784_i32 = arith.constant 45718784 : i32
    %c48864512_i32 = arith.constant 48864512 : i32
    %c46243072_i32 = arith.constant 46243072 : i32
    %c46767360_i32 = arith.constant 46767360 : i32
    %c47291648_i32 = arith.constant 47291648 : i32
    %c47815936_i32 = arith.constant 47815936 : i32
    %c52010240_i32 = arith.constant 52010240 : i32
    %c9280768_i32 = arith.constant 9280768 : i32
    %c56204544_i32 = arith.constant 56204544 : i32
    %c48340224_i32 = arith.constant 48340224 : i32
    %c9346304_i32 = arith.constant 9346304 : i32
    %c9362688_i32 = arith.constant 9362688 : i32
    %c49388800_i32 = arith.constant 49388800 : i32
    %c58301696_i32 = arith.constant 58301696 : i32
    %c60398848_i32 = arith.constant 60398848 : i32
    %c62496000_i32 = arith.constant 62496000 : i32
    %c64593152_i32 = arith.constant 64593152 : i32
    %c65641728_i32 = arith.constant 65641728 : i32
    %c9379072_i32 = arith.constant 9379072 : i32
    %c9395456_i32 = arith.constant 9395456 : i32
    %c51910400_i32 = arith.constant 51910400 : i32
    %c66690304_i32 = arith.constant 66690304 : i32
    %c66030848_i32 = arith.constant 66030848 : i32
    %c66066176_i32 = arith.constant 66066176 : i32
    %c68163328_i32 = arith.constant 68163328 : i32
    %c49745152_i32 = arith.constant 49745152 : i32
    %c49813248_i32 = arith.constant 49813248 : i32
    %c49204480_i32 = arith.constant 49204480 : i32
    %c50861824_i32 = arith.constant 50861824 : i32
    %c61447424_i32 = arith.constant 61447424 : i32
    %c70260480_i32 = arith.constant 70260480 : i32
    %c55056128_i32 = arith.constant 55056128 : i32
    %c50104064_i32 = arith.constant 50104064 : i32
    %c50237696_i32 = arith.constant 50237696 : i32
    %c30772480_i32 = arith.constant 30772480 : i32
    %c48041216_i32 = arith.constant 48041216 : i32
    %c48240384_i32 = arith.constant 48240384 : i32
    %c48449280_i32 = arith.constant 48449280 : i32
    %c50761984_i32 = arith.constant 50761984 : i32
    %c38378752_i32 = arith.constant 38378752 : i32
    %c42573056_i32 = arith.constant 42573056 : i32
    %c30938880_i32 = arith.constant 30938880 : i32
    %c49288960_i32 = arith.constant 49288960 : i32
    %c50397440_i32 = arith.constant 50397440 : i32
    %c9243904_i32 = arith.constant 9243904 : i32
    %c50756352_i32 = arith.constant 50756352 : i32
    %c8068352_i32 = arith.constant 8068352 : i32
    %c4967680_i32 = arith.constant 4967680 : i32
    %c5314304_i32 = arith.constant 5314304 : i32
    %c5838592_i32 = arith.constant 5838592 : i32
    %c6887168_i32 = arith.constant 6887168 : i32
    %c7935744_i32 = arith.constant 7935744 : i32
    %c56104704_i32 = arith.constant 56104704 : i32
    %c57153280_i32 = arith.constant 57153280 : i32
    %c61347584_i32 = arith.constant 61347584 : i32
    %c6362880_i32 = arith.constant 6362880 : i32
    %c54007552_i32 = arith.constant 54007552 : i32
    %c60299008_i32 = arith.constant 60299008 : i32
    %c3280128_i32 = arith.constant 3280128 : i32
    %c3675904_i32 = arith.constant 3675904 : i32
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
        stream.cmd.dispatch @main_dispatch_0::@vulkan_spirv_fb::@main_dispatch_0_elementwise_3072_f32xf16 {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_1::@vulkan_spirv_fb::@main_dispatch_1_elementwise_12288_f32xf16(%c28672_i32, %c6144_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_2::@vulkan_spirv_fb::@main_dispatch_2_elementwise_4096_f32xf16(%c77824_i32, %c30720_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c94208_i32, %c38912_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c126976_i32, %c55296_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_1::@vulkan_spirv_fb::@main_dispatch_1_elementwise_12288_f32xf16(%c159744_i32, %c71680_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_2::@vulkan_spirv_fb::@main_dispatch_2_elementwise_4096_f32xf16(%c208896_i32, %c96256_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c225280_i32, %c104448_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c258048_i32, %c120832_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_1::@vulkan_spirv_fb::@main_dispatch_1_elementwise_12288_f32xf16(%c290816_i32, %c137216_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_2::@vulkan_spirv_fb::@main_dispatch_2_elementwise_4096_f32xf16(%c339968_i32, %c161792_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c356352_i32, %c169984_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c389120_i32, %c186368_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_13::@vulkan_spirv_fb::@main_dispatch_13_elementwise_640_f32xf16 {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_14::@vulkan_spirv_fb::@main_dispatch_14_elementwise_transpose_512x4x8x12_i8xf16 {
          ro %arg5[%c0 for %c196608] : !stream.resource<external>{%c196608},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_15::@vulkan_spirv_fb::@main_dispatch_15_matmul_4096x64x48_f16xf16xf32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_16::@vulkan_spirv_fb::@main_dispatch_16_elementwise_64x4096_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_4096x64_f32(%c1645824_i32, %c597248_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_4096x64_f32(%c597248_i32, %c2694400_i32, %c2710784_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c597248_i32, %c2710784_i32, %c2727168_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_matmul_4096x192x64_f16xf16xf32(%c2727168_i32, %c6144_i32, %c3251456_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_transpose_64x64x3x4x16_f32(%c3251456_i32, %c6397184_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@vulkan_spirv_fb::@main_dispatch_22_elementwise_64x4x64x16_f32xf16(%c6397184_i32, %c3251456_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_23::@vulkan_spirv_fb::@main_dispatch_23_elementwise_64x4x64x16_f32xf16(%c6397184_i32, %c3775744_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@vulkan_spirv_fb::@main_dispatch_24_elementwise_64x4x64x16_f32xf16(%c6397184_i32, %c4300032_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_256x64x16_f16(%c3775744_i32, %c4824320_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@vulkan_spirv_fb::@main_dispatch_26_batch_matmul_256x64x64x16_f16xf16xf32(%c3251456_i32, %c4824320_i32, %c5348608_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_27::@vulkan_spirv_fb::@main_dispatch_27_reduction_16384x64_f32(%c5348608_i32, %c9542912_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@vulkan_spirv_fb::@main_dispatch_28_reduction_16384x64_f32(%c9542912_i32, %c4824320_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_29::@vulkan_spirv_fb::@main_dispatch_29_softmax_64x4x64x64xf32_generic(%c5348608_i32, %c13737216_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@vulkan_spirv_fb::@main_dispatch_30_batch_matmul_256x64x16x64_f16xf16xf32(%c13737216_i32, %c4300032_i32, %c4889856_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_31::@vulkan_spirv_fb::@main_dispatch_31_elementwise_transpose_64x4x64x16_f32xf16(%c4889856_i32, %c5938432_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_32::@vulkan_spirv_fb::@main_dispatch_32_matmul_4096x64x64_f16xf16xf32(%c5938432_i32, %c30720_i32, %c1645824_i32, %c4889856_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_4096x64_f32(%c4889856_i32, %c1645824_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_4096x64_f32(%c1645824_i32, %c6462720_i32, %c6479104_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c1645824_i32, %c6479104_i32, %c6495488_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_36::@vulkan_spirv_fb::@main_dispatch_36_matmul_4096x128x64_f16xf16xf32(%c6495488_i32, %c38912_i32, %c7019776_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_37::@vulkan_spirv_fb::@main_dispatch_37_elementwise_524288_f32xf32xf32xf32xf16(%c7019776_i32, %c15834368_i32, %c17931520_i32, %c20028672_i32, %c22125824_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_38::@vulkan_spirv_fb::@main_dispatch_38_matmul_4096x64x128_f16xf16xf32(%c22125824_i32, %c55296_i32, %c4889856_i32, %c23174400_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_4096x64_f32(%c23174400_i32, %c4889856_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_4096x64_f32(%c4889856_i32, %c9116928_i32, %c9133312_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c4889856_i32, %c9133312_i32, %c24222976_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_matmul_4096x192x64_f16xf16xf32(%c24222976_i32, %c71680_i32, %c24747264_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_transpose_64x64x3x4x16_f32(%c24747264_i32, %c27892992_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@vulkan_spirv_fb::@main_dispatch_22_elementwise_64x4x64x16_f32xf16(%c27892992_i32, %c24747264_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_23::@vulkan_spirv_fb::@main_dispatch_23_elementwise_64x4x64x16_f32xf16(%c27892992_i32, %c25271552_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@vulkan_spirv_fb::@main_dispatch_24_elementwise_64x4x64x16_f32xf16(%c27892992_i32, %c25795840_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_256x64x16_f16(%c25271552_i32, %c26320128_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@vulkan_spirv_fb::@main_dispatch_26_batch_matmul_256x64x64x16_f16xf16xf32(%c24747264_i32, %c26320128_i32, %c26844416_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_27::@vulkan_spirv_fb::@main_dispatch_27_reduction_16384x64_f32(%c26844416_i32, %c31038720_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@vulkan_spirv_fb::@main_dispatch_28_reduction_16384x64_f32(%c31038720_i32, %c9149696_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_29::@vulkan_spirv_fb::@main_dispatch_29_softmax_64x4x64x64xf32_generic(%c26844416_i32, %c35233024_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@vulkan_spirv_fb::@main_dispatch_30_batch_matmul_256x64x16x64_f16xf16xf32(%c35233024_i32, %c25795840_i32, %c26320128_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_31::@vulkan_spirv_fb::@main_dispatch_31_elementwise_transpose_64x4x64x16_f32xf16(%c26320128_i32, %c27368704_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_32::@vulkan_spirv_fb::@main_dispatch_32_matmul_4096x64x64_f16xf16xf32(%c27368704_i32, %c96256_i32, %c23174400_i32, %c26320128_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_4096x64_f32(%c26320128_i32, %c23174400_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_4096x64_f32(%c23174400_i32, %c9215232_i32, %c9231616_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c23174400_i32, %c9231616_i32, %c27892992_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_36::@vulkan_spirv_fb::@main_dispatch_36_matmul_4096x128x64_f16xf16xf32(%c27892992_i32, %c104448_i32, %c28417280_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_37::@vulkan_spirv_fb::@main_dispatch_37_elementwise_524288_f32xf32xf32xf32xf16(%c28417280_i32, %c37330176_i32, %c39427328_i32, %c41524480_i32, %c43621632_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_38::@vulkan_spirv_fb::@main_dispatch_38_matmul_4096x64x128_f16xf16xf32(%c43621632_i32, %c120832_i32, %c26320128_i32, %c44670208_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_4096x64_f32(%c44670208_i32, %c26320128_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_4096x64_f32(%c26320128_i32, %c9248000_i32, %c9264384_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c26320128_i32, %c9264384_i32, %c30514432_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_matmul_4096x192x64_f16xf16xf32(%c30514432_i32, %c137216_i32, %c45718784_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_transpose_64x64x3x4x16_f32(%c45718784_i32, %c48864512_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@vulkan_spirv_fb::@main_dispatch_22_elementwise_64x4x64x16_f32xf16(%c48864512_i32, %c45718784_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_23::@vulkan_spirv_fb::@main_dispatch_23_elementwise_64x4x64x16_f32xf16(%c48864512_i32, %c46243072_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@vulkan_spirv_fb::@main_dispatch_24_elementwise_64x4x64x16_f32xf16(%c48864512_i32, %c46767360_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_256x64x16_f16(%c46243072_i32, %c47291648_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@vulkan_spirv_fb::@main_dispatch_26_batch_matmul_256x64x64x16_f16xf16xf32(%c45718784_i32, %c47291648_i32, %c47815936_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_27::@vulkan_spirv_fb::@main_dispatch_27_reduction_16384x64_f32(%c47815936_i32, %c52010240_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@vulkan_spirv_fb::@main_dispatch_28_reduction_16384x64_f32(%c52010240_i32, %c9280768_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_29::@vulkan_spirv_fb::@main_dispatch_29_softmax_64x4x64x64xf32_generic(%c47815936_i32, %c56204544_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@vulkan_spirv_fb::@main_dispatch_30_batch_matmul_256x64x16x64_f16xf16xf32(%c56204544_i32, %c46767360_i32, %c47291648_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_31::@vulkan_spirv_fb::@main_dispatch_31_elementwise_transpose_64x4x64x16_f32xf16(%c47291648_i32, %c48340224_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_32::@vulkan_spirv_fb::@main_dispatch_32_matmul_4096x64x64_f16xf16xf32(%c48340224_i32, %c161792_i32, %c44670208_i32, %c47291648_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_4096x64_f32(%c47291648_i32, %c44670208_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_4096x64_f32(%c44670208_i32, %c9346304_i32, %c9362688_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_4096x64_f32xf32xf16(%c44670208_i32, %c9362688_i32, %c48864512_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_36::@vulkan_spirv_fb::@main_dispatch_36_matmul_4096x128x64_f16xf16xf32(%c48864512_i32, %c169984_i32, %c49388800_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_37::@vulkan_spirv_fb::@main_dispatch_37_elementwise_524288_f32xf32xf32xf32xf16(%c49388800_i32, %c58301696_i32, %c60398848_i32, %c62496000_i32, %c64593152_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_38::@vulkan_spirv_fb::@main_dispatch_38_matmul_4096x64x128_f16xf16xf32(%c64593152_i32, %c186368_i32, %c47291648_i32, %c65641728_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_4096x64_f32(%c65641728_i32, %c47291648_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_4096x64_f32(%c47291648_i32, %c9379072_i32, %c9395456_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_85::@vulkan_spirv_fb::@main_dispatch_85_matvec_like_64x64x64_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_86::@vulkan_spirv_fb::@main_dispatch_86_matmul_64x10x64_f16xf16xf32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_87::@vulkan_spirv_fb::@main_dispatch_87_reduction_64x10_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_88::@vulkan_spirv_fb::@main_dispatch_88_reduction_64x10_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_89::@vulkan_spirv_fb::@main_dispatch_89_elementwise_64x10_f32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_90::@vulkan_spirv_fb::@main_dispatch_90_elementwise_broadcast_64x10_i32xf32 {
          ro %arg6[%c0 for %c256] : !stream.resource<external>{%c256},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_91::@vulkan_spirv_fb::@main_dispatch_91_matvec_like_64x10_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_92::@vulkan_spirv_fb::@main_dispatch_92_reduction_64_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_93::@vulkan_spirv_fb::@main_dispatch_93_elementwise {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960}
        }
        stream.cmd.dispatch @main_dispatch_94::@vulkan_spirv_fb::@main_dispatch_94_elementwise_640_f32 {
          ro %arg7[%c0 for %c4] : !stream.resource<constant>{%c4},
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_95::@vulkan_spirv_fb::@main_dispatch_95_reduction_64x10_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_96::@vulkan_spirv_fb::@main_dispatch_96_matmul_10x64x64_f32xf16xf32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c51485952 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_97::@vulkan_spirv_fb::@main_dispatch_97_elementwise_transpose_10x64_f16xf32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_98::@vulkan_spirv_fb::@main_dispatch_98_matmul_64x64x10_f32xf16xf32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_99::@vulkan_spirv_fb::@main_dispatch_99_matvec_like_64x64x64_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_100::@vulkan_spirv_fb::@main_dispatch_100_reduction_64x64x64_f32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@vulkan_spirv_fb::@main_dispatch_101_matmul_64x128x4096_f32xf16xf32(%c66690304_i32, %c64593152_i32, %c51910400_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c65641728 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@vulkan_spirv_fb::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c51910400_i32, %c66030848_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_103::@vulkan_spirv_fb::@main_dispatch_103_matmul_4096x128x64_f32xf16xf32(%c47291648_i32, %c186368_i32, %c62496000_i32, %c49388800_i32, %c60398848_i32, %c58301696_i32, %c66066176_i32, %c68163328_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@vulkan_spirv_fb::@main_dispatch_104_matmul_128x64x4096_f32xf16xf32(%c68163328_i32, %c48864512_i32, %c186368_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c49388800 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@vulkan_spirv_fb::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c186368_i32, %c49745152_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_106::@vulkan_spirv_fb::@main_dispatch_106_matmul_4096x64x128_f32xf16xf32(%c66066176_i32, %c169984_i32, %c48864512_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_4096x64_f32(%c48864512_i32, %c44670208_i32, %c9362688_i32, %c9346304_i32, %c49813248_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_64x64x64_f32(%c49813248_i32, %c47291648_i32, %c44670208_i32, %c58301696_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@vulkan_spirv_fb::@main_dispatch_109_matmul_64x64x4096_f32xf16xf32(%c58301696_i32, %c48340224_i32, %c169984_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c48864512 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@vulkan_spirv_fb::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c169984_i32, %c49204480_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_111::@vulkan_spirv_fb::@main_dispatch_111_matmul_4096x64x64_f32xf16xf32(%c44670208_i32, %c161792_i32, %c47291648_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@vulkan_spirv_fb::@main_dispatch_112_transpose_64x64x4x16_f32(%c47291648_i32, %c47815936_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_113::@vulkan_spirv_fb::@main_dispatch_113_transpose_64x64x64_f32(%c47291648_i32, %c49813248_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@vulkan_spirv_fb::@main_dispatch_114_batch_matmul_256x16x64x64_f32xf16xf32(%c49813248_i32, %c56204544_i32, %c47291648_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_256x64x16_f16(%c46767360_i32, %c50861824_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@vulkan_spirv_fb::@main_dispatch_116_batch_matmul_256x64x64x16_f32xf16xf32(%c47815936_i32, %c50861824_i32, %c56204544_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c58301696 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@vulkan_spirv_fb::@main_dispatch_117_elementwise_transpose_256x16x64_f16xf32(%c47291648_i32, %c60398848_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_118::@vulkan_spirv_fb::@main_dispatch_118_elementwise_16384x64_f32(%c56204544_i32, %c9280768_i32, %c61447424_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@vulkan_spirv_fb::@main_dispatch_119_matvec_like_256x64x64_f32(%c56204544_i32, %c61447424_i32, %c52010240_i32, %c9280768_i32, %c66066176_i32, %c70260480_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32(%c70260480_i32, %c45718784_i32, %c49813248_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c61447424 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_262144_f16xf32(%c49813248_i32, %c62496000_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32(%c66066176_i32, %c46243072_i32, %c45718784_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c51910400 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_262144_f16xf32(%c45718784_i32, %c51910400_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_124::@vulkan_spirv_fb::@main_dispatch_124_elementwise_transpose_3x64x4x64x16_f32(%c58301696_i32, %c61447424_i32, %c51910400_i32, %c45718784_i32, %c55056128_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@vulkan_spirv_fb::@main_dispatch_125_matmul_192x64x4096_f32xf16xf32(%c55056128_i32, %c30514432_i32, %c161792_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c49813248 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@vulkan_spirv_fb::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c161792_i32, %c50104064_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_127::@vulkan_spirv_fb::@main_dispatch_127_matmul_4096x64x192_f32xf16xf32(%c45718784_i32, %c137216_i32, %c30514432_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_4096x64_f32(%c30514432_i32, %c26320128_i32, %c9264384_i32, %c9248000_i32, %c50237696_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_64x64x64_f32(%c50237696_i32, %c44670208_i32, %c26320128_i32, %c45718784_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@vulkan_spirv_fb::@main_dispatch_101_matmul_64x128x4096_f32xf16xf32(%c45718784_i32, %c43621632_i32, %c137216_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c30514432 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@vulkan_spirv_fb::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c137216_i32, %c30772480_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_103::@vulkan_spirv_fb::@main_dispatch_103_matmul_4096x128x64_f32xf16xf32(%c26320128_i32, %c120832_i32, %c41524480_i32, %c28417280_i32, %c39427328_i32, %c37330176_i32, %c43621632_i32, %c45718784_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@vulkan_spirv_fb::@main_dispatch_104_matmul_128x64x4096_f32xf16xf32(%c45718784_i32, %c27892992_i32, %c120832_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c47815936 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@vulkan_spirv_fb::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c120832_i32, %c48041216_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_106::@vulkan_spirv_fb::@main_dispatch_106_matmul_4096x64x128_f32xf16xf32(%c43621632_i32, %c104448_i32, %c48240384_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_4096x64_f32(%c48240384_i32, %c23174400_i32, %c9231616_i32, %c9215232_i32, %c50237696_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_64x64x64_f32(%c50237696_i32, %c26320128_i32, %c23174400_i32, %c27892992_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@vulkan_spirv_fb::@main_dispatch_109_matmul_64x64x4096_f32xf16xf32(%c27892992_i32, %c27368704_i32, %c104448_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c48240384 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@vulkan_spirv_fb::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c104448_i32, %c48449280_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_111::@vulkan_spirv_fb::@main_dispatch_111_matmul_4096x64x64_f32xf16xf32(%c23174400_i32, %c96256_i32, %c50237696_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@vulkan_spirv_fb::@main_dispatch_112_transpose_64x64x4x16_f32(%c50237696_i32, %c26320128_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_113::@vulkan_spirv_fb::@main_dispatch_113_transpose_64x64x64_f32(%c50237696_i32, %c27368704_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@vulkan_spirv_fb::@main_dispatch_114_batch_matmul_256x16x64x64_f32xf16xf32(%c27368704_i32, %c35233024_i32, %c50237696_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_256x64x16_f16(%c25795840_i32, %c50761984_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@vulkan_spirv_fb::@main_dispatch_116_batch_matmul_256x64x64x16_f32xf16xf32(%c26320128_i32, %c50761984_i32, %c27368704_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c35233024 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@vulkan_spirv_fb::@main_dispatch_117_elementwise_transpose_256x16x64_f16xf32(%c50237696_i32, %c37330176_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_118::@vulkan_spirv_fb::@main_dispatch_118_elementwise_16384x64_f32(%c27368704_i32, %c9149696_i32, %c38378752_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@vulkan_spirv_fb::@main_dispatch_119_matvec_like_256x64x64_f32(%c27368704_i32, %c38378752_i32, %c31038720_i32, %c9149696_i32, %c42573056_i32, %c51910400_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32(%c51910400_i32, %c24747264_i32, %c46767360_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c38378752 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_262144_f16xf32(%c46767360_i32, %c39427328_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32(%c42573056_i32, %c25271552_i32, %c24747264_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c30938880 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_262144_f16xf32(%c24747264_i32, %c30938880_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_124::@vulkan_spirv_fb::@main_dispatch_124_elementwise_transpose_3x64x4x64x16_f32(%c35233024_i32, %c38378752_i32, %c30938880_i32, %c24747264_i32, %c41524480_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@vulkan_spirv_fb::@main_dispatch_125_matmul_192x64x4096_f32xf16xf32(%c41524480_i32, %c24222976_i32, %c49288960_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c50237696 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@vulkan_spirv_fb::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c49288960_i32, %c50397440_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_127::@vulkan_spirv_fb::@main_dispatch_127_matmul_4096x64x192_f32xf16xf32(%c24747264_i32, %c71680_i32, %c24222976_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_4096x64_f32(%c24222976_i32, %c4889856_i32, %c9133312_i32, %c9116928_i32, %c24747264_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_64x64x64_f32(%c24747264_i32, %c23174400_i32, %c4889856_i32, %c25795840_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@vulkan_spirv_fb::@main_dispatch_101_matmul_64x128x4096_f32xf16xf32(%c25795840_i32, %c22125824_i32, %c49288960_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c9116928 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@vulkan_spirv_fb::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c49288960_i32, %c9243904_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_103::@vulkan_spirv_fb::@main_dispatch_103_matmul_4096x128x64_f32xf16xf32(%c4889856_i32, %c55296_i32, %c20028672_i32, %c7019776_i32, %c17931520_i32, %c15834368_i32, %c22125824_i32, %c24222976_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@vulkan_spirv_fb::@main_dispatch_104_matmul_128x64x4096_f32xf16xf32(%c24222976_i32, %c6495488_i32, %c49288960_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c50662144 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@vulkan_spirv_fb::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c49288960_i32, %c50756352_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_106::@vulkan_spirv_fb::@main_dispatch_106_matmul_4096x64x128_f32xf16xf32(%c22125824_i32, %c38912_i32, %c6495488_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_4096x64_f32(%c6495488_i32, %c1645824_i32, %c6479104_i32, %c6462720_i32, %c7019776_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_64x64x64_f32(%c7019776_i32, %c4889856_i32, %c1645824_i32, %c8068352_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@vulkan_spirv_fb::@main_dispatch_109_matmul_64x64x4096_f32xf16xf32(%c8068352_i32, %c5938432_i32, %c49288960_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c4889856 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@vulkan_spirv_fb::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c49288960_i32, %c4967680_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_111::@vulkan_spirv_fb::@main_dispatch_111_matmul_4096x64x64_f32xf16xf32(%c1645824_i32, %c30720_i32, %c5314304_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@vulkan_spirv_fb::@main_dispatch_112_transpose_64x64x4x16_f32(%c5314304_i32, %c5838592_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_113::@vulkan_spirv_fb::@main_dispatch_113_transpose_64x64x64_f32(%c5314304_i32, %c6887168_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@vulkan_spirv_fb::@main_dispatch_114_batch_matmul_256x16x64x64_f32xf16xf32(%c6887168_i32, %c13737216_i32, %c5314304_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_256x64x16_f16(%c4300032_i32, %c7935744_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@vulkan_spirv_fb::@main_dispatch_116_batch_matmul_256x64x64x16_f32xf16xf32(%c5838592_i32, %c7935744_i32, %c51910400_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c54007552 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@vulkan_spirv_fb::@main_dispatch_117_elementwise_transpose_256x16x64_f16xf32(%c5314304_i32, %c56104704_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_118::@vulkan_spirv_fb::@main_dispatch_118_elementwise_16384x64_f32(%c51910400_i32, %c4824320_i32, %c57153280_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@vulkan_spirv_fb::@main_dispatch_119_matvec_like_256x64x64_f32(%c51910400_i32, %c57153280_i32, %c9542912_i32, %c4824320_i32, %c61347584_i32, %c13737216_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32(%c13737216_i32, %c3251456_i32, %c4300032_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c5314304 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_262144_f16xf32(%c4300032_i32, %c6362880_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_256x64x16x64_f32xf16xf32(%c61347584_i32, %c3775744_i32, %c3251456_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c57153280 for %c3145728] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_262144_f16xf32(%c3251456_i32, %c57153280_i32 : i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_124::@vulkan_spirv_fb::@main_dispatch_124_elementwise_transpose_3x64x4x64x16_f32(%c54007552_i32, %c5314304_i32, %c57153280_i32, %c60299008_i32, %c30938880_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@vulkan_spirv_fb::@main_dispatch_125_matmul_192x64x4096_f32xf16xf32(%c30938880_i32, %c2727168_i32, %c49288960_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c3251456 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@vulkan_spirv_fb::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c49288960_i32, %c3280128_i32 : i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_127::@vulkan_spirv_fb::@main_dispatch_127_matmul_4096x64x192_f32xf16xf32(%c60299008_i32, %c6144_i32, %c2727168_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_4096x64_f32(%c2727168_i32, %c597248_i32, %c2710784_i32, %c2694400_i32, %c3675904_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_187::@vulkan_spirv_fb::@main_dispatch_187_reduction_4096x64_f32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c2694400 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_188::@vulkan_spirv_fb::@main_dispatch_188_reduction_4096x64_f32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.dispatch @main_dispatch_189::@vulkan_spirv_fb::@main_dispatch_189_transpose_4096x64_f32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_190::@vulkan_spirv_fb::@main_dispatch_190_matmul_64x48x4096_f32xf16xf32 {
          ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
          wo %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
        }
        stream.cmd.fill %c0_i8, %arg10[%c597248 for %c424448] : i8 -> !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_191::@vulkan_spirv_fb::@main_dispatch_191_elementwise_transpose_64x48_f16xf32 {
        ro %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784},
        rw %arg10[%c0 for %c74454784] : !stream.resource<transient>{%c74454784}
      }
      stream.cmd.dispatch @main_dispatch_192::@vulkan_spirv_fb::@main_dispatch_192_elementwise_106112_f32 {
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