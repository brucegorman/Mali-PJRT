module @jit_step attributes {stream.affinity.default = #hal.device.affinity<@__device_0>} {
  util.global private @__device_0 = #hal.device.target<"vulkan", [#hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>]> : !hal.device
  util.global private @__hoisted_tensor_f32 : !stream.resource<constant>
  util.initializer {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c-1124073472_i32 = arith.constant -1124073472 : i32
    %result, %result_timepoint = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<constant>{%c4} => !stream.timepoint
    %0 = stream.cmd.execute once on(#hal.device.affinity<@__device_0>) await(%result_timepoint) => with(%result as %arg0: !stream.resource<constant>{%c4}) {
      stream.cmd.fill %c-1124073472_i32, %arg0[%c0 for %c4] : i32 -> !stream.resource<constant>{%c4}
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
      hal.executable.export public @main_dispatch_14_elementwise_transpose_256x4x8x12_i8xf16 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_14_elementwise_transpose_256x4x8x12_i8xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [1, 8, 2]>} {
          %cst = arith.constant 0.00784313772 : f32
          %cst_0 = arith.constant 1.000000e+00 : f32
          %c0 = arith.constant 0 : index
          %c204032 = arith.constant 204032 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x4x8x12xi8>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c204032) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x8x4x12xf16>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0, 0], sizes = [256, 4, 8, 12], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<256x4x8x12xi8>> -> tensor<256x4x8x12xi8>
          %3 = tensor.empty() : tensor<256x8x4x12xf16>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2 : tensor<256x4x8x12xi8>) outs(%3 : tensor<256x8x4x12xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 2, 8, 4], [0, 1, 1, 4]]>} {
          ^bb0(%in: i8, %out: f16):
            %5 = arith.uitofp %in : i8 to f32
            %6 = arith.mulf %5, %cst : f32
            %7 = arith.subf %6, %cst_0 : f32
            %8 = arith.truncf %7 : f32 to f16
            linalg.yield %8 : f16
          } -> tensor<256x8x4x12xf16>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0, 0, 0], sizes = [256, 8, 4, 12], strides = [1, 1, 1, 1] : tensor<256x8x4x12xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<256x8x4x12xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_15 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_15_matmul_2048x64x48_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_15_matmul_2048x64x48_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c204032 = arith.constant 204032 : index
          %c0 = arith.constant 0 : index
          %c400640 = arith.constant 400640 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c204032) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x48xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<48x64xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c400640) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [2048, 48], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x48xf16>> -> tensor<2048x48xf16>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [48, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<48x64xf16>> -> tensor<48x64xf16>
          %5 = tensor.empty() : tensor<2048x64xf32>
          %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<2048x64xf32>) -> tensor<2048x64xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<2048x48xf16>, tensor<48x64xf16>) outs(%6 : tensor<2048x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %8 = arith.extf %in : f16 to f32
            %9 = arith.extf %in_0 : f16 to f32
            %10 = arith.mulf %8, %9 : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<2048x64xf32>
          iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : tensor<2048x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_16 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_16_elementwise_32x4096_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_16_elementwise_32x4096_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c400640 = arith.constant 400640 : index
          %c12288 = arith.constant 12288 : index
          %c924928 = arith.constant 924928 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c400640) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x4096xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12288) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c924928) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4096xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x4096xf32>> -> tensor<32x4096xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
          %5 = tensor.empty() : tensor<32x4096xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %4 : tensor<32x4096xf32>, tensor<4096xf32>) outs(%5 : tensor<32x4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %7 = arith.addf %in, %in_0 : f32
            linalg.yield %7 : f32
          } -> tensor<32x4096xf32>
          iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0, 0], sizes = [32, 4096], strides = [1, 1] : tensor<32x4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4096xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_17 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_17_reduction_2048x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_17_reduction_2048x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 924928, umax = 924928, udiv = 924928>, <umin = 2546944, umax = 2546944, udiv = 2546944>, <umin = 11689216, umax = 11689216, udiv = 11689216>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 22437120, umax = 22437120, udiv = 22437120>, <umin = 23747840, umax = 23747840, udiv = 23747840>, <umin = 32922880, umax = 32922880, udiv = 32922880>], 
              %3[<umin = 400640, umax = 400640, udiv = 400640>, <umin = 924928, umax = 924928, udiv = 924928>, <umin = 2546944, umax = 2546944, udiv = 2546944>, <umin = 11689216, umax = 11689216, udiv = 11689216>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 22437120, umax = 22437120, udiv = 22437120>, <umin = 23747840, umax = 23747840, udiv = 23747840>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
          %8 = tensor.empty() : tensor<2048xf32>
          %9 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_0 : f32) outs(%8 : tensor<2048xf32>) -> tensor<2048xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<2048x64xf32>) outs(%9 : tensor<2048xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %13 = arith.addf %out, %in : f32
            linalg.yield %13 : f32
          } -> tensor<2048xf32>
          %11 = tensor.empty() : tensor<2048x64xf32>
          %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7, %10 : tensor<2048x64xf32>, tensor<2048xf32>) outs(%11 : tensor<2048x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %13 = arith.divf %in_1, %cst : f32
            %14 = arith.subf %in, %13 : f32
            linalg.yield %14 : f32
          } -> tensor<2048x64xf32>
          iree_tensor_ext.dispatch.tensor.store %12, %6, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : tensor<2048x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_18 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_18_reduction_2048x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_18_reduction_2048x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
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
              %3[<umin = 400640, umax = 400640, udiv = 400640>, <umin = 924928, umax = 924928, udiv = 924928>, <umin = 2546944, umax = 2546944, udiv = 2546944>, <umin = 11689216, umax = 11689216, udiv = 11689216>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 22437120, umax = 22437120, udiv = 22437120>, <umin = 23747840, umax = 23747840, udiv = 23747840>], 
              %4[<umin = 1449216, umax = 1449216, udiv = 1449216>, <umin = 3333376, umax = 3333376, udiv = 3333376>, <umin = 4660480, umax = 4660480, udiv = 4660480>, <umin = 4709632, umax = 4709632, udiv = 4709632>, <umin = 4726016, umax = 4726016, udiv = 4726016>, <umin = 4775168, umax = 4775168, udiv = 4775168>, <umin = 4791552, umax = 4791552, udiv = 4791552>], 
              %5[<umin = 1457408, umax = 1457408, udiv = 1457408>, <umin = 3341568, umax = 3341568, udiv = 3341568>, <umin = 4668672, umax = 4668672, udiv = 4668672>, <umin = 4717824, umax = 4717824, udiv = 4717824>, <umin = 4734208, umax = 4734208, udiv = 4734208>, <umin = 4783360, umax = 4783360, udiv = 4783360>, <umin = 4799744, umax = 4799744, udiv = 4799744>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
          %11 = tensor.empty() : tensor<2048xf32>
          %12 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_1 : f32) outs(%11 : tensor<2048xf32>) -> tensor<2048xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%10 : tensor<2048x64xf32>) outs(%12 : tensor<2048xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %15 = arith.mulf %in, %in : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<2048xf32>
          %14:2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%13 : tensor<2048xf32>) outs(%11, %11 : tensor<2048xf32>, tensor<2048xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32, %out_2: f32):
            %15 = arith.divf %in, %cst_0 : f32
            %16 = arith.addf %15, %cst : f32
            %17 = math.rsqrt %16 : f32
            linalg.yield %16, %17 : f32, f32
          } -> (tensor<2048xf32>, tensor<2048xf32>)
          iree_tensor_ext.dispatch.tensor.store %14#0, %8, offsets = [0], sizes = [2048], strides = [1] : tensor<2048xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xf32>>
          iree_tensor_ext.dispatch.tensor.store %14#1, %9, offsets = [0], sizes = [2048], strides = [1] : tensor<2048xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_19 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_19_elementwise_2048x64_f32xf32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_19_elementwise_2048x64_f32xf32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 400640, umax = 400640, udiv = 400640>, <umin = 924928, umax = 924928, udiv = 924928>, <umin = 2546944, umax = 2546944, udiv = 2546944>, <umin = 11689216, umax = 11689216, udiv = 11689216>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 22437120, umax = 22437120, udiv = 22437120>], 
              %4[<umin = 1457408, umax = 1457408, udiv = 1457408>, <umin = 3341568, umax = 3341568, udiv = 3341568>, <umin = 4668672, umax = 4668672, udiv = 4668672>, <umin = 4717824, umax = 4717824, udiv = 4717824>, <umin = 4734208, umax = 4734208, udiv = 4734208>, <umin = 4783360, umax = 4783360, udiv = 4783360>], 
              %5[<umin = 1465600, umax = 1465600, udiv = 1465600>, <umin = 3349760, umax = 3349760, udiv = 3349760>, <umin = 12213504, umax = 12213504, udiv = 12213504>, <umin = 14048512, umax = 14048512, udiv = 14048512>, <umin = 15359232, umax = 15359232, udiv = 15359232>, <umin = 24534272, umax = 24534272, udiv = 24534272>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>> -> tensor<2048xf32>
          %12 = tensor.empty() : tensor<2048x64xf16>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10, %11 : tensor<2048x64xf32>, tensor<2048xf32>) outs(%12 : tensor<2048x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f16):
            %14 = arith.mulf %in, %in_0 : f32
            %15 = arith.truncf %14 : f32 to f16
            linalg.yield %15 : f16
          } -> tensor<2048x64xf16>
          iree_tensor_ext.dispatch.tensor.store %13, %9, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : tensor<2048x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_20 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_20_matmul_2048x192x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_20_matmul_2048x192x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 1465600, umax = 1465600, udiv = 1465600>, <umin = 12213504, umax = 12213504, udiv = 12213504>, <umin = 15359232, umax = 15359232, udiv = 15359232>], 
              %4[<umin = 6144, umax = 6144, udiv = 6144>, <umin = 71680, umax = 71680, udiv = 71680>, <umin = 137216, umax = 137216, udiv = 137216>], 
              %5[<umin = 1727744, umax = 1727744, udiv = 1727744>, <umin = 12475648, umax = 12475648, udiv = 12475648>, <umin = 22961408, umax = 22961408, udiv = 22961408>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x192xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf16>> -> tensor<2048x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>> -> tensor<64x192xf16>
          %12 = tensor.empty() : tensor<2048x192xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<2048x192xf32>) -> tensor<2048x192xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<2048x64xf16>, tensor<64x192xf16>) outs(%13 : tensor<2048x192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.extf %in_0 : f16 to f32
            %17 = arith.mulf %15, %16 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<2048x192xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [2048, 192], strides = [1, 1] : tensor<2048x192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_21 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_21_transpose_32x64x3x4x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_21_transpose_32x64x3x4x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 1727744, umax = 1727744, udiv = 1727744>, <umin = 12475648, umax = 12475648, udiv = 12475648>, <umin = 22961408, umax = 22961408, udiv = 22961408>], 
              %3[<umin = 3300608, umax = 3300608, udiv = 3300608>, <umin = 14048512, umax = 14048512, udiv = 14048512>, <umin = 24534272, umax = 24534272, udiv = 24534272>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x3x4x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x32x4x64x16xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0, 0], sizes = [32, 64, 3, 4, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x3x4x16xf32>> -> tensor<32x64x3x4x16xf32>
          %8 = tensor.empty() : tensor<3x32x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d2, d0, d3, d1, d4)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<32x64x3x4x16xf32>) outs(%8 : tensor<3x32x4x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1, 4, 16], [0, 0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<3x32x4x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0, 0], sizes = [3, 32, 4, 64, 16], strides = [1, 1, 1, 1, 1] : tensor<3x32x4x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x32x4x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_22 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_22_elementwise_32x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_22_elementwise_32x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 3300608, umax = 3300608, udiv = 3300608>, <umin = 14048512, umax = 14048512, udiv = 14048512>, <umin = 24534272, umax = 24534272, udiv = 24534272>], 
              %3[<umin = 1727744, umax = 1727744, udiv = 1727744>, <umin = 12475648, umax = 12475648, udiv = 12475648>, <umin = 22961408, umax = 22961408, udiv = 22961408>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x32x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4x64x16xf16>>
          %7 = tensor.empty() : tensor<32x4x64x16xf16>
          %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0, 0], sizes = [1, 32, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x32x4x64x16xf32>> -> tensor<32x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<32x4x64x16xf32>) outs(%7 : tensor<32x4x64x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<32x4x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [32, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<32x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_23 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_23_elementwise_32x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_23_elementwise_32x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 3300608, umax = 3300608, udiv = 3300608>, <umin = 14048512, umax = 14048512, udiv = 14048512>, <umin = 24534272, umax = 24534272, udiv = 24534272>], 
              %3[<umin = 1989888, umax = 1989888, udiv = 1989888>, <umin = 12737792, umax = 12737792, udiv = 12737792>, <umin = 23223552, umax = 23223552, udiv = 23223552>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x32x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4x64x16xf16>>
          %7 = tensor.empty() : tensor<32x4x64x16xf16>
          %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [1, 0, 0, 0, 0], sizes = [1, 32, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x32x4x64x16xf32>> -> tensor<32x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<32x4x64x16xf32>) outs(%7 : tensor<32x4x64x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<32x4x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [32, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<32x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_24 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_24_elementwise_32x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_24_elementwise_32x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 3300608, umax = 3300608, udiv = 3300608>, <umin = 14048512, umax = 14048512, udiv = 14048512>, <umin = 24534272, umax = 24534272, udiv = 24534272>], 
              %3[<umin = 2252032, umax = 2252032, udiv = 2252032>, <umin = 12999936, umax = 12999936, udiv = 12999936>, <umin = 23485696, umax = 23485696, udiv = 23485696>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x32x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4x64x16xf16>>
          %7 = tensor.empty() : tensor<32x4x64x16xf16>
          %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [2, 0, 0, 0, 0], sizes = [1, 32, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x32x4x64x16xf32>> -> tensor<32x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<32x4x64x16xf32>) outs(%7 : tensor<32x4x64x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<32x4x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [32, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<32x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_25 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_25_transpose_128x64x16_f16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_25_transpose_128x64x16_f16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 1989888, umax = 1989888, udiv = 1989888>, <umin = 12737792, umax = 12737792, udiv = 12737792>, <umin = 23223552, umax = 23223552, udiv = 23223552>, <umin = 23485696, umax = 23485696, udiv = 23485696>, <umin = 12999936, umax = 12999936, udiv = 12999936>, <umin = 2252032, umax = 2252032, udiv = 2252032>], 
              %3[<umin = 2514176, umax = 2514176, udiv = 2514176>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 23747840, umax = 23747840, udiv = 23747840>, <umin = 24172288, umax = 24172288, udiv = 24172288>, <umin = 14572800, umax = 14572800, udiv = 14572800>, <umin = 2971392, umax = 2971392, udiv = 2971392>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x16xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x16x64xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [128, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x16xf16>> -> tensor<128x64x16xf16>
          %8 = tensor.empty() : tensor<128x16x64xf16>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%7 : tensor<128x64x16xf16>) outs(%8 : tensor<128x16x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 4, 16], [1, 1, 4]]>} {
          ^bb0(%in: f16, %out: f16):
            linalg.yield %in : f16
          } -> tensor<128x16x64xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0], sizes = [128, 16, 64], strides = [1, 1, 1] : tensor<128x16x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x16x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_26 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_26_batch_matmul_128x64x64x16_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_26_batch_matmul_128x64x64x16_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 4.000000e+00 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 1727744, umax = 1727744, udiv = 1727744>, <umin = 12475648, umax = 12475648, udiv = 12475648>, <umin = 22961408, umax = 22961408, udiv = 22961408>], 
              %4[<umin = 2514176, umax = 2514176, udiv = 2514176>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 23747840, umax = 23747840, udiv = 23747840>], 
              %5[<umin = 2776320, umax = 2776320, udiv = 2776320>, <umin = 13524224, umax = 13524224, udiv = 13524224>, <umin = 24009984, umax = 24009984, udiv = 24009984>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x16xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [128, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x16xf16>> -> tensor<128x64x16xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [128, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16x64xf16>> -> tensor<128x16x64xf16>
          %12 = tensor.empty() : tensor<128x64x64xf32>
          %13 = linalg.fill ins(%cst_0 : f32) outs(%12 : tensor<128x64x64xf32>) -> tensor<128x64x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<128x64x16xf16>, tensor<128x16x64xf16>) outs(%13 : tensor<128x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 4, 64], [1, 2, 8], [0, 0, 0, 8]]>} {
          ^bb0(%in: f16, %in_1: f16, %out: f32):
            %16 = arith.extf %in : f16 to f32
            %17 = arith.extf %in_1 : f16 to f32
            %18 = arith.mulf %16, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<128x64x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%14 : tensor<128x64x64xf32>) outs(%12 : tensor<128x64x64xf32>) {
          ^bb0(%in: f32, %out: f32):
            %16 = arith.divf %in, %cst : f32
            linalg.yield %16 : f32
          } -> tensor<128x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %15, %9, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : tensor<128x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_27 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_27_reduction_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_27_reduction_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0xFF800000 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 2776320, umax = 2776320, udiv = 2776320>, <umin = 13524224, umax = 13524224, udiv = 13524224>, <umin = 24009984, umax = 24009984, udiv = 24009984>], 
              %3[<umin = 4873472, umax = 4873472, udiv = 4873472>, <umin = 15621376, umax = 15621376, udiv = 15621376>, <umin = 26107136, umax = 26107136, udiv = 26107136>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %8 = tensor.empty() : tensor<8192xf32>
          %9 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%8 : tensor<8192xf32>) -> tensor<8192xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<8192x64xf32>) outs(%9 : tensor<8192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %13 = arith.maximumf %out, %in : f32
            linalg.yield %13 : f32
          } -> tensor<8192xf32>
          %11 = tensor.empty() : tensor<8192x64xf32>
          %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7, %10 : tensor<8192x64xf32>, tensor<8192xf32>) outs(%11 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %13 = arith.subf %in, %in_0 : f32
            %14 = math.exp %13 : f32
            linalg.yield %14 : f32
          } -> tensor<8192x64xf32>
          iree_tensor_ext.dispatch.tensor.store %12, %6, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_28 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_28_reduction_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_28_reduction_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 4873472, umax = 4873472, udiv = 4873472>, <umin = 15621376, umax = 15621376, udiv = 15621376>, <umin = 26107136, umax = 26107136, udiv = 26107136>], 
              %3[<umin = 2514176, umax = 2514176, udiv = 2514176>, <umin = 4676864, umax = 4676864, udiv = 4676864>, <umin = 4742400, umax = 4742400, udiv = 4742400>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %8 = tensor.empty() : tensor<8192xf32>
          %9 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%8 : tensor<8192xf32>) -> tensor<8192xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<8192x64xf32>) outs(%9 : tensor<8192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %11 = arith.addf %out, %in : f32
            linalg.yield %11 : f32
          } -> tensor<8192xf32>
          iree_tensor_ext.dispatch.tensor.store %10, %6, offsets = [0], sizes = [8192], strides = [1] : tensor<8192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_29 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_29_softmax_32x4x64x64xf32_generic ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_29_softmax_32x4x64x64xf32_generic() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %cst_0 = arith.constant 0xFFC00000 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 2776320, umax = 2776320, udiv = 2776320>, <umin = 13524224, umax = 13524224, udiv = 13524224>, <umin = 24009984, umax = 24009984, udiv = 24009984>], 
              %3[<umin = 6970624, umax = 6970624, udiv = 6970624>, <umin = 17718528, umax = 17718528, udiv = 17718528>, <umin = 28204288, umax = 28204288, udiv = 28204288>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x4x64x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4x64x64xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [32, 4, 64, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x4x64x64xf32>> -> tensor<32x4x64x64xf32>
          %8 = tensor.empty() : tensor<32x4x64x64xf16>
          %9 = tensor.empty() : tensor<32x4x64xf32>
          %10 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} ins(%cst_0 : f32) outs(%9 : tensor<32x4x64xf32>) -> tensor<32x4x64xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%7 : tensor<32x4x64x64xf32>) outs(%10 : tensor<32x4x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %15 = arith.maxnumf %in, %out : f32
            linalg.yield %15 : f32
          } -> tensor<32x4x64xf32>
          %12 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} ins(%cst : f32) outs(%9 : tensor<32x4x64xf32>) -> tensor<32x4x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%7, %11 : tensor<32x4x64x64xf32>, tensor<32x4x64xf32>) outs(%12 : tensor<32x4x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %15 = arith.subf %in, %in_1 : f32
            %16 = math.exp %15 : f32
            %17 = arith.addf %16, %out : f32
            linalg.yield %17 : f32
          } -> tensor<32x4x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7, %11, %13 : tensor<32x4x64x64xf32>, tensor<32x4x64xf32>, tensor<32x4x64xf32>) outs(%8 : tensor<32x4x64x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f16):
            %15 = arith.subf %in, %in_1 : f32
            %16 = math.exp %15 : f32
            %17 = arith.divf %16, %in_2 : f32
            %18 = arith.truncf %17 : f32 to f16
            linalg.yield %18 : f16
          } -> tensor<32x4x64x64xf16>
          iree_tensor_ext.dispatch.tensor.store %14, %6, offsets = [0, 0, 0, 0], sizes = [32, 4, 64, 64], strides = [1, 1, 1, 1] : tensor<32x4x64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4x64x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_30 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_30_batch_matmul_128x64x16x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_30_batch_matmul_128x64x16x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [2, 8, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 6970624, umax = 6970624, udiv = 6970624>, <umin = 17718528, umax = 17718528, udiv = 17718528>, <umin = 28204288, umax = 28204288, udiv = 28204288>], 
              %4[<umin = 2252032, umax = 2252032, udiv = 2252032>, <umin = 12999936, umax = 12999936, udiv = 12999936>, <umin = 23485696, umax = 23485696, udiv = 23485696>], 
              %5[<umin = 2546944, umax = 2546944, udiv = 2546944>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 23747840, umax = 23747840, udiv = 23747840>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x16xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x16xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf16>> -> tensor<128x64x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [128, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x16xf16>> -> tensor<128x64x16xf16>
          %12 = tensor.empty() : tensor<128x64x16xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<128x64x16xf32>) -> tensor<128x64x16xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<128x64x64xf16>, tensor<128x64x16xf16>) outs(%13 : tensor<128x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 16, 16], [1, 2, 8], [0, 0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.extf %in_0 : f16 to f32
            %17 = arith.mulf %15, %16 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<128x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0, 0], sizes = [128, 64, 16], strides = [1, 1, 1] : tensor<128x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_31 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_31_elementwise_transpose_32x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_31_elementwise_transpose_32x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 2546944, umax = 2546944, udiv = 2546944>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 23747840, umax = 23747840, udiv = 23747840>], 
              %3[<umin = 3071232, umax = 3071232, udiv = 3071232>, <umin = 13786368, umax = 13786368, udiv = 13786368>, <umin = 24272128, umax = 24272128, udiv = 24272128>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64x4x16xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [32, 4, 64, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x4x64x16xf32>> -> tensor<32x4x64x16xf32>
          %8 = tensor.empty() : tensor<32x64x4x16xf16>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<32x4x64x16xf32>) outs(%8 : tensor<32x64x4x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<32x64x4x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [32, 64, 4, 16], strides = [1, 1, 1, 1] : tensor<32x64x4x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64x4x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_32 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_32_matmul_2048x64x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_32_matmul_2048x64x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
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
              %4[<umin = 3071232, umax = 3071232, udiv = 3071232>, <umin = 13786368, umax = 13786368, udiv = 13786368>, <umin = 24272128, umax = 24272128, udiv = 24272128>], 
              %5[<umin = 30720, umax = 30720, udiv = 30720>, <umin = 96256, umax = 96256, udiv = 96256>, <umin = 161792, umax = 161792, udiv = 161792>], 
              %6[<umin = 924928, umax = 924928, udiv = 924928>, <umin = 11689216, umax = 11689216, udiv = 11689216>, <umin = 22437120, umax = 22437120, udiv = 22437120>], 
              %7[<umin = 2546944, umax = 2546944, udiv = 2546944>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 23747840, umax = 23747840, udiv = 23747840>]
            : index, index, index, index
          %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf16>>
          %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
          %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf16>> -> tensor<2048x64xf16>
          %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
          %15 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
          %16 = tensor.empty() : tensor<2048x64xf32>
          %17 = linalg.fill ins(%cst : f32) outs(%16 : tensor<2048x64xf32>) -> tensor<2048x64xf32>
          %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%13, %14 : tensor<2048x64xf16>, tensor<64x64xf16>) outs(%17 : tensor<2048x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %20 = arith.extf %in : f16 to f32
            %21 = arith.extf %in_0 : f16 to f32
            %22 = arith.mulf %20, %21 : f32
            %23 = arith.addf %out, %22 : f32
            linalg.yield %23 : f32
          } -> tensor<2048x64xf32>
          %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15, %18 : tensor<2048x64xf32>, tensor<2048x64xf32>) outs(%16 : tensor<2048x64xf32>) {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %20 = arith.addf %in, %in_0 : f32
            linalg.yield %20 : f32
          } -> tensor<2048x64xf32>
          iree_tensor_ext.dispatch.tensor.store %19, %12, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : tensor<2048x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_36 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_36_matmul_2048x128x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_36_matmul_2048x128x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 3349760, umax = 3349760, udiv = 3349760>, <umin = 14048512, umax = 14048512, udiv = 14048512>, <umin = 24534272, umax = 24534272, udiv = 24534272>], 
              %4[<umin = 38912, umax = 38912, udiv = 38912>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 169984, umax = 169984, udiv = 169984>], 
              %5[<umin = 3611904, umax = 3611904, udiv = 3611904>, <umin = 14310656, umax = 14310656, udiv = 14310656>, <umin = 24796416, umax = 24796416, udiv = 24796416>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x128xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf16>> -> tensor<2048x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
          %12 = tensor.empty() : tensor<2048x128xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<2048x128xf32>) -> tensor<2048x128xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<2048x64xf16>, tensor<64x128xf16>) outs(%13 : tensor<2048x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.extf %in_0 : f16 to f32
            %17 = arith.mulf %15, %16 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<2048x128xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [2048, 128], strides = [1, 1] : tensor<2048x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x128xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_37 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_37_elementwise_262144_f32xf32xf32xf32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_37_elementwise_262144_f32xf32xf32xf32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [16, 1, 1]>} {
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
              %5[<umin = 3611904, umax = 3611904, udiv = 3611904>, <umin = 14310656, umax = 14310656, udiv = 14310656>, <umin = 24796416, umax = 24796416, udiv = 24796416>], 
              %6[<umin = 8019200, umax = 8019200, udiv = 8019200>, <umin = 18767104, umax = 18767104, udiv = 18767104>, <umin = 29252864, umax = 29252864, udiv = 29252864>], 
              %7[<umin = 9067776, umax = 9067776, udiv = 9067776>, <umin = 19815680, umax = 19815680, udiv = 19815680>, <umin = 30301440, umax = 30301440, udiv = 30301440>], 
              %8[<umin = 10116352, umax = 10116352, udiv = 10116352>, <umin = 20864256, umax = 20864256, udiv = 20864256>, <umin = 31350016, umax = 31350016, udiv = 31350016>], 
              %9[<umin = 11164928, umax = 11164928, udiv = 11164928>, <umin = 21912832, umax = 21912832, udiv = 21912832>, <umin = 32398592, umax = 32398592, udiv = 32398592>]
            : index, index, index, index, index
          %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>
          %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%10#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf16>>
          %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [262144], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>> -> tensor<262144xf32>
          %17 = tensor.empty() : tensor<262144xf32>
          %18 = tensor.empty() : tensor<262144xf16>
          %19:4 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%16 : tensor<262144xf32>) outs(%17, %17, %17, %18 : tensor<262144xf32>, tensor<262144xf32>, tensor<262144xf32>, tensor<262144xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1]]>} {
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
          } -> (tensor<262144xf32>, tensor<262144xf32>, tensor<262144xf32>, tensor<262144xf16>)
          iree_tensor_ext.dispatch.tensor.store %19#0, %12, offsets = [0], sizes = [262144], strides = [1] : tensor<262144xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>
          iree_tensor_ext.dispatch.tensor.store %19#1, %13, offsets = [0], sizes = [262144], strides = [1] : tensor<262144xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>
          iree_tensor_ext.dispatch.tensor.store %19#2, %14, offsets = [0], sizes = [262144], strides = [1] : tensor<262144xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>
          iree_tensor_ext.dispatch.tensor.store %19#3, %15, offsets = [0], sizes = [262144], strides = [1] : tensor<262144xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_38 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_38_matmul_2048x64x128_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_38_matmul_2048x64x128_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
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
              %4[<umin = 11164928, umax = 11164928, udiv = 11164928>, <umin = 21912832, umax = 21912832, udiv = 21912832>, <umin = 32398592, umax = 32398592, udiv = 32398592>], 
              %5[<umin = 55296, umax = 55296, udiv = 55296>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 186368, umax = 186368, udiv = 186368>], 
              %6[<umin = 2546944, umax = 2546944, udiv = 2546944>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 23747840, umax = 23747840, udiv = 23747840>], 
              %7[<umin = 11689216, umax = 11689216, udiv = 11689216>, <umin = 22437120, umax = 22437120, udiv = 22437120>, <umin = 32922880, umax = 32922880, udiv = 32922880>]
            : index, index, index, index
          %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf16>>
          %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
          %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [2048, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf16>> -> tensor<2048x128xf16>
          %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
          %15 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
          %16 = tensor.empty() : tensor<2048x64xf32>
          %17 = linalg.fill ins(%cst : f32) outs(%16 : tensor<2048x64xf32>) -> tensor<2048x64xf32>
          %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%13, %14 : tensor<2048x128xf16>, tensor<128x64xf16>) outs(%17 : tensor<2048x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %20 = arith.extf %in : f16 to f32
            %21 = arith.extf %in_0 : f16 to f32
            %22 = arith.mulf %20, %21 : f32
            %23 = arith.addf %out, %22 : f32
            linalg.yield %23 : f32
          } -> tensor<2048x64xf32>
          %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15, %18 : tensor<2048x64xf32>, tensor<2048x64xf32>) outs(%16 : tensor<2048x64xf32>) {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %20 = arith.addf %in, %in_0 : f32
            linalg.yield %20 : f32
          } -> tensor<2048x64xf32>
          iree_tensor_ext.dispatch.tensor.store %19, %12, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : tensor<2048x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_85 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_85_matvec_like_32x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_85_matvec_like_32x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %cst_0 = arith.constant 6.400000e+01 : f32
          %c23747840 = arith.constant 23747840 : index
          %c4799744 = arith.constant 4799744 : index
          %c0 = arith.constant 0 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c23747840) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4799744) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [32, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x64xf32>> -> tensor<32x64x64xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>> -> tensor<32x64xf32>
          %5 = tensor.empty() : tensor<32x64xf16>
          %6 = tensor.empty() : tensor<32x64xf32>
          %7 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst : f32) outs(%6 : tensor<32x64xf32>) -> tensor<32x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<32x64x64xf32>, tensor<32x64xf32>) outs(%7 : tensor<32x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %10 = arith.mulf %in, %in_1 : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<32x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<32x64xf32>) outs(%5 : tensor<32x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.divf %in, %cst_0 : f32
            %11 = arith.truncf %10 : f32 to f16
            linalg.yield %11 : f16
          } -> tensor<32x64xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : tensor<32x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_86 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_86_matmul_32x10x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_86_matmul_32x10x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c0 = arith.constant 0 : index
          %c202752 = arith.constant 202752 : index
          %c4096 = arith.constant 4096 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c202752) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c4096) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x10xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf16>> -> tensor<32x64xf16>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>> -> tensor<64x10xf16>
          %5 = tensor.empty() : tensor<32x10xf32>
          %6 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst : f32) outs(%5 : tensor<32x10xf32>) -> tensor<32x10xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<32x64xf16>, tensor<64x10xf16>) outs(%6 : tensor<32x10xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %8 = arith.extf %in : f16 to f32
            %9 = arith.extf %in_0 : f16 to f32
            %10 = arith.mulf %8, %9 : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<32x10xf32>
          iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : tensor<32x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_87 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_87_reduction_32x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_87_reduction_32x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0xFF800000 : f32
          %c4096 = arith.constant 4096 : index
          %c4807936 = arith.constant 4807936 : index
          %c4809216 = arith.constant 4809216 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c4807936) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x10xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c4809216) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x10xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>> -> tensor<32x10xf32>
          %4 = tensor.empty() : tensor<32x10xf32>
          %5 = tensor.empty() : tensor<32xf32>
          %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<32xf32>) -> tensor<32xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3 : tensor<32x10xf32>) outs(%6 : tensor<32xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
          ^bb0(%in: f32, %out: f32):
            %9 = arith.maximumf %out, %in : f32
            linalg.yield %9 : f32
          } -> tensor<32xf32>
          %8:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %7 : tensor<32x10xf32>, tensor<32xf32>) outs(%4, %4 : tensor<32x10xf32>, tensor<32x10xf32>) {
          ^bb0(%in: f32, %in_0: f32, %out: f32, %out_1: f32):
            %9 = arith.subf %in, %in_0 : f32
            %10 = math.exp %9 : f32
            linalg.yield %9, %10 : f32, f32
          } -> (tensor<32x10xf32>, tensor<32x10xf32>)
          iree_tensor_ext.dispatch.tensor.store %8#0, %1, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : tensor<32x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x10xf32>>
          iree_tensor_ext.dispatch.tensor.store %8#1, %2, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : tensor<32x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_88 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_88_reduction_32x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_88_reduction_32x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c4809216 = arith.constant 4809216 : index
          %c4096 = arith.constant 4096 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4809216) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c4096) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>> -> tensor<32x10xf32>
          %3 = tensor.empty() : tensor<32xf32>
          %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<32xf32>) -> tensor<32xf32>
          %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%2 : tensor<32x10xf32>) outs(%4 : tensor<32xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
          ^bb0(%in: f32, %out: f32):
            %6 = arith.addf %out, %in : f32
            linalg.yield %6 : f32
          } -> tensor<32xf32>
          iree_tensor_ext.dispatch.tensor.store %5, %1, offsets = [0], sizes = [32], strides = [1] : tensor<32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_89 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_89_elementwise_32x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_89_elementwise_32x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [2, 8, 1]>} {
          %c4807936 = arith.constant 4807936 : index
          %c4096 = arith.constant 4096 : index
          %c4224 = arith.constant 4224 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4807936) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c4224) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x10xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>> -> tensor<32x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [32], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xf32>> -> tensor<32xf32>
          %5 = tensor.empty() : tensor<32x10xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %4 : tensor<32x10xf32>, tensor<32xf32>) outs(%5 : tensor<32x10xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 2], [1, 1]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %7 = math.log %in_0 : f32
            %8 = arith.subf %in, %7 : f32
            linalg.yield %8 : f32
          } -> tensor<32x10xf32>
          iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : tensor<32x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_90 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_90_elementwise_broadcast_32x10_i32xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_90_elementwise_broadcast_32x10_i32xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [2, 8, 1]>} {
          %c0 = arith.constant 0 : index
          %c4810496 = arith.constant 4810496 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xi32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c4810496) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x10xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [32], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xi32>> -> tensor<32xi32>
          %3 = tensor.empty() : tensor<32x10xf32>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<32xi32>) outs(%3 : tensor<32x10xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 2], [1, 1]]>} {
          ^bb0(%in: i32, %out: f32):
            %5 = linalg.index 1 : index
            %6 = arith.index_cast %5 : index to i32
            %7 = arith.cmpi eq, %in, %6 : i32
            %8 = arith.uitofp %7 : i1 to f32
            linalg.yield %8 : f32
          } -> tensor<32x10xf32>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : tensor<32x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_91 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_91_matvec_like_32x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_91_matvec_like_32x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c4224 = arith.constant 4224 : index
          %c4810496 = arith.constant 4810496 : index
          %c5504 = arith.constant 5504 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4224) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4810496) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c5504) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>> -> tensor<32x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>> -> tensor<32x10xf32>
          %5 = tensor.empty() : tensor<32xf32>
          %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<32xf32>) -> tensor<32xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3, %4 : tensor<32x10xf32>, tensor<32x10xf32>) outs(%6 : tensor<32xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %8 = arith.mulf %in, %in_0 : f32
            %9 = arith.addf %out, %8 : f32
            linalg.yield %9 : f32
          } -> tensor<32xf32>
          iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0], sizes = [32], strides = [1] : tensor<32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_92 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_92_reduction_32_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_92_reduction_32_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c5504 = arith.constant 5504 : index
          %c5632 = arith.constant 5632 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c5504) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c5632) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [32], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xf32>> -> tensor<32xf32>
          %3 = tensor.empty() : tensor<f32>
          %4 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[], [32]]>} ins(%cst : f32) outs(%3 : tensor<f32>) -> tensor<f32>
          %5 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%2 : tensor<32xf32>) outs(%4 : tensor<f32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[], [32]]>} {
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
          %cst = arith.constant 3.200000e+01 : f32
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
      hal.executable.export public @main_dispatch_94_elementwise_320_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_94_elementwise_320_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c0 = arith.constant 0 : index
          %c4810496 = arith.constant 4810496 : index
          %c4807936 = arith.constant 4807936 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c4810496) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<320xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c4807936) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<320xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [320], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<320xf32>> -> tensor<320xf32>
          %5 = tensor.empty() : tensor<320xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%3, %4 : tensor<f32>, tensor<320xf32>) outs(%5 : tensor<320xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[64], [4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %7 = arith.mulf %in, %in_0 : f32
            linalg.yield %7 : f32
          } -> tensor<320xf32>
          iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0], sizes = [320], strides = [1] : tensor<320xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<320xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_95 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_95_reduction_32x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_95_reduction_32x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c4807936 = arith.constant 4807936 : index
          %c4096 = arith.constant 4096 : index
          %c4809216 = arith.constant 4809216 : index
          %c4224 = arith.constant 4224 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4807936) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4809216) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c4224) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x10xf32>>
          %4 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>> -> tensor<32x10xf32>
          %5 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [32], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32xf32>> -> tensor<32xf32>
          %6 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>> -> tensor<32x10xf32>
          %7 = tensor.empty() : tensor<32x10xf32>
          %8 = tensor.empty() : tensor<32xf32>
          %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<32xf32>) -> tensor<32xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%4 : tensor<32x10xf32>) outs(%9 : tensor<32xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
          ^bb0(%in: f32, %out: f32):
            %12 = arith.negf %in : f32
            %13 = arith.addf %out, %12 : f32
            linalg.yield %13 : f32
          } -> tensor<32xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4, %10, %5, %6 : tensor<32x10xf32>, tensor<32xf32>, tensor<32xf32>, tensor<32x10xf32>) outs(%7 : tensor<32x10xf32>) {
          ^bb0(%in: f32, %in_0: f32, %in_1: f32, %in_2: f32, %out: f32):
            %12 = arith.divf %in_0, %in_1 : f32
            %13 = arith.addf %12, %cst : f32
            %14 = arith.mulf %13, %in_2 : f32
            %15 = arith.addf %in, %14 : f32
            linalg.yield %15 : f32
          } -> tensor<32x10xf32>
          iree_tensor_ext.dispatch.tensor.store %11, %3, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : tensor<32x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_96 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_96_matmul_10x64x32_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_96_matmul_10x64x32_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c4224 = arith.constant 4224 : index
          %c0 = arith.constant 0 : index
          %c4807936 = arith.constant 4807936 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4224) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c4807936) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<10x64xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>> -> tensor<32x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf16>> -> tensor<32x64xf16>
          %5 = tensor.empty() : tensor<10x64xf16>
          %6 = tensor.empty() : tensor<10x64xf32>
          %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<10x64xf32>) -> tensor<10x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<32x10xf32>, tensor<32x64xf16>) outs(%7 : tensor<10x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[10, 32], [5, 4], [0, 0, 4]]>} {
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
          %c4807936 = arith.constant 4807936 : index
          %c33344768 = arith.constant 33344768 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4807936) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x64xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c33344768) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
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
      hal.executable.export public @main_dispatch_98_matmul_32x64x10_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_98_matmul_32x64x10_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c4224 = arith.constant 4224 : index
          %c202752 = arith.constant 202752 : index
          %c0 = arith.constant 0 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4224) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c202752) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x10xf32>> -> tensor<32x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>> -> tensor<64x10xf16>
          %5 = tensor.empty() : tensor<32x64xf16>
          %6 = tensor.empty() : tensor<32x64xf32>
          %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<32x64xf32>) -> tensor<32x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<32x10xf32>, tensor<64x10xf16>) outs(%7 : tensor<32x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 2]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %10 = arith.extf %in_0 : f16 to f32
            %11 = arith.mulf %in, %10 : f32
            %12 = arith.addf %out, %11 : f32
            linalg.yield %12 : f32
          } -> tensor<32x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<32x64xf32>) outs(%5 : tensor<32x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<32x64xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : tensor<32x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_99 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_99_matvec_like_32x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_99_matvec_like_32x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant -5.000000e-01 : f32
          %cst_0 = arith.constant 2.000000e+00 : f32
          %cst_1 = arith.constant 6.400000e+01 : f32
          %cst_2 = arith.constant 0.000000e+00 : f32
          %c0 = arith.constant 0 : index
          %c23747840 = arith.constant 23747840 : index
          %c4799744 = arith.constant 4799744 : index
          %c4791552 = arith.constant 4791552 : index
          %c33347328 = arith.constant 33347328 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c23747840) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4799744) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4791552) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>>
          %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c33347328) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64x64xf32>>
          %5 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf16>> -> tensor<32x64xf16>
          %6 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0], sizes = [32, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x64xf32>> -> tensor<32x64x64xf32>
          %7 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>> -> tensor<32x64xf32>
          %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>> -> tensor<32x64xf32>
          %9 = tensor.empty() : tensor<32x64x64xf32>
          %10 = tensor.empty() : tensor<32x64xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<32x64xf16>) outs(%10 : tensor<32x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.divf %15, %cst_1 : f32
            linalg.yield %16 : f32
          } -> tensor<32x64xf32>
          %12 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst_2 : f32) outs(%10 : tensor<32x64xf32>) -> tensor<32x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%6, %11 : tensor<32x64x64xf32>, tensor<32x64xf32>) outs(%12 : tensor<32x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_3: f32, %out: f32):
            %15 = arith.mulf %in, %in_3 : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<32x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%11, %7, %13, %8, %6 : tensor<32x64xf32>, tensor<32x64xf32>, tensor<32x64xf32>, tensor<32x64xf32>, tensor<32x64x64xf32>) outs(%9 : tensor<32x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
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
          } -> tensor<32x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %4, offsets = [0, 0, 0], sizes = [32, 64, 64], strides = [1, 1, 1] : tensor<32x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_100 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_100_reduction_2048x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_100_reduction_2048x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %c33347328 = arith.constant 33347328 : index
          %c23747840 = arith.constant 23747840 : index
          %c33871616 = arith.constant 33871616 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c33347328) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c23747840) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c33871616) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x2048xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
          %4 = tensor.empty() : tensor<2048xf32>
          %5 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_0 : f32) outs(%4 : tensor<2048xf32>) -> tensor<2048xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3 : tensor<2048x64xf32>) outs(%5 : tensor<2048xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %10 = arith.negf %in : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<2048xf32>
          %7 = tensor.empty() : tensor<2048x64xf32>
          %8 = tensor.empty() : tensor<64x2048xf32>
          %9:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%3, %6 : tensor<2048x64xf32>, tensor<2048xf32>) outs(%7, %8 : tensor<2048x64xf32>, tensor<64x2048xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32, %out_2: f32):
            %10 = arith.divf %in_1, %cst : f32
            %11 = arith.addf %10, %cst_0 : f32
            %12 = arith.addf %in, %11 : f32
            linalg.yield %12, %12 : f32, f32
          } -> (tensor<2048x64xf32>, tensor<64x2048xf32>)
          iree_tensor_ext.dispatch.tensor.store %9#0, %1, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : tensor<2048x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          iree_tensor_ext.dispatch.tensor.store %9#1, %2, offsets = [0, 0], sizes = [64, 2048], strides = [1, 1] : tensor<64x2048xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x2048xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_101 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_101_matmul_64x128x2048_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_101_matmul_64x128x2048_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 33871616, umax = 33871616, udiv = 33871616>, <umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 26007296, umax = 26007296, udiv = 26007296>], 
              %4[<umin = 32398592, umax = 32398592, udiv = 32398592>, <umin = 21912832, umax = 21912832, udiv = 21912832>, <umin = 11164928, umax = 11164928, udiv = 11164928>], 
              %5[<umin = 4791552, umax = 4791552, udiv = 4791552>, <umin = 137216, umax = 137216, udiv = 137216>, <umin = 23710464, umax = 23710464, udiv = 23710464>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x2048xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [64, 2048], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x2048xf32>> -> tensor<64x2048xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [2048, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf16>> -> tensor<2048x128xf16>
          %12 = tensor.empty() : tensor<64x128xf16>
          %13 = tensor.empty() : tensor<64x128xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<64x128xf32>) -> tensor<64x128xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x2048xf32>, tensor<2048x128xf16>) outs(%14 : tensor<64x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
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
              %2[<umin = 4791552, umax = 4791552, udiv = 4791552>, <umin = 137216, umax = 137216, udiv = 137216>, <umin = 23710464, umax = 23710464, udiv = 23710464>], 
              %3[<umin = 33736448, umax = 33736448, udiv = 33736448>, <umin = 22695168, umax = 22695168, udiv = 22695168>, <umin = 25347840, umax = 25347840, udiv = 25347840>]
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
      hal.executable.export public @main_dispatch_103_matmul_2048x128x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_103_matmul_2048x128x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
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
              %8[<umin = 23747840, umax = 23747840, udiv = 23747840>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 2546944, umax = 2546944, udiv = 2546944>], 
              %9[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 55296, umax = 55296, udiv = 55296>], 
              %10[<umin = 31350016, umax = 31350016, udiv = 31350016>, <umin = 20864256, umax = 20864256, udiv = 20864256>, <umin = 10116352, umax = 10116352, udiv = 10116352>], 
              %11[<umin = 24796416, umax = 24796416, udiv = 24796416>, <umin = 14310656, umax = 14310656, udiv = 14310656>, <umin = 3611904, umax = 3611904, udiv = 3611904>], 
              %12[<umin = 30301440, umax = 30301440, udiv = 30301440>, <umin = 19815680, umax = 19815680, udiv = 19815680>, <umin = 9067776, umax = 9067776, udiv = 9067776>], 
              %13[<umin = 29252864, umax = 29252864, udiv = 29252864>, <umin = 18767104, umax = 18767104, udiv = 18767104>, <umin = 8019200, umax = 8019200, udiv = 8019200>], 
              %14[<umin = 33771776, umax = 33771776, udiv = 33771776>, <umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 25645312, umax = 25645312, udiv = 25645312>], 
              %15[<umin = 34820352, umax = 34820352, udiv = 34820352>, <umin = 26269440, umax = 26269440, udiv = 26269440>, <umin = 26693888, umax = 26693888, udiv = 26693888>]
            : index, index, index, index, index, index, index, index
          %17 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
          %18 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
          %19 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>>
          %20 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>>
          %21 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#4) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>>
          %22 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#5) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>>
          %23 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%16#6) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x128xf32>>
          %24 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%16#7) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x2048xf32>>
          %25 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
          %26 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
          %27 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [0, 0], sizes = [2048, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>> -> tensor<2048x128xf32>
          %28 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 0], sizes = [2048, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>> -> tensor<2048x128xf32>
          %29 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 0], sizes = [2048, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>> -> tensor<2048x128xf32>
          %30 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [0, 0], sizes = [2048, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>> -> tensor<2048x128xf32>
          %31 = tensor.empty() : tensor<128x2048xf32>
          %32 = tensor.empty() : tensor<2048x128xf32>
          %33 = linalg.fill ins(%cst_4 : f32) outs(%32 : tensor<2048x128xf32>) -> tensor<2048x128xf32>
          %34 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%25, %26 : tensor<2048x64xf32>, tensor<128x64xf16>) outs(%33 : tensor<2048x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_5: f16, %out: f32):
            %36 = arith.extf %in_5 : f16 to f32
            %37 = arith.mulf %in, %36 : f32
            %38 = arith.addf %out, %37 : f32
            linalg.yield %38 : f32
          } -> tensor<2048x128xf32>
          %35:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%34, %27, %28, %29, %30 : tensor<2048x128xf32>, tensor<2048x128xf32>, tensor<2048x128xf32>, tensor<2048x128xf32>, tensor<2048x128xf32>) outs(%32, %31 : tensor<2048x128xf32>, tensor<128x2048xf32>) {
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
          } -> (tensor<2048x128xf32>, tensor<128x2048xf32>)
          iree_tensor_ext.dispatch.tensor.store %35#0, %23, offsets = [0, 0], sizes = [2048, 128], strides = [1, 1] : tensor<2048x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x128xf32>>
          iree_tensor_ext.dispatch.tensor.store %35#1, %24, offsets = [0, 0], sizes = [128, 2048], strides = [1, 1] : tensor<128x2048xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x2048xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_104 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_104_matmul_128x64x2048_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_104_matmul_128x64x2048_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 34820352, umax = 34820352, udiv = 34820352>, <umin = 26269440, umax = 26269440, udiv = 26269440>, <umin = 26693888, umax = 26693888, udiv = 26693888>], 
              %4[<umin = 24534272, umax = 24534272, udiv = 24534272>, <umin = 14048512, umax = 14048512, udiv = 14048512>, <umin = 3349760, umax = 3349760, udiv = 3349760>], 
              %5[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 23710464, umax = 23710464, udiv = 23710464>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x2048xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [128, 2048], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x2048xf32>> -> tensor<128x2048xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf16>> -> tensor<2048x64xf16>
          %12 = tensor.empty() : tensor<128x64xf16>
          %13 = tensor.empty() : tensor<128x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<128x64xf32>) -> tensor<128x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<128x2048xf32>, tensor<2048x64xf16>) outs(%14 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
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
              %2[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 23710464, umax = 23710464, udiv = 23710464>], 
              %3[<umin = 25152768, umax = 25152768, udiv = 25152768>, <umin = 23086848, umax = 23086848, udiv = 23086848>, <umin = 3706112, umax = 3706112, udiv = 3706112>]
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
      hal.executable.export public @main_dispatch_106_matmul_2048x64x128_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_106_matmul_2048x64x128_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 33771776, umax = 33771776, udiv = 33771776>, <umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 25645312, umax = 25645312, udiv = 25645312>], 
              %4[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 38912, umax = 38912, udiv = 38912>], 
              %5[<umin = 24534272, umax = 24534272, udiv = 24534272>, <umin = 23286016, umax = 23286016, udiv = 23286016>, <umin = 3349760, umax = 3349760, udiv = 3349760>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [2048, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x128xf32>> -> tensor<2048x128xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
          %12 = tensor.empty() : tensor<2048x64xf16>
          %13 = tensor.empty() : tensor<2048x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<2048x64xf32>) -> tensor<2048x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<2048x128xf32>, tensor<64x128xf16>) outs(%14 : tensor<2048x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<2048x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<2048x64xf32>) outs(%12 : tensor<2048x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<2048x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : tensor<2048x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_107 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_107_matvec_like_2048x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_107_matvec_like_2048x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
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
              %5[<umin = 24534272, umax = 24534272, udiv = 24534272>, <umin = 15359232, umax = 15359232, udiv = 15359232>, <umin = 23286016, umax = 23286016, udiv = 23286016>, <umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 3349760, umax = 3349760, udiv = 3349760>, <umin = 1465600, umax = 1465600, udiv = 1465600>], 
              %6[<umin = 22437120, umax = 22437120, udiv = 22437120>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 11689216, umax = 11689216, udiv = 11689216>, <umin = 2546944, umax = 2546944, udiv = 2546944>, <umin = 924928, umax = 924928, udiv = 924928>, <umin = 400640, umax = 400640, udiv = 400640>], 
              %7[<umin = 4783360, umax = 4783360, udiv = 4783360>, <umin = 4734208, umax = 4734208, udiv = 4734208>, <umin = 4717824, umax = 4717824, udiv = 4717824>, <umin = 4668672, umax = 4668672, udiv = 4668672>, <umin = 3341568, umax = 3341568, udiv = 3341568>, <umin = 1457408, umax = 1457408, udiv = 1457408>], 
              %8[<umin = 4775168, umax = 4775168, udiv = 4775168>, <umin = 4726016, umax = 4726016, udiv = 4726016>, <umin = 4709632, umax = 4709632, udiv = 4709632>, <umin = 4660480, umax = 4660480, udiv = 4660480>, <umin = 3333376, umax = 3333376, udiv = 3333376>, <umin = 1449216, umax = 1449216, udiv = 1449216>], 
              %9[<umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 22961408, umax = 22961408, udiv = 22961408>, <umin = 14048512, umax = 14048512, udiv = 14048512>, <umin = 25483008, umax = 25483008, udiv = 25483008>, <umin = 4036352, umax = 4036352, udiv = 4036352>, <umin = 1727744, umax = 1727744, udiv = 1727744>]
            : index, index, index, index, index
          %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf16>>
          %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
          %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf16>> -> tensor<2048x64xf16>
          %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
          %18 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>> -> tensor<2048xf32>
          %19 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0], sizes = [2048], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048xf32>> -> tensor<2048xf32>
          %20 = tensor.empty() : tensor<2048x64xf32>
          %21 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%16 : tensor<2048x64xf16>) outs(%20 : tensor<2048x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f16, %out: f32):
            %26 = arith.extf %in : f16 to f32
            linalg.yield %26 : f32
          } -> tensor<2048x64xf32>
          %22 = tensor.empty() : tensor<2048xf32>
          %23 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%22 : tensor<2048xf32>) -> tensor<2048xf32>
          %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%17, %21 : tensor<2048x64xf32>, tensor<2048x64xf32>) outs(%23 : tensor<2048xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_3: f32, %out: f32):
            %26 = arith.mulf %in, %in_3 : f32
            %27 = arith.addf %out, %26 : f32
            linalg.yield %27 : f32
          } -> tensor<2048xf32>
          %25 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%21, %18, %24, %19, %17 : tensor<2048x64xf32>, tensor<2048xf32>, tensor<2048xf32>, tensor<2048xf32>, tensor<2048x64xf32>) outs(%20 : tensor<2048x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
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
          } -> tensor<2048x64xf32>
          iree_tensor_ext.dispatch.tensor.store %25, %15, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : tensor<2048x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_108 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_108_reduction_2048x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_108_reduction_2048x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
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
              %4[<umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 22961408, umax = 22961408, udiv = 22961408>, <umin = 14048512, umax = 14048512, udiv = 14048512>, <umin = 25483008, umax = 25483008, udiv = 25483008>, <umin = 4036352, umax = 4036352, udiv = 4036352>], 
              %5[<umin = 23747840, umax = 23747840, udiv = 23747840>, <umin = 22437120, umax = 22437120, udiv = 22437120>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 11689216, umax = 11689216, udiv = 11689216>, <umin = 2546944, umax = 2546944, udiv = 2546944>], 
              %6[<umin = 22437120, umax = 22437120, udiv = 22437120>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 11689216, umax = 11689216, udiv = 11689216>, <umin = 2546944, umax = 2546944, udiv = 2546944>, <umin = 924928, umax = 924928, udiv = 924928>], 
              %7[<umin = 29252864, umax = 29252864, udiv = 29252864>, <umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 14572800, umax = 14572800, udiv = 14572800>, <umin = 26007296, umax = 26007296, udiv = 26007296>, <umin = 25645312, umax = 25645312, udiv = 25645312>]
            : index, index, index, index
          %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
          %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
          %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x2048xf32>>
          %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
          %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
          %15 = tensor.empty() : tensor<2048xf32>
          %16 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%15 : tensor<2048xf32>) -> tensor<2048xf32>
          %17 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%13 : tensor<2048x64xf32>) outs(%16 : tensor<2048xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %21 = arith.negf %in : f32
            %22 = arith.addf %out, %21 : f32
            linalg.yield %22 : f32
          } -> tensor<2048xf32>
          %18 = tensor.empty() : tensor<2048x64xf32>
          %19 = tensor.empty() : tensor<64x2048xf32>
          %20:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%14, %13, %17 : tensor<2048x64xf32>, tensor<2048x64xf32>, tensor<2048xf32>) outs(%18, %19 : tensor<2048x64xf32>, tensor<64x2048xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32, %out_3: f32):
            %21 = arith.divf %in_2, %cst_0 : f32
            %22 = arith.addf %21, %cst : f32
            %23 = arith.addf %in, %in_1 : f32
            %24 = arith.addf %23, %22 : f32
            linalg.yield %24, %24 : f32, f32
          } -> (tensor<2048x64xf32>, tensor<64x2048xf32>)
          iree_tensor_ext.dispatch.tensor.store %20#0, %11, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : tensor<2048x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          iree_tensor_ext.dispatch.tensor.store %20#1, %12, offsets = [0, 0], sizes = [64, 2048], strides = [1, 1] : tensor<64x2048xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x2048xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_109 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_109_matmul_64x64x2048_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_109_matmul_64x64x2048_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 29252864, umax = 29252864, udiv = 29252864>, <umin = 14572800, umax = 14572800, udiv = 14572800>, <umin = 25645312, umax = 25645312, udiv = 25645312>], 
              %4[<umin = 24272128, umax = 24272128, udiv = 24272128>, <umin = 13786368, umax = 13786368, udiv = 13786368>, <umin = 3071232, umax = 3071232, udiv = 3071232>], 
              %5[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 23710464, umax = 23710464, udiv = 23710464>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x2048xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [64, 2048], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x2048xf32>> -> tensor<64x2048xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf16>> -> tensor<2048x64xf16>
          %12 = tensor.empty() : tensor<64x64xf16>
          %13 = tensor.empty() : tensor<64x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<64x64xf32>) -> tensor<64x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x2048xf32>, tensor<2048x64xf16>) outs(%14 : tensor<64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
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
              %2[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 23710464, umax = 23710464, udiv = 23710464>], 
              %3[<umin = 24087808, umax = 24087808, udiv = 24087808>, <umin = 23494912, umax = 23494912, udiv = 23494912>, <umin = 2624768, umax = 2624768, udiv = 2624768>]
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
      hal.executable.export public @main_dispatch_111_matmul_2048x64x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_111_matmul_2048x64x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 22437120, umax = 22437120, udiv = 22437120>, <umin = 11689216, umax = 11689216, udiv = 11689216>, <umin = 924928, umax = 924928, udiv = 924928>], 
              %4[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 96256, umax = 96256, udiv = 96256>, <umin = 30720, umax = 30720, udiv = 30720>], 
              %5[<umin = 24172288, umax = 24172288, udiv = 24172288>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 2971392, umax = 2971392, udiv = 2971392>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
          %12 = tensor.empty() : tensor<2048x64xf16>
          %13 = tensor.empty() : tensor<2048x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<2048x64xf32>) -> tensor<2048x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<2048x64xf32>, tensor<64x64xf16>) outs(%14 : tensor<2048x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<2048x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<2048x64xf32>) outs(%12 : tensor<2048x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<2048x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : tensor<2048x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_112 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_112_transpose_32x64x4x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_112_transpose_32x64x4x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 24172288, umax = 24172288, udiv = 24172288>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 2971392, umax = 2971392, udiv = 2971392>], 
              %3[<umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 13524224, umax = 13524224, udiv = 13524224>, <umin = 4036352, umax = 4036352, udiv = 4036352>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x4x16xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4x64x16xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [32, 64, 4, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x4x16xf16>> -> tensor<32x64x4x16xf16>
          %8 = tensor.empty() : tensor<32x4x64x16xf32>
          %9 = tensor.empty() : tensor<32x64x4x16xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<32x64x4x16xf16>) outs(%9 : tensor<32x64x4x16xf32>) {
          ^bb0(%in: f16, %out: f32):
            %12 = arith.extf %in : f16 to f32
            linalg.yield %12 : f32
          } -> tensor<32x64x4x16xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%10 : tensor<32x64x4x16xf32>) outs(%8 : tensor<32x4x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<32x4x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %11, %6, offsets = [0, 0, 0, 0], sizes = [32, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<32x4x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_113 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_113_transpose_32x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_113_transpose_32x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 24172288, umax = 24172288, udiv = 24172288>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 2971392, umax = 2971392, udiv = 2971392>], 
              %3[<umin = 29252864, umax = 29252864, udiv = 29252864>, <umin = 14048512, umax = 14048512, udiv = 14048512>, <umin = 25645312, umax = 25645312, udiv = 25645312>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x64xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [32, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64x64xf16>> -> tensor<32x64x64xf16>
          %8 = tensor.empty() : tensor<32x64x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%7 : tensor<32x64x64xf16>) outs(%8 : tensor<32x64x64xf32>) {
          ^bb0(%in: f16, %out: f32):
            %11 = arith.extf %in : f16 to f32
            linalg.yield %11 : f32
          } -> tensor<32x64x64xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%9 : tensor<32x64x64xf32>) outs(%8 : tensor<32x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 64], [1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<32x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %10, %6, offsets = [0, 0, 0], sizes = [32, 64, 64], strides = [1, 1, 1] : tensor<32x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_114 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_114_batch_matmul_128x16x64x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_114_batch_matmul_128x16x64x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 29252864, umax = 29252864, udiv = 29252864>, <umin = 14048512, umax = 14048512, udiv = 14048512>, <umin = 25645312, umax = 25645312, udiv = 25645312>], 
              %4[<umin = 28204288, umax = 28204288, udiv = 28204288>, <umin = 17718528, umax = 17718528, udiv = 17718528>, <umin = 6970624, umax = 6970624, udiv = 6970624>], 
              %5[<umin = 25745152, umax = 25745152, udiv = 25745152>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 4560640, umax = 4560640, udiv = 4560640>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x16x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [128, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16x64xf32>> -> tensor<128x16x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf16>> -> tensor<128x64x64xf16>
          %12 = tensor.empty() : tensor<128x16x64xf16>
          %13 = tensor.empty() : tensor<128x16x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<128x16x64xf32>) -> tensor<128x16x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<128x16x64xf32>, tensor<128x64x64xf16>) outs(%14 : tensor<128x16x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 8, 32], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<128x16x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%15 : tensor<128x16x64xf32>) outs(%12 : tensor<128x16x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<128x16x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0, 0], sizes = [128, 16, 64], strides = [1, 1, 1] : tensor<128x16x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x16x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_116 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_116_batch_matmul_128x64x64x16_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_116_batch_matmul_128x64x64x16_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 13524224, umax = 13524224, udiv = 13524224>, <umin = 4036352, umax = 4036352, udiv = 4036352>], 
              %4[<umin = 24172288, umax = 24172288, udiv = 24172288>, <umin = 14572800, umax = 14572800, udiv = 14572800>, <umin = 2971392, umax = 2971392, udiv = 2971392>], 
              %5[<umin = 28204288, umax = 28204288, udiv = 28204288>, <umin = 17718528, umax = 17718528, udiv = 17718528>, <umin = 25645312, umax = 25645312, udiv = 25645312>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x16xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [128, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x16xf32>> -> tensor<128x64x16xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [128, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16x64xf16>> -> tensor<128x16x64xf16>
          %12 = tensor.empty() : tensor<128x64x64xf16>
          %13 = tensor.empty() : tensor<128x64x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<128x64x64xf32>) -> tensor<128x64x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<128x64x16xf32>, tensor<128x16x64xf16>) outs(%14 : tensor<128x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 8, 32], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<128x64x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%15 : tensor<128x64x64xf32>) outs(%12 : tensor<128x64x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<128x64x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : tensor<128x64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_117 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_117_elementwise_transpose_128x16x64_f16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_117_elementwise_transpose_128x16x64_f16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 25745152, umax = 25745152, udiv = 25745152>, <umin = 13262080, umax = 13262080, udiv = 13262080>, <umin = 4560640, umax = 4560640, udiv = 4560640>], 
              %3[<umin = 30301440, umax = 30301440, udiv = 30301440>, <umin = 19815680, umax = 19815680, udiv = 19815680>, <umin = 27742464, umax = 27742464, udiv = 27742464>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16x64xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x16xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [128, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x16x64xf16>> -> tensor<128x16x64xf16>
          %8 = tensor.empty() : tensor<128x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%7 : tensor<128x16x64xf16>) outs(%8 : tensor<128x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 64], [1, 1, 4]]>} {
          ^bb0(%in: f16, %out: f32):
            %10 = arith.extf %in : f16 to f32
            linalg.yield %10 : f32
          } -> tensor<128x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0], sizes = [128, 64, 16], strides = [1, 1, 1] : tensor<128x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_118 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_118_elementwise_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_118_elementwise_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 1.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 28204288, umax = 28204288, udiv = 28204288>, <umin = 17718528, umax = 17718528, udiv = 17718528>, <umin = 25645312, umax = 25645312, udiv = 25645312>], 
              %4[<umin = 4742400, umax = 4742400, udiv = 4742400>, <umin = 4676864, umax = 4676864, udiv = 4676864>, <umin = 2514176, umax = 2514176, udiv = 2514176>], 
              %5[<umin = 30825728, umax = 30825728, udiv = 30825728>, <umin = 13524224, umax = 13524224, udiv = 13524224>, <umin = 28266752, umax = 28266752, udiv = 28266752>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>> -> tensor<8192x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [8192], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>> -> tensor<8192xf32>
          %12 = tensor.empty() : tensor<8192x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10 : tensor<8192x64xf16>) outs(%12 : tensor<8192x64xf32>) {
          ^bb0(%in: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            linalg.yield %15 : f32
          } -> tensor<8192x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%13, %11 : tensor<8192x64xf32>, tensor<8192xf32>) outs(%12 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %15 = arith.mulf %in_0, %in_0 : f32
            %16 = arith.divf %cst, %15 : f32
            %17 = arith.mulf %in, %16 : f32
            linalg.yield %17 : f32
          } -> tensor<8192x64xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_119 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_119_matvec_like_128x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_119_matvec_like_128x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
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
              %6[<umin = 28204288, umax = 28204288, udiv = 28204288>, <umin = 17718528, umax = 17718528, udiv = 17718528>, <umin = 25645312, umax = 25645312, udiv = 25645312>], 
              %7[<umin = 30825728, umax = 30825728, udiv = 30825728>, <umin = 13524224, umax = 13524224, udiv = 13524224>, <umin = 28266752, umax = 28266752, udiv = 28266752>], 
              %8[<umin = 26107136, umax = 26107136, udiv = 26107136>, <umin = 15621376, umax = 15621376, udiv = 15621376>, <umin = 4873472, umax = 4873472, udiv = 4873472>], 
              %9[<umin = 4742400, umax = 4742400, udiv = 4742400>, <umin = 4676864, umax = 4676864, udiv = 4676864>, <umin = 2514176, umax = 2514176, udiv = 2514176>], 
              %10[<umin = 33771776, umax = 33771776, udiv = 33771776>, <umin = 20339968, umax = 20339968, udiv = 20339968>, <umin = 30363904, umax = 30363904, udiv = 30363904>], 
              %11[<umin = 35868928, umax = 35868928, udiv = 35868928>, <umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 6970624, umax = 6970624, udiv = 6970624>]
            : index, index, index, index, index, index
          %13 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf16>>
          %14 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>>
          %16 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>>
          %17 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%12#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf32>>
          %18 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%12#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf32>>
          %19 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf16>> -> tensor<128x64x64xf16>
          %20 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>> -> tensor<128x64x64xf32>
          %21 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>> -> tensor<128x64x64xf32>
          %22 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>> -> tensor<128x64xf32>
          %23 = tensor.empty() : tensor<128x64x64xf32>
          %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%19 : tensor<128x64x64xf16>) outs(%23 : tensor<128x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f16, %out: f32):
            %29 = arith.extf %in : f16 to f32
            linalg.yield %29 : f32
          } -> tensor<128x64x64xf32>
          %25 = tensor.empty() : tensor<128x64xf32>
          %26 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst_0 : f32) outs(%25 : tensor<128x64xf32>) -> tensor<128x64xf32>
          %27 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%20, %21 : tensor<128x64x64xf32>, tensor<128x64x64xf32>) outs(%26 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %29 = arith.mulf %in, %in_1 : f32
            %30 = arith.addf %out, %29 : f32
            linalg.yield %30 : f32
          } -> tensor<128x64xf32>
          %28:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%24, %22, %27, %21 : tensor<128x64x64xf32>, tensor<128x64xf32>, tensor<128x64xf32>, tensor<128x64x64xf32>) outs(%23, %23 : tensor<128x64x64xf32>, tensor<128x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %in_3: f32, %out: f32, %out_4: f32):
            %29 = arith.negf %in_2 : f32
            %30 = arith.addf %29, %cst_0 : f32
            %31 = arith.divf %in, %in_1 : f32
            %32 = arith.addf %31, %30 : f32
            %33 = arith.mulf %32, %in_3 : f32
            %34 = arith.divf %33, %cst : f32
            linalg.yield %34, %34 : f32, f32
          } -> (tensor<128x64x64xf32>, tensor<128x64x64xf32>)
          iree_tensor_ext.dispatch.tensor.store %28#0, %17, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : tensor<128x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf32>>
          iree_tensor_ext.dispatch.tensor.store %28#1, %18, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : tensor<128x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_120 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_120_batch_matmul_128x64x16x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_120_batch_matmul_128x64x16x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 35868928, umax = 35868928, udiv = 35868928>, <umin = 33771776, umax = 33771776, udiv = 33771776>, <umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 20339968, umax = 20339968, udiv = 20339968>, <umin = 6970624, umax = 6970624, udiv = 6970624>, <umin = 30363904, umax = 30363904, udiv = 30363904>], 
              %4[<umin = 22961408, umax = 22961408, udiv = 22961408>, <umin = 23223552, umax = 23223552, udiv = 23223552>, <umin = 12475648, umax = 12475648, udiv = 12475648>, <umin = 12737792, umax = 12737792, udiv = 12737792>, <umin = 1727744, umax = 1727744, udiv = 1727744>, <umin = 1989888, umax = 1989888, udiv = 1989888>], 
              %5[<umin = 23485696, umax = 23485696, udiv = 23485696>, <umin = 22961408, umax = 22961408, udiv = 22961408>, <umin = 27318016, umax = 27318016, udiv = 27318016>, <umin = 12475648, umax = 12475648, udiv = 12475648>, <umin = 2252032, umax = 2252032, udiv = 2252032>, <umin = 1727744, umax = 1727744, udiv = 1727744>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x16xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x16xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>> -> tensor<128x64x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [128, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x16xf16>> -> tensor<128x64x16xf16>
          %12 = tensor.empty() : tensor<128x64x16xf16>
          %13 = tensor.empty() : tensor<128x64x16xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<128x64x16xf32>) -> tensor<128x64x16xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<128x64x64xf32>, tensor<128x64x16xf16>) outs(%14 : tensor<128x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 16, 16], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<128x64x16xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%15 : tensor<128x64x16xf32>) outs(%12 : tensor<128x64x16xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<128x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0, 0], sizes = [128, 64, 16], strides = [1, 1, 1] : tensor<128x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_121 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_121_elementwise_131072_f16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_121_elementwise_131072_f16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 23485696, umax = 23485696, udiv = 23485696>, <umin = 22961408, umax = 22961408, udiv = 22961408>, <umin = 27318016, umax = 27318016, udiv = 27318016>, <umin = 12475648, umax = 12475648, udiv = 12475648>, <umin = 2252032, umax = 2252032, udiv = 2252032>, <umin = 1727744, umax = 1727744, udiv = 1727744>], 
              %3[<umin = 31350016, umax = 31350016, udiv = 31350016>, <umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 28104448, umax = 28104448, udiv = 28104448>, <umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 28791040, umax = 28791040, udiv = 28791040>, <umin = 4036352, umax = 4036352, udiv = 4036352>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [131072], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf16>> -> tensor<131072xf16>
          %8 = tensor.empty() : tensor<131072xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%7 : tensor<131072xf16>) outs(%8 : tensor<131072xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[64], [4]]>} {
          ^bb0(%in: f16, %out: f32):
            %10 = arith.extf %in : f16 to f32
            linalg.yield %10 : f32
          } -> tensor<131072xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0], sizes = [131072], strides = [1] : tensor<131072xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_124 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_124_elementwise_transpose_3x32x4x64x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_124_elementwise_transpose_3x32x4x64x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [16, 1, 1]>} {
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
              %5[<umin = 29252864, umax = 29252864, udiv = 29252864>, <umin = 18767104, umax = 18767104, udiv = 18767104>, <umin = 26693888, umax = 26693888, udiv = 26693888>], 
              %6[<umin = 30825728, umax = 30825728, udiv = 30825728>, <umin = 27580160, umax = 27580160, udiv = 27580160>, <umin = 28266752, umax = 28266752, udiv = 28266752>], 
              %7[<umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 4036352, umax = 4036352, udiv = 4036352>], 
              %8[<umin = 26793728, umax = 26793728, udiv = 26793728>, <umin = 20339968, umax = 20339968, udiv = 20339968>, <umin = 29839616, umax = 29839616, udiv = 29839616>], 
              %9[<umin = 33771776, umax = 33771776, udiv = 33771776>, <umin = 29153024, umax = 29153024, udiv = 29153024>, <umin = 5609216, umax = 5609216, udiv = 5609216>]
            : index, index, index, index, index
          %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x32x4x64x16xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x32x4x64x16xf32>>
          %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x32x4x64x16xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64x3x4x16xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x4x16x32x64xf32>>
          %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0, 0, 0, 0], sizes = [3, 32, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x32x4x64x16xf32>> -> tensor<3x32x4x64x16xf32>
          %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0, 0, 0, 0], sizes = [3, 32, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x32x4x64x16xf32>> -> tensor<3x32x4x64x16xf32>
          %18 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0, 0, 0, 0], sizes = [3, 32, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x32x4x64x16xf32>> -> tensor<3x32x4x64x16xf32>
          %19 = tensor.empty() : tensor<3x4x16x32x64xf32>
          %20 = tensor.empty() : tensor<32x64x3x4x16xf32>
          %21:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d1, d3, d0, d2, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%16, %17, %18 : tensor<3x32x4x64x16xf32>, tensor<3x32x4x64x16xf32>, tensor<3x32x4x64x16xf32>) outs(%20, %19 : tensor<32x64x3x4x16xf32>, tensor<3x4x16x32x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[0, 0, 1, 1, 16], [0, 0, 1, 1, 1]]>} {
          ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32, %out_2: f32):
            %22 = arith.addf %in, %in_0 : f32
            %23 = arith.addf %22, %in_1 : f32
            linalg.yield %23, %23 : f32, f32
          } -> (tensor<32x64x3x4x16xf32>, tensor<3x4x16x32x64xf32>)
          iree_tensor_ext.dispatch.tensor.store %21#0, %14, offsets = [0, 0, 0, 0, 0], sizes = [32, 64, 3, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<32x64x3x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64x3x4x16xf32>>
          iree_tensor_ext.dispatch.tensor.store %21#1, %15, offsets = [0, 0, 0, 0, 0], sizes = [3, 4, 16, 32, 64], strides = [1, 1, 1, 1, 1] : tensor<3x4x16x32x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x4x16x32x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_125 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_125_matmul_192x64x2048_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_125_matmul_192x64x2048_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 33771776, umax = 33771776, udiv = 33771776>, <umin = 29153024, umax = 29153024, udiv = 29153024>, <umin = 5609216, umax = 5609216, udiv = 5609216>], 
              %4[<umin = 15359232, umax = 15359232, udiv = 15359232>, <umin = 12213504, umax = 12213504, udiv = 12213504>, <umin = 1465600, umax = 1465600, udiv = 1465600>], 
              %5[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 23710464, umax = 23710464, udiv = 23710464>, <umin = 23710464, umax = 23710464, udiv = 23710464>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x2048xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [192, 2048], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x2048xf32>> -> tensor<192x2048xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf16>> -> tensor<2048x64xf16>
          %12 = tensor.empty() : tensor<192x64xf16>
          %13 = tensor.empty() : tensor<192x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<192x64xf32>) -> tensor<192x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<192x2048xf32>, tensor<2048x64xf16>) outs(%14 : tensor<192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[12, 32], [6, 4], [0, 0, 4]]>} {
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
              %2[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 23710464, umax = 23710464, udiv = 23710464>, <umin = 23710464, umax = 23710464, udiv = 23710464>], 
              %3[<umin = 24463104, umax = 24463104, udiv = 24463104>, <umin = 22072576, umax = 22072576, udiv = 22072576>, <umin = 3000064, umax = 3000064, udiv = 3000064>]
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
      hal.executable.export public @main_dispatch_127_matmul_2048x64x192_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_127_matmul_2048x64x192_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 26793728, umax = 26793728, udiv = 26793728>, <umin = 20339968, umax = 20339968, udiv = 20339968>, <umin = 29839616, umax = 29839616, udiv = 29839616>], 
              %4[<umin = 137216, umax = 137216, udiv = 137216>, <umin = 71680, umax = 71680, udiv = 71680>, <umin = 6144, umax = 6144, udiv = 6144>], 
              %5[<umin = 15359232, umax = 15359232, udiv = 15359232>, <umin = 25220864, umax = 25220864, udiv = 25220864>, <umin = 1465600, umax = 1465600, udiv = 1465600>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x192xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [2048, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x192xf32>> -> tensor<2048x192xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>> -> tensor<64x192xf16>
          %12 = tensor.empty() : tensor<2048x64xf16>
          %13 = tensor.empty() : tensor<2048x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<2048x64xf32>) -> tensor<2048x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<2048x192xf32>, tensor<64x192xf16>) outs(%14 : tensor<2048x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<2048x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<2048x64xf32>) outs(%12 : tensor<2048x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<2048x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : tensor<2048x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_187 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_187_reduction_2048x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_187_reduction_2048x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %c1727744 = arith.constant 1727744 : index
          %c924928 = arith.constant 924928 : index
          %c400640 = arith.constant 400640 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1727744) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c924928) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c400640) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
          %5 = tensor.empty() : tensor<2048xf32>
          %6 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_0 : f32) outs(%5 : tensor<2048xf32>) -> tensor<2048xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3 : tensor<2048x64xf32>) outs(%6 : tensor<2048xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %10 = arith.negf %in : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<2048xf32>
          %8 = tensor.empty() : tensor<2048x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4, %3, %7 : tensor<2048x64xf32>, tensor<2048x64xf32>, tensor<2048xf32>) outs(%8 : tensor<2048x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32):
            %10 = arith.divf %in_2, %cst : f32
            %11 = arith.addf %10, %cst_0 : f32
            %12 = arith.addf %in, %in_1 : f32
            %13 = arith.addf %12, %11 : f32
            linalg.yield %13 : f32
          } -> tensor<2048x64xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : tensor<2048x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<2048x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_188 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_188_reduction_4096x32_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_188_reduction_4096x32_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c400640 = arith.constant 400640 : index
          %c25657600 = arith.constant 25657600 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c400640) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x4096xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c25657600) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [32, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x4096xf32>> -> tensor<32x4096xf32>
          %3 = tensor.empty() : tensor<4096xf32>
          %4 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 32]]>} ins(%cst : f32) outs(%3 : tensor<4096xf32>) -> tensor<4096xf32>
          %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%2 : tensor<32x4096xf32>) outs(%4 : tensor<4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 32]]>} {
          ^bb0(%in: f32, %out: f32):
            %7 = arith.addf %out, %in : f32
            linalg.yield %7 : f32
          } -> tensor<4096xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%5 : tensor<4096xf32>) outs(%3 : tensor<4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 32]]>} {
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
      hal.executable.export public @main_dispatch_189_transpose_2048x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_189_transpose_2048x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c400640 = arith.constant 400640 : index
          %c924928 = arith.constant 924928 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c400640) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c924928) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x2048xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [2048, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x64xf32>> -> tensor<2048x64xf32>
          %3 = tensor.empty() : tensor<64x2048xf32>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<2048x64xf32>) outs(%3 : tensor<64x2048xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<64x2048xf32>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [64, 2048], strides = [1, 1] : tensor<64x2048xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x2048xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_190 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_190_matmul_64x48x2048_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_190_matmul_64x48x2048_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c924928 = arith.constant 924928 : index
          %c204032 = arith.constant 204032 : index
          %c23710464 = arith.constant 23710464 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c924928) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x2048xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c204032) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x48xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c23710464) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x48xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 2048], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x2048xf32>> -> tensor<64x2048xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [2048, 48], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2048x48xf16>> -> tensor<2048x48xf16>
          %5 = tensor.empty() : tensor<64x48xf16>
          %6 = tensor.empty() : tensor<64x48xf32>
          %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<64x48xf32>) -> tensor<64x48xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<64x2048xf32>, tensor<2048x48xf16>) outs(%7 : tensor<64x48xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16, 16], [4, 4], [0, 0, 4]]>} {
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
          %c23710464 = arith.constant 23710464 : index
          %c400640 = arith.constant 400640 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c23710464) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x48xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c400640) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<48x64xf32>>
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
          %c32922880 = arith.constant 32922880 : index
          %c33347328 = arith.constant 33347328 : index
          %c24796416 = arith.constant 24796416 : index
          %c23747840 = arith.constant 23747840 : index
          %c24172288 = arith.constant 24172288 : index
          %c22437120 = arith.constant 22437120 : index
          %c22861568 = arith.constant 22861568 : index
          %c23286016 = arith.constant 23286016 : index
          %c21912832 = arith.constant 21912832 : index
          %c25220864 = arith.constant 25220864 : index
          %c3611904 = arith.constant 3611904 : index
          %c2546944 = arith.constant 2546944 : index
          %c2971392 = arith.constant 2971392 : index
          %c25645312 = arith.constant 25645312 : index
          %c400640 = arith.constant 400640 : index
          %c64 = arith.constant 64 : index
          %c424512 = arith.constant 424512 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c32922880) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c33347328) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c24796416) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %5 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c23747840) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %6 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c24172288) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %7 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c22437120) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %8 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c22861568) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %9 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c23286016) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %10 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c21912832) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %11 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c25220864) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %12 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c3611904) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %13 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c2546944) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %14 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c2971392) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %15 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c25645312) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %16 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c400640) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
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
  util.func public @main(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view, %arg2: !hal.buffer_view, %arg3: !hal.buffer_view) -> (!hal.buffer_view, !hal.buffer_view, !hal.buffer_view) attributes {iree.abi.stub, iree.reflection = {iree.abi.declaration = "sync func @main(%input0: tensor<106112xf32>, %input1: tensor<106112xf32>, %input2: tensor<32x32x32x3xi8> {iree.abi.encoding = tensor<32x32x32x3xui8>}, %input3: tensor<32xi32>) -> (%output0: tensor<106112xf32>, %output1: tensor<106112xf32>, %output2: tensor<f32>)"}} {
    %c0 = arith.constant 0 : index
    %c37966080 = arith.constant 37966080 : index
    %c28266752 = arith.constant 28266752 : index
    %c2971392 = arith.constant 2971392 : index
    %c4036352 = arith.constant 4036352 : index
    %c26693888 = arith.constant 26693888 : index
    %c25645312 = arith.constant 25645312 : index
    %c27580160 = arith.constant 27580160 : index
    %c23286016 = arith.constant 23286016 : index
    %c22861568 = arith.constant 22861568 : index
    %c30825728 = arith.constant 30825728 : index
    %c24172288 = arith.constant 24172288 : index
    %c25220864 = arith.constant 25220864 : index
    %c33347328 = arith.constant 33347328 : index
    %c32922880 = arith.constant 32922880 : index
    %c29252864 = arith.constant 29252864 : index
    %c24796416 = arith.constant 24796416 : index
    %c23747840 = arith.constant 23747840 : index
    %c22437120 = arith.constant 22437120 : index
    %c21912832 = arith.constant 21912832 : index
    %c18767104 = arith.constant 18767104 : index
    %c3611904 = arith.constant 3611904 : index
    %c2546944 = arith.constant 2546944 : index
    %c400640 = arith.constant 400640 : index
    %c848960 = arith.constant 848960 : index
    %c424512 = arith.constant 424512 : index
    %c64 = arith.constant 64 : index
    %c106112 = arith.constant 106112 : index
    %c32 = arith.constant 32 : index
    %c3 = arith.constant 3 : index
    %c0_i8 = arith.constant 0 : i8
    %c424448 = arith.constant 424448 : index
    %c98304 = arith.constant 98304 : index
    %c128 = arith.constant 128 : index
    %c1572864 = arith.constant 1572864 : index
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
    %c400640_i32 = arith.constant 400640 : i32
    %c924928_i32 = arith.constant 924928 : i32
    %c1449216_i32 = arith.constant 1449216 : i32
    %c1457408_i32 = arith.constant 1457408 : i32
    %c1465600_i32 = arith.constant 1465600 : i32
    %c1727744_i32 = arith.constant 1727744 : i32
    %c3300608_i32 = arith.constant 3300608 : i32
    %c1989888_i32 = arith.constant 1989888 : i32
    %c2252032_i32 = arith.constant 2252032 : i32
    %c2514176_i32 = arith.constant 2514176 : i32
    %c2776320_i32 = arith.constant 2776320 : i32
    %c4873472_i32 = arith.constant 4873472 : i32
    %c6970624_i32 = arith.constant 6970624 : i32
    %c2546944_i32 = arith.constant 2546944 : i32
    %c3071232_i32 = arith.constant 3071232 : i32
    %c3333376_i32 = arith.constant 3333376 : i32
    %c3341568_i32 = arith.constant 3341568 : i32
    %c3349760_i32 = arith.constant 3349760 : i32
    %c3611904_i32 = arith.constant 3611904 : i32
    %c8019200_i32 = arith.constant 8019200 : i32
    %c9067776_i32 = arith.constant 9067776 : i32
    %c10116352_i32 = arith.constant 10116352 : i32
    %c11164928_i32 = arith.constant 11164928 : i32
    %c11689216_i32 = arith.constant 11689216 : i32
    %c4660480_i32 = arith.constant 4660480 : i32
    %c4668672_i32 = arith.constant 4668672 : i32
    %c12213504_i32 = arith.constant 12213504 : i32
    %c12475648_i32 = arith.constant 12475648 : i32
    %c14048512_i32 = arith.constant 14048512 : i32
    %c12737792_i32 = arith.constant 12737792 : i32
    %c12999936_i32 = arith.constant 12999936 : i32
    %c13262080_i32 = arith.constant 13262080 : i32
    %c13524224_i32 = arith.constant 13524224 : i32
    %c15621376_i32 = arith.constant 15621376 : i32
    %c4676864_i32 = arith.constant 4676864 : i32
    %c17718528_i32 = arith.constant 17718528 : i32
    %c13786368_i32 = arith.constant 13786368 : i32
    %c4709632_i32 = arith.constant 4709632 : i32
    %c4717824_i32 = arith.constant 4717824 : i32
    %c14310656_i32 = arith.constant 14310656 : i32
    %c18767104_i32 = arith.constant 18767104 : i32
    %c19815680_i32 = arith.constant 19815680 : i32
    %c20864256_i32 = arith.constant 20864256 : i32
    %c21912832_i32 = arith.constant 21912832 : i32
    %c22437120_i32 = arith.constant 22437120 : i32
    %c4726016_i32 = arith.constant 4726016 : i32
    %c4734208_i32 = arith.constant 4734208 : i32
    %c15359232_i32 = arith.constant 15359232 : i32
    %c22961408_i32 = arith.constant 22961408 : i32
    %c24534272_i32 = arith.constant 24534272 : i32
    %c23223552_i32 = arith.constant 23223552 : i32
    %c23485696_i32 = arith.constant 23485696 : i32
    %c23747840_i32 = arith.constant 23747840 : i32
    %c24009984_i32 = arith.constant 24009984 : i32
    %c26107136_i32 = arith.constant 26107136 : i32
    %c4742400_i32 = arith.constant 4742400 : i32
    %c28204288_i32 = arith.constant 28204288 : i32
    %c24272128_i32 = arith.constant 24272128 : i32
    %c4775168_i32 = arith.constant 4775168 : i32
    %c4783360_i32 = arith.constant 4783360 : i32
    %c24796416_i32 = arith.constant 24796416 : i32
    %c29252864_i32 = arith.constant 29252864 : i32
    %c30301440_i32 = arith.constant 30301440 : i32
    %c31350016_i32 = arith.constant 31350016 : i32
    %c32398592_i32 = arith.constant 32398592 : i32
    %c32922880_i32 = arith.constant 32922880 : i32
    %c4791552_i32 = arith.constant 4791552 : i32
    %c4799744_i32 = arith.constant 4799744 : i32
    %c33871616_i32 = arith.constant 33871616 : i32
    %c33736448_i32 = arith.constant 33736448 : i32
    %c33771776_i32 = arith.constant 33771776 : i32
    %c34820352_i32 = arith.constant 34820352 : i32
    %c25152768_i32 = arith.constant 25152768 : i32
    %c25220864_i32 = arith.constant 25220864 : i32
    %c24087808_i32 = arith.constant 24087808 : i32
    %c24172288_i32 = arith.constant 24172288 : i32
    %c25745152_i32 = arith.constant 25745152 : i32
    %c30825728_i32 = arith.constant 30825728 : i32
    %c35868928_i32 = arith.constant 35868928 : i32
    %c26793728_i32 = arith.constant 26793728 : i32
    %c24463104_i32 = arith.constant 24463104 : i32
    %c22695168_i32 = arith.constant 22695168 : i32
    %c26269440_i32 = arith.constant 26269440 : i32
    %c23086848_i32 = arith.constant 23086848 : i32
    %c23286016_i32 = arith.constant 23286016 : i32
    %c14572800_i32 = arith.constant 14572800 : i32
    %c23494912_i32 = arith.constant 23494912 : i32
    %c20339968_i32 = arith.constant 20339968 : i32
    %c27318016_i32 = arith.constant 27318016 : i32
    %c28104448_i32 = arith.constant 28104448 : i32
    %c27580160_i32 = arith.constant 27580160 : i32
    %c29153024_i32 = arith.constant 29153024 : i32
    %c23710464_i32 = arith.constant 23710464 : i32
    %c22072576_i32 = arith.constant 22072576 : i32
    %c25483008_i32 = arith.constant 25483008 : i32
    %c26007296_i32 = arith.constant 26007296 : i32
    %c25347840_i32 = arith.constant 25347840 : i32
    %c25645312_i32 = arith.constant 25645312 : i32
    %c26693888_i32 = arith.constant 26693888 : i32
    %c3706112_i32 = arith.constant 3706112 : i32
    %c4036352_i32 = arith.constant 4036352 : i32
    %c2624768_i32 = arith.constant 2624768 : i32
    %c2971392_i32 = arith.constant 2971392 : i32
    %c4560640_i32 = arith.constant 4560640 : i32
    %c27742464_i32 = arith.constant 27742464 : i32
    %c28266752_i32 = arith.constant 28266752 : i32
    %c30363904_i32 = arith.constant 30363904 : i32
    %c28791040_i32 = arith.constant 28791040 : i32
    %c29839616_i32 = arith.constant 29839616 : i32
    %c5609216_i32 = arith.constant 5609216 : i32
    %c3000064_i32 = arith.constant 3000064 : i32
    %__hoisted_tensor_f32 = util.global.load immutable @__hoisted_tensor_f32 : !stream.resource<constant>
    %element_type_f32 = hal.element_type<f32> : i32
    %dense_row_major = hal.encoding_type<dense_row_major> : i32
    hal.buffer_view.assert<%arg0 : !hal.buffer_view> message("input0") shape([%c106112]) type(%element_type_f32) encoding(%dense_row_major)
    %0 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg0 : !hal.buffer_view -> tensor<106112xf32> in !stream.resource<external>{%c424448}
    hal.buffer_view.assert<%arg1 : !hal.buffer_view> message("input1") shape([%c106112]) type(%element_type_f32) encoding(%dense_row_major)
    %1 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg1 : !hal.buffer_view -> tensor<106112xf32> in !stream.resource<external>{%c424448}
    %element_type_ui8 = hal.element_type<ui8> : i32
    hal.buffer_view.assert<%arg2 : !hal.buffer_view> message("input2") shape([%c32, %c32, %c32, %c3]) type(%element_type_ui8) encoding(%dense_row_major)
    %2 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg2 : !hal.buffer_view -> tensor<32x32x32x3xui8> in !stream.resource<external>{%c98304}
    %element_type_i32 = hal.element_type<i32> : i32
    hal.buffer_view.assert<%arg3 : !hal.buffer_view> message("input3") shape([%c32]) type(%element_type_i32) encoding(%dense_row_major)
    %3 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg3 : !hal.buffer_view -> tensor<32xi32> in !stream.resource<external>{%c128}
    %result, %result_timepoint = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<external>{%c848960} => !stream.timepoint
    %result_0, %result_timepoint_1 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<transient>{%c37966080} => !stream.timepoint
    %4 = stream.timepoint.join max(%result_timepoint, %result_timepoint_1) => !stream.timepoint
    %5 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%4) => with(%0 as %arg4: !stream.resource<external>{%c424448}, %2 as %arg5: !stream.resource<external>{%c98304}, %3 as %arg6: !stream.resource<external>{%c128}, %__hoisted_tensor_f32 as %arg7: !stream.resource<constant>{%c4}, %1 as %arg8: !stream.resource<external>{%c424448}, %result as %arg9: !stream.resource<external>{%c848960}, %result_0 as %arg10: !stream.resource<transient>{%c37966080}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_0::@vulkan_spirv_fb::@main_dispatch_0_elementwise_3072_f32xf16 {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_1::@vulkan_spirv_fb::@main_dispatch_1_elementwise_12288_f32xf16(%c28672_i32, %c6144_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_2::@vulkan_spirv_fb::@main_dispatch_2_elementwise_4096_f32xf16(%c77824_i32, %c30720_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c94208_i32, %c38912_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c126976_i32, %c55296_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_1::@vulkan_spirv_fb::@main_dispatch_1_elementwise_12288_f32xf16(%c159744_i32, %c71680_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_2::@vulkan_spirv_fb::@main_dispatch_2_elementwise_4096_f32xf16(%c208896_i32, %c96256_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c225280_i32, %c104448_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c258048_i32, %c120832_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_1::@vulkan_spirv_fb::@main_dispatch_1_elementwise_12288_f32xf16(%c290816_i32, %c137216_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_2::@vulkan_spirv_fb::@main_dispatch_2_elementwise_4096_f32xf16(%c339968_i32, %c161792_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c356352_i32, %c169984_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c389120_i32, %c186368_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_13::@vulkan_spirv_fb::@main_dispatch_13_elementwise_640_f32xf16 {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_14::@vulkan_spirv_fb::@main_dispatch_14_elementwise_transpose_256x4x8x12_i8xf16 {
          ro %arg5[%c0 for %c98304] : !stream.resource<external>{%c98304},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_15::@vulkan_spirv_fb::@main_dispatch_15_matmul_2048x64x48_f16xf16xf32 {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_16::@vulkan_spirv_fb::@main_dispatch_16_elementwise_32x4096_f32 {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_2048x64_f32(%c924928_i32, %c400640_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_2048x64_f32(%c400640_i32, %c1449216_i32, %c1457408_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_2048x64_f32xf32xf16(%c400640_i32, %c1457408_i32, %c1465600_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_matmul_2048x192x64_f16xf16xf32(%c1465600_i32, %c6144_i32, %c1727744_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_transpose_32x64x3x4x16_f32(%c1727744_i32, %c3300608_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@vulkan_spirv_fb::@main_dispatch_22_elementwise_32x4x64x16_f32xf16(%c3300608_i32, %c1727744_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_23::@vulkan_spirv_fb::@main_dispatch_23_elementwise_32x4x64x16_f32xf16(%c3300608_i32, %c1989888_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@vulkan_spirv_fb::@main_dispatch_24_elementwise_32x4x64x16_f32xf16(%c3300608_i32, %c2252032_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_128x64x16_f16(%c1989888_i32, %c2514176_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@vulkan_spirv_fb::@main_dispatch_26_batch_matmul_128x64x64x16_f16xf16xf32(%c1727744_i32, %c2514176_i32, %c2776320_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_27::@vulkan_spirv_fb::@main_dispatch_27_reduction_8192x64_f32(%c2776320_i32, %c4873472_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@vulkan_spirv_fb::@main_dispatch_28_reduction_8192x64_f32(%c4873472_i32, %c2514176_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_29::@vulkan_spirv_fb::@main_dispatch_29_softmax_32x4x64x64xf32_generic(%c2776320_i32, %c6970624_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@vulkan_spirv_fb::@main_dispatch_30_batch_matmul_128x64x16x64_f16xf16xf32(%c6970624_i32, %c2252032_i32, %c2546944_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_31::@vulkan_spirv_fb::@main_dispatch_31_elementwise_transpose_32x4x64x16_f32xf16(%c2546944_i32, %c3071232_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_32::@vulkan_spirv_fb::@main_dispatch_32_matmul_2048x64x64_f16xf16xf32(%c3071232_i32, %c30720_i32, %c924928_i32, %c2546944_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_2048x64_f32(%c2546944_i32, %c924928_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_2048x64_f32(%c924928_i32, %c3333376_i32, %c3341568_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_2048x64_f32xf32xf16(%c924928_i32, %c3341568_i32, %c3349760_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_36::@vulkan_spirv_fb::@main_dispatch_36_matmul_2048x128x64_f16xf16xf32(%c3349760_i32, %c38912_i32, %c3611904_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_37::@vulkan_spirv_fb::@main_dispatch_37_elementwise_262144_f32xf32xf32xf32xf16(%c3611904_i32, %c8019200_i32, %c9067776_i32, %c10116352_i32, %c11164928_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_38::@vulkan_spirv_fb::@main_dispatch_38_matmul_2048x64x128_f16xf16xf32(%c11164928_i32, %c55296_i32, %c2546944_i32, %c11689216_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_2048x64_f32(%c11689216_i32, %c2546944_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_2048x64_f32(%c2546944_i32, %c4660480_i32, %c4668672_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_2048x64_f32xf32xf16(%c2546944_i32, %c4668672_i32, %c12213504_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_matmul_2048x192x64_f16xf16xf32(%c12213504_i32, %c71680_i32, %c12475648_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_transpose_32x64x3x4x16_f32(%c12475648_i32, %c14048512_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@vulkan_spirv_fb::@main_dispatch_22_elementwise_32x4x64x16_f32xf16(%c14048512_i32, %c12475648_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_23::@vulkan_spirv_fb::@main_dispatch_23_elementwise_32x4x64x16_f32xf16(%c14048512_i32, %c12737792_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@vulkan_spirv_fb::@main_dispatch_24_elementwise_32x4x64x16_f32xf16(%c14048512_i32, %c12999936_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_128x64x16_f16(%c12737792_i32, %c13262080_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@vulkan_spirv_fb::@main_dispatch_26_batch_matmul_128x64x64x16_f16xf16xf32(%c12475648_i32, %c13262080_i32, %c13524224_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_27::@vulkan_spirv_fb::@main_dispatch_27_reduction_8192x64_f32(%c13524224_i32, %c15621376_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@vulkan_spirv_fb::@main_dispatch_28_reduction_8192x64_f32(%c15621376_i32, %c4676864_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_29::@vulkan_spirv_fb::@main_dispatch_29_softmax_32x4x64x64xf32_generic(%c13524224_i32, %c17718528_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@vulkan_spirv_fb::@main_dispatch_30_batch_matmul_128x64x16x64_f16xf16xf32(%c17718528_i32, %c12999936_i32, %c13262080_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_31::@vulkan_spirv_fb::@main_dispatch_31_elementwise_transpose_32x4x64x16_f32xf16(%c13262080_i32, %c13786368_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_32::@vulkan_spirv_fb::@main_dispatch_32_matmul_2048x64x64_f16xf16xf32(%c13786368_i32, %c96256_i32, %c11689216_i32, %c13262080_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_2048x64_f32(%c13262080_i32, %c11689216_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_2048x64_f32(%c11689216_i32, %c4709632_i32, %c4717824_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_2048x64_f32xf32xf16(%c11689216_i32, %c4717824_i32, %c14048512_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_36::@vulkan_spirv_fb::@main_dispatch_36_matmul_2048x128x64_f16xf16xf32(%c14048512_i32, %c104448_i32, %c14310656_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_37::@vulkan_spirv_fb::@main_dispatch_37_elementwise_262144_f32xf32xf32xf32xf16(%c14310656_i32, %c18767104_i32, %c19815680_i32, %c20864256_i32, %c21912832_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_38::@vulkan_spirv_fb::@main_dispatch_38_matmul_2048x64x128_f16xf16xf32(%c21912832_i32, %c120832_i32, %c13262080_i32, %c22437120_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_2048x64_f32(%c22437120_i32, %c13262080_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_2048x64_f32(%c13262080_i32, %c4726016_i32, %c4734208_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_2048x64_f32xf32xf16(%c13262080_i32, %c4734208_i32, %c15359232_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_matmul_2048x192x64_f16xf16xf32(%c15359232_i32, %c137216_i32, %c22961408_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_transpose_32x64x3x4x16_f32(%c22961408_i32, %c24534272_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@vulkan_spirv_fb::@main_dispatch_22_elementwise_32x4x64x16_f32xf16(%c24534272_i32, %c22961408_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_23::@vulkan_spirv_fb::@main_dispatch_23_elementwise_32x4x64x16_f32xf16(%c24534272_i32, %c23223552_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@vulkan_spirv_fb::@main_dispatch_24_elementwise_32x4x64x16_f32xf16(%c24534272_i32, %c23485696_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_128x64x16_f16(%c23223552_i32, %c23747840_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@vulkan_spirv_fb::@main_dispatch_26_batch_matmul_128x64x64x16_f16xf16xf32(%c22961408_i32, %c23747840_i32, %c24009984_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_27::@vulkan_spirv_fb::@main_dispatch_27_reduction_8192x64_f32(%c24009984_i32, %c26107136_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@vulkan_spirv_fb::@main_dispatch_28_reduction_8192x64_f32(%c26107136_i32, %c4742400_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_29::@vulkan_spirv_fb::@main_dispatch_29_softmax_32x4x64x64xf32_generic(%c24009984_i32, %c28204288_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@vulkan_spirv_fb::@main_dispatch_30_batch_matmul_128x64x16x64_f16xf16xf32(%c28204288_i32, %c23485696_i32, %c23747840_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_31::@vulkan_spirv_fb::@main_dispatch_31_elementwise_transpose_32x4x64x16_f32xf16(%c23747840_i32, %c24272128_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_32::@vulkan_spirv_fb::@main_dispatch_32_matmul_2048x64x64_f16xf16xf32(%c24272128_i32, %c161792_i32, %c22437120_i32, %c23747840_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_2048x64_f32(%c23747840_i32, %c22437120_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_2048x64_f32(%c22437120_i32, %c4775168_i32, %c4783360_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_2048x64_f32xf32xf16(%c22437120_i32, %c4783360_i32, %c24534272_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_36::@vulkan_spirv_fb::@main_dispatch_36_matmul_2048x128x64_f16xf16xf32(%c24534272_i32, %c169984_i32, %c24796416_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_37::@vulkan_spirv_fb::@main_dispatch_37_elementwise_262144_f32xf32xf32xf32xf16(%c24796416_i32, %c29252864_i32, %c30301440_i32, %c31350016_i32, %c32398592_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_38::@vulkan_spirv_fb::@main_dispatch_38_matmul_2048x64x128_f16xf16xf32(%c32398592_i32, %c186368_i32, %c23747840_i32, %c32922880_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_2048x64_f32(%c32922880_i32, %c23747840_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_2048x64_f32(%c23747840_i32, %c4791552_i32, %c4799744_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_85::@vulkan_spirv_fb::@main_dispatch_85_matvec_like_32x64x64_f32 {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_86::@vulkan_spirv_fb::@main_dispatch_86_matmul_32x10x64_f16xf16xf32 {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_87::@vulkan_spirv_fb::@main_dispatch_87_reduction_32x10_f32 {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_88::@vulkan_spirv_fb::@main_dispatch_88_reduction_32x10_f32 {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_89::@vulkan_spirv_fb::@main_dispatch_89_elementwise_32x10_f32 {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_90::@vulkan_spirv_fb::@main_dispatch_90_elementwise_broadcast_32x10_i32xf32 {
          ro %arg6[%c0 for %c128] : !stream.resource<external>{%c128},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_91::@vulkan_spirv_fb::@main_dispatch_91_matvec_like_32x10_f32 {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_92::@vulkan_spirv_fb::@main_dispatch_92_reduction_32_f32 {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_93::@vulkan_spirv_fb::@main_dispatch_93_elementwise {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960}
        }
        stream.cmd.dispatch @main_dispatch_94::@vulkan_spirv_fb::@main_dispatch_94_elementwise_320_f32 {
          ro %arg7[%c0 for %c4] : !stream.resource<constant>{%c4},
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_95::@vulkan_spirv_fb::@main_dispatch_95_reduction_32x10_f32 {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_96::@vulkan_spirv_fb::@main_dispatch_96_matmul_10x64x32_f32xf16xf32 {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c32922880 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_97::@vulkan_spirv_fb::@main_dispatch_97_elementwise_transpose_10x64_f16xf32 {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_98::@vulkan_spirv_fb::@main_dispatch_98_matmul_32x64x10_f32xf16xf32 {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_99::@vulkan_spirv_fb::@main_dispatch_99_matvec_like_32x64x64_f32 {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_100::@vulkan_spirv_fb::@main_dispatch_100_reduction_2048x64_f32 {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@vulkan_spirv_fb::@main_dispatch_101_matmul_64x128x2048_f32xf16xf32(%c33871616_i32, %c32398592_i32, %c4791552_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c33347328 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@vulkan_spirv_fb::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c4791552_i32, %c33736448_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_103::@vulkan_spirv_fb::@main_dispatch_103_matmul_2048x128x64_f32xf16xf32(%c23747840_i32, %c186368_i32, %c31350016_i32, %c24796416_i32, %c30301440_i32, %c29252864_i32, %c33771776_i32, %c34820352_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@vulkan_spirv_fb::@main_dispatch_104_matmul_128x64x2048_f32xf16xf32(%c34820352_i32, %c24534272_i32, %c186368_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c24796416 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@vulkan_spirv_fb::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c186368_i32, %c25152768_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_106::@vulkan_spirv_fb::@main_dispatch_106_matmul_2048x64x128_f32xf16xf32(%c33771776_i32, %c169984_i32, %c24534272_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_2048x64_f32(%c24534272_i32, %c22437120_i32, %c4783360_i32, %c4775168_i32, %c25220864_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_2048x64_f32(%c25220864_i32, %c23747840_i32, %c22437120_i32, %c29252864_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@vulkan_spirv_fb::@main_dispatch_109_matmul_64x64x2048_f32xf16xf32(%c29252864_i32, %c24272128_i32, %c169984_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c23747840 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@vulkan_spirv_fb::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c169984_i32, %c24087808_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_111::@vulkan_spirv_fb::@main_dispatch_111_matmul_2048x64x64_f32xf16xf32(%c22437120_i32, %c161792_i32, %c24172288_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@vulkan_spirv_fb::@main_dispatch_112_transpose_32x64x4x16_f32(%c24172288_i32, %c25220864_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_113::@vulkan_spirv_fb::@main_dispatch_113_transpose_32x64x64_f32(%c24172288_i32, %c29252864_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@vulkan_spirv_fb::@main_dispatch_114_batch_matmul_128x16x64x64_f32xf16xf32(%c29252864_i32, %c28204288_i32, %c25745152_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_128x64x16_f16(%c23485696_i32, %c24172288_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@vulkan_spirv_fb::@main_dispatch_116_batch_matmul_128x64x64x16_f32xf16xf32(%c25220864_i32, %c24172288_i32, %c28204288_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c29252864 for %c1572864] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@vulkan_spirv_fb::@main_dispatch_117_elementwise_transpose_128x16x64_f16xf32(%c25745152_i32, %c30301440_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_118::@vulkan_spirv_fb::@main_dispatch_118_elementwise_8192x64_f32(%c28204288_i32, %c4742400_i32, %c30825728_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@vulkan_spirv_fb::@main_dispatch_119_matvec_like_128x64x64_f32(%c28204288_i32, %c30825728_i32, %c26107136_i32, %c4742400_i32, %c33771776_i32, %c35868928_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_128x64x16x64_f32xf16xf32(%c35868928_i32, %c22961408_i32, %c23485696_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c30825728 for %c1572864] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_131072_f16xf32(%c23485696_i32, %c31350016_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_128x64x16x64_f32xf16xf32(%c33771776_i32, %c23223552_i32, %c22961408_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c25220864 for %c1572864] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_131072_f16xf32(%c22961408_i32, %c25220864_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_124::@vulkan_spirv_fb::@main_dispatch_124_elementwise_transpose_3x32x4x64x16_f32(%c29252864_i32, %c30825728_i32, %c25220864_i32, %c26793728_i32, %c33771776_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@vulkan_spirv_fb::@main_dispatch_125_matmul_192x64x2048_f32xf16xf32(%c33771776_i32, %c15359232_i32, %c161792_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c24172288 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@vulkan_spirv_fb::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c161792_i32, %c24463104_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_127::@vulkan_spirv_fb::@main_dispatch_127_matmul_2048x64x192_f32xf16xf32(%c26793728_i32, %c137216_i32, %c15359232_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_2048x64_f32(%c15359232_i32, %c13262080_i32, %c4734208_i32, %c4726016_i32, %c22961408_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_2048x64_f32(%c22961408_i32, %c22437120_i32, %c13262080_i32, %c25220864_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@vulkan_spirv_fb::@main_dispatch_101_matmul_64x128x2048_f32xf16xf32(%c25220864_i32, %c21912832_i32, %c137216_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c22437120 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@vulkan_spirv_fb::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c137216_i32, %c22695168_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_103::@vulkan_spirv_fb::@main_dispatch_103_matmul_2048x128x64_f32xf16xf32(%c13262080_i32, %c120832_i32, %c20864256_i32, %c14310656_i32, %c19815680_i32, %c18767104_i32, %c25220864_i32, %c26269440_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@vulkan_spirv_fb::@main_dispatch_104_matmul_128x64x2048_f32xf16xf32(%c26269440_i32, %c14048512_i32, %c120832_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c22861568 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@vulkan_spirv_fb::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c120832_i32, %c23086848_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_106::@vulkan_spirv_fb::@main_dispatch_106_matmul_2048x64x128_f32xf16xf32(%c25220864_i32, %c104448_i32, %c23286016_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_2048x64_f32(%c23286016_i32, %c11689216_i32, %c4717824_i32, %c4709632_i32, %c14048512_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_2048x64_f32(%c14048512_i32, %c13262080_i32, %c11689216_i32, %c14572800_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@vulkan_spirv_fb::@main_dispatch_109_matmul_64x64x2048_f32xf16xf32(%c14572800_i32, %c13786368_i32, %c104448_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c23286016 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@vulkan_spirv_fb::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c104448_i32, %c23494912_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_111::@vulkan_spirv_fb::@main_dispatch_111_matmul_2048x64x64_f32xf16xf32(%c11689216_i32, %c96256_i32, %c13262080_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@vulkan_spirv_fb::@main_dispatch_112_transpose_32x64x4x16_f32(%c13262080_i32, %c13524224_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_113::@vulkan_spirv_fb::@main_dispatch_113_transpose_32x64x64_f32(%c13262080_i32, %c14048512_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@vulkan_spirv_fb::@main_dispatch_114_batch_matmul_128x16x64x64_f32xf16xf32(%c14048512_i32, %c17718528_i32, %c13262080_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_128x64x16_f16(%c12999936_i32, %c14572800_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@vulkan_spirv_fb::@main_dispatch_116_batch_matmul_128x64x64x16_f32xf16xf32(%c13524224_i32, %c14572800_i32, %c17718528_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c18767104 for %c1572864] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@vulkan_spirv_fb::@main_dispatch_117_elementwise_transpose_128x16x64_f16xf32(%c13262080_i32, %c19815680_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_118::@vulkan_spirv_fb::@main_dispatch_118_elementwise_8192x64_f32(%c17718528_i32, %c4676864_i32, %c13524224_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@vulkan_spirv_fb::@main_dispatch_119_matvec_like_128x64x64_f32(%c17718528_i32, %c13524224_i32, %c15621376_i32, %c4676864_i32, %c20339968_i32, %c25220864_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_128x64x16x64_f32xf16xf32(%c25220864_i32, %c12475648_i32, %c27318016_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c27580160 for %c1572864] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_131072_f16xf32(%c27318016_i32, %c28104448_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_128x64x16x64_f32xf16xf32(%c20339968_i32, %c12737792_i32, %c12475648_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c25220864 for %c1572864] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_131072_f16xf32(%c12475648_i32, %c25220864_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_124::@vulkan_spirv_fb::@main_dispatch_124_elementwise_transpose_3x32x4x64x16_f32(%c18767104_i32, %c27580160_i32, %c25220864_i32, %c20339968_i32, %c29153024_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@vulkan_spirv_fb::@main_dispatch_125_matmul_192x64x2048_f32xf16xf32(%c29153024_i32, %c12213504_i32, %c23710464_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c21912832 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@vulkan_spirv_fb::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c23710464_i32, %c22072576_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_127::@vulkan_spirv_fb::@main_dispatch_127_matmul_2048x64x192_f32xf16xf32(%c20339968_i32, %c71680_i32, %c25220864_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_2048x64_f32(%c25220864_i32, %c2546944_i32, %c4668672_i32, %c4660480_i32, %c25483008_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_2048x64_f32(%c25483008_i32, %c11689216_i32, %c2546944_i32, %c26007296_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@vulkan_spirv_fb::@main_dispatch_101_matmul_64x128x2048_f32xf16xf32(%c26007296_i32, %c11164928_i32, %c23710464_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c25220864 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@vulkan_spirv_fb::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c23710464_i32, %c25347840_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_103::@vulkan_spirv_fb::@main_dispatch_103_matmul_2048x128x64_f32xf16xf32(%c2546944_i32, %c55296_i32, %c10116352_i32, %c3611904_i32, %c9067776_i32, %c8019200_i32, %c25645312_i32, %c26693888_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@vulkan_spirv_fb::@main_dispatch_104_matmul_128x64x2048_f32xf16xf32(%c26693888_i32, %c3349760_i32, %c23710464_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c3611904 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@vulkan_spirv_fb::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c23710464_i32, %c3706112_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_106::@vulkan_spirv_fb::@main_dispatch_106_matmul_2048x64x128_f32xf16xf32(%c25645312_i32, %c38912_i32, %c3349760_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_2048x64_f32(%c3349760_i32, %c924928_i32, %c3341568_i32, %c3333376_i32, %c4036352_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_2048x64_f32(%c4036352_i32, %c2546944_i32, %c924928_i32, %c25645312_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@vulkan_spirv_fb::@main_dispatch_109_matmul_64x64x2048_f32xf16xf32(%c25645312_i32, %c3071232_i32, %c23710464_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c2546944 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@vulkan_spirv_fb::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c23710464_i32, %c2624768_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_111::@vulkan_spirv_fb::@main_dispatch_111_matmul_2048x64x64_f32xf16xf32(%c924928_i32, %c30720_i32, %c2971392_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@vulkan_spirv_fb::@main_dispatch_112_transpose_32x64x4x16_f32(%c2971392_i32, %c4036352_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_113::@vulkan_spirv_fb::@main_dispatch_113_transpose_32x64x64_f32(%c2971392_i32, %c25645312_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@vulkan_spirv_fb::@main_dispatch_114_batch_matmul_128x16x64x64_f32xf16xf32(%c25645312_i32, %c6970624_i32, %c4560640_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_128x64x16_f16(%c2252032_i32, %c2971392_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@vulkan_spirv_fb::@main_dispatch_116_batch_matmul_128x64x64x16_f32xf16xf32(%c4036352_i32, %c2971392_i32, %c25645312_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c26693888 for %c1572864] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@vulkan_spirv_fb::@main_dispatch_117_elementwise_transpose_128x16x64_f16xf32(%c4560640_i32, %c27742464_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_118::@vulkan_spirv_fb::@main_dispatch_118_elementwise_8192x64_f32(%c25645312_i32, %c2514176_i32, %c28266752_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@vulkan_spirv_fb::@main_dispatch_119_matvec_like_128x64x64_f32(%c25645312_i32, %c28266752_i32, %c4873472_i32, %c2514176_i32, %c30363904_i32, %c6970624_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_128x64x16x64_f32xf16xf32(%c6970624_i32, %c1727744_i32, %c2252032_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c28266752 for %c1572864] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_131072_f16xf32(%c2252032_i32, %c28791040_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_128x64x16x64_f32xf16xf32(%c30363904_i32, %c1989888_i32, %c1727744_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c4036352 for %c1572864] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_131072_f16xf32(%c1727744_i32, %c4036352_i32 : i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_124::@vulkan_spirv_fb::@main_dispatch_124_elementwise_transpose_3x32x4x64x16_f32(%c26693888_i32, %c28266752_i32, %c4036352_i32, %c29839616_i32, %c5609216_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@vulkan_spirv_fb::@main_dispatch_125_matmul_192x64x2048_f32xf16xf32(%c5609216_i32, %c1465600_i32, %c23710464_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c2971392 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@vulkan_spirv_fb::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c23710464_i32, %c3000064_i32 : i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_127::@vulkan_spirv_fb::@main_dispatch_127_matmul_2048x64x192_f32xf16xf32(%c29839616_i32, %c6144_i32, %c1465600_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_2048x64_f32(%c1465600_i32, %c400640_i32, %c1457408_i32, %c1449216_i32, %c1727744_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_187::@vulkan_spirv_fb::@main_dispatch_187_reduction_2048x64_f32 {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c25645312 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_188::@vulkan_spirv_fb::@main_dispatch_188_reduction_4096x32_f32 {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.dispatch @main_dispatch_189::@vulkan_spirv_fb::@main_dispatch_189_transpose_2048x64_f32 {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_190::@vulkan_spirv_fb::@main_dispatch_190_matmul_64x48x2048_f32xf16xf32 {
          ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
          wo %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
        }
        stream.cmd.fill %c0_i8, %arg10[%c400640 for %c424448] : i8 -> !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_191::@vulkan_spirv_fb::@main_dispatch_191_elementwise_transpose_64x48_f16xf32 {
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        rw %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080}
      }
      stream.cmd.dispatch @main_dispatch_192::@vulkan_spirv_fb::@main_dispatch_192_elementwise_106112_f32 {
        ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
        ro %arg8[%c0 for %c424448] : !stream.resource<external>{%c424448},
        ro %arg10[%c0 for %c37966080] : !stream.resource<transient>{%c37966080},
        wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960},
        wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960}
      }
    } => !stream.timepoint
    %6 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%5) => %result_0 : !stream.resource<transient>{%c37966080} => !stream.timepoint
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