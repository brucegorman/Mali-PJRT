module @jit_step attributes {stream.affinity.default = #hal.device.affinity<@__device_0>} {
  util.global private @__device_0 = #hal.device.target<"vulkan", [#hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>]> : !hal.device
  util.global private @__hoisted_tensor_f32 : !stream.resource<constant>
  util.initializer {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c-1115684864_i32 = arith.constant -1115684864 : i32
    %result, %result_timepoint = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<constant>{%c4} => !stream.timepoint
    %0 = stream.cmd.execute once on(#hal.device.affinity<@__device_0>) await(%result_timepoint) => with(%result as %arg0: !stream.resource<constant>{%c4}) {
      stream.cmd.fill %c-1115684864_i32, %arg0[%c0 for %c4] : i32 -> !stream.resource<constant>{%c4}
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
      hal.executable.export public @main_dispatch_14_elementwise_transpose_128x4x8x12_i8xf16 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_14_elementwise_transpose_128x4x8x12_i8xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [1, 8, 2]>} {
          %cst = arith.constant 0.00784313772 : f32
          %cst_0 = arith.constant 1.000000e+00 : f32
          %c0 = arith.constant 0 : index
          %c204032 = arith.constant 204032 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4x8x12xi8>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c204032) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x8x4x12xf16>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0, 0], sizes = [128, 4, 8, 12], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4x8x12xi8>> -> tensor<128x4x8x12xi8>
          %3 = tensor.empty() : tensor<128x8x4x12xf16>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2 : tensor<128x4x8x12xi8>) outs(%3 : tensor<128x8x4x12xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 2, 8, 4], [0, 1, 1, 4]]>} {
          ^bb0(%in: i8, %out: f16):
            %5 = arith.uitofp %in : i8 to f32
            %6 = arith.mulf %5, %cst : f32
            %7 = arith.subf %6, %cst_0 : f32
            %8 = arith.truncf %7 : f32 to f16
            linalg.yield %8 : f16
          } -> tensor<128x8x4x12xf16>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0, 0, 0], sizes = [128, 8, 4, 12], strides = [1, 1, 1, 1] : tensor<128x8x4x12xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x8x4x12xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_15 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_15_matmul_1024x64x48_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_15_matmul_1024x64x48_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c204032 = arith.constant 204032 : index
          %c0 = arith.constant 0 : index
          %c302336 = arith.constant 302336 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c204032) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x48xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<48x64xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c302336) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [1024, 48], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x48xf16>> -> tensor<1024x48xf16>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [48, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<48x64xf16>> -> tensor<48x64xf16>
          %5 = tensor.empty() : tensor<1024x64xf32>
          %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<1024x64xf32>) -> tensor<1024x64xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<1024x48xf16>, tensor<48x64xf16>) outs(%6 : tensor<1024x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %8 = arith.extf %in : f16 to f32
            %9 = arith.extf %in_0 : f16 to f32
            %10 = arith.mulf %8, %9 : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<1024x64xf32>
          iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_16 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_16_elementwise_16x4096_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_16_elementwise_16x4096_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c302336 = arith.constant 302336 : index
          %c12288 = arith.constant 12288 : index
          %c564480 = arith.constant 564480 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c302336) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x4096xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12288) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c564480) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4096xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [16, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x4096xf32>> -> tensor<16x4096xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
          %5 = tensor.empty() : tensor<16x4096xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %4 : tensor<16x4096xf32>, tensor<4096xf32>) outs(%5 : tensor<16x4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %7 = arith.addf %in, %in_0 : f32
            linalg.yield %7 : f32
          } -> tensor<16x4096xf32>
          iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0, 0], sizes = [16, 4096], strides = [1, 1] : tensor<16x4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4096xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_17 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_17_reduction_1024x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_17_reduction_1024x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 564480, umax = 564480, udiv = 564480>, <umin = 1371392, umax = 1371392, udiv = 1371392>, <umin = 5942528, umax = 5942528, udiv = 5942528>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 11316480, umax = 11316480, udiv = 11316480>, <umin = 11971840, umax = 11971840, udiv = 11971840>, <umin = 16559360, umax = 16559360, udiv = 16559360>], 
              %3[<umin = 302336, umax = 302336, udiv = 302336>, <umin = 564480, umax = 564480, udiv = 564480>, <umin = 1371392, umax = 1371392, udiv = 1371392>, <umin = 5942528, umax = 5942528, udiv = 5942528>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 11316480, umax = 11316480, udiv = 11316480>, <umin = 11971840, umax = 11971840, udiv = 11971840>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
          %8 = tensor.empty() : tensor<1024xf32>
          %9 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_0 : f32) outs(%8 : tensor<1024xf32>) -> tensor<1024xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<1024x64xf32>) outs(%9 : tensor<1024xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %13 = arith.addf %out, %in : f32
            linalg.yield %13 : f32
          } -> tensor<1024xf32>
          %11 = tensor.empty() : tensor<1024x64xf32>
          %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7, %10 : tensor<1024x64xf32>, tensor<1024xf32>) outs(%11 : tensor<1024x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %13 = arith.divf %in_1, %cst : f32
            %14 = arith.subf %in, %13 : f32
            linalg.yield %14 : f32
          } -> tensor<1024x64xf32>
          iree_tensor_ext.dispatch.tensor.store %12, %6, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_18 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_18_reduction_1024x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_18_reduction_1024x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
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
              %3[<umin = 302336, umax = 302336, udiv = 302336>, <umin = 564480, umax = 564480, udiv = 564480>, <umin = 1371392, umax = 1371392, udiv = 1371392>, <umin = 5942528, umax = 5942528, udiv = 5942528>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 11316480, umax = 11316480, udiv = 11316480>, <umin = 11971840, umax = 11971840, udiv = 11971840>], 
              %4[<umin = 0, umax = 0>, <umin = 1764608, umax = 1764608, udiv = 1764608>, <umin = 2428160, umax = 2428160, udiv = 2428160>, <umin = 2452736, umax = 2452736, udiv = 2452736>, <umin = 2460928, umax = 2460928, udiv = 2460928>, <umin = 2485504, umax = 2485504, udiv = 2485504>, <umin = 2493696, umax = 2493696, udiv = 2493696>], 
              %5[<umin = 826624, umax = 826624, udiv = 826624>, <umin = 1768704, umax = 1768704, udiv = 1768704>, <umin = 2432256, umax = 2432256, udiv = 2432256>, <umin = 2456832, umax = 2456832, udiv = 2456832>, <umin = 2465024, umax = 2465024, udiv = 2465024>, <umin = 2489600, umax = 2489600, udiv = 2489600>, <umin = 2497792, umax = 2497792, udiv = 2497792>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
          %11 = tensor.empty() : tensor<1024xf32>
          %12 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_1 : f32) outs(%11 : tensor<1024xf32>) -> tensor<1024xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%10 : tensor<1024x64xf32>) outs(%12 : tensor<1024xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %15 = arith.mulf %in, %in : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<1024xf32>
          %14:2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%13 : tensor<1024xf32>) outs(%11, %11 : tensor<1024xf32>, tensor<1024xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32, %out_2: f32):
            %15 = arith.divf %in, %cst_0 : f32
            %16 = arith.addf %15, %cst : f32
            %17 = math.rsqrt %16 : f32
            linalg.yield %16, %17 : f32, f32
          } -> (tensor<1024xf32>, tensor<1024xf32>)
          iree_tensor_ext.dispatch.tensor.store %14#0, %8, offsets = [0], sizes = [1024], strides = [1] : tensor<1024xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xf32>>
          iree_tensor_ext.dispatch.tensor.store %14#1, %9, offsets = [0], sizes = [1024], strides = [1] : tensor<1024xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_19 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_19_elementwise_1024x64_f32xf32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_19_elementwise_1024x64_f32xf32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 302336, umax = 302336, udiv = 302336>, <umin = 564480, umax = 564480, udiv = 564480>, <umin = 1371392, umax = 1371392, udiv = 1371392>, <umin = 5942528, umax = 5942528, udiv = 5942528>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 11316480, umax = 11316480, udiv = 11316480>], 
              %4[<umin = 826624, umax = 826624, udiv = 826624>, <umin = 1768704, umax = 1768704, udiv = 1768704>, <umin = 2432256, umax = 2432256, udiv = 2432256>, <umin = 2456832, umax = 2456832, udiv = 2456832>, <umin = 2465024, umax = 2465024, udiv = 2465024>, <umin = 2489600, umax = 2489600, udiv = 2489600>], 
              %5[<umin = 830720, umax = 830720, udiv = 830720>, <umin = 1772800, umax = 1772800, udiv = 1772800>, <umin = 6204672, umax = 6204672, udiv = 6204672>, <umin = 7122176, umax = 7122176, udiv = 7122176>, <umin = 7777536, umax = 7777536, udiv = 7777536>, <umin = 12365056, umax = 12365056, udiv = 12365056>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<1024xf32>
          %12 = tensor.empty() : tensor<1024x64xf16>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10, %11 : tensor<1024x64xf32>, tensor<1024xf32>) outs(%12 : tensor<1024x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f16):
            %14 = arith.mulf %in, %in_0 : f32
            %15 = arith.truncf %14 : f32 to f16
            linalg.yield %15 : f16
          } -> tensor<1024x64xf16>
          iree_tensor_ext.dispatch.tensor.store %13, %9, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_20 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_20_matmul_1024x192x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_20_matmul_1024x192x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 830720, umax = 830720, udiv = 830720>, <umin = 6204672, umax = 6204672, udiv = 6204672>, <umin = 7777536, umax = 7777536, udiv = 7777536>], 
              %4[<umin = 6144, umax = 6144, udiv = 6144>, <umin = 71680, umax = 71680, udiv = 71680>, <umin = 137216, umax = 137216, udiv = 137216>], 
              %5[<umin = 961792, umax = 961792, udiv = 961792>, <umin = 6335744, umax = 6335744, udiv = 6335744>, <umin = 11578624, umax = 11578624, udiv = 11578624>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x192xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf16>> -> tensor<1024x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>> -> tensor<64x192xf16>
          %12 = tensor.empty() : tensor<1024x192xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<1024x192xf32>) -> tensor<1024x192xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<1024x64xf16>, tensor<64x192xf16>) outs(%13 : tensor<1024x192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.extf %in_0 : f16 to f32
            %17 = arith.mulf %15, %16 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<1024x192xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [1024, 192], strides = [1, 1] : tensor<1024x192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_21 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_21_transpose_16x64x3x4x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_21_transpose_16x64x3x4x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 961792, umax = 961792, udiv = 961792>, <umin = 6335744, umax = 6335744, udiv = 6335744>, <umin = 11578624, umax = 11578624, udiv = 11578624>], 
              %3[<umin = 1748224, umax = 1748224, udiv = 1748224>, <umin = 7122176, umax = 7122176, udiv = 7122176>, <umin = 12365056, umax = 12365056, udiv = 12365056>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x3x4x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x16x4x64x16xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0, 0], sizes = [16, 64, 3, 4, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x3x4x16xf32>> -> tensor<16x64x3x4x16xf32>
          %8 = tensor.empty() : tensor<3x16x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d2, d0, d3, d1, d4)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<16x64x3x4x16xf32>) outs(%8 : tensor<3x16x4x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1, 4, 16], [0, 0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<3x16x4x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0, 0], sizes = [3, 16, 4, 64, 16], strides = [1, 1, 1, 1, 1] : tensor<3x16x4x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x16x4x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_22 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_22_elementwise_16x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_22_elementwise_16x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 1748224, umax = 1748224, udiv = 1748224>, <umin = 7122176, umax = 7122176, udiv = 7122176>, <umin = 12365056, umax = 12365056, udiv = 12365056>], 
              %3[<umin = 961792, umax = 961792, udiv = 961792>, <umin = 6335744, umax = 6335744, udiv = 6335744>, <umin = 11578624, umax = 11578624, udiv = 11578624>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x16x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x64x16xf16>>
          %7 = tensor.empty() : tensor<16x4x64x16xf16>
          %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0, 0], sizes = [1, 16, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x16x4x64x16xf32>> -> tensor<16x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<16x4x64x16xf32>) outs(%7 : tensor<16x4x64x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<16x4x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [16, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<16x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_23 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_23_elementwise_16x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_23_elementwise_16x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 1748224, umax = 1748224, udiv = 1748224>, <umin = 7122176, umax = 7122176, udiv = 7122176>, <umin = 12365056, umax = 12365056, udiv = 12365056>], 
              %3[<umin = 1092864, umax = 1092864, udiv = 1092864>, <umin = 6466816, umax = 6466816, udiv = 6466816>, <umin = 11709696, umax = 11709696, udiv = 11709696>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x16x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x64x16xf16>>
          %7 = tensor.empty() : tensor<16x4x64x16xf16>
          %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [1, 0, 0, 0, 0], sizes = [1, 16, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x16x4x64x16xf32>> -> tensor<16x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<16x4x64x16xf32>) outs(%7 : tensor<16x4x64x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<16x4x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [16, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<16x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_24 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_24_elementwise_16x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_24_elementwise_16x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 1748224, umax = 1748224, udiv = 1748224>, <umin = 7122176, umax = 7122176, udiv = 7122176>, <umin = 12365056, umax = 12365056, udiv = 12365056>], 
              %3[<umin = 1223936, umax = 1223936, udiv = 1223936>, <umin = 6597888, umax = 6597888, udiv = 6597888>, <umin = 11840768, umax = 11840768, udiv = 11840768>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x16x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x64x16xf16>>
          %7 = tensor.empty() : tensor<16x4x64x16xf16>
          %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [2, 0, 0, 0, 0], sizes = [1, 16, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x16x4x64x16xf32>> -> tensor<16x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<16x4x64x16xf32>) outs(%7 : tensor<16x4x64x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<16x4x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [16, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<16x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_25 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_25_transpose_64x64x16_f16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_25_transpose_64x64x16_f16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 1092864, umax = 1092864, udiv = 1092864>, <umin = 6466816, umax = 6466816, udiv = 6466816>, <umin = 11709696, umax = 11709696, udiv = 11709696>, <umin = 11840768, umax = 11840768, udiv = 11840768>, <umin = 6597888, umax = 6597888, udiv = 6597888>, <umin = 1223936, umax = 1223936, udiv = 1223936>], 
              %3[<umin = 1355008, umax = 1355008, udiv = 1355008>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 11971840, umax = 11971840, udiv = 11971840>, <umin = 16983808, umax = 16983808, udiv = 16983808>, <umin = 11740928, umax = 11740928, udiv = 11740928>, <umin = 12165376, umax = 12165376, udiv = 12165376>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x16xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x16x64xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [64, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x16xf16>> -> tensor<64x64x16xf16>
          %8 = tensor.empty() : tensor<64x16x64xf16>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%7 : tensor<64x64x16xf16>) outs(%8 : tensor<64x16x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 4, 16], [1, 1, 4]]>} {
          ^bb0(%in: f16, %out: f16):
            linalg.yield %in : f16
          } -> tensor<64x16x64xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0], sizes = [64, 16, 64], strides = [1, 1, 1] : tensor<64x16x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x16x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_26 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_26_batch_matmul_64x64x64x16_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_26_batch_matmul_64x64x64x16_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 4.000000e+00 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 961792, umax = 961792, udiv = 961792>, <umin = 6335744, umax = 6335744, udiv = 6335744>, <umin = 11578624, umax = 11578624, udiv = 11578624>], 
              %4[<umin = 1355008, umax = 1355008, udiv = 1355008>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 11971840, umax = 11971840, udiv = 11971840>], 
              %5[<umin = 1486080, umax = 1486080, udiv = 1486080>, <umin = 6860032, umax = 6860032, udiv = 6860032>, <umin = 12102912, umax = 12102912, udiv = 12102912>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x16xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [64, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x16xf16>> -> tensor<64x64x16xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [64, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16x64xf16>> -> tensor<64x16x64xf16>
          %12 = tensor.empty() : tensor<64x64x64xf32>
          %13 = linalg.fill ins(%cst_0 : f32) outs(%12 : tensor<64x64x64xf32>) -> tensor<64x64x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x64x16xf16>, tensor<64x16x64xf16>) outs(%13 : tensor<64x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 4, 64], [1, 2, 8], [0, 0, 0, 8]]>} {
          ^bb0(%in: f16, %in_1: f16, %out: f32):
            %16 = arith.extf %in : f16 to f32
            %17 = arith.extf %in_1 : f16 to f32
            %18 = arith.mulf %16, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<64x64x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%14 : tensor<64x64x64xf32>) outs(%12 : tensor<64x64x64xf32>) {
          ^bb0(%in: f32, %out: f32):
            %16 = arith.divf %in, %cst : f32
            linalg.yield %16 : f32
          } -> tensor<64x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %15, %9, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_27 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_27_reduction_4096x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_27_reduction_4096x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0xFF800000 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 1486080, umax = 1486080, udiv = 1486080>, <umin = 6860032, umax = 6860032, udiv = 6860032>, <umin = 12102912, umax = 12102912, udiv = 12102912>], 
              %3[<umin = 2534656, umax = 2534656, udiv = 2534656>, <umin = 7908608, umax = 7908608, udiv = 7908608>, <umin = 13151488, umax = 13151488, udiv = 13151488>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
          %8 = tensor.empty() : tensor<4096xf32>
          %9 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%8 : tensor<4096xf32>) -> tensor<4096xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<4096x64xf32>) outs(%9 : tensor<4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %13 = arith.maximumf %out, %in : f32
            linalg.yield %13 : f32
          } -> tensor<4096xf32>
          %11 = tensor.empty() : tensor<4096x64xf32>
          %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7, %10 : tensor<4096x64xf32>, tensor<4096xf32>) outs(%11 : tensor<4096x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %13 = arith.subf %in, %in_0 : f32
            %14 = math.exp %13 : f32
            linalg.yield %14 : f32
          } -> tensor<4096x64xf32>
          iree_tensor_ext.dispatch.tensor.store %12, %6, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_28 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_28_reduction_4096x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_28_reduction_4096x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 2534656, umax = 2534656, udiv = 2534656>, <umin = 7908608, umax = 7908608, udiv = 7908608>, <umin = 13151488, umax = 13151488, udiv = 13151488>], 
              %3[<umin = 1355008, umax = 1355008, udiv = 1355008>, <umin = 2436352, umax = 2436352, udiv = 2436352>, <umin = 2469120, umax = 2469120, udiv = 2469120>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf32>> -> tensor<4096x64xf32>
          %8 = tensor.empty() : tensor<4096xf32>
          %9 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%8 : tensor<4096xf32>) -> tensor<4096xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<4096x64xf32>) outs(%9 : tensor<4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %11 = arith.addf %out, %in : f32
            linalg.yield %11 : f32
          } -> tensor<4096xf32>
          iree_tensor_ext.dispatch.tensor.store %10, %6, offsets = [0], sizes = [4096], strides = [1] : tensor<4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_29 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_29_softmax_16x4x64x64xf32_generic ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_29_softmax_16x4x64x64xf32_generic() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %cst_0 = arith.constant 0xFFC00000 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 1486080, umax = 1486080, udiv = 1486080>, <umin = 6860032, umax = 6860032, udiv = 6860032>, <umin = 12102912, umax = 12102912, udiv = 12102912>], 
              %3[<umin = 3583232, umax = 3583232, udiv = 3583232>, <umin = 8957184, umax = 8957184, udiv = 8957184>, <umin = 14200064, umax = 14200064, udiv = 14200064>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x4x64x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x64x64xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [16, 4, 64, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x4x64x64xf32>> -> tensor<16x4x64x64xf32>
          %8 = tensor.empty() : tensor<16x4x64x64xf16>
          %9 = tensor.empty() : tensor<16x4x64xf32>
          %10 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} ins(%cst_0 : f32) outs(%9 : tensor<16x4x64xf32>) -> tensor<16x4x64xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%7 : tensor<16x4x64x64xf32>) outs(%10 : tensor<16x4x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %15 = arith.maxnumf %in, %out : f32
            linalg.yield %15 : f32
          } -> tensor<16x4x64xf32>
          %12 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} ins(%cst : f32) outs(%9 : tensor<16x4x64xf32>) -> tensor<16x4x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%7, %11 : tensor<16x4x64x64xf32>, tensor<16x4x64xf32>) outs(%12 : tensor<16x4x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %15 = arith.subf %in, %in_1 : f32
            %16 = math.exp %15 : f32
            %17 = arith.addf %16, %out : f32
            linalg.yield %17 : f32
          } -> tensor<16x4x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7, %11, %13 : tensor<16x4x64x64xf32>, tensor<16x4x64xf32>, tensor<16x4x64xf32>) outs(%8 : tensor<16x4x64x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f16):
            %15 = arith.subf %in, %in_1 : f32
            %16 = math.exp %15 : f32
            %17 = arith.divf %16, %in_2 : f32
            %18 = arith.truncf %17 : f32 to f16
            linalg.yield %18 : f16
          } -> tensor<16x4x64x64xf16>
          iree_tensor_ext.dispatch.tensor.store %14, %6, offsets = [0, 0, 0, 0], sizes = [16, 4, 64, 64], strides = [1, 1, 1, 1] : tensor<16x4x64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x64x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_30 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_30_batch_matmul_64x64x16x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_30_batch_matmul_64x64x16x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [2, 8, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 3583232, umax = 3583232, udiv = 3583232>, <umin = 8957184, umax = 8957184, udiv = 8957184>, <umin = 14200064, umax = 14200064, udiv = 14200064>], 
              %4[<umin = 1223936, umax = 1223936, udiv = 1223936>, <umin = 6597888, umax = 6597888, udiv = 6597888>, <umin = 11840768, umax = 11840768, udiv = 11840768>], 
              %5[<umin = 1371392, umax = 1371392, udiv = 1371392>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 11971840, umax = 11971840, udiv = 11971840>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x16xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x16xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf16>> -> tensor<64x64x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [64, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x16xf16>> -> tensor<64x64x16xf16>
          %12 = tensor.empty() : tensor<64x64x16xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<64x64x16xf32>) -> tensor<64x64x16xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x64x64xf16>, tensor<64x64x16xf16>) outs(%13 : tensor<64x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 16, 16], [1, 2, 8], [0, 0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.extf %in_0 : f16 to f32
            %17 = arith.mulf %15, %16 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<64x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0, 0], sizes = [64, 64, 16], strides = [1, 1, 1] : tensor<64x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_31 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_31_elementwise_transpose_16x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_31_elementwise_transpose_16x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 1371392, umax = 1371392, udiv = 1371392>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 11971840, umax = 11971840, udiv = 11971840>], 
              %3[<umin = 1633536, umax = 1633536, udiv = 1633536>, <umin = 6991104, umax = 6991104, udiv = 6991104>, <umin = 12233984, umax = 12233984, udiv = 12233984>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64x4x16xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [16, 4, 64, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x4x64x16xf32>> -> tensor<16x4x64x16xf32>
          %8 = tensor.empty() : tensor<16x64x4x16xf16>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<16x4x64x16xf32>) outs(%8 : tensor<16x64x4x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<16x64x4x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [16, 64, 4, 16], strides = [1, 1, 1, 1] : tensor<16x64x4x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64x4x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_32 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_32_matmul_1024x64x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_32_matmul_1024x64x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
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
              %4[<umin = 1633536, umax = 1633536, udiv = 1633536>, <umin = 6991104, umax = 6991104, udiv = 6991104>, <umin = 12233984, umax = 12233984, udiv = 12233984>], 
              %5[<umin = 30720, umax = 30720, udiv = 30720>, <umin = 96256, umax = 96256, udiv = 96256>, <umin = 161792, umax = 161792, udiv = 161792>], 
              %6[<umin = 564480, umax = 564480, udiv = 564480>, <umin = 5942528, umax = 5942528, udiv = 5942528>, <umin = 11316480, umax = 11316480, udiv = 11316480>], 
              %7[<umin = 1371392, umax = 1371392, udiv = 1371392>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 11971840, umax = 11971840, udiv = 11971840>]
            : index, index, index, index
          %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf16>>
          %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
          %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf16>> -> tensor<1024x64xf16>
          %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
          %15 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
          %16 = tensor.empty() : tensor<1024x64xf32>
          %17 = linalg.fill ins(%cst : f32) outs(%16 : tensor<1024x64xf32>) -> tensor<1024x64xf32>
          %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%13, %14 : tensor<1024x64xf16>, tensor<64x64xf16>) outs(%17 : tensor<1024x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %20 = arith.extf %in : f16 to f32
            %21 = arith.extf %in_0 : f16 to f32
            %22 = arith.mulf %20, %21 : f32
            %23 = arith.addf %out, %22 : f32
            linalg.yield %23 : f32
          } -> tensor<1024x64xf32>
          %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15, %18 : tensor<1024x64xf32>, tensor<1024x64xf32>) outs(%16 : tensor<1024x64xf32>) {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %20 = arith.addf %in, %in_0 : f32
            linalg.yield %20 : f32
          } -> tensor<1024x64xf32>
          iree_tensor_ext.dispatch.tensor.store %19, %12, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_36 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_36_matmul_1024x128x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_36_matmul_1024x128x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 1772800, umax = 1772800, udiv = 1772800>, <umin = 7122176, umax = 7122176, udiv = 7122176>, <umin = 12365056, umax = 12365056, udiv = 12365056>], 
              %4[<umin = 38912, umax = 38912, udiv = 38912>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 169984, umax = 169984, udiv = 169984>], 
              %5[<umin = 1903872, umax = 1903872, udiv = 1903872>, <umin = 7253248, umax = 7253248, udiv = 7253248>, <umin = 12496128, umax = 12496128, udiv = 12496128>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x128xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf16>> -> tensor<1024x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
          %12 = tensor.empty() : tensor<1024x128xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<1024x128xf32>) -> tensor<1024x128xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<1024x64xf16>, tensor<64x128xf16>) outs(%13 : tensor<1024x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.extf %in_0 : f16 to f32
            %17 = arith.mulf %15, %16 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<1024x128xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [1024, 128], strides = [1, 1] : tensor<1024x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x128xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_37 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_37_elementwise_131072_f32xf32xf32xf32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_37_elementwise_131072_f32xf32xf32xf32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [16, 1, 1]>} {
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
              %5[<umin = 1903872, umax = 1903872, udiv = 1903872>, <umin = 7253248, umax = 7253248, udiv = 7253248>, <umin = 12496128, umax = 12496128, udiv = 12496128>], 
              %6[<umin = 4107520, umax = 4107520, udiv = 4107520>, <umin = 9481472, umax = 9481472, udiv = 9481472>, <umin = 14724352, umax = 14724352, udiv = 14724352>], 
              %7[<umin = 4631808, umax = 4631808, udiv = 4631808>, <umin = 10005760, umax = 10005760, udiv = 10005760>, <umin = 15248640, umax = 15248640, udiv = 15248640>], 
              %8[<umin = 5156096, umax = 5156096, udiv = 5156096>, <umin = 10530048, umax = 10530048, udiv = 10530048>, <umin = 15772928, umax = 15772928, udiv = 15772928>], 
              %9[<umin = 5680384, umax = 5680384, udiv = 5680384>, <umin = 11054336, umax = 11054336, udiv = 11054336>, <umin = 16297216, umax = 16297216, udiv = 16297216>]
            : index, index, index, index, index
          %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>
          %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%10#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf16>>
          %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [131072], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>> -> tensor<131072xf32>
          %17 = tensor.empty() : tensor<131072xf32>
          %18 = tensor.empty() : tensor<131072xf16>
          %19:4 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%16 : tensor<131072xf32>) outs(%17, %17, %17, %18 : tensor<131072xf32>, tensor<131072xf32>, tensor<131072xf32>, tensor<131072xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1]]>} {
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
          } -> (tensor<131072xf32>, tensor<131072xf32>, tensor<131072xf32>, tensor<131072xf16>)
          iree_tensor_ext.dispatch.tensor.store %19#0, %12, offsets = [0], sizes = [131072], strides = [1] : tensor<131072xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>
          iree_tensor_ext.dispatch.tensor.store %19#1, %13, offsets = [0], sizes = [131072], strides = [1] : tensor<131072xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>
          iree_tensor_ext.dispatch.tensor.store %19#2, %14, offsets = [0], sizes = [131072], strides = [1] : tensor<131072xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>
          iree_tensor_ext.dispatch.tensor.store %19#3, %15, offsets = [0], sizes = [131072], strides = [1] : tensor<131072xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_38 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_38_matmul_1024x64x128_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_38_matmul_1024x64x128_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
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
              %4[<umin = 5680384, umax = 5680384, udiv = 5680384>, <umin = 11054336, umax = 11054336, udiv = 11054336>, <umin = 16297216, umax = 16297216, udiv = 16297216>], 
              %5[<umin = 55296, umax = 55296, udiv = 55296>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 186368, umax = 186368, udiv = 186368>], 
              %6[<umin = 1371392, umax = 1371392, udiv = 1371392>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 11971840, umax = 11971840, udiv = 11971840>], 
              %7[<umin = 5942528, umax = 5942528, udiv = 5942528>, <umin = 11316480, umax = 11316480, udiv = 11316480>, <umin = 16559360, umax = 16559360, udiv = 16559360>]
            : index, index, index, index
          %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x128xf16>>
          %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
          %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [1024, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x128xf16>> -> tensor<1024x128xf16>
          %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
          %15 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
          %16 = tensor.empty() : tensor<1024x64xf32>
          %17 = linalg.fill ins(%cst : f32) outs(%16 : tensor<1024x64xf32>) -> tensor<1024x64xf32>
          %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%13, %14 : tensor<1024x128xf16>, tensor<128x64xf16>) outs(%17 : tensor<1024x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %20 = arith.extf %in : f16 to f32
            %21 = arith.extf %in_0 : f16 to f32
            %22 = arith.mulf %20, %21 : f32
            %23 = arith.addf %out, %22 : f32
            linalg.yield %23 : f32
          } -> tensor<1024x64xf32>
          %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15, %18 : tensor<1024x64xf32>, tensor<1024x64xf32>) outs(%16 : tensor<1024x64xf32>) {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %20 = arith.addf %in, %in_0 : f32
            linalg.yield %20 : f32
          } -> tensor<1024x64xf32>
          iree_tensor_ext.dispatch.tensor.store %19, %12, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_85 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_85_matvec_like_16x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_85_matvec_like_16x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %cst_0 = arith.constant 6.400000e+01 : f32
          %c11971840 = arith.constant 11971840 : index
          %c2497792 = arith.constant 2497792 : index
          %c4096 = arith.constant 4096 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c11971840) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2497792) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c4096) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [16, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x64xf32>> -> tensor<16x64x64xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>> -> tensor<16x64xf32>
          %5 = tensor.empty() : tensor<16x64xf16>
          %6 = tensor.empty() : tensor<16x64xf32>
          %7 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst : f32) outs(%6 : tensor<16x64xf32>) -> tensor<16x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<16x64x64xf32>, tensor<16x64xf32>) outs(%7 : tensor<16x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %10 = arith.mulf %in, %in_1 : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<16x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<16x64xf32>) outs(%5 : tensor<16x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.divf %in, %cst_0 : f32
            %11 = arith.truncf %10 : f32 to f16
            linalg.yield %11 : f16
          } -> tensor<16x64xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : tensor<16x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_86 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_86_matmul_16x10x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_86_matmul_16x10x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c4096 = arith.constant 4096 : index
          %c202752 = arith.constant 202752 : index
          %c2501888 = arith.constant 2501888 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c202752) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2501888) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf16>> -> tensor<16x64xf16>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>> -> tensor<64x10xf16>
          %5 = tensor.empty() : tensor<16x10xf32>
          %6 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst : f32) outs(%5 : tensor<16x10xf32>) -> tensor<16x10xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<16x64xf16>, tensor<64x10xf16>) outs(%6 : tensor<16x10xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %8 = arith.extf %in : f16 to f32
            %9 = arith.extf %in_0 : f16 to f32
            %10 = arith.mulf %8, %9 : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<16x10xf32>
          iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : tensor<16x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_87 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_87_reduction_16x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_87_reduction_16x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0xFF800000 : f32
          %c2501888 = arith.constant 2501888 : index
          %c2502528 = arith.constant 2502528 : index
          %c2503168 = arith.constant 2503168 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2501888) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2502528) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c2503168) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
          %4 = tensor.empty() : tensor<16x10xf32>
          %5 = tensor.empty() : tensor<16xf32>
          %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<16xf32>) -> tensor<16xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3 : tensor<16x10xf32>) outs(%6 : tensor<16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
          ^bb0(%in: f32, %out: f32):
            %9 = arith.maximumf %out, %in : f32
            linalg.yield %9 : f32
          } -> tensor<16xf32>
          %8:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %7 : tensor<16x10xf32>, tensor<16xf32>) outs(%4, %4 : tensor<16x10xf32>, tensor<16x10xf32>) {
          ^bb0(%in: f32, %in_0: f32, %out: f32, %out_1: f32):
            %9 = arith.subf %in, %in_0 : f32
            %10 = math.exp %9 : f32
            linalg.yield %9, %10 : f32, f32
          } -> (tensor<16x10xf32>, tensor<16x10xf32>)
          iree_tensor_ext.dispatch.tensor.store %8#0, %1, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : tensor<16x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
          iree_tensor_ext.dispatch.tensor.store %8#1, %2, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : tensor<16x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_88 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_88_reduction_16x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_88_reduction_16x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c2503168 = arith.constant 2503168 : index
          %c2501888 = arith.constant 2501888 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2503168) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2501888) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
          %3 = tensor.empty() : tensor<16xf32>
          %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<16xf32>) -> tensor<16xf32>
          %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%2 : tensor<16x10xf32>) outs(%4 : tensor<16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
          ^bb0(%in: f32, %out: f32):
            %6 = arith.addf %out, %in : f32
            linalg.yield %6 : f32
          } -> tensor<16xf32>
          iree_tensor_ext.dispatch.tensor.store %5, %1, offsets = [0], sizes = [16], strides = [1] : tensor<16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_89 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_89_elementwise_16x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_89_elementwise_16x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [2, 8, 1]>} {
          %c2502528 = arith.constant 2502528 : index
          %c2501888 = arith.constant 2501888 : index
          %c2503808 = arith.constant 2503808 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2502528) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2501888) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2503808) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
          %5 = tensor.empty() : tensor<16x10xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %4 : tensor<16x10xf32>, tensor<16xf32>) outs(%5 : tensor<16x10xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 2], [1, 1]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %7 = math.log %in_0 : f32
            %8 = arith.subf %in, %7 : f32
            linalg.yield %8 : f32
          } -> tensor<16x10xf32>
          iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : tensor<16x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_90 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_90_elementwise_broadcast_16x10_i32xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_90_elementwise_broadcast_16x10_i32xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [2, 8, 1]>} {
          %c0 = arith.constant 0 : index
          %c2504448 = arith.constant 2504448 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2504448) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi32>> -> tensor<16xi32>
          %3 = tensor.empty() : tensor<16x10xf32>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<16xi32>) outs(%3 : tensor<16x10xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 2], [1, 1]]>} {
          ^bb0(%in: i32, %out: f32):
            %5 = linalg.index 1 : index
            %6 = arith.index_cast %5 : index to i32
            %7 = arith.cmpi eq, %in, %6 : i32
            %8 = arith.uitofp %7 : i1 to f32
            linalg.yield %8 : f32
          } -> tensor<16x10xf32>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : tensor<16x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_91 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_91_matvec_like_16x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_91_matvec_like_16x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c2503808 = arith.constant 2503808 : index
          %c2504448 = arith.constant 2504448 : index
          %c2501952 = arith.constant 2501952 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2503808) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2504448) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2501952) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
          %5 = tensor.empty() : tensor<16xf32>
          %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<16xf32>) -> tensor<16xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3, %4 : tensor<16x10xf32>, tensor<16x10xf32>) outs(%6 : tensor<16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %8 = arith.mulf %in, %in_0 : f32
            %9 = arith.addf %out, %8 : f32
            linalg.yield %9 : f32
          } -> tensor<16xf32>
          iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0], sizes = [16], strides = [1] : tensor<16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_92 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_92_reduction_16_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_92_reduction_16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c2501952 = arith.constant 2501952 : index
          %c2503808 = arith.constant 2503808 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2501952) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2503808) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
          %3 = tensor.empty() : tensor<f32>
          %4 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[], [16]]>} ins(%cst : f32) outs(%3 : tensor<f32>) -> tensor<f32>
          %5 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%2 : tensor<16xf32>) outs(%4 : tensor<f32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[], [16]]>} {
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
          %cst = arith.constant 1.600000e+01 : f32
          %c2503808 = arith.constant 2503808 : index
          %c0 = arith.constant 0 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2503808) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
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
      hal.executable.export public @main_dispatch_94_elementwise_160_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_94_elementwise_160_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c0 = arith.constant 0 : index
          %c2504448 = arith.constant 2504448 : index
          %c2501952 = arith.constant 2501952 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2504448) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c2501952) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<160xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [160], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<160xf32>> -> tensor<160xf32>
          %5 = tensor.empty() : tensor<160xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%3, %4 : tensor<f32>, tensor<160xf32>) outs(%5 : tensor<160xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %7 = arith.mulf %in, %in_0 : f32
            linalg.yield %7 : f32
          } -> tensor<160xf32>
          iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0], sizes = [160], strides = [1] : tensor<160xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<160xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_95 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_95_reduction_16x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_95_reduction_16x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c2501952 = arith.constant 2501952 : index
          %c2501888 = arith.constant 2501888 : index
          %c2503168 = arith.constant 2503168 : index
          %c2503808 = arith.constant 2503808 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2501952) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2501888) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2503168) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2503808) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
          %4 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
          %5 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>> -> tensor<16xf32>
          %6 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
          %7 = tensor.empty() : tensor<16x10xf32>
          %8 = tensor.empty() : tensor<16xf32>
          %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<16xf32>) -> tensor<16xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%4 : tensor<16x10xf32>) outs(%9 : tensor<16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
          ^bb0(%in: f32, %out: f32):
            %12 = arith.negf %in : f32
            %13 = arith.addf %out, %12 : f32
            linalg.yield %13 : f32
          } -> tensor<16xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4, %10, %5, %6 : tensor<16x10xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16x10xf32>) outs(%7 : tensor<16x10xf32>) {
          ^bb0(%in: f32, %in_0: f32, %in_1: f32, %in_2: f32, %out: f32):
            %12 = arith.divf %in_0, %in_1 : f32
            %13 = arith.addf %12, %cst : f32
            %14 = arith.mulf %13, %in_2 : f32
            %15 = arith.addf %in, %14 : f32
            linalg.yield %15 : f32
          } -> tensor<16x10xf32>
          iree_tensor_ext.dispatch.tensor.store %11, %3, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : tensor<16x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_96 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_96_matmul_10x64x16_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_96_matmul_10x64x16_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c2503808 = arith.constant 2503808 : index
          %c4096 = arith.constant 4096 : index
          %c2501888 = arith.constant 2501888 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2503808) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c2501888) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<10x64xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf16>> -> tensor<16x64xf16>
          %5 = tensor.empty() : tensor<10x64xf16>
          %6 = tensor.empty() : tensor<10x64xf32>
          %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<10x64xf32>) -> tensor<10x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<16x10xf32>, tensor<16x64xf16>) outs(%7 : tensor<10x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[10, 32], [5, 4], [0, 0, 4]]>} {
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
          %c2501888 = arith.constant 2501888 : index
          %c16981248 = arith.constant 16981248 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2501888) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x64xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c16981248) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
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
      hal.executable.export public @main_dispatch_98_matmul_16x64x10_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_98_matmul_16x64x10_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c2503808 = arith.constant 2503808 : index
          %c202752 = arith.constant 202752 : index
          %c4096 = arith.constant 4096 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2503808) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c202752) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c4096) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [16, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>> -> tensor<16x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>> -> tensor<64x10xf16>
          %5 = tensor.empty() : tensor<16x64xf16>
          %6 = tensor.empty() : tensor<16x64xf32>
          %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<16x64xf32>) -> tensor<16x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<16x10xf32>, tensor<64x10xf16>) outs(%7 : tensor<16x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 2]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %10 = arith.extf %in_0 : f16 to f32
            %11 = arith.mulf %in, %10 : f32
            %12 = arith.addf %out, %11 : f32
            linalg.yield %12 : f32
          } -> tensor<16x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<16x64xf32>) outs(%5 : tensor<16x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<16x64xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : tensor<16x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_99 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_99_matvec_like_16x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_99_matvec_like_16x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant -5.000000e-01 : f32
          %cst_0 = arith.constant 2.000000e+00 : f32
          %cst_1 = arith.constant 6.400000e+01 : f32
          %cst_2 = arith.constant 0.000000e+00 : f32
          %c4096 = arith.constant 4096 : index
          %c11971840 = arith.constant 11971840 : index
          %c2497792 = arith.constant 2497792 : index
          %c2493696 = arith.constant 2493696 : index
          %c16983808 = arith.constant 16983808 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c4096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c11971840) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2497792) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c2493696) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>>
          %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c16983808) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64x64xf32>>
          %5 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf16>> -> tensor<16x64xf16>
          %6 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0], sizes = [16, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x64xf32>> -> tensor<16x64x64xf32>
          %7 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>> -> tensor<16x64xf32>
          %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [16, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>> -> tensor<16x64xf32>
          %9 = tensor.empty() : tensor<16x64x64xf32>
          %10 = tensor.empty() : tensor<16x64xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<16x64xf16>) outs(%10 : tensor<16x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.divf %15, %cst_1 : f32
            linalg.yield %16 : f32
          } -> tensor<16x64xf32>
          %12 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst_2 : f32) outs(%10 : tensor<16x64xf32>) -> tensor<16x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%6, %11 : tensor<16x64x64xf32>, tensor<16x64xf32>) outs(%12 : tensor<16x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_3: f32, %out: f32):
            %15 = arith.mulf %in, %in_3 : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<16x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%11, %7, %13, %8, %6 : tensor<16x64xf32>, tensor<16x64xf32>, tensor<16x64xf32>, tensor<16x64xf32>, tensor<16x64x64xf32>) outs(%9 : tensor<16x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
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
          } -> tensor<16x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %4, offsets = [0, 0, 0], sizes = [16, 64, 64], strides = [1, 1, 1] : tensor<16x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_100 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_100_reduction_1024x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_100_reduction_1024x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %c16983808 = arith.constant 16983808 : index
          %c11971840 = arith.constant 11971840 : index
          %c17245952 = arith.constant 17245952 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c16983808) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c11971840) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c17245952) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x1024xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
          %4 = tensor.empty() : tensor<1024xf32>
          %5 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_0 : f32) outs(%4 : tensor<1024xf32>) -> tensor<1024xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3 : tensor<1024x64xf32>) outs(%5 : tensor<1024xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %10 = arith.negf %in : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<1024xf32>
          %7 = tensor.empty() : tensor<1024x64xf32>
          %8 = tensor.empty() : tensor<64x1024xf32>
          %9:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%3, %6 : tensor<1024x64xf32>, tensor<1024xf32>) outs(%7, %8 : tensor<1024x64xf32>, tensor<64x1024xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32, %out_2: f32):
            %10 = arith.divf %in_1, %cst : f32
            %11 = arith.addf %10, %cst_0 : f32
            %12 = arith.addf %in, %11 : f32
            linalg.yield %12, %12 : f32, f32
          } -> (tensor<1024x64xf32>, tensor<64x1024xf32>)
          iree_tensor_ext.dispatch.tensor.store %9#0, %1, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          iree_tensor_ext.dispatch.tensor.store %9#1, %2, offsets = [0, 0], sizes = [64, 1024], strides = [1, 1] : tensor<64x1024xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x1024xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_101 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_101_matmul_64x128x1024_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_101_matmul_64x128x1024_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 17245952, umax = 17245952, udiv = 17245952>, <umin = 11840768, umax = 11840768, udiv = 11840768>, <umin = 15573248, umax = 15573248, udiv = 15573248>], 
              %4[<umin = 16297216, umax = 16297216, udiv = 16297216>, <umin = 11054336, umax = 11054336, udiv = 11054336>, <umin = 5680384, umax = 5680384, udiv = 5680384>], 
              %5[<umin = 2493696, umax = 2493696, udiv = 2493696>, <umin = 137216, umax = 137216, udiv = 137216>, <umin = 17408256, umax = 17408256, udiv = 17408256>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x1024xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x128xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [64, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x1024xf32>> -> tensor<64x1024xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [1024, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x128xf16>> -> tensor<1024x128xf16>
          %12 = tensor.empty() : tensor<64x128xf16>
          %13 = tensor.empty() : tensor<64x128xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<64x128xf32>) -> tensor<64x128xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x1024xf32>, tensor<1024x128xf16>) outs(%14 : tensor<64x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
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
              %2[<umin = 2493696, umax = 2493696, udiv = 2493696>, <umin = 137216, umax = 137216, udiv = 137216>, <umin = 17408256, umax = 17408256, udiv = 17408256>], 
              %3[<umin = 17897216, umax = 17897216, udiv = 17897216>, <umin = 11574528, umax = 11574528, udiv = 11574528>, <umin = 15962368, umax = 15962368, udiv = 15962368>]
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
      hal.executable.export public @main_dispatch_103_matmul_1024x128x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_103_matmul_1024x128x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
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
              %8[<umin = 11971840, umax = 11971840, udiv = 11971840>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 1371392, umax = 1371392, udiv = 1371392>], 
              %9[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 55296, umax = 55296, udiv = 55296>], 
              %10[<umin = 15772928, umax = 15772928, udiv = 15772928>, <umin = 10530048, umax = 10530048, udiv = 10530048>, <umin = 5156096, umax = 5156096, udiv = 5156096>], 
              %11[<umin = 12496128, umax = 12496128, udiv = 12496128>, <umin = 7253248, umax = 7253248, udiv = 7253248>, <umin = 1903872, umax = 1903872, udiv = 1903872>], 
              %12[<umin = 15248640, umax = 15248640, udiv = 15248640>, <umin = 10005760, umax = 10005760, udiv = 10005760>, <umin = 4631808, umax = 4631808, udiv = 4631808>], 
              %13[<umin = 14724352, umax = 14724352, udiv = 14724352>, <umin = 9481472, umax = 9481472, udiv = 9481472>, <umin = 4107520, umax = 4107520, udiv = 4107520>], 
              %14[<umin = 16983808, umax = 16983808, udiv = 16983808>, <umin = 11740928, umax = 11740928, udiv = 11740928>, <umin = 5680384, umax = 5680384, udiv = 5680384>], 
              %15[<umin = 17932544, umax = 17932544, udiv = 17932544>, <umin = 15148800, umax = 15148800, udiv = 15148800>, <umin = 6204672, umax = 6204672, udiv = 6204672>]
            : index, index, index, index, index, index, index, index
          %17 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>
          %18 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
          %19 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x128xf32>>
          %20 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x128xf32>>
          %21 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#4) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x128xf32>>
          %22 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#5) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x128xf32>>
          %23 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%16#6) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x128xf32>>
          %24 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%16#7) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x1024xf32>>
          %25 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
          %26 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
          %27 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [0, 0], sizes = [1024, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x128xf32>> -> tensor<1024x128xf32>
          %28 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 0], sizes = [1024, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x128xf32>> -> tensor<1024x128xf32>
          %29 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 0], sizes = [1024, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x128xf32>> -> tensor<1024x128xf32>
          %30 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [0, 0], sizes = [1024, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x128xf32>> -> tensor<1024x128xf32>
          %31 = tensor.empty() : tensor<128x1024xf32>
          %32 = tensor.empty() : tensor<1024x128xf32>
          %33 = linalg.fill ins(%cst_4 : f32) outs(%32 : tensor<1024x128xf32>) -> tensor<1024x128xf32>
          %34 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%25, %26 : tensor<1024x64xf32>, tensor<128x64xf16>) outs(%33 : tensor<1024x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_5: f16, %out: f32):
            %36 = arith.extf %in_5 : f16 to f32
            %37 = arith.mulf %in, %36 : f32
            %38 = arith.addf %out, %37 : f32
            linalg.yield %38 : f32
          } -> tensor<1024x128xf32>
          %35:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%34, %27, %28, %29, %30 : tensor<1024x128xf32>, tensor<1024x128xf32>, tensor<1024x128xf32>, tensor<1024x128xf32>, tensor<1024x128xf32>) outs(%32, %31 : tensor<1024x128xf32>, tensor<128x1024xf32>) {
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
          } -> (tensor<1024x128xf32>, tensor<128x1024xf32>)
          iree_tensor_ext.dispatch.tensor.store %35#0, %23, offsets = [0, 0], sizes = [1024, 128], strides = [1, 1] : tensor<1024x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x128xf32>>
          iree_tensor_ext.dispatch.tensor.store %35#1, %24, offsets = [0, 0], sizes = [128, 1024], strides = [1, 1] : tensor<128x1024xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x1024xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_104 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_104_matmul_128x64x1024_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_104_matmul_128x64x1024_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 17932544, umax = 17932544, udiv = 17932544>, <umin = 15148800, umax = 15148800, udiv = 15148800>, <umin = 6204672, umax = 6204672, udiv = 6204672>], 
              %4[<umin = 12365056, umax = 12365056, udiv = 12365056>, <umin = 7122176, umax = 7122176, udiv = 7122176>, <umin = 1772800, umax = 1772800, udiv = 1772800>], 
              %5[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 2460928, umax = 2460928, udiv = 2460928>, <umin = 17408256, umax = 17408256, udiv = 17408256>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x1024xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [128, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x1024xf32>> -> tensor<128x1024xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf16>> -> tensor<1024x64xf16>
          %12 = tensor.empty() : tensor<128x64xf16>
          %13 = tensor.empty() : tensor<128x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<128x64xf32>) -> tensor<128x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<128x1024xf32>, tensor<1024x64xf16>) outs(%14 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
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
              %2[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 2460928, umax = 2460928, udiv = 2460928>, <umin = 17408256, umax = 17408256, udiv = 17408256>], 
              %3[<umin = 12852480, umax = 12852480, udiv = 12852480>, <umin = 7478528, umax = 7478528, udiv = 7478528>, <umin = 6823168, umax = 6823168, udiv = 6823168>]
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
      hal.executable.export public @main_dispatch_106_matmul_1024x64x128_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_106_matmul_1024x64x128_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 16983808, umax = 16983808, udiv = 16983808>, <umin = 11740928, umax = 11740928, udiv = 11740928>, <umin = 5680384, umax = 5680384, udiv = 5680384>], 
              %4[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 38912, umax = 38912, udiv = 38912>], 
              %5[<umin = 12365056, umax = 12365056, udiv = 12365056>, <umin = 7122176, umax = 7122176, udiv = 7122176>, <umin = 55296, umax = 55296, udiv = 55296>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x128xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [1024, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x128xf32>> -> tensor<1024x128xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
          %12 = tensor.empty() : tensor<1024x64xf16>
          %13 = tensor.empty() : tensor<1024x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<1024x64xf32>) -> tensor<1024x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<1024x128xf32>, tensor<64x128xf16>) outs(%14 : tensor<1024x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<1024x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<1024x64xf32>) outs(%12 : tensor<1024x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<1024x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_107 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_107_matvec_like_1024x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_107_matvec_like_1024x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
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
              %5[<umin = 12365056, umax = 12365056, udiv = 12365056>, <umin = 7777536, umax = 7777536, udiv = 7777536>, <umin = 7122176, umax = 7122176, udiv = 7122176>, <umin = 6204672, umax = 6204672, udiv = 6204672>, <umin = 55296, umax = 55296, udiv = 55296>, <umin = 830720, umax = 830720, udiv = 830720>], 
              %6[<umin = 11316480, umax = 11316480, udiv = 11316480>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 5942528, umax = 5942528, udiv = 5942528>, <umin = 1371392, umax = 1371392, udiv = 1371392>, <umin = 564480, umax = 564480, udiv = 564480>, <umin = 302336, umax = 302336, udiv = 302336>], 
              %7[<umin = 2489600, umax = 2489600, udiv = 2489600>, <umin = 2465024, umax = 2465024, udiv = 2465024>, <umin = 2456832, umax = 2456832, udiv = 2456832>, <umin = 2432256, umax = 2432256, udiv = 2432256>, <umin = 1768704, umax = 1768704, udiv = 1768704>, <umin = 826624, umax = 826624, udiv = 826624>], 
              %8[<umin = 2485504, umax = 2485504, udiv = 2485504>, <umin = 2460928, umax = 2460928, udiv = 2460928>, <umin = 2452736, umax = 2452736, udiv = 2452736>, <umin = 2428160, umax = 2428160, udiv = 2428160>, <umin = 1764608, umax = 1764608, udiv = 1764608>, <umin = 0, umax = 0>], 
              %9[<umin = 16983808, umax = 16983808, udiv = 16983808>, <umin = 11578624, umax = 11578624, udiv = 11578624>, <umin = 11740928, umax = 11740928, udiv = 11740928>, <umin = 12165376, umax = 12165376, udiv = 12165376>, <umin = 15573248, umax = 15573248, udiv = 15573248>, <umin = 15573248, umax = 15573248, udiv = 15573248>]
            : index, index, index, index, index
          %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf16>>
          %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>
          %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf16>> -> tensor<1024x64xf16>
          %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
          %18 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<1024xf32>
          %19 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0], sizes = [1024], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024xf32>> -> tensor<1024xf32>
          %20 = tensor.empty() : tensor<1024x64xf32>
          %21 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%16 : tensor<1024x64xf16>) outs(%20 : tensor<1024x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f16, %out: f32):
            %26 = arith.extf %in : f16 to f32
            linalg.yield %26 : f32
          } -> tensor<1024x64xf32>
          %22 = tensor.empty() : tensor<1024xf32>
          %23 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%22 : tensor<1024xf32>) -> tensor<1024xf32>
          %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%17, %21 : tensor<1024x64xf32>, tensor<1024x64xf32>) outs(%23 : tensor<1024xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_3: f32, %out: f32):
            %26 = arith.mulf %in, %in_3 : f32
            %27 = arith.addf %out, %26 : f32
            linalg.yield %27 : f32
          } -> tensor<1024xf32>
          %25 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%21, %18, %24, %19, %17 : tensor<1024x64xf32>, tensor<1024xf32>, tensor<1024xf32>, tensor<1024xf32>, tensor<1024x64xf32>) outs(%20 : tensor<1024x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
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
          } -> tensor<1024x64xf32>
          iree_tensor_ext.dispatch.tensor.store %25, %15, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_108 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_108_reduction_1024x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_108_reduction_1024x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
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
              %4[<umin = 16983808, umax = 16983808, udiv = 16983808>, <umin = 11578624, umax = 11578624, udiv = 11578624>, <umin = 11740928, umax = 11740928, udiv = 11740928>, <umin = 12165376, umax = 12165376, udiv = 12165376>, <umin = 15573248, umax = 15573248, udiv = 15573248>], 
              %5[<umin = 11971840, umax = 11971840, udiv = 11971840>, <umin = 11316480, umax = 11316480, udiv = 11316480>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 5942528, umax = 5942528, udiv = 5942528>, <umin = 1371392, umax = 1371392, udiv = 1371392>], 
              %6[<umin = 11316480, umax = 11316480, udiv = 11316480>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 5942528, umax = 5942528, udiv = 5942528>, <umin = 1371392, umax = 1371392, udiv = 1371392>, <umin = 564480, umax = 564480, udiv = 564480>], 
              %7[<umin = 17245952, umax = 17245952, udiv = 17245952>, <umin = 11840768, umax = 11840768, udiv = 11840768>, <umin = 12003072, umax = 12003072, udiv = 12003072>, <umin = 15573248, umax = 15573248, udiv = 15573248>, <umin = 16259840, umax = 16259840, udiv = 16259840>]
            : index, index, index, index
          %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>
          %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>
          %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x1024xf32>>
          %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
          %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
          %15 = tensor.empty() : tensor<1024xf32>
          %16 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%15 : tensor<1024xf32>) -> tensor<1024xf32>
          %17 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%13 : tensor<1024x64xf32>) outs(%16 : tensor<1024xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %21 = arith.negf %in : f32
            %22 = arith.addf %out, %21 : f32
            linalg.yield %22 : f32
          } -> tensor<1024xf32>
          %18 = tensor.empty() : tensor<1024x64xf32>
          %19 = tensor.empty() : tensor<64x1024xf32>
          %20:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%14, %13, %17 : tensor<1024x64xf32>, tensor<1024x64xf32>, tensor<1024xf32>) outs(%18, %19 : tensor<1024x64xf32>, tensor<64x1024xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32, %out_3: f32):
            %21 = arith.divf %in_2, %cst_0 : f32
            %22 = arith.addf %21, %cst : f32
            %23 = arith.addf %in, %in_1 : f32
            %24 = arith.addf %23, %22 : f32
            linalg.yield %24, %24 : f32, f32
          } -> (tensor<1024x64xf32>, tensor<64x1024xf32>)
          iree_tensor_ext.dispatch.tensor.store %20#0, %11, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          iree_tensor_ext.dispatch.tensor.store %20#1, %12, offsets = [0, 0], sizes = [64, 1024], strides = [1, 1] : tensor<64x1024xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x1024xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_109 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_109_matmul_64x64x1024_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_109_matmul_64x64x1024_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 17245952, umax = 17245952, udiv = 17245952>, <umin = 12003072, umax = 12003072, udiv = 12003072>, <umin = 16259840, umax = 16259840, udiv = 16259840>], 
              %4[<umin = 12233984, umax = 12233984, udiv = 12233984>, <umin = 6991104, umax = 6991104, udiv = 6991104>, <umin = 1633536, umax = 1633536, udiv = 1633536>], 
              %5[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 2452736, umax = 2452736, udiv = 2452736>, <umin = 16521984, umax = 16521984, udiv = 16521984>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x1024xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [64, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x1024xf32>> -> tensor<64x1024xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf16>> -> tensor<1024x64xf16>
          %12 = tensor.empty() : tensor<64x64xf16>
          %13 = tensor.empty() : tensor<64x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<64x64xf32>) -> tensor<64x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x1024xf32>, tensor<1024x64xf16>) outs(%14 : tensor<64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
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
              %2[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 2452736, umax = 2452736, udiv = 2452736>, <umin = 16521984, umax = 16521984, udiv = 16521984>], 
              %3[<umin = 15064320, umax = 15064320, udiv = 15064320>, <umin = 15357696, umax = 15357696, udiv = 15357696>, <umin = 1842432, umax = 1842432, udiv = 1842432>]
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
      hal.executable.export public @main_dispatch_111_matmul_1024x64x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_111_matmul_1024x64x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 11316480, umax = 11316480, udiv = 11316480>, <umin = 5942528, umax = 5942528, udiv = 5942528>, <umin = 564480, umax = 564480, udiv = 564480>], 
              %4[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 96256, umax = 96256, udiv = 96256>, <umin = 30720, umax = 30720, udiv = 30720>], 
              %5[<umin = 12920576, umax = 12920576, udiv = 12920576>, <umin = 7677696, umax = 7677696, udiv = 7677696>, <umin = 38912, umax = 38912, udiv = 38912>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
          %12 = tensor.empty() : tensor<1024x64xf16>
          %13 = tensor.empty() : tensor<1024x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<1024x64xf32>) -> tensor<1024x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<1024x64xf32>, tensor<64x64xf16>) outs(%14 : tensor<1024x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<1024x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<1024x64xf32>) outs(%12 : tensor<1024x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<1024x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_112 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_112_transpose_16x64x4x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_112_transpose_16x64x4x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 12920576, umax = 12920576, udiv = 12920576>, <umin = 7677696, umax = 7677696, udiv = 7677696>, <umin = 38912, umax = 38912, udiv = 38912>], 
              %3[<umin = 11971840, umax = 11971840, udiv = 11971840>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 15573248, umax = 15573248, udiv = 15573248>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x4x16xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x64x16xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [16, 64, 4, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x4x16xf16>> -> tensor<16x64x4x16xf16>
          %8 = tensor.empty() : tensor<16x4x64x16xf32>
          %9 = tensor.empty() : tensor<16x64x4x16xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<16x64x4x16xf16>) outs(%9 : tensor<16x64x4x16xf32>) {
          ^bb0(%in: f16, %out: f32):
            %12 = arith.extf %in : f16 to f32
            linalg.yield %12 : f32
          } -> tensor<16x64x4x16xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%10 : tensor<16x64x4x16xf32>) outs(%8 : tensor<16x4x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<16x4x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %11, %6, offsets = [0, 0, 0, 0], sizes = [16, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<16x4x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x4x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_113 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_113_transpose_16x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_113_transpose_16x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 12920576, umax = 12920576, udiv = 12920576>, <umin = 7677696, umax = 7677696, udiv = 7677696>, <umin = 38912, umax = 38912, udiv = 38912>], 
              %3[<umin = 12233984, umax = 12233984, udiv = 12233984>, <umin = 6991104, umax = 6991104, udiv = 6991104>, <umin = 16259840, umax = 16259840, udiv = 16259840>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x64xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [16, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x64xf16>> -> tensor<16x64x64xf16>
          %8 = tensor.empty() : tensor<16x64x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%7 : tensor<16x64x64xf16>) outs(%8 : tensor<16x64x64xf32>) {
          ^bb0(%in: f16, %out: f32):
            %11 = arith.extf %in : f16 to f32
            linalg.yield %11 : f32
          } -> tensor<16x64x64xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%9 : tensor<16x64x64xf32>) outs(%8 : tensor<16x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 64], [1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<16x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %10, %6, offsets = [0, 0, 0], sizes = [16, 64, 64], strides = [1, 1, 1] : tensor<16x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_114 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_114_batch_matmul_64x16x64x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_114_batch_matmul_64x16x64x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 12233984, umax = 12233984, udiv = 12233984>, <umin = 6991104, umax = 6991104, udiv = 6991104>, <umin = 16259840, umax = 16259840, udiv = 16259840>], 
              %4[<umin = 14200064, umax = 14200064, udiv = 14200064>, <umin = 8957184, umax = 8957184, udiv = 8957184>, <umin = 3583232, umax = 3583232, udiv = 3583232>], 
              %5[<umin = 12920576, umax = 12920576, udiv = 12920576>, <umin = 7677696, umax = 7677696, udiv = 7677696>, <umin = 30720, umax = 30720, udiv = 30720>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x16x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [64, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16x64xf32>> -> tensor<64x16x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf16>> -> tensor<64x64x64xf16>
          %12 = tensor.empty() : tensor<64x16x64xf16>
          %13 = tensor.empty() : tensor<64x16x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<64x16x64xf32>) -> tensor<64x16x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x16x64xf32>, tensor<64x64x64xf16>) outs(%14 : tensor<64x16x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 8, 32], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<64x16x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%15 : tensor<64x16x64xf32>) outs(%12 : tensor<64x16x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<64x16x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0, 0], sizes = [64, 16, 64], strides = [1, 1, 1] : tensor<64x16x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x16x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_116 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_116_batch_matmul_64x64x64x16_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_116_batch_matmul_64x64x64x16_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 11971840, umax = 11971840, udiv = 11971840>, <umin = 6728960, umax = 6728960, udiv = 6728960>, <umin = 15573248, umax = 15573248, udiv = 15573248>], 
              %4[<umin = 16983808, umax = 16983808, udiv = 16983808>, <umin = 11740928, umax = 11740928, udiv = 11740928>, <umin = 12165376, umax = 12165376, udiv = 12165376>], 
              %5[<umin = 14200064, umax = 14200064, udiv = 14200064>, <umin = 11872000, umax = 11872000, udiv = 11872000>, <umin = 12920576, umax = 12920576, udiv = 12920576>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x16xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [64, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x16xf32>> -> tensor<64x64x16xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [64, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16x64xf16>> -> tensor<64x16x64xf16>
          %12 = tensor.empty() : tensor<64x64x64xf16>
          %13 = tensor.empty() : tensor<64x64x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<64x64x64xf32>) -> tensor<64x64x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x64x16xf32>, tensor<64x16x64xf16>) outs(%14 : tensor<64x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 8, 32], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<64x64x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%15 : tensor<64x64x64xf32>) outs(%12 : tensor<64x64x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<64x64x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_117 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_117_elementwise_transpose_64x16x64_f16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_117_elementwise_transpose_64x16x64_f16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 12920576, umax = 12920576, udiv = 12920576>, <umin = 7677696, umax = 7677696, udiv = 7677696>, <umin = 30720, umax = 30720, udiv = 30720>], 
              %3[<umin = 15673088, umax = 15673088, udiv = 15673088>, <umin = 16097536, umax = 16097536, udiv = 16097536>, <umin = 13969152, umax = 13969152, udiv = 13969152>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16x64xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x16xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [64, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x16x64xf16>> -> tensor<64x16x64xf16>
          %8 = tensor.empty() : tensor<64x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%7 : tensor<64x16x64xf16>) outs(%8 : tensor<64x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 64], [1, 1, 4]]>} {
          ^bb0(%in: f16, %out: f32):
            %10 = arith.extf %in : f16 to f32
            linalg.yield %10 : f32
          } -> tensor<64x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0], sizes = [64, 64, 16], strides = [1, 1, 1] : tensor<64x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_118 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_118_elementwise_4096x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_118_elementwise_4096x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 1.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 14200064, umax = 14200064, udiv = 14200064>, <umin = 11872000, umax = 11872000, udiv = 11872000>, <umin = 12920576, umax = 12920576, udiv = 12920576>], 
              %4[<umin = 2469120, umax = 2469120, udiv = 2469120>, <umin = 2436352, umax = 2436352, udiv = 2436352>, <umin = 1355008, umax = 1355008, udiv = 1355008>], 
              %5[<umin = 17932544, umax = 17932544, udiv = 17932544>, <umin = 12920576, umax = 12920576, udiv = 12920576>, <umin = 3583232, umax = 3583232, udiv = 3583232>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x64xf16>> -> tensor<4096x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
          %12 = tensor.empty() : tensor<4096x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10 : tensor<4096x64xf16>) outs(%12 : tensor<4096x64xf32>) {
          ^bb0(%in: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            linalg.yield %15 : f32
          } -> tensor<4096x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%13, %11 : tensor<4096x64xf32>, tensor<4096xf32>) outs(%12 : tensor<4096x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %15 = arith.mulf %in_0, %in_0 : f32
            %16 = arith.divf %cst, %15 : f32
            %17 = arith.mulf %in, %16 : f32
            linalg.yield %17 : f32
          } -> tensor<4096x64xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [4096, 64], strides = [1, 1] : tensor<4096x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_119 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_119_matvec_like_64x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_119_matvec_like_64x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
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
              %6[<umin = 14200064, umax = 14200064, udiv = 14200064>, <umin = 11872000, umax = 11872000, udiv = 11872000>, <umin = 12920576, umax = 12920576, udiv = 12920576>], 
              %7[<umin = 17932544, umax = 17932544, udiv = 17932544>, <umin = 12920576, umax = 12920576, udiv = 12920576>, <umin = 3583232, umax = 3583232, udiv = 3583232>], 
              %8[<umin = 13151488, umax = 13151488, udiv = 13151488>, <umin = 7908608, umax = 7908608, udiv = 7908608>, <umin = 2534656, umax = 2534656, udiv = 2534656>], 
              %9[<umin = 2469120, umax = 2469120, udiv = 2469120>, <umin = 2436352, umax = 2436352, udiv = 2436352>, <umin = 1355008, umax = 1355008, udiv = 1355008>], 
              %10[<umin = 18981120, umax = 18981120, udiv = 18981120>, <umin = 8957184, umax = 8957184, udiv = 8957184>, <umin = 4631808, umax = 4631808, udiv = 4631808>], 
              %11[<umin = 20029696, umax = 20029696, udiv = 20029696>, <umin = 10005760, umax = 10005760, udiv = 10005760>, <umin = 5680384, umax = 5680384, udiv = 5680384>]
            : index, index, index, index, index, index
          %13 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf16>>
          %14 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
          %16 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
          %17 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%12#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          %18 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%12#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          %19 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf16>> -> tensor<64x64x64xf16>
          %20 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>> -> tensor<64x64x64xf32>
          %21 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>> -> tensor<64x64x64xf32>
          %22 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
          %23 = tensor.empty() : tensor<64x64x64xf32>
          %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%19 : tensor<64x64x64xf16>) outs(%23 : tensor<64x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f16, %out: f32):
            %29 = arith.extf %in : f16 to f32
            linalg.yield %29 : f32
          } -> tensor<64x64x64xf32>
          %25 = tensor.empty() : tensor<64x64xf32>
          %26 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst_0 : f32) outs(%25 : tensor<64x64xf32>) -> tensor<64x64xf32>
          %27 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%20, %21 : tensor<64x64x64xf32>, tensor<64x64x64xf32>) outs(%26 : tensor<64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %29 = arith.mulf %in, %in_1 : f32
            %30 = arith.addf %out, %29 : f32
            linalg.yield %30 : f32
          } -> tensor<64x64xf32>
          %28:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%24, %22, %27, %21 : tensor<64x64x64xf32>, tensor<64x64xf32>, tensor<64x64xf32>, tensor<64x64x64xf32>) outs(%23, %23 : tensor<64x64x64xf32>, tensor<64x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %in_3: f32, %out: f32, %out_4: f32):
            %29 = arith.negf %in_2 : f32
            %30 = arith.addf %29, %cst_0 : f32
            %31 = arith.divf %in, %in_1 : f32
            %32 = arith.addf %31, %30 : f32
            %33 = arith.mulf %32, %in_3 : f32
            %34 = arith.divf %33, %cst : f32
            linalg.yield %34, %34 : f32, f32
          } -> (tensor<64x64x64xf32>, tensor<64x64x64xf32>)
          iree_tensor_ext.dispatch.tensor.store %28#0, %17, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          iree_tensor_ext.dispatch.tensor.store %28#1, %18, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : tensor<64x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_120 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_120_batch_matmul_64x64x16x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_120_batch_matmul_64x64x16x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 20029696, umax = 20029696, udiv = 20029696>, <umin = 18981120, umax = 18981120, udiv = 18981120>, <umin = 10005760, umax = 10005760, udiv = 10005760>, <umin = 8957184, umax = 8957184, udiv = 8957184>, <umin = 5680384, umax = 5680384, udiv = 5680384>, <umin = 4631808, umax = 4631808, udiv = 4631808>], 
              %4[<umin = 11578624, umax = 11578624, udiv = 11578624>, <umin = 11709696, umax = 11709696, udiv = 11709696>, <umin = 6335744, umax = 6335744, udiv = 6335744>, <umin = 6466816, umax = 6466816, udiv = 6466816>, <umin = 961792, umax = 961792, udiv = 961792>, <umin = 1092864, umax = 1092864, udiv = 1092864>], 
              %5[<umin = 16983808, umax = 16983808, udiv = 16983808>, <umin = 11578624, umax = 11578624, udiv = 11578624>, <umin = 16359680, umax = 16359680, udiv = 16359680>, <umin = 6335744, umax = 6335744, udiv = 6335744>, <umin = 30720, umax = 30720, udiv = 30720>, <umin = 961792, umax = 961792, udiv = 961792>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x16xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x16xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [64, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x64xf32>> -> tensor<64x64x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [64, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64x16xf16>> -> tensor<64x64x16xf16>
          %12 = tensor.empty() : tensor<64x64x16xf16>
          %13 = tensor.empty() : tensor<64x64x16xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<64x64x16xf32>) -> tensor<64x64x16xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x64x64xf32>, tensor<64x64x16xf16>) outs(%14 : tensor<64x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 16, 16], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<64x64x16xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%15 : tensor<64x64x16xf32>) outs(%12 : tensor<64x64x16xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<64x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0, 0], sizes = [64, 64, 16], strides = [1, 1, 1] : tensor<64x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_121 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_121_elementwise_65536_f16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_121_elementwise_65536_f16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 16983808, umax = 16983808, udiv = 16983808>, <umin = 11578624, umax = 11578624, udiv = 11578624>, <umin = 16359680, umax = 16359680, udiv = 16359680>, <umin = 6335744, umax = 6335744, udiv = 6335744>, <umin = 30720, umax = 30720, udiv = 30720>, <umin = 961792, umax = 961792, udiv = 961792>], 
              %3[<umin = 18194688, umax = 18194688, udiv = 18194688>, <umin = 12920576, umax = 12920576, udiv = 12920576>, <umin = 7939840, umax = 7939840, udiv = 7939840>, <umin = 10005760, umax = 10005760, udiv = 10005760>, <umin = 2451200, umax = 2451200, udiv = 2451200>, <umin = 5680384, umax = 5680384, udiv = 5680384>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<65536xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<65536xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [65536], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<65536xf16>> -> tensor<65536xf16>
          %8 = tensor.empty() : tensor<65536xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%7 : tensor<65536xf16>) outs(%8 : tensor<65536xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[64], [4]]>} {
          ^bb0(%in: f16, %out: f32):
            %10 = arith.extf %in : f16 to f32
            linalg.yield %10 : f32
          } -> tensor<65536xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0], sizes = [65536], strides = [1] : tensor<65536xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<65536xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_124 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_124_elementwise_transpose_3x16x4x64x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_124_elementwise_transpose_3x16x4x64x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [16, 1, 1]>} {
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
              %5[<umin = 15148800, umax = 15148800, udiv = 15148800>, <umin = 15573248, umax = 15573248, udiv = 15573248>, <umin = 13444864, umax = 13444864, udiv = 13444864>], 
              %6[<umin = 17932544, umax = 17932544, udiv = 17932544>, <umin = 7677696, umax = 7677696, udiv = 7677696>, <umin = 2189056, umax = 2189056, udiv = 2189056>], 
              %7[<umin = 12920576, umax = 12920576, udiv = 12920576>, <umin = 10005760, umax = 10005760, udiv = 10005760>, <umin = 5680384, umax = 5680384, udiv = 5680384>], 
              %8[<umin = 11578624, umax = 11578624, udiv = 11578624>, <umin = 6335744, umax = 6335744, udiv = 6335744>, <umin = 961792, umax = 961792, udiv = 961792>], 
              %9[<umin = 13707008, umax = 13707008, udiv = 13707008>, <umin = 8464128, umax = 8464128, udiv = 8464128>, <umin = 2975488, umax = 2975488, udiv = 2975488>]
            : index, index, index, index, index
          %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x16x4x64x16xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x16x4x64x16xf32>>
          %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x16x4x64x16xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64x3x4x16xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x4x16x16x64xf32>>
          %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0, 0, 0, 0], sizes = [3, 16, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x16x4x64x16xf32>> -> tensor<3x16x4x64x16xf32>
          %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0, 0, 0, 0], sizes = [3, 16, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x16x4x64x16xf32>> -> tensor<3x16x4x64x16xf32>
          %18 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0, 0, 0, 0], sizes = [3, 16, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x16x4x64x16xf32>> -> tensor<3x16x4x64x16xf32>
          %19 = tensor.empty() : tensor<3x4x16x16x64xf32>
          %20 = tensor.empty() : tensor<16x64x3x4x16xf32>
          %21:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d1, d3, d0, d2, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%16, %17, %18 : tensor<3x16x4x64x16xf32>, tensor<3x16x4x64x16xf32>, tensor<3x16x4x64x16xf32>) outs(%20, %19 : tensor<16x64x3x4x16xf32>, tensor<3x4x16x16x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[0, 0, 1, 1, 16], [0, 0, 1, 1, 1]]>} {
          ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32, %out_2: f32):
            %22 = arith.addf %in, %in_0 : f32
            %23 = arith.addf %22, %in_1 : f32
            linalg.yield %23, %23 : f32, f32
          } -> (tensor<16x64x3x4x16xf32>, tensor<3x4x16x16x64xf32>)
          iree_tensor_ext.dispatch.tensor.store %21#0, %14, offsets = [0, 0, 0, 0, 0], sizes = [16, 64, 3, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<16x64x3x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64x3x4x16xf32>>
          iree_tensor_ext.dispatch.tensor.store %21#1, %15, offsets = [0, 0, 0, 0, 0], sizes = [3, 4, 16, 16, 64], strides = [1, 1, 1, 1, 1] : tensor<3x4x16x16x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x4x16x16x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_125 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_125_matmul_192x64x1024_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_125_matmul_192x64x1024_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 13707008, umax = 13707008, udiv = 13707008>, <umin = 8464128, umax = 8464128, udiv = 8464128>, <umin = 2975488, umax = 2975488, udiv = 2975488>], 
              %4[<umin = 7777536, umax = 7777536, udiv = 7777536>, <umin = 6204672, umax = 6204672, udiv = 6204672>, <umin = 830720, umax = 830720, udiv = 830720>], 
              %5[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 2436352, umax = 2436352, udiv = 2436352>, <umin = 7153408, umax = 7153408, udiv = 7153408>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x1024xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [192, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x1024xf32>> -> tensor<192x1024xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf16>> -> tensor<1024x64xf16>
          %12 = tensor.empty() : tensor<192x64xf16>
          %13 = tensor.empty() : tensor<192x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<192x64xf32>) -> tensor<192x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<192x1024xf32>, tensor<1024x64xf16>) outs(%14 : tensor<192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[12, 32], [6, 4], [0, 0, 4]]>} {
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
              %2[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 2436352, umax = 2436352, udiv = 2436352>, <umin = 7153408, umax = 7153408, udiv = 7153408>], 
              %3[<umin = 17274624, umax = 17274624, udiv = 17274624>, <umin = 11900672, umax = 11900672, udiv = 11900672>, <umin = 2217728, umax = 2217728, udiv = 2217728>]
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
      hal.executable.export public @main_dispatch_127_matmul_1024x64x192_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_127_matmul_1024x64x192_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 11578624, umax = 11578624, udiv = 11578624>, <umin = 6335744, umax = 6335744, udiv = 6335744>, <umin = 961792, umax = 961792, udiv = 961792>], 
              %4[<umin = 137216, umax = 137216, udiv = 137216>, <umin = 71680, umax = 71680, udiv = 71680>, <umin = 6144, umax = 6144, udiv = 6144>], 
              %5[<umin = 7777536, umax = 7777536, udiv = 7777536>, <umin = 6204672, umax = 6204672, udiv = 6204672>, <umin = 830720, umax = 830720, udiv = 830720>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x192xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [1024, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x192xf32>> -> tensor<1024x192xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>> -> tensor<64x192xf16>
          %12 = tensor.empty() : tensor<1024x64xf16>
          %13 = tensor.empty() : tensor<1024x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<1024x64xf32>) -> tensor<1024x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<1024x192xf32>, tensor<64x192xf16>) outs(%14 : tensor<1024x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<1024x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<1024x64xf32>) outs(%12 : tensor<1024x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<1024x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_187 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_187_reduction_1024x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_187_reduction_1024x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %c15573248 = arith.constant 15573248 : index
          %c564480 = arith.constant 564480 : index
          %c302336 = arith.constant 302336 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c15573248) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c564480) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c302336) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
          %5 = tensor.empty() : tensor<1024xf32>
          %6 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_0 : f32) outs(%5 : tensor<1024xf32>) -> tensor<1024xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3 : tensor<1024x64xf32>) outs(%6 : tensor<1024xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %10 = arith.negf %in : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<1024xf32>
          %8 = tensor.empty() : tensor<1024x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4, %3, %7 : tensor<1024x64xf32>, tensor<1024x64xf32>, tensor<1024xf32>) outs(%8 : tensor<1024x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32):
            %10 = arith.divf %in_2, %cst : f32
            %11 = arith.addf %10, %cst_0 : f32
            %12 = arith.addf %in, %in_1 : f32
            %13 = arith.addf %12, %11 : f32
            linalg.yield %13 : f32
          } -> tensor<1024x64xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_188 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_188_reduction_4096x16_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_188_reduction_4096x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c302336 = arith.constant 302336 : index
          %c838912 = arith.constant 838912 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c302336) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x4096xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c838912) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [16, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x4096xf32>> -> tensor<16x4096xf32>
          %3 = tensor.empty() : tensor<4096xf32>
          %4 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 16]]>} ins(%cst : f32) outs(%3 : tensor<4096xf32>) -> tensor<4096xf32>
          %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%2 : tensor<16x4096xf32>) outs(%4 : tensor<4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 16]]>} {
          ^bb0(%in: f32, %out: f32):
            %7 = arith.addf %out, %in : f32
            linalg.yield %7 : f32
          } -> tensor<4096xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%5 : tensor<4096xf32>) outs(%3 : tensor<4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 16]]>} {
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
      hal.executable.export public @main_dispatch_189_transpose_1024x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_189_transpose_1024x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c302336 = arith.constant 302336 : index
          %c564480 = arith.constant 564480 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c302336) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c564480) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x1024xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
          %3 = tensor.empty() : tensor<64x1024xf32>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<1024x64xf32>) outs(%3 : tensor<64x1024xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<64x1024xf32>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [64, 1024], strides = [1, 1] : tensor<64x1024xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x1024xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_190 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_190_matmul_64x48x1024_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_190_matmul_64x48x1024_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c564480 = arith.constant 564480 : index
          %c204032 = arith.constant 204032 : index
          %c7153408 = arith.constant 7153408 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c564480) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x1024xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c204032) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x48xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c7153408) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x48xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 1024], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x1024xf32>> -> tensor<64x1024xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [1024, 48], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x48xf16>> -> tensor<1024x48xf16>
          %5 = tensor.empty() : tensor<64x48xf16>
          %6 = tensor.empty() : tensor<64x48xf32>
          %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<64x48xf32>) -> tensor<64x48xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<64x1024xf32>, tensor<1024x48xf16>) outs(%7 : tensor<64x48xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16, 16], [4, 4], [0, 0, 4]]>} {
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
          %c7153408 = arith.constant 7153408 : index
          %c1251072 = arith.constant 1251072 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c7153408) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x48xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c1251072) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<48x64xf32>>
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
          %c16559360 = arith.constant 16559360 : index
          %c17508096 = arith.constant 17508096 : index
          %c12496128 = arith.constant 12496128 : index
          %c14724352 = arith.constant 14724352 : index
          %c16983808 = arith.constant 16983808 : index
          %c11316480 = arith.constant 11316480 : index
          %c7253248 = arith.constant 7253248 : index
          %c15148800 = arith.constant 15148800 : index
          %c11740928 = arith.constant 11740928 : index
          %c15835392 = arith.constant 15835392 : index
          %c6728960 = arith.constant 6728960 : index
          %c1764608 = arith.constant 1764608 : index
          %c2189056 = arith.constant 2189056 : index
          %c826624 = arith.constant 826624 : index
          %c1251072 = arith.constant 1251072 : index
          %c64 = arith.constant 64 : index
          %c424512 = arith.constant 424512 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c16559360) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c17508096) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c12496128) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %5 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c14724352) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %6 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c16983808) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %7 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c11316480) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %8 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c7253248) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %9 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c15148800) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %10 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c11740928) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %11 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c15835392) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %12 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c6728960) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %13 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c1764608) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %14 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c2189056) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %15 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c826624) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %16 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c1251072) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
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
  util.func public @main(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view, %arg2: !hal.buffer_view, %arg3: !hal.buffer_view) -> (!hal.buffer_view, !hal.buffer_view, !hal.buffer_view) attributes {iree.abi.stub, iree.reflection = {iree.abi.declaration = "sync func @main(%input0: tensor<106112xf32>, %input1: tensor<106112xf32>, %input2: tensor<16x32x32x3xi8> {iree.abi.encoding = tensor<16x32x32x3xui8>}, %input3: tensor<16xi32>) -> (%output0: tensor<106112xf32>, %output1: tensor<106112xf32>, %output2: tensor<f32>)"}} {
    %c0 = arith.constant 0 : index
    %c21078272 = arith.constant 21078272 : index
    %c1251072 = arith.constant 1251072 : index
    %c2189056 = arith.constant 2189056 : index
    %c13444864 = arith.constant 13444864 : index
    %c15835392 = arith.constant 15835392 : index
    %c15573248 = arith.constant 15573248 : index
    %c7677696 = arith.constant 7677696 : index
    %c11740928 = arith.constant 11740928 : index
    %c15148800 = arith.constant 15148800 : index
    %c12920576 = arith.constant 12920576 : index
    %c17932544 = arith.constant 17932544 : index
    %c17508096 = arith.constant 17508096 : index
    %c16983808 = arith.constant 16983808 : index
    %c16559360 = arith.constant 16559360 : index
    %c14724352 = arith.constant 14724352 : index
    %c12496128 = arith.constant 12496128 : index
    %c11316480 = arith.constant 11316480 : index
    %c10005760 = arith.constant 10005760 : index
    %c7253248 = arith.constant 7253248 : index
    %c6728960 = arith.constant 6728960 : index
    %c5680384 = arith.constant 5680384 : index
    %c1764608 = arith.constant 1764608 : index
    %c826624 = arith.constant 826624 : index
    %c848960 = arith.constant 848960 : index
    %c424512 = arith.constant 424512 : index
    %c106112 = arith.constant 106112 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c3 = arith.constant 3 : index
    %c0_i8 = arith.constant 0 : i8
    %c424448 = arith.constant 424448 : index
    %c49152 = arith.constant 49152 : index
    %c64 = arith.constant 64 : index
    %c786432 = arith.constant 786432 : index
    %c4 = arith.constant 4 : index
    %c0_i32 = arith.constant 0 : i32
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
    %c302336_i32 = arith.constant 302336 : i32
    %c564480_i32 = arith.constant 564480 : i32
    %c826624_i32 = arith.constant 826624 : i32
    %c830720_i32 = arith.constant 830720 : i32
    %c961792_i32 = arith.constant 961792 : i32
    %c1748224_i32 = arith.constant 1748224 : i32
    %c1092864_i32 = arith.constant 1092864 : i32
    %c1223936_i32 = arith.constant 1223936 : i32
    %c1355008_i32 = arith.constant 1355008 : i32
    %c1486080_i32 = arith.constant 1486080 : i32
    %c2534656_i32 = arith.constant 2534656 : i32
    %c3583232_i32 = arith.constant 3583232 : i32
    %c1371392_i32 = arith.constant 1371392 : i32
    %c1633536_i32 = arith.constant 1633536 : i32
    %c1764608_i32 = arith.constant 1764608 : i32
    %c1768704_i32 = arith.constant 1768704 : i32
    %c1772800_i32 = arith.constant 1772800 : i32
    %c1903872_i32 = arith.constant 1903872 : i32
    %c4107520_i32 = arith.constant 4107520 : i32
    %c4631808_i32 = arith.constant 4631808 : i32
    %c5156096_i32 = arith.constant 5156096 : i32
    %c5680384_i32 = arith.constant 5680384 : i32
    %c5942528_i32 = arith.constant 5942528 : i32
    %c2428160_i32 = arith.constant 2428160 : i32
    %c2432256_i32 = arith.constant 2432256 : i32
    %c6204672_i32 = arith.constant 6204672 : i32
    %c6335744_i32 = arith.constant 6335744 : i32
    %c7122176_i32 = arith.constant 7122176 : i32
    %c6466816_i32 = arith.constant 6466816 : i32
    %c6597888_i32 = arith.constant 6597888 : i32
    %c6728960_i32 = arith.constant 6728960 : i32
    %c6860032_i32 = arith.constant 6860032 : i32
    %c7908608_i32 = arith.constant 7908608 : i32
    %c2436352_i32 = arith.constant 2436352 : i32
    %c8957184_i32 = arith.constant 8957184 : i32
    %c6991104_i32 = arith.constant 6991104 : i32
    %c2452736_i32 = arith.constant 2452736 : i32
    %c2456832_i32 = arith.constant 2456832 : i32
    %c7253248_i32 = arith.constant 7253248 : i32
    %c9481472_i32 = arith.constant 9481472 : i32
    %c10005760_i32 = arith.constant 10005760 : i32
    %c10530048_i32 = arith.constant 10530048 : i32
    %c11054336_i32 = arith.constant 11054336 : i32
    %c11316480_i32 = arith.constant 11316480 : i32
    %c2460928_i32 = arith.constant 2460928 : i32
    %c2465024_i32 = arith.constant 2465024 : i32
    %c7777536_i32 = arith.constant 7777536 : i32
    %c11578624_i32 = arith.constant 11578624 : i32
    %c12365056_i32 = arith.constant 12365056 : i32
    %c11709696_i32 = arith.constant 11709696 : i32
    %c11840768_i32 = arith.constant 11840768 : i32
    %c11971840_i32 = arith.constant 11971840 : i32
    %c12102912_i32 = arith.constant 12102912 : i32
    %c13151488_i32 = arith.constant 13151488 : i32
    %c2469120_i32 = arith.constant 2469120 : i32
    %c14200064_i32 = arith.constant 14200064 : i32
    %c12233984_i32 = arith.constant 12233984 : i32
    %c2485504_i32 = arith.constant 2485504 : i32
    %c2489600_i32 = arith.constant 2489600 : i32
    %c12496128_i32 = arith.constant 12496128 : i32
    %c14724352_i32 = arith.constant 14724352 : i32
    %c15248640_i32 = arith.constant 15248640 : i32
    %c15772928_i32 = arith.constant 15772928 : i32
    %c16297216_i32 = arith.constant 16297216 : i32
    %c16559360_i32 = arith.constant 16559360 : i32
    %c2493696_i32 = arith.constant 2493696 : i32
    %c2497792_i32 = arith.constant 2497792 : i32
    %c16983808_i32 = arith.constant 16983808 : i32
    %c17245952_i32 = arith.constant 17245952 : i32
    %c17897216_i32 = arith.constant 17897216 : i32
    %c17932544_i32 = arith.constant 17932544 : i32
    %c12852480_i32 = arith.constant 12852480 : i32
    %c15064320_i32 = arith.constant 15064320 : i32
    %c12920576_i32 = arith.constant 12920576 : i32
    %c15673088_i32 = arith.constant 15673088 : i32
    %c18981120_i32 = arith.constant 18981120 : i32
    %c20029696_i32 = arith.constant 20029696 : i32
    %c18194688_i32 = arith.constant 18194688 : i32
    %c15148800_i32 = arith.constant 15148800 : i32
    %c13707008_i32 = arith.constant 13707008 : i32
    %c17274624_i32 = arith.constant 17274624 : i32
    %c11574528_i32 = arith.constant 11574528 : i32
    %c11740928_i32 = arith.constant 11740928 : i32
    %c7478528_i32 = arith.constant 7478528 : i32
    %c12003072_i32 = arith.constant 12003072 : i32
    %c15357696_i32 = arith.constant 15357696 : i32
    %c7677696_i32 = arith.constant 7677696 : i32
    %c11872000_i32 = arith.constant 11872000 : i32
    %c16097536_i32 = arith.constant 16097536 : i32
    %c16359680_i32 = arith.constant 16359680 : i32
    %c7939840_i32 = arith.constant 7939840 : i32
    %c15573248_i32 = arith.constant 15573248 : i32
    %c8464128_i32 = arith.constant 8464128 : i32
    %c11900672_i32 = arith.constant 11900672 : i32
    %c12165376_i32 = arith.constant 12165376 : i32
    %c17408256_i32 = arith.constant 17408256 : i32
    %c15962368_i32 = arith.constant 15962368 : i32
    %c6823168_i32 = arith.constant 6823168 : i32
    %c16259840_i32 = arith.constant 16259840 : i32
    %c16521984_i32 = arith.constant 16521984 : i32
    %c1842432_i32 = arith.constant 1842432 : i32
    %c13969152_i32 = arith.constant 13969152 : i32
    %c2451200_i32 = arith.constant 2451200 : i32
    %c13444864_i32 = arith.constant 13444864 : i32
    %c2189056_i32 = arith.constant 2189056 : i32
    %c2975488_i32 = arith.constant 2975488 : i32
    %c7153408_i32 = arith.constant 7153408 : i32
    %c2217728_i32 = arith.constant 2217728 : i32
    %__hoisted_tensor_f32 = util.global.load immutable @__hoisted_tensor_f32 : !stream.resource<constant>
    %element_type_f32 = hal.element_type<f32> : i32
    %dense_row_major = hal.encoding_type<dense_row_major> : i32
    hal.buffer_view.assert<%arg0 : !hal.buffer_view> message("input0") shape([%c106112]) type(%element_type_f32) encoding(%dense_row_major)
    %0 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg0 : !hal.buffer_view -> tensor<106112xf32> in !stream.resource<external>{%c424448}
    hal.buffer_view.assert<%arg1 : !hal.buffer_view> message("input1") shape([%c106112]) type(%element_type_f32) encoding(%dense_row_major)
    %1 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg1 : !hal.buffer_view -> tensor<106112xf32> in !stream.resource<external>{%c424448}
    %element_type_ui8 = hal.element_type<ui8> : i32
    hal.buffer_view.assert<%arg2 : !hal.buffer_view> message("input2") shape([%c16, %c32, %c32, %c3]) type(%element_type_ui8) encoding(%dense_row_major)
    %2 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg2 : !hal.buffer_view -> tensor<16x32x32x3xui8> in !stream.resource<external>{%c49152}
    %element_type_i32 = hal.element_type<i32> : i32
    hal.buffer_view.assert<%arg3 : !hal.buffer_view> message("input3") shape([%c16]) type(%element_type_i32) encoding(%dense_row_major)
    %3 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg3 : !hal.buffer_view -> tensor<16xi32> in !stream.resource<external>{%c64}
    %result, %result_timepoint = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<external>{%c848960} => !stream.timepoint
    %result_0, %result_timepoint_1 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<transient>{%c21078272} => !stream.timepoint
    %4 = stream.timepoint.join max(%result_timepoint, %result_timepoint_1) => !stream.timepoint
    %5 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%4) => with(%0 as %arg4: !stream.resource<external>{%c424448}, %2 as %arg5: !stream.resource<external>{%c49152}, %3 as %arg6: !stream.resource<external>{%c64}, %__hoisted_tensor_f32 as %arg7: !stream.resource<constant>{%c4}, %1 as %arg8: !stream.resource<external>{%c424448}, %result as %arg9: !stream.resource<external>{%c848960}, %result_0 as %arg10: !stream.resource<transient>{%c21078272}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_0::@vulkan_spirv_fb::@main_dispatch_0_elementwise_3072_f32xf16 {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_1::@vulkan_spirv_fb::@main_dispatch_1_elementwise_12288_f32xf16(%c28672_i32, %c6144_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_2::@vulkan_spirv_fb::@main_dispatch_2_elementwise_4096_f32xf16(%c77824_i32, %c30720_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c94208_i32, %c38912_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c126976_i32, %c55296_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_1::@vulkan_spirv_fb::@main_dispatch_1_elementwise_12288_f32xf16(%c159744_i32, %c71680_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_2::@vulkan_spirv_fb::@main_dispatch_2_elementwise_4096_f32xf16(%c208896_i32, %c96256_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c225280_i32, %c104448_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c258048_i32, %c120832_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_1::@vulkan_spirv_fb::@main_dispatch_1_elementwise_12288_f32xf16(%c290816_i32, %c137216_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_2::@vulkan_spirv_fb::@main_dispatch_2_elementwise_4096_f32xf16(%c339968_i32, %c161792_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c356352_i32, %c169984_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c389120_i32, %c186368_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_13::@vulkan_spirv_fb::@main_dispatch_13_elementwise_640_f32xf16 {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_14::@vulkan_spirv_fb::@main_dispatch_14_elementwise_transpose_128x4x8x12_i8xf16 {
          ro %arg5[%c0 for %c49152] : !stream.resource<external>{%c49152},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_15::@vulkan_spirv_fb::@main_dispatch_15_matmul_1024x64x48_f16xf16xf32 {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_16::@vulkan_spirv_fb::@main_dispatch_16_elementwise_16x4096_f32 {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_1024x64_f32(%c564480_i32, %c302336_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_1024x64_f32(%c302336_i32, %c0_i32, %c826624_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_1024x64_f32xf32xf16(%c302336_i32, %c826624_i32, %c830720_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_matmul_1024x192x64_f16xf16xf32(%c830720_i32, %c6144_i32, %c961792_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_transpose_16x64x3x4x16_f32(%c961792_i32, %c1748224_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@vulkan_spirv_fb::@main_dispatch_22_elementwise_16x4x64x16_f32xf16(%c1748224_i32, %c961792_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_23::@vulkan_spirv_fb::@main_dispatch_23_elementwise_16x4x64x16_f32xf16(%c1748224_i32, %c1092864_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@vulkan_spirv_fb::@main_dispatch_24_elementwise_16x4x64x16_f32xf16(%c1748224_i32, %c1223936_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_64x64x16_f16(%c1092864_i32, %c1355008_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@vulkan_spirv_fb::@main_dispatch_26_batch_matmul_64x64x64x16_f16xf16xf32(%c961792_i32, %c1355008_i32, %c1486080_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_27::@vulkan_spirv_fb::@main_dispatch_27_reduction_4096x64_f32(%c1486080_i32, %c2534656_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@vulkan_spirv_fb::@main_dispatch_28_reduction_4096x64_f32(%c2534656_i32, %c1355008_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_29::@vulkan_spirv_fb::@main_dispatch_29_softmax_16x4x64x64xf32_generic(%c1486080_i32, %c3583232_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@vulkan_spirv_fb::@main_dispatch_30_batch_matmul_64x64x16x64_f16xf16xf32(%c3583232_i32, %c1223936_i32, %c1371392_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_31::@vulkan_spirv_fb::@main_dispatch_31_elementwise_transpose_16x4x64x16_f32xf16(%c1371392_i32, %c1633536_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_32::@vulkan_spirv_fb::@main_dispatch_32_matmul_1024x64x64_f16xf16xf32(%c1633536_i32, %c30720_i32, %c564480_i32, %c1371392_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_1024x64_f32(%c1371392_i32, %c564480_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_1024x64_f32(%c564480_i32, %c1764608_i32, %c1768704_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_1024x64_f32xf32xf16(%c564480_i32, %c1768704_i32, %c1772800_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_36::@vulkan_spirv_fb::@main_dispatch_36_matmul_1024x128x64_f16xf16xf32(%c1772800_i32, %c38912_i32, %c1903872_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_37::@vulkan_spirv_fb::@main_dispatch_37_elementwise_131072_f32xf32xf32xf32xf16(%c1903872_i32, %c4107520_i32, %c4631808_i32, %c5156096_i32, %c5680384_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_38::@vulkan_spirv_fb::@main_dispatch_38_matmul_1024x64x128_f16xf16xf32(%c5680384_i32, %c55296_i32, %c1371392_i32, %c5942528_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_1024x64_f32(%c5942528_i32, %c1371392_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_1024x64_f32(%c1371392_i32, %c2428160_i32, %c2432256_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_1024x64_f32xf32xf16(%c1371392_i32, %c2432256_i32, %c6204672_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_matmul_1024x192x64_f16xf16xf32(%c6204672_i32, %c71680_i32, %c6335744_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_transpose_16x64x3x4x16_f32(%c6335744_i32, %c7122176_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@vulkan_spirv_fb::@main_dispatch_22_elementwise_16x4x64x16_f32xf16(%c7122176_i32, %c6335744_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_23::@vulkan_spirv_fb::@main_dispatch_23_elementwise_16x4x64x16_f32xf16(%c7122176_i32, %c6466816_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@vulkan_spirv_fb::@main_dispatch_24_elementwise_16x4x64x16_f32xf16(%c7122176_i32, %c6597888_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_64x64x16_f16(%c6466816_i32, %c6728960_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@vulkan_spirv_fb::@main_dispatch_26_batch_matmul_64x64x64x16_f16xf16xf32(%c6335744_i32, %c6728960_i32, %c6860032_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_27::@vulkan_spirv_fb::@main_dispatch_27_reduction_4096x64_f32(%c6860032_i32, %c7908608_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@vulkan_spirv_fb::@main_dispatch_28_reduction_4096x64_f32(%c7908608_i32, %c2436352_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_29::@vulkan_spirv_fb::@main_dispatch_29_softmax_16x4x64x64xf32_generic(%c6860032_i32, %c8957184_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@vulkan_spirv_fb::@main_dispatch_30_batch_matmul_64x64x16x64_f16xf16xf32(%c8957184_i32, %c6597888_i32, %c6728960_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_31::@vulkan_spirv_fb::@main_dispatch_31_elementwise_transpose_16x4x64x16_f32xf16(%c6728960_i32, %c6991104_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_32::@vulkan_spirv_fb::@main_dispatch_32_matmul_1024x64x64_f16xf16xf32(%c6991104_i32, %c96256_i32, %c5942528_i32, %c6728960_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_1024x64_f32(%c6728960_i32, %c5942528_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_1024x64_f32(%c5942528_i32, %c2452736_i32, %c2456832_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_1024x64_f32xf32xf16(%c5942528_i32, %c2456832_i32, %c7122176_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_36::@vulkan_spirv_fb::@main_dispatch_36_matmul_1024x128x64_f16xf16xf32(%c7122176_i32, %c104448_i32, %c7253248_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_37::@vulkan_spirv_fb::@main_dispatch_37_elementwise_131072_f32xf32xf32xf32xf16(%c7253248_i32, %c9481472_i32, %c10005760_i32, %c10530048_i32, %c11054336_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_38::@vulkan_spirv_fb::@main_dispatch_38_matmul_1024x64x128_f16xf16xf32(%c11054336_i32, %c120832_i32, %c6728960_i32, %c11316480_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_1024x64_f32(%c11316480_i32, %c6728960_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_1024x64_f32(%c6728960_i32, %c2460928_i32, %c2465024_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_1024x64_f32xf32xf16(%c6728960_i32, %c2465024_i32, %c7777536_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_matmul_1024x192x64_f16xf16xf32(%c7777536_i32, %c137216_i32, %c11578624_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_transpose_16x64x3x4x16_f32(%c11578624_i32, %c12365056_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@vulkan_spirv_fb::@main_dispatch_22_elementwise_16x4x64x16_f32xf16(%c12365056_i32, %c11578624_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_23::@vulkan_spirv_fb::@main_dispatch_23_elementwise_16x4x64x16_f32xf16(%c12365056_i32, %c11709696_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@vulkan_spirv_fb::@main_dispatch_24_elementwise_16x4x64x16_f32xf16(%c12365056_i32, %c11840768_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_64x64x16_f16(%c11709696_i32, %c11971840_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@vulkan_spirv_fb::@main_dispatch_26_batch_matmul_64x64x64x16_f16xf16xf32(%c11578624_i32, %c11971840_i32, %c12102912_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_27::@vulkan_spirv_fb::@main_dispatch_27_reduction_4096x64_f32(%c12102912_i32, %c13151488_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@vulkan_spirv_fb::@main_dispatch_28_reduction_4096x64_f32(%c13151488_i32, %c2469120_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_29::@vulkan_spirv_fb::@main_dispatch_29_softmax_16x4x64x64xf32_generic(%c12102912_i32, %c14200064_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@vulkan_spirv_fb::@main_dispatch_30_batch_matmul_64x64x16x64_f16xf16xf32(%c14200064_i32, %c11840768_i32, %c11971840_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_31::@vulkan_spirv_fb::@main_dispatch_31_elementwise_transpose_16x4x64x16_f32xf16(%c11971840_i32, %c12233984_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_32::@vulkan_spirv_fb::@main_dispatch_32_matmul_1024x64x64_f16xf16xf32(%c12233984_i32, %c161792_i32, %c11316480_i32, %c11971840_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_1024x64_f32(%c11971840_i32, %c11316480_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_1024x64_f32(%c11316480_i32, %c2485504_i32, %c2489600_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_1024x64_f32xf32xf16(%c11316480_i32, %c2489600_i32, %c12365056_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_36::@vulkan_spirv_fb::@main_dispatch_36_matmul_1024x128x64_f16xf16xf32(%c12365056_i32, %c169984_i32, %c12496128_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_37::@vulkan_spirv_fb::@main_dispatch_37_elementwise_131072_f32xf32xf32xf32xf16(%c12496128_i32, %c14724352_i32, %c15248640_i32, %c15772928_i32, %c16297216_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_38::@vulkan_spirv_fb::@main_dispatch_38_matmul_1024x64x128_f16xf16xf32(%c16297216_i32, %c186368_i32, %c11971840_i32, %c16559360_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_1024x64_f32(%c16559360_i32, %c11971840_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_1024x64_f32(%c11971840_i32, %c2493696_i32, %c2497792_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_85::@vulkan_spirv_fb::@main_dispatch_85_matvec_like_16x64x64_f32 {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_86::@vulkan_spirv_fb::@main_dispatch_86_matmul_16x10x64_f16xf16xf32 {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_87::@vulkan_spirv_fb::@main_dispatch_87_reduction_16x10_f32 {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_88::@vulkan_spirv_fb::@main_dispatch_88_reduction_16x10_f32 {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_89::@vulkan_spirv_fb::@main_dispatch_89_elementwise_16x10_f32 {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_90::@vulkan_spirv_fb::@main_dispatch_90_elementwise_broadcast_16x10_i32xf32 {
          ro %arg6[%c0 for %c64] : !stream.resource<external>{%c64},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_91::@vulkan_spirv_fb::@main_dispatch_91_matvec_like_16x10_f32 {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_92::@vulkan_spirv_fb::@main_dispatch_92_reduction_16_f32 {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_93::@vulkan_spirv_fb::@main_dispatch_93_elementwise {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960}
        }
        stream.cmd.dispatch @main_dispatch_94::@vulkan_spirv_fb::@main_dispatch_94_elementwise_160_f32 {
          ro %arg7[%c0 for %c4] : !stream.resource<constant>{%c4},
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_95::@vulkan_spirv_fb::@main_dispatch_95_reduction_16x10_f32 {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_96::@vulkan_spirv_fb::@main_dispatch_96_matmul_10x64x16_f32xf16xf32 {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c16559360 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_97::@vulkan_spirv_fb::@main_dispatch_97_elementwise_transpose_10x64_f16xf32 {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_98::@vulkan_spirv_fb::@main_dispatch_98_matmul_16x64x10_f32xf16xf32 {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_99::@vulkan_spirv_fb::@main_dispatch_99_matvec_like_16x64x64_f32 {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_100::@vulkan_spirv_fb::@main_dispatch_100_reduction_1024x64_f32 {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@vulkan_spirv_fb::@main_dispatch_101_matmul_64x128x1024_f32xf16xf32(%c17245952_i32, %c16297216_i32, %c2493696_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c17508096 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@vulkan_spirv_fb::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c2493696_i32, %c17897216_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_103::@vulkan_spirv_fb::@main_dispatch_103_matmul_1024x128x64_f32xf16xf32(%c11971840_i32, %c186368_i32, %c15772928_i32, %c12496128_i32, %c15248640_i32, %c14724352_i32, %c16983808_i32, %c17932544_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@vulkan_spirv_fb::@main_dispatch_104_matmul_128x64x1024_f32xf16xf32(%c17932544_i32, %c12365056_i32, %c186368_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c12496128 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@vulkan_spirv_fb::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c186368_i32, %c12852480_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_106::@vulkan_spirv_fb::@main_dispatch_106_matmul_1024x64x128_f32xf16xf32(%c16983808_i32, %c169984_i32, %c12365056_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_1024x64_f32(%c12365056_i32, %c11316480_i32, %c2489600_i32, %c2485504_i32, %c16983808_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_1024x64_f32(%c16983808_i32, %c11971840_i32, %c11316480_i32, %c17245952_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@vulkan_spirv_fb::@main_dispatch_109_matmul_64x64x1024_f32xf16xf32(%c17245952_i32, %c12233984_i32, %c169984_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c14724352 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@vulkan_spirv_fb::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c169984_i32, %c15064320_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_111::@vulkan_spirv_fb::@main_dispatch_111_matmul_1024x64x64_f32xf16xf32(%c11316480_i32, %c161792_i32, %c12920576_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@vulkan_spirv_fb::@main_dispatch_112_transpose_16x64x4x16_f32(%c12920576_i32, %c11971840_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_113::@vulkan_spirv_fb::@main_dispatch_113_transpose_16x64x64_f32(%c12920576_i32, %c12233984_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@vulkan_spirv_fb::@main_dispatch_114_batch_matmul_64x16x64x64_f32xf16xf32(%c12233984_i32, %c14200064_i32, %c12920576_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_64x64x16_f16(%c11840768_i32, %c16983808_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@vulkan_spirv_fb::@main_dispatch_116_batch_matmul_64x64x64x16_f32xf16xf32(%c11971840_i32, %c16983808_i32, %c14200064_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c15148800 for %c786432] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@vulkan_spirv_fb::@main_dispatch_117_elementwise_transpose_64x16x64_f16xf32(%c12920576_i32, %c15673088_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_118::@vulkan_spirv_fb::@main_dispatch_118_elementwise_4096x64_f32(%c14200064_i32, %c2469120_i32, %c17932544_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@vulkan_spirv_fb::@main_dispatch_119_matvec_like_64x64x64_f32(%c14200064_i32, %c17932544_i32, %c13151488_i32, %c2469120_i32, %c18981120_i32, %c20029696_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_64x64x16x64_f32xf16xf32(%c20029696_i32, %c11578624_i32, %c16983808_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c17932544 for %c786432] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_65536_f16xf32(%c16983808_i32, %c18194688_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_64x64x16x64_f32xf16xf32(%c18981120_i32, %c11709696_i32, %c11578624_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c12920576 for %c786432] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_65536_f16xf32(%c11578624_i32, %c12920576_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_124::@vulkan_spirv_fb::@main_dispatch_124_elementwise_transpose_3x16x4x64x16_f32(%c15148800_i32, %c17932544_i32, %c12920576_i32, %c11578624_i32, %c13707008_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@vulkan_spirv_fb::@main_dispatch_125_matmul_192x64x1024_f32xf16xf32(%c13707008_i32, %c7777536_i32, %c161792_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c16983808 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@vulkan_spirv_fb::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c161792_i32, %c17274624_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_127::@vulkan_spirv_fb::@main_dispatch_127_matmul_1024x64x192_f32xf16xf32(%c11578624_i32, %c137216_i32, %c7777536_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_1024x64_f32(%c7777536_i32, %c6728960_i32, %c2465024_i32, %c2460928_i32, %c11578624_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_1024x64_f32(%c11578624_i32, %c11316480_i32, %c6728960_i32, %c11840768_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@vulkan_spirv_fb::@main_dispatch_101_matmul_64x128x1024_f32xf16xf32(%c11840768_i32, %c11054336_i32, %c137216_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c11316480 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@vulkan_spirv_fb::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c137216_i32, %c11574528_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_103::@vulkan_spirv_fb::@main_dispatch_103_matmul_1024x128x64_f32xf16xf32(%c6728960_i32, %c120832_i32, %c10530048_i32, %c7253248_i32, %c10005760_i32, %c9481472_i32, %c11740928_i32, %c15148800_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@vulkan_spirv_fb::@main_dispatch_104_matmul_128x64x1024_f32xf16xf32(%c15148800_i32, %c7122176_i32, %c2460928_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c7253248 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@vulkan_spirv_fb::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c2460928_i32, %c7478528_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_106::@vulkan_spirv_fb::@main_dispatch_106_matmul_1024x64x128_f32xf16xf32(%c11740928_i32, %c104448_i32, %c7122176_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_1024x64_f32(%c7122176_i32, %c5942528_i32, %c2456832_i32, %c2452736_i32, %c11740928_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_1024x64_f32(%c11740928_i32, %c6728960_i32, %c5942528_i32, %c12003072_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@vulkan_spirv_fb::@main_dispatch_109_matmul_64x64x1024_f32xf16xf32(%c12003072_i32, %c6991104_i32, %c2452736_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c15148800 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@vulkan_spirv_fb::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c2452736_i32, %c15357696_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_111::@vulkan_spirv_fb::@main_dispatch_111_matmul_1024x64x64_f32xf16xf32(%c5942528_i32, %c96256_i32, %c7677696_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@vulkan_spirv_fb::@main_dispatch_112_transpose_16x64x4x16_f32(%c7677696_i32, %c6728960_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_113::@vulkan_spirv_fb::@main_dispatch_113_transpose_16x64x64_f32(%c7677696_i32, %c6991104_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@vulkan_spirv_fb::@main_dispatch_114_batch_matmul_64x16x64x64_f32xf16xf32(%c6991104_i32, %c8957184_i32, %c7677696_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_64x64x16_f16(%c6597888_i32, %c11740928_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@vulkan_spirv_fb::@main_dispatch_116_batch_matmul_64x64x64x16_f32xf16xf32(%c6728960_i32, %c11740928_i32, %c11872000_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c15573248 for %c786432] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@vulkan_spirv_fb::@main_dispatch_117_elementwise_transpose_64x16x64_f16xf32(%c7677696_i32, %c16097536_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_118::@vulkan_spirv_fb::@main_dispatch_118_elementwise_4096x64_f32(%c11872000_i32, %c2436352_i32, %c12920576_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@vulkan_spirv_fb::@main_dispatch_119_matvec_like_64x64x64_f32(%c11872000_i32, %c12920576_i32, %c7908608_i32, %c2436352_i32, %c8957184_i32, %c10005760_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_64x64x16x64_f32xf16xf32(%c10005760_i32, %c6335744_i32, %c16359680_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c7677696 for %c786432] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_65536_f16xf32(%c16359680_i32, %c7939840_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_64x64x16x64_f32xf16xf32(%c8957184_i32, %c6466816_i32, %c6335744_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c10005760 for %c786432] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_65536_f16xf32(%c6335744_i32, %c10005760_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_124::@vulkan_spirv_fb::@main_dispatch_124_elementwise_transpose_3x16x4x64x16_f32(%c15573248_i32, %c7677696_i32, %c10005760_i32, %c6335744_i32, %c8464128_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@vulkan_spirv_fb::@main_dispatch_125_matmul_192x64x1024_f32xf16xf32(%c8464128_i32, %c6204672_i32, %c2436352_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c11740928 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@vulkan_spirv_fb::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c2436352_i32, %c11900672_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_127::@vulkan_spirv_fb::@main_dispatch_127_matmul_1024x64x192_f32xf16xf32(%c6335744_i32, %c71680_i32, %c6204672_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_1024x64_f32(%c6204672_i32, %c1371392_i32, %c2432256_i32, %c2428160_i32, %c12165376_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_1024x64_f32(%c12165376_i32, %c5942528_i32, %c1371392_i32, %c15573248_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@vulkan_spirv_fb::@main_dispatch_101_matmul_64x128x1024_f32xf16xf32(%c15573248_i32, %c5680384_i32, %c17408256_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c15835392 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@vulkan_spirv_fb::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c17408256_i32, %c15962368_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_103::@vulkan_spirv_fb::@main_dispatch_103_matmul_1024x128x64_f32xf16xf32(%c1371392_i32, %c55296_i32, %c5156096_i32, %c1903872_i32, %c4631808_i32, %c4107520_i32, %c5680384_i32, %c6204672_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@vulkan_spirv_fb::@main_dispatch_104_matmul_128x64x1024_f32xf16xf32(%c6204672_i32, %c1772800_i32, %c17408256_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c6728960 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@vulkan_spirv_fb::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c17408256_i32, %c6823168_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_106::@vulkan_spirv_fb::@main_dispatch_106_matmul_1024x64x128_f32xf16xf32(%c5680384_i32, %c38912_i32, %c55296_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_1024x64_f32(%c55296_i32, %c564480_i32, %c1768704_i32, %c1764608_i32, %c15573248_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_1024x64_f32(%c15573248_i32, %c1371392_i32, %c564480_i32, %c16259840_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@vulkan_spirv_fb::@main_dispatch_109_matmul_64x64x1024_f32xf16xf32(%c16259840_i32, %c1633536_i32, %c16521984_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c1764608 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@vulkan_spirv_fb::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c16521984_i32, %c1842432_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_111::@vulkan_spirv_fb::@main_dispatch_111_matmul_1024x64x64_f32xf16xf32(%c564480_i32, %c30720_i32, %c38912_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@vulkan_spirv_fb::@main_dispatch_112_transpose_16x64x4x16_f32(%c38912_i32, %c15573248_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_113::@vulkan_spirv_fb::@main_dispatch_113_transpose_16x64x64_f32(%c38912_i32, %c16259840_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@vulkan_spirv_fb::@main_dispatch_114_batch_matmul_64x16x64x64_f32xf16xf32(%c16259840_i32, %c3583232_i32, %c30720_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_64x64x16_f16(%c1223936_i32, %c12165376_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@vulkan_spirv_fb::@main_dispatch_116_batch_matmul_64x64x64x16_f32xf16xf32(%c15573248_i32, %c12165376_i32, %c12920576_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c13444864 for %c786432] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@vulkan_spirv_fb::@main_dispatch_117_elementwise_transpose_64x16x64_f16xf32(%c30720_i32, %c13969152_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_118::@vulkan_spirv_fb::@main_dispatch_118_elementwise_4096x64_f32(%c12920576_i32, %c1355008_i32, %c3583232_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@vulkan_spirv_fb::@main_dispatch_119_matvec_like_64x64x64_f32(%c12920576_i32, %c3583232_i32, %c2534656_i32, %c1355008_i32, %c4631808_i32, %c5680384_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_64x64x16x64_f32xf16xf32(%c5680384_i32, %c961792_i32, %c30720_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c2189056 for %c786432] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_65536_f16xf32(%c30720_i32, %c2451200_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_64x64x16x64_f32xf16xf32(%c4631808_i32, %c1092864_i32, %c961792_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c5680384 for %c786432] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_65536_f16xf32(%c961792_i32, %c5680384_i32 : i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_124::@vulkan_spirv_fb::@main_dispatch_124_elementwise_transpose_3x16x4x64x16_f32(%c13444864_i32, %c2189056_i32, %c5680384_i32, %c961792_i32, %c2975488_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@vulkan_spirv_fb::@main_dispatch_125_matmul_192x64x1024_f32xf16xf32(%c2975488_i32, %c830720_i32, %c7153408_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c2189056 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@vulkan_spirv_fb::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c7153408_i32, %c2217728_i32 : i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_127::@vulkan_spirv_fb::@main_dispatch_127_matmul_1024x64x192_f32xf16xf32(%c961792_i32, %c6144_i32, %c830720_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_1024x64_f32(%c830720_i32, %c302336_i32, %c826624_i32, %c0_i32, %c15573248_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_187::@vulkan_spirv_fb::@main_dispatch_187_reduction_1024x64_f32 {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c826624 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_188::@vulkan_spirv_fb::@main_dispatch_188_reduction_4096x16_f32 {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.dispatch @main_dispatch_189::@vulkan_spirv_fb::@main_dispatch_189_transpose_1024x64_f32 {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_190::@vulkan_spirv_fb::@main_dispatch_190_matmul_64x48x1024_f32xf16xf32 {
          ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
          wo %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
        }
        stream.cmd.fill %c0_i8, %arg10[%c1251072 for %c424448] : i8 -> !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_191::@vulkan_spirv_fb::@main_dispatch_191_elementwise_transpose_64x48_f16xf32 {
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        rw %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272}
      }
      stream.cmd.dispatch @main_dispatch_192::@vulkan_spirv_fb::@main_dispatch_192_elementwise_106112_f32 {
        ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
        ro %arg8[%c0 for %c424448] : !stream.resource<external>{%c424448},
        ro %arg10[%c0 for %c21078272] : !stream.resource<transient>{%c21078272},
        wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960},
        wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960}
      }
    } => !stream.timepoint
    %6 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%5) => %result_0 : !stream.resource<transient>{%c21078272} => !stream.timepoint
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