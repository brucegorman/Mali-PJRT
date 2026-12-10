module @jit_step attributes {stream.affinity.default = #hal.device.affinity<@__device_0>} {
  util.global private @__device_0 = #hal.device.target<"vulkan", [#hal.executable.target<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>]> : !hal.device
  util.global private @__hoisted_tensor_f32 : !stream.resource<constant>
  util.initializer {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c-1140850688_i32 = arith.constant -1140850688 : i32
    %result, %result_timepoint = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<constant>{%c4} => !stream.timepoint
    %0 = stream.cmd.execute once on(#hal.device.affinity<@__device_0>) await(%result_timepoint) => with(%result as %arg0: !stream.resource<constant>{%c4}) {
      stream.cmd.fill %c-1140850688_i32, %arg0[%c0 for %c4] : i32 -> !stream.resource<constant>{%c4}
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
      hal.executable.export public @main_dispatch_14_elementwise_transpose_1024x4x8x12_i8xf16 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_14_elementwise_transpose_1024x4x8x12_i8xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [1, 8, 2]>} {
          %cst = arith.constant 0.00784313772 : f32
          %cst_0 = arith.constant 1.000000e+00 : f32
          %c0 = arith.constant 0 : index
          %c204032 = arith.constant 204032 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x4x8x12xi8>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c204032) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x8x4x12xf16>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0, 0], sizes = [1024, 4, 8, 12], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x4x8x12xi8>> -> tensor<1024x4x8x12xi8>
          %3 = tensor.empty() : tensor<1024x8x4x12xf16>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2 : tensor<1024x4x8x12xi8>) outs(%3 : tensor<1024x8x4x12xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 2, 8, 4], [0, 1, 1, 4]]>} {
          ^bb0(%in: i8, %out: f16):
            %5 = arith.uitofp %in : i8 to f32
            %6 = arith.mulf %5, %cst : f32
            %7 = arith.subf %6, %cst_0 : f32
            %8 = arith.truncf %7 : f32 to f16
            linalg.yield %8 : f16
          } -> tensor<1024x8x4x12xf16>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0, 0, 0], sizes = [1024, 8, 4, 12], strides = [1, 1, 1, 1] : tensor<1024x8x4x12xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x8x4x12xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_15 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_15_matmul_8192x64x48_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_15_matmul_8192x64x48_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c204032 = arith.constant 204032 : index
          %c0 = arith.constant 0 : index
          %c990464 = arith.constant 990464 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c204032) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x48xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<48x64xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c990464) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [8192, 48], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x48xf16>> -> tensor<8192x48xf16>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [48, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<48x64xf16>> -> tensor<48x64xf16>
          %5 = tensor.empty() : tensor<8192x64xf32>
          %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<8192x64xf32>) -> tensor<8192x64xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<8192x48xf16>, tensor<48x64xf16>) outs(%6 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %8 = arith.extf %in : f16 to f32
            %9 = arith.extf %in_0 : f16 to f32
            %10 = arith.mulf %8, %9 : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<8192x64xf32>
          iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_16 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_16_elementwise_128x4096_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_16_elementwise_128x4096_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c990464 = arith.constant 990464 : index
          %c12288 = arith.constant 12288 : index
          %c3087616 = arith.constant 3087616 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c990464) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4096xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12288) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c3087616) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4096xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [128, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4096xf32>> -> tensor<128x4096xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [4096], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>> -> tensor<4096xf32>
          %5 = tensor.empty() : tensor<128x4096xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %4 : tensor<128x4096xf32>, tensor<4096xf32>) outs(%5 : tensor<128x4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %7 = arith.addf %in, %in_0 : f32
            linalg.yield %7 : f32
          } -> tensor<128x4096xf32>
          iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0, 0], sizes = [128, 4096], strides = [1, 1] : tensor<128x4096xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4096xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_17 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_17_reduction_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_17_reduction_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 3087616, umax = 3087616, udiv = 3087616>, <umin = 9575680, umax = 9575680, udiv = 9575680>, <umin = 46144768, umax = 46144768, udiv = 46144768>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 89136384, umax = 89136384, udiv = 89136384>, <umin = 94379264, umax = 94379264, udiv = 94379264>, <umin = 131079424, umax = 131079424, udiv = 131079424>], 
              %3[<umin = 990464, umax = 990464, udiv = 990464>, <umin = 3087616, umax = 3087616, udiv = 3087616>, <umin = 9575680, umax = 9575680, udiv = 9575680>, <umin = 46144768, umax = 46144768, udiv = 46144768>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 89136384, umax = 89136384, udiv = 89136384>, <umin = 94379264, umax = 94379264, udiv = 94379264>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %8 = tensor.empty() : tensor<8192xf32>
          %9 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_0 : f32) outs(%8 : tensor<8192xf32>) -> tensor<8192xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<8192x64xf32>) outs(%9 : tensor<8192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %13 = arith.addf %out, %in : f32
            linalg.yield %13 : f32
          } -> tensor<8192xf32>
          %11 = tensor.empty() : tensor<8192x64xf32>
          %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7, %10 : tensor<8192x64xf32>, tensor<8192xf32>) outs(%11 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %13 = arith.divf %in_1, %cst : f32
            %14 = arith.subf %in, %13 : f32
            linalg.yield %14 : f32
          } -> tensor<8192x64xf32>
          iree_tensor_ext.dispatch.tensor.store %12, %6, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_18 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_18_reduction_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_18_reduction_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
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
              %3[<umin = 990464, umax = 990464, udiv = 990464>, <umin = 3087616, umax = 3087616, udiv = 3087616>, <umin = 9575680, umax = 9575680, udiv = 9575680>, <umin = 46144768, umax = 46144768, udiv = 46144768>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 89136384, umax = 89136384, udiv = 89136384>, <umin = 94379264, umax = 94379264, udiv = 94379264>], 
              %4[<umin = 5184768, umax = 5184768, udiv = 5184768>, <umin = 12721408, umax = 12721408, udiv = 12721408>, <umin = 18029824, umax = 18029824, udiv = 18029824>, <umin = 18226432, umax = 18226432, udiv = 18226432>, <umin = 18291968, umax = 18291968, udiv = 18291968>, <umin = 18488576, umax = 18488576, udiv = 18488576>, <umin = 18554112, umax = 18554112, udiv = 18554112>], 
              %5[<umin = 5217536, umax = 5217536, udiv = 5217536>, <umin = 12754176, umax = 12754176, udiv = 12754176>, <umin = 18062592, umax = 18062592, udiv = 18062592>, <umin = 18259200, umax = 18259200, udiv = 18259200>, <umin = 18324736, umax = 18324736, udiv = 18324736>, <umin = 18521344, umax = 18521344, udiv = 18521344>, <umin = 18586880, umax = 18586880, udiv = 18586880>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %11 = tensor.empty() : tensor<8192xf32>
          %12 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_1 : f32) outs(%11 : tensor<8192xf32>) -> tensor<8192xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%10 : tensor<8192x64xf32>) outs(%12 : tensor<8192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %15 = arith.mulf %in, %in : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<8192xf32>
          %14:2 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%13 : tensor<8192xf32>) outs(%11, %11 : tensor<8192xf32>, tensor<8192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32, %out_2: f32):
            %15 = arith.divf %in, %cst_0 : f32
            %16 = arith.addf %15, %cst : f32
            %17 = math.rsqrt %16 : f32
            linalg.yield %16, %17 : f32, f32
          } -> (tensor<8192xf32>, tensor<8192xf32>)
          iree_tensor_ext.dispatch.tensor.store %14#0, %8, offsets = [0], sizes = [8192], strides = [1] : tensor<8192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192xf32>>
          iree_tensor_ext.dispatch.tensor.store %14#1, %9, offsets = [0], sizes = [8192], strides = [1] : tensor<8192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_19 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_19_elementwise_8192x64_f32xf32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_19_elementwise_8192x64_f32xf32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 990464, umax = 990464, udiv = 990464>, <umin = 3087616, umax = 3087616, udiv = 3087616>, <umin = 9575680, umax = 9575680, udiv = 9575680>, <umin = 46144768, umax = 46144768, udiv = 46144768>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 89136384, umax = 89136384, udiv = 89136384>], 
              %4[<umin = 5217536, umax = 5217536, udiv = 5217536>, <umin = 12754176, umax = 12754176, udiv = 12754176>, <umin = 18062592, umax = 18062592, udiv = 18062592>, <umin = 18259200, umax = 18259200, udiv = 18259200>, <umin = 18324736, umax = 18324736, udiv = 18324736>, <umin = 18521344, umax = 18521344, udiv = 18521344>], 
              %5[<umin = 5250304, umax = 5250304, udiv = 5250304>, <umin = 12786944, umax = 12786944, udiv = 12786944>, <umin = 48241920, umax = 48241920, udiv = 48241920>, <umin = 55581952, umax = 55581952, udiv = 55581952>, <umin = 60824832, umax = 60824832, udiv = 60824832>, <umin = 97524992, umax = 97524992, udiv = 97524992>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [8192], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>> -> tensor<8192xf32>
          %12 = tensor.empty() : tensor<8192x64xf16>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10, %11 : tensor<8192x64xf32>, tensor<8192xf32>) outs(%12 : tensor<8192x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f16):
            %14 = arith.mulf %in, %in_0 : f32
            %15 = arith.truncf %14 : f32 to f16
            linalg.yield %15 : f16
          } -> tensor<8192x64xf16>
          iree_tensor_ext.dispatch.tensor.store %13, %9, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_20 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_20_matmul_8192x192x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_20_matmul_8192x192x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 5250304, umax = 5250304, udiv = 5250304>, <umin = 48241920, umax = 48241920, udiv = 48241920>, <umin = 60824832, umax = 60824832, udiv = 60824832>], 
              %4[<umin = 6144, umax = 6144, udiv = 6144>, <umin = 71680, umax = 71680, udiv = 71680>, <umin = 137216, umax = 137216, udiv = 137216>], 
              %5[<umin = 6298880, umax = 6298880, udiv = 6298880>, <umin = 49290496, umax = 49290496, udiv = 49290496>, <umin = 91233536, umax = 91233536, udiv = 91233536>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x192xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>> -> tensor<8192x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>> -> tensor<64x192xf16>
          %12 = tensor.empty() : tensor<8192x192xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<8192x192xf32>) -> tensor<8192x192xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<8192x64xf16>, tensor<64x192xf16>) outs(%13 : tensor<8192x192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.extf %in_0 : f16 to f32
            %17 = arith.mulf %15, %16 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<8192x192xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [8192, 192], strides = [1, 1] : tensor<8192x192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_21 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_21_transpose_128x64x3x4x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_21_transpose_128x64x3x4x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 6298880, umax = 6298880, udiv = 6298880>, <umin = 49290496, umax = 49290496, udiv = 49290496>, <umin = 91233536, umax = 91233536, udiv = 91233536>], 
              %3[<umin = 12590336, umax = 12590336, udiv = 12590336>, <umin = 55581952, umax = 55581952, udiv = 55581952>, <umin = 97524992, umax = 97524992, udiv = 97524992>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x3x4x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x128x4x64x16xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0, 0], sizes = [128, 64, 3, 4, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x3x4x16xf32>> -> tensor<128x64x3x4x16xf32>
          %8 = tensor.empty() : tensor<3x128x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d2, d0, d3, d1, d4)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<128x64x3x4x16xf32>) outs(%8 : tensor<3x128x4x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1, 4, 16], [0, 0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<3x128x4x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0, 0], sizes = [3, 128, 4, 64, 16], strides = [1, 1, 1, 1, 1] : tensor<3x128x4x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x128x4x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_22 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_22_elementwise_128x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_22_elementwise_128x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 12590336, umax = 12590336, udiv = 12590336>, <umin = 55581952, umax = 55581952, udiv = 55581952>, <umin = 97524992, umax = 97524992, udiv = 97524992>], 
              %3[<umin = 6298880, umax = 6298880, udiv = 6298880>, <umin = 49290496, umax = 49290496, udiv = 49290496>, <umin = 91233536, umax = 91233536, udiv = 91233536>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x64x16xf16>>
          %7 = tensor.empty() : tensor<128x4x64x16xf16>
          %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0, 0], sizes = [1, 128, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>> -> tensor<128x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<128x4x64x16xf32>) outs(%7 : tensor<128x4x64x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<128x4x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [128, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<128x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_23 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_23_elementwise_128x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_23_elementwise_128x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 12590336, umax = 12590336, udiv = 12590336>, <umin = 55581952, umax = 55581952, udiv = 55581952>, <umin = 97524992, umax = 97524992, udiv = 97524992>], 
              %3[<umin = 7347456, umax = 7347456, udiv = 7347456>, <umin = 50339072, umax = 50339072, udiv = 50339072>, <umin = 92282112, umax = 92282112, udiv = 92282112>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x64x16xf16>>
          %7 = tensor.empty() : tensor<128x4x64x16xf16>
          %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [1, 0, 0, 0, 0], sizes = [1, 128, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>> -> tensor<128x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<128x4x64x16xf32>) outs(%7 : tensor<128x4x64x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<128x4x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [128, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<128x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_24 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_24_elementwise_128x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_24_elementwise_128x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 12590336, umax = 12590336, udiv = 12590336>, <umin = 55581952, umax = 55581952, udiv = 55581952>, <umin = 97524992, umax = 97524992, udiv = 97524992>], 
              %3[<umin = 8396032, umax = 8396032, udiv = 8396032>, <umin = 51387648, umax = 51387648, udiv = 51387648>, <umin = 93330688, umax = 93330688, udiv = 93330688>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x64x16xf16>>
          %7 = tensor.empty() : tensor<128x4x64x16xf16>
          %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [2, 0, 0, 0, 0], sizes = [1, 128, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>> -> tensor<128x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<128x4x64x16xf32>) outs(%7 : tensor<128x4x64x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<128x4x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [128, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<128x4x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_25 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_25_transpose_512x64x16_f16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_25_transpose_512x64x16_f16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 7347456, umax = 7347456, udiv = 7347456>, <umin = 50339072, umax = 50339072, udiv = 50339072>, <umin = 92282112, umax = 92282112, udiv = 92282112>, <umin = 93330688, umax = 93330688, udiv = 93330688>, <umin = 51387648, umax = 51387648, udiv = 51387648>, <umin = 8396032, umax = 8396032, udiv = 8396032>], 
              %3[<umin = 9444608, umax = 9444608, udiv = 9444608>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 94379264, umax = 94379264, udiv = 94379264>, <umin = 101095168, umax = 101095168, udiv = 101095168>, <umin = 101095168, umax = 101095168, udiv = 101095168>, <umin = 12097280, umax = 12097280, udiv = 12097280>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x16x64xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [512, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf16>> -> tensor<512x64x16xf16>
          %8 = tensor.empty() : tensor<512x16x64xf16>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%7 : tensor<512x64x16xf16>) outs(%8 : tensor<512x16x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 4, 16], [1, 1, 4]]>} {
          ^bb0(%in: f16, %out: f16):
            linalg.yield %in : f16
          } -> tensor<512x16x64xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0], sizes = [512, 16, 64], strides = [1, 1, 1] : tensor<512x16x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x16x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_26 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_26_batch_matmul_512x64x64x16_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_26_batch_matmul_512x64x64x16_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 4.000000e+00 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 6298880, umax = 6298880, udiv = 6298880>, <umin = 49290496, umax = 49290496, udiv = 49290496>, <umin = 91233536, umax = 91233536, udiv = 91233536>], 
              %4[<umin = 9444608, umax = 9444608, udiv = 9444608>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 94379264, umax = 94379264, udiv = 94379264>], 
              %5[<umin = 10493184, umax = 10493184, udiv = 10493184>, <umin = 53484800, umax = 53484800, udiv = 53484800>, <umin = 95427840, umax = 95427840, udiv = 95427840>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x16x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [512, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf16>> -> tensor<512x64x16xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [512, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x16x64xf16>> -> tensor<512x16x64xf16>
          %12 = tensor.empty() : tensor<512x64x64xf32>
          %13 = linalg.fill ins(%cst_0 : f32) outs(%12 : tensor<512x64x64xf32>) -> tensor<512x64x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<512x64x16xf16>, tensor<512x16x64xf16>) outs(%13 : tensor<512x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 4, 64], [1, 2, 8], [0, 0, 0, 8]]>} {
          ^bb0(%in: f16, %in_1: f16, %out: f32):
            %16 = arith.extf %in : f16 to f32
            %17 = arith.extf %in_1 : f16 to f32
            %18 = arith.mulf %16, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<512x64x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%14 : tensor<512x64x64xf32>) outs(%12 : tensor<512x64x64xf32>) {
          ^bb0(%in: f32, %out: f32):
            %16 = arith.divf %in, %cst : f32
            linalg.yield %16 : f32
          } -> tensor<512x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %15, %9, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : tensor<512x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_27 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_27_reduction_32768x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_27_reduction_32768x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0xFF800000 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 10493184, umax = 10493184, udiv = 10493184>, <umin = 53484800, umax = 53484800, udiv = 53484800>, <umin = 95427840, umax = 95427840, udiv = 95427840>], 
              %3[<umin = 18881792, umax = 18881792, udiv = 18881792>, <umin = 61873408, umax = 61873408, udiv = 61873408>, <umin = 103816448, umax = 103816448, udiv = 103816448>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32768x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [32768, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x64xf32>> -> tensor<32768x64xf32>
          %8 = tensor.empty() : tensor<32768xf32>
          %9 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%8 : tensor<32768xf32>) -> tensor<32768xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<32768x64xf32>) outs(%9 : tensor<32768xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %13 = arith.maximumf %out, %in : f32
            linalg.yield %13 : f32
          } -> tensor<32768xf32>
          %11 = tensor.empty() : tensor<32768x64xf32>
          %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7, %10 : tensor<32768x64xf32>, tensor<32768xf32>) outs(%11 : tensor<32768x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %13 = arith.subf %in, %in_0 : f32
            %14 = math.exp %13 : f32
            linalg.yield %14 : f32
          } -> tensor<32768x64xf32>
          iree_tensor_ext.dispatch.tensor.store %12, %6, offsets = [0, 0], sizes = [32768, 64], strides = [1, 1] : tensor<32768x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32768x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_28 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_28_reduction_32768x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_28_reduction_32768x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 18881792, umax = 18881792, udiv = 18881792>, <umin = 61873408, umax = 61873408, udiv = 61873408>, <umin = 103816448, umax = 103816448, udiv = 103816448>], 
              %3[<umin = 9444608, umax = 9444608, udiv = 9444608>, <umin = 18095360, umax = 18095360, udiv = 18095360>, <umin = 18357504, umax = 18357504, udiv = 18357504>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32768xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [32768, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x64xf32>> -> tensor<32768x64xf32>
          %8 = tensor.empty() : tensor<32768xf32>
          %9 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%8 : tensor<32768xf32>) -> tensor<32768xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%7 : tensor<32768x64xf32>) outs(%9 : tensor<32768xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %11 = arith.addf %out, %in : f32
            linalg.yield %11 : f32
          } -> tensor<32768xf32>
          iree_tensor_ext.dispatch.tensor.store %10, %6, offsets = [0], sizes = [32768], strides = [1] : tensor<32768xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32768xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_29 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_29_softmax_128x4x64x64xf32_generic ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_29_softmax_128x4x64x64xf32_generic() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %cst_0 = arith.constant 0xFFC00000 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 10493184, umax = 10493184, udiv = 10493184>, <umin = 53484800, umax = 53484800, udiv = 53484800>, <umin = 95427840, umax = 95427840, udiv = 95427840>], 
              %3[<umin = 27270400, umax = 27270400, udiv = 27270400>, <umin = 70262016, umax = 70262016, udiv = 70262016>, <umin = 112205056, umax = 112205056, udiv = 112205056>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4x64x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x64x64xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [128, 4, 64, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4x64x64xf32>> -> tensor<128x4x64x64xf32>
          %8 = tensor.empty() : tensor<128x4x64x64xf16>
          %9 = tensor.empty() : tensor<128x4x64xf32>
          %10 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} ins(%cst_0 : f32) outs(%9 : tensor<128x4x64xf32>) -> tensor<128x4x64xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%7 : tensor<128x4x64x64xf32>) outs(%10 : tensor<128x4x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %15 = arith.maxnumf %in, %out : f32
            linalg.yield %15 : f32
          } -> tensor<128x4x64xf32>
          %12 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} ins(%cst : f32) outs(%9 : tensor<128x4x64xf32>) -> tensor<128x4x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%7, %11 : tensor<128x4x64x64xf32>, tensor<128x4x64xf32>) outs(%12 : tensor<128x4x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %15 = arith.subf %in, %in_1 : f32
            %16 = math.exp %15 : f32
            %17 = arith.addf %16, %out : f32
            linalg.yield %17 : f32
          } -> tensor<128x4x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7, %11, %13 : tensor<128x4x64x64xf32>, tensor<128x4x64xf32>, tensor<128x4x64xf32>) outs(%8 : tensor<128x4x64x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f16):
            %15 = arith.subf %in, %in_1 : f32
            %16 = math.exp %15 : f32
            %17 = arith.divf %16, %in_2 : f32
            %18 = arith.truncf %17 : f32 to f16
            linalg.yield %18 : f16
          } -> tensor<128x4x64x64xf16>
          iree_tensor_ext.dispatch.tensor.store %14, %6, offsets = [0, 0, 0, 0], sizes = [128, 4, 64, 64], strides = [1, 1, 1, 1] : tensor<128x4x64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x64x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_30 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_30_batch_matmul_512x64x16x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_30_batch_matmul_512x64x16x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [2, 8, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 27270400, umax = 27270400, udiv = 27270400>, <umin = 70262016, umax = 70262016, udiv = 70262016>, <umin = 112205056, umax = 112205056, udiv = 112205056>], 
              %4[<umin = 8396032, umax = 8396032, udiv = 8396032>, <umin = 51387648, umax = 51387648, udiv = 51387648>, <umin = 93330688, umax = 93330688, udiv = 93330688>], 
              %5[<umin = 9575680, umax = 9575680, udiv = 9575680>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 94379264, umax = 94379264, udiv = 94379264>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x16xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf16>> -> tensor<512x64x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [512, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf16>> -> tensor<512x64x16xf16>
          %12 = tensor.empty() : tensor<512x64x16xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<512x64x16xf32>) -> tensor<512x64x16xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<512x64x64xf16>, tensor<512x64x16xf16>) outs(%13 : tensor<512x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 16, 16], [1, 2, 8], [0, 0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.extf %in_0 : f16 to f32
            %17 = arith.mulf %15, %16 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<512x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0, 0], sizes = [512, 64, 16], strides = [1, 1, 1] : tensor<512x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_31 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_31_elementwise_transpose_128x4x64x16_f32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_31_elementwise_transpose_128x4x64x16_f32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 9575680, umax = 9575680, udiv = 9575680>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 94379264, umax = 94379264, udiv = 94379264>], 
              %3[<umin = 11672832, umax = 11672832, udiv = 11672832>, <umin = 54533376, umax = 54533376, udiv = 54533376>, <umin = 96476416, umax = 96476416, udiv = 96476416>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x4x16xf16>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [128, 4, 64, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4x64x16xf32>> -> tensor<128x4x64x16xf32>
          %8 = tensor.empty() : tensor<128x64x4x16xf16>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<128x4x64x16xf32>) outs(%8 : tensor<128x64x4x16xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<128x64x4x16xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [128, 64, 4, 16], strides = [1, 1, 1, 1] : tensor<128x64x4x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x4x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_32 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_32_matmul_8192x64x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_32_matmul_8192x64x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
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
              %4[<umin = 11672832, umax = 11672832, udiv = 11672832>, <umin = 54533376, umax = 54533376, udiv = 54533376>, <umin = 96476416, umax = 96476416, udiv = 96476416>], 
              %5[<umin = 30720, umax = 30720, udiv = 30720>, <umin = 96256, umax = 96256, udiv = 96256>, <umin = 161792, umax = 161792, udiv = 161792>], 
              %6[<umin = 3087616, umax = 3087616, udiv = 3087616>, <umin = 46144768, umax = 46144768, udiv = 46144768>, <umin = 89136384, umax = 89136384, udiv = 89136384>], 
              %7[<umin = 9575680, umax = 9575680, udiv = 9575680>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 94379264, umax = 94379264, udiv = 94379264>]
            : index, index, index, index
          %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>>
          %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
          %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>> -> tensor<8192x64xf16>
          %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
          %15 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %16 = tensor.empty() : tensor<8192x64xf32>
          %17 = linalg.fill ins(%cst : f32) outs(%16 : tensor<8192x64xf32>) -> tensor<8192x64xf32>
          %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%13, %14 : tensor<8192x64xf16>, tensor<64x64xf16>) outs(%17 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %20 = arith.extf %in : f16 to f32
            %21 = arith.extf %in_0 : f16 to f32
            %22 = arith.mulf %20, %21 : f32
            %23 = arith.addf %out, %22 : f32
            linalg.yield %23 : f32
          } -> tensor<8192x64xf32>
          %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15, %18 : tensor<8192x64xf32>, tensor<8192x64xf32>) outs(%16 : tensor<8192x64xf32>) {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %20 = arith.addf %in, %in_0 : f32
            linalg.yield %20 : f32
          } -> tensor<8192x64xf32>
          iree_tensor_ext.dispatch.tensor.store %19, %12, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_36 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_36_matmul_8192x128x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_36_matmul_8192x128x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 12786944, umax = 12786944, udiv = 12786944>, <umin = 55581952, umax = 55581952, udiv = 55581952>, <umin = 97524992, umax = 97524992, udiv = 97524992>], 
              %4[<umin = 38912, umax = 38912, udiv = 38912>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 169984, umax = 169984, udiv = 169984>], 
              %5[<umin = 13835520, umax = 13835520, udiv = 13835520>, <umin = 56630528, umax = 56630528, udiv = 56630528>, <umin = 98573568, umax = 98573568, udiv = 98573568>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x128xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>> -> tensor<8192x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
          %12 = tensor.empty() : tensor<8192x128xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<8192x128xf32>) -> tensor<8192x128xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<8192x64xf16>, tensor<64x128xf16>) outs(%13 : tensor<8192x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.extf %in_0 : f16 to f32
            %17 = arith.mulf %15, %16 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<8192x128xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : tensor<8192x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x128xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_37 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_37_elementwise_1048576_f32xf32xf32xf32xf16 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_37_elementwise_1048576_f32xf32xf32xf32xf16() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [16, 1, 1]>} {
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
              %5[<umin = 13835520, umax = 13835520, udiv = 13835520>, <umin = 56630528, umax = 56630528, udiv = 56630528>, <umin = 98573568, umax = 98573568, udiv = 98573568>], 
              %6[<umin = 31464704, umax = 31464704, udiv = 31464704>, <umin = 74456320, umax = 74456320, udiv = 74456320>, <umin = 116399360, umax = 116399360, udiv = 116399360>], 
              %7[<umin = 35659008, umax = 35659008, udiv = 35659008>, <umin = 78650624, umax = 78650624, udiv = 78650624>, <umin = 120593664, umax = 120593664, udiv = 120593664>], 
              %8[<umin = 39853312, umax = 39853312, udiv = 39853312>, <umin = 82844928, umax = 82844928, udiv = 82844928>, <umin = 124787968, umax = 124787968, udiv = 124787968>], 
              %9[<umin = 44047616, umax = 44047616, udiv = 44047616>, <umin = 87039232, umax = 87039232, udiv = 87039232>, <umin = 128982272, umax = 128982272, udiv = 128982272>]
            : index, index, index, index, index
          %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1048576xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf32>>
          %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%10#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf16>>
          %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [1048576], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1048576xf32>> -> tensor<1048576xf32>
          %17 = tensor.empty() : tensor<1048576xf32>
          %18 = tensor.empty() : tensor<1048576xf16>
          %19:4 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%16 : tensor<1048576xf32>) outs(%17, %17, %17, %18 : tensor<1048576xf32>, tensor<1048576xf32>, tensor<1048576xf32>, tensor<1048576xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1]]>} {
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
          } -> (tensor<1048576xf32>, tensor<1048576xf32>, tensor<1048576xf32>, tensor<1048576xf16>)
          iree_tensor_ext.dispatch.tensor.store %19#0, %12, offsets = [0], sizes = [1048576], strides = [1] : tensor<1048576xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf32>>
          iree_tensor_ext.dispatch.tensor.store %19#1, %13, offsets = [0], sizes = [1048576], strides = [1] : tensor<1048576xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf32>>
          iree_tensor_ext.dispatch.tensor.store %19#2, %14, offsets = [0], sizes = [1048576], strides = [1] : tensor<1048576xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf32>>
          iree_tensor_ext.dispatch.tensor.store %19#3, %15, offsets = [0], sizes = [1048576], strides = [1] : tensor<1048576xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_38 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_38_matmul_8192x64x128_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_38_matmul_8192x64x128_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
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
              %4[<umin = 44047616, umax = 44047616, udiv = 44047616>, <umin = 87039232, umax = 87039232, udiv = 87039232>, <umin = 128982272, umax = 128982272, udiv = 128982272>], 
              %5[<umin = 55296, umax = 55296, udiv = 55296>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 186368, umax = 186368, udiv = 186368>], 
              %6[<umin = 9575680, umax = 9575680, udiv = 9575680>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 94379264, umax = 94379264, udiv = 94379264>], 
              %7[<umin = 46144768, umax = 46144768, udiv = 46144768>, <umin = 89136384, umax = 89136384, udiv = 89136384>, <umin = 131079424, umax = 131079424, udiv = 131079424>]
            : index, index, index, index
          %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf16>>
          %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
          %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf16>> -> tensor<8192x128xf16>
          %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
          %15 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %16 = tensor.empty() : tensor<8192x64xf32>
          %17 = linalg.fill ins(%cst : f32) outs(%16 : tensor<8192x64xf32>) -> tensor<8192x64xf32>
          %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%13, %14 : tensor<8192x128xf16>, tensor<128x64xf16>) outs(%17 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[4, 64], [2, 8], [0, 0, 8]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %20 = arith.extf %in : f16 to f32
            %21 = arith.extf %in_0 : f16 to f32
            %22 = arith.mulf %20, %21 : f32
            %23 = arith.addf %out, %22 : f32
            linalg.yield %23 : f32
          } -> tensor<8192x64xf32>
          %19 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15, %18 : tensor<8192x64xf32>, tensor<8192x64xf32>) outs(%16 : tensor<8192x64xf32>) {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %20 = arith.addf %in, %in_0 : f32
            linalg.yield %20 : f32
          } -> tensor<8192x64xf32>
          iree_tensor_ext.dispatch.tensor.store %19, %12, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_85 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_85_matvec_like_128x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_85_matvec_like_128x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %cst_0 = arith.constant 6.400000e+01 : f32
          %c94379264 = arith.constant 94379264 : index
          %c18586880 = arith.constant 18586880 : index
          %c18619648 = arith.constant 18619648 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c94379264) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c18586880) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c18619648) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>> -> tensor<128x64x64xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>> -> tensor<128x64xf32>
          %5 = tensor.empty() : tensor<128x64xf16>
          %6 = tensor.empty() : tensor<128x64xf32>
          %7 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst : f32) outs(%6 : tensor<128x64xf32>) -> tensor<128x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<128x64x64xf32>, tensor<128x64xf32>) outs(%7 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %10 = arith.mulf %in, %in_1 : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<128x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<128x64xf32>) outs(%5 : tensor<128x64xf16>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.divf %in, %cst_0 : f32
            %11 = arith.truncf %10 : f32 to f16
            linalg.yield %11 : f16
          } -> tensor<128x64xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : tensor<128x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_86 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_86_matmul_128x10x64_f16xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_86_matmul_128x10x64_f16xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c18619648 = arith.constant 18619648 : index
          %c202752 = arith.constant 202752 : index
          %c0 = arith.constant 0 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c18619648) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c202752) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>> -> tensor<64x10xf16>
          %5 = tensor.empty() : tensor<128x10xf32>
          %6 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst : f32) outs(%5 : tensor<128x10xf32>) -> tensor<128x10xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<128x64xf16>, tensor<64x10xf16>) outs(%6 : tensor<128x10xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f16, %in_0: f16, %out: f32):
            %8 = arith.extf %in : f16 to f32
            %9 = arith.extf %in_0 : f16 to f32
            %10 = arith.mulf %8, %9 : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<128x10xf32>
          iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : tensor<128x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_87 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_87_reduction_128x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_87_reduction_128x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0xFF800000 : f32
          %c0 = arith.constant 0 : index
          %c18636032 = arith.constant 18636032 : index
          %c18641152 = arith.constant 18641152 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c18636032) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c18641152) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>> -> tensor<128x10xf32>
          %4 = tensor.empty() : tensor<128x10xf32>
          %5 = tensor.empty() : tensor<128xf32>
          %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<128xf32>) -> tensor<128xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3 : tensor<128x10xf32>) outs(%6 : tensor<128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
          ^bb0(%in: f32, %out: f32):
            %9 = arith.maximumf %out, %in : f32
            linalg.yield %9 : f32
          } -> tensor<128xf32>
          %8:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %7 : tensor<128x10xf32>, tensor<128xf32>) outs(%4, %4 : tensor<128x10xf32>, tensor<128x10xf32>) {
          ^bb0(%in: f32, %in_0: f32, %out: f32, %out_1: f32):
            %9 = arith.subf %in, %in_0 : f32
            %10 = math.exp %9 : f32
            linalg.yield %9, %10 : f32, f32
          } -> (tensor<128x10xf32>, tensor<128x10xf32>)
          iree_tensor_ext.dispatch.tensor.store %8#0, %1, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : tensor<128x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          iree_tensor_ext.dispatch.tensor.store %8#1, %2, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : tensor<128x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_88 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_88_reduction_128x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_88_reduction_128x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c18641152 = arith.constant 18641152 : index
          %c0 = arith.constant 0 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c18641152) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>> -> tensor<128x10xf32>
          %3 = tensor.empty() : tensor<128xf32>
          %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<128xf32>) -> tensor<128xf32>
          %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%2 : tensor<128x10xf32>) outs(%4 : tensor<128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
          ^bb0(%in: f32, %out: f32):
            %6 = arith.addf %out, %in : f32
            linalg.yield %6 : f32
          } -> tensor<128xf32>
          iree_tensor_ext.dispatch.tensor.store %5, %1, offsets = [0], sizes = [128], strides = [1] : tensor<128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_89 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_89_elementwise_128x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_89_elementwise_128x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [2, 8, 1]>} {
          %c18636032 = arith.constant 18636032 : index
          %c0 = arith.constant 0 : index
          %c512 = arith.constant 512 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c18636032) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c512) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>> -> tensor<128x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>> -> tensor<128xf32>
          %5 = tensor.empty() : tensor<128x10xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%3, %4 : tensor<128x10xf32>, tensor<128xf32>) outs(%5 : tensor<128x10xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 2], [1, 1]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %7 = math.log %in_0 : f32
            %8 = arith.subf %in, %7 : f32
            linalg.yield %8 : f32
          } -> tensor<128x10xf32>
          iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : tensor<128x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_90 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_90_elementwise_broadcast_128x10_i32xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_90_elementwise_broadcast_128x10_i32xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [2, 8, 1]>} {
          %c0 = arith.constant 0 : index
          %c18646272 = arith.constant 18646272 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xi32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c18646272) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xi32>> -> tensor<128xi32>
          %3 = tensor.empty() : tensor<128x10xf32>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<128xi32>) outs(%3 : tensor<128x10xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 2], [1, 1]]>} {
          ^bb0(%in: i32, %out: f32):
            %5 = linalg.index 1 : index
            %6 = arith.index_cast %5 : index to i32
            %7 = arith.cmpi eq, %in, %6 : i32
            %8 = arith.uitofp %7 : i1 to f32
            linalg.yield %8 : f32
          } -> tensor<128x10xf32>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : tensor<128x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_91 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_91_matvec_like_128x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_91_matvec_like_128x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c512 = arith.constant 512 : index
          %c18646272 = arith.constant 18646272 : index
          %c5632 = arith.constant 5632 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c512) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c18646272) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c5632) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>> -> tensor<128x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>> -> tensor<128x10xf32>
          %5 = tensor.empty() : tensor<128xf32>
          %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<128xf32>) -> tensor<128xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3, %4 : tensor<128x10xf32>, tensor<128x10xf32>) outs(%6 : tensor<128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %8 = arith.mulf %in, %in_0 : f32
            %9 = arith.addf %out, %8 : f32
            linalg.yield %9 : f32
          } -> tensor<128xf32>
          iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0], sizes = [128], strides = [1] : tensor<128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_92 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_92_reduction_128_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_92_reduction_128_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [32, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c5632 = arith.constant 5632 : index
          %c512 = arith.constant 512 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c5632) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c512) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>> -> tensor<128xf32>
          %3 = tensor.empty() : tensor<f32>
          %4 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[], [128]]>} ins(%cst : f32) outs(%3 : tensor<f32>) -> tensor<f32>
          %5 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"]} ins(%2 : tensor<128xf32>) outs(%4 : tensor<f32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[], [128]]>} {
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
          %cst = arith.constant 1.280000e+02 : f32
          %c512 = arith.constant 512 : index
          %c0 = arith.constant 0 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c512) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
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
      hal.executable.export public @main_dispatch_94_elementwise_1280_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_94_elementwise_1280_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c0 = arith.constant 0 : index
          %c18646272 = arith.constant 18646272 : index
          %c18636032 = arith.constant 18636032 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c18646272) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1280xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c18636032) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1280xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [], sizes = [], strides = [] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>> -> tensor<f32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [1280], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1280xf32>> -> tensor<1280xf32>
          %5 = tensor.empty() : tensor<1280xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%3, %4 : tensor<f32>, tensor<1280xf32>) outs(%5 : tensor<1280xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[64], [4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %7 = arith.mulf %in, %in_0 : f32
            linalg.yield %7 : f32
          } -> tensor<1280xf32>
          iree_tensor_ext.dispatch.tensor.store %6, %2, offsets = [0], sizes = [1280], strides = [1] : tensor<1280xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1280xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_95 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_95_reduction_128x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_95_reduction_128x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c18636032 = arith.constant 18636032 : index
          %c0 = arith.constant 0 : index
          %c18641152 = arith.constant 18641152 : index
          %c512 = arith.constant 512 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c18636032) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c18641152) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c512) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          %4 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>> -> tensor<128x10xf32>
          %5 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0], sizes = [128], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>> -> tensor<128xf32>
          %6 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>> -> tensor<128x10xf32>
          %7 = tensor.empty() : tensor<128x10xf32>
          %8 = tensor.empty() : tensor<128xf32>
          %9 = linalg.fill ins(%cst : f32) outs(%8 : tensor<128xf32>) -> tensor<128xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%4 : tensor<128x10xf32>) outs(%9 : tensor<128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1], [0, 2]]>} {
          ^bb0(%in: f32, %out: f32):
            %12 = arith.negf %in : f32
            %13 = arith.addf %out, %12 : f32
            linalg.yield %13 : f32
          } -> tensor<128xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4, %10, %5, %6 : tensor<128x10xf32>, tensor<128xf32>, tensor<128xf32>, tensor<128x10xf32>) outs(%7 : tensor<128x10xf32>) {
          ^bb0(%in: f32, %in_0: f32, %in_1: f32, %in_2: f32, %out: f32):
            %12 = arith.divf %in_0, %in_1 : f32
            %13 = arith.addf %12, %cst : f32
            %14 = arith.mulf %13, %in_2 : f32
            %15 = arith.addf %in, %14 : f32
            linalg.yield %15 : f32
          } -> tensor<128x10xf32>
          iree_tensor_ext.dispatch.tensor.store %11, %3, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : tensor<128x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_96 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_96_matmul_10x64x128_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_96_matmul_10x64x128_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c512 = arith.constant 512 : index
          %c18619648 = arith.constant 18619648 : index
          %c18636032 = arith.constant 18636032 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c512) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c18619648) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c18636032) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<10x64xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>> -> tensor<128x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
          %5 = tensor.empty() : tensor<10x64xf16>
          %6 = tensor.empty() : tensor<10x64xf32>
          %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<10x64xf32>) -> tensor<10x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<128x10xf32>, tensor<128x64xf16>) outs(%7 : tensor<10x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[10, 32], [5, 4], [0, 0, 4]]>} {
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
          %c18636032 = arith.constant 18636032 : index
          %c103189760 = arith.constant 103189760 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c18636032) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x64xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c103189760) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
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
      hal.executable.export public @main_dispatch_98_matmul_128x64x10_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_98_matmul_128x64x10_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c512 = arith.constant 512 : index
          %c202752 = arith.constant 202752 : index
          %c18619648 = arith.constant 18619648 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c512) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c202752) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c18619648) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>> -> tensor<128x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf16>> -> tensor<64x10xf16>
          %5 = tensor.empty() : tensor<128x64xf16>
          %6 = tensor.empty() : tensor<128x64xf32>
          %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<128x64xf32>) -> tensor<128x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<128x10xf32>, tensor<64x10xf16>) outs(%7 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 2]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %10 = arith.extf %in_0 : f16 to f32
            %11 = arith.mulf %in, %10 : f32
            %12 = arith.addf %out, %11 : f32
            linalg.yield %12 : f32
          } -> tensor<128x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<128x64xf32>) outs(%5 : tensor<128x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %10 = arith.truncf %in : f32 to f16
            linalg.yield %10 : f16
          } -> tensor<128x64xf16>
          iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : tensor<128x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_99 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_99_matvec_like_128x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_99_matvec_like_128x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant -5.000000e-01 : f32
          %cst_0 = arith.constant 2.000000e+00 : f32
          %cst_1 = arith.constant 6.400000e+01 : f32
          %cst_2 = arith.constant 0.000000e+00 : f32
          %c18619648 = arith.constant 18619648 : index
          %c94379264 = arith.constant 94379264 : index
          %c18586880 = arith.constant 18586880 : index
          %c18554112 = arith.constant 18554112 : index
          %c131079424 = arith.constant 131079424 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c18619648) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c94379264) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c18586880) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c18554112) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>>
          %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c131079424) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf32>>
          %5 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
          %6 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>> -> tensor<128x64x64xf32>
          %7 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>> -> tensor<128x64xf32>
          %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>> -> tensor<128x64xf32>
          %9 = tensor.empty() : tensor<128x64x64xf32>
          %10 = tensor.empty() : tensor<128x64xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<128x64xf16>) outs(%10 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            %16 = arith.divf %15, %cst_1 : f32
            linalg.yield %16 : f32
          } -> tensor<128x64xf32>
          %12 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst_2 : f32) outs(%10 : tensor<128x64xf32>) -> tensor<128x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%6, %11 : tensor<128x64x64xf32>, tensor<128x64xf32>) outs(%12 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_3: f32, %out: f32):
            %15 = arith.mulf %in, %in_3 : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<128x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%11, %7, %13, %8, %6 : tensor<128x64xf32>, tensor<128x64xf32>, tensor<128x64xf32>, tensor<128x64xf32>, tensor<128x64x64xf32>) outs(%9 : tensor<128x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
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
          } -> tensor<128x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %4, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : tensor<128x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_100 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_100_reduction_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_100_reduction_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %c131079424 = arith.constant 131079424 : index
          %c94379264 = arith.constant 94379264 : index
          %c133176576 = arith.constant 133176576 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c131079424) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c94379264) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c133176576) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x8192xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %4 = tensor.empty() : tensor<8192xf32>
          %5 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_0 : f32) outs(%4 : tensor<8192xf32>) -> tensor<8192xf32>
          %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3 : tensor<8192x64xf32>) outs(%5 : tensor<8192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %10 = arith.negf %in : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<8192xf32>
          %7 = tensor.empty() : tensor<8192x64xf32>
          %8 = tensor.empty() : tensor<64x8192xf32>
          %9:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%3, %6 : tensor<8192x64xf32>, tensor<8192xf32>) outs(%7, %8 : tensor<8192x64xf32>, tensor<64x8192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32, %out_2: f32):
            %10 = arith.divf %in_1, %cst : f32
            %11 = arith.addf %10, %cst_0 : f32
            %12 = arith.addf %in, %11 : f32
            linalg.yield %12, %12 : f32, f32
          } -> (tensor<8192x64xf32>, tensor<64x8192xf32>)
          iree_tensor_ext.dispatch.tensor.store %9#0, %1, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          iree_tensor_ext.dispatch.tensor.store %9#1, %2, offsets = [0, 0], sizes = [64, 8192], strides = [1, 1] : tensor<64x8192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x8192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_101 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_101_matmul_64x128x8192_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_101_matmul_64x128x8192_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 133176576, umax = 133176576, udiv = 133176576>, <umin = 91233536, umax = 91233536, udiv = 91233536>, <umin = 48241920, umax = 48241920, udiv = 48241920>], 
              %4[<umin = 128982272, umax = 128982272, udiv = 128982272>, <umin = 87039232, umax = 87039232, udiv = 87039232>, <umin = 44047616, umax = 44047616, udiv = 44047616>], 
              %5[<umin = 18554112, umax = 18554112, udiv = 18554112>, <umin = 18291968, umax = 18291968, udiv = 18291968>, <umin = 18781952, umax = 18781952, udiv = 18781952>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x8192xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [64, 8192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x8192xf32>> -> tensor<64x8192xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf16>> -> tensor<8192x128xf16>
          %12 = tensor.empty() : tensor<64x128xf16>
          %13 = tensor.empty() : tensor<64x128xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<64x128xf32>) -> tensor<64x128xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x8192xf32>, tensor<8192x128xf16>) outs(%14 : tensor<64x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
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
              %2[<umin = 18554112, umax = 18554112, udiv = 18554112>, <umin = 18291968, umax = 18291968, udiv = 18291968>, <umin = 18781952, umax = 18781952, udiv = 18781952>], 
              %3[<umin = 103581440, umax = 103581440, udiv = 103581440>, <umin = 98207488, umax = 98207488, udiv = 98207488>, <umin = 96828160, umax = 96828160, udiv = 96828160>]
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
      hal.executable.export public @main_dispatch_103_matmul_8192x128x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_103_matmul_8192x128x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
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
              %8[<umin = 94379264, umax = 94379264, udiv = 94379264>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 9575680, umax = 9575680, udiv = 9575680>], 
              %9[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 120832, umax = 120832, udiv = 120832>, <umin = 55296, umax = 55296, udiv = 55296>], 
              %10[<umin = 124787968, umax = 124787968, udiv = 124787968>, <umin = 82844928, umax = 82844928, udiv = 82844928>, <umin = 39853312, umax = 39853312, udiv = 39853312>], 
              %11[<umin = 98573568, umax = 98573568, udiv = 98573568>, <umin = 56630528, umax = 56630528, udiv = 56630528>, <umin = 13835520, umax = 13835520, udiv = 13835520>], 
              %12[<umin = 120593664, umax = 120593664, udiv = 120593664>, <umin = 78650624, umax = 78650624, udiv = 78650624>, <umin = 35659008, umax = 35659008, udiv = 35659008>], 
              %13[<umin = 116399360, umax = 116399360, udiv = 116399360>, <umin = 74456320, umax = 74456320, udiv = 74456320>, <umin = 31464704, umax = 31464704, udiv = 31464704>], 
              %14[<umin = 128982272, umax = 128982272, udiv = 128982272>, <umin = 87039232, umax = 87039232, udiv = 87039232>, <umin = 44047616, umax = 44047616, udiv = 44047616>], 
              %15[<umin = 133176576, umax = 133176576, udiv = 133176576>, <umin = 91233536, umax = 91233536, udiv = 91233536>, <umin = 48241920, umax = 48241920, udiv = 48241920>]
            : index, index, index, index, index, index, index, index
          %17 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %18 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>>
          %19 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>>
          %20 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>>
          %21 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#4) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>>
          %22 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#5) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>>
          %23 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%16#6) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x128xf32>>
          %24 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%16#7) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x8192xf32>>
          %25 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %26 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf16>> -> tensor<128x64xf16>
          %27 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>> -> tensor<8192x128xf32>
          %28 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>> -> tensor<8192x128xf32>
          %29 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>> -> tensor<8192x128xf32>
          %30 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>> -> tensor<8192x128xf32>
          %31 = tensor.empty() : tensor<128x8192xf32>
          %32 = tensor.empty() : tensor<8192x128xf32>
          %33 = linalg.fill ins(%cst_4 : f32) outs(%32 : tensor<8192x128xf32>) -> tensor<8192x128xf32>
          %34 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%25, %26 : tensor<8192x64xf32>, tensor<128x64xf16>) outs(%33 : tensor<8192x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_5: f16, %out: f32):
            %36 = arith.extf %in_5 : f16 to f32
            %37 = arith.mulf %in, %36 : f32
            %38 = arith.addf %out, %37 : f32
            linalg.yield %38 : f32
          } -> tensor<8192x128xf32>
          %35:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%34, %27, %28, %29, %30 : tensor<8192x128xf32>, tensor<8192x128xf32>, tensor<8192x128xf32>, tensor<8192x128xf32>, tensor<8192x128xf32>) outs(%32, %31 : tensor<8192x128xf32>, tensor<128x8192xf32>) {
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
          } -> (tensor<8192x128xf32>, tensor<128x8192xf32>)
          iree_tensor_ext.dispatch.tensor.store %35#0, %23, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : tensor<8192x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x128xf32>>
          iree_tensor_ext.dispatch.tensor.store %35#1, %24, offsets = [0, 0], sizes = [128, 8192], strides = [1, 1] : tensor<128x8192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x8192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_104 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_104_matmul_128x64x8192_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_104_matmul_128x64x8192_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 133176576, umax = 133176576, udiv = 133176576>, <umin = 91233536, umax = 91233536, udiv = 91233536>, <umin = 48241920, umax = 48241920, udiv = 48241920>], 
              %4[<umin = 97524992, umax = 97524992, udiv = 97524992>, <umin = 55581952, umax = 55581952, udiv = 55581952>, <umin = 12786944, umax = 12786944, udiv = 12786944>], 
              %5[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 18291968, umax = 18291968, udiv = 18291968>, <umin = 18781952, umax = 18781952, udiv = 18781952>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x8192xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [128, 8192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x8192xf32>> -> tensor<128x8192xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>> -> tensor<8192x64xf16>
          %12 = tensor.empty() : tensor<128x64xf16>
          %13 = tensor.empty() : tensor<128x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<128x64xf32>) -> tensor<128x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<128x8192xf32>, tensor<8192x64xf16>) outs(%14 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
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
              %2[<umin = 186368, umax = 186368, udiv = 186368>, <umin = 18291968, umax = 18291968, udiv = 18291968>, <umin = 18781952, umax = 18781952, udiv = 18781952>], 
              %3[<umin = 98929920, umax = 98929920, udiv = 98929920>, <umin = 95653120, umax = 95653120, udiv = 95653120>, <umin = 99092224, umax = 99092224, udiv = 99092224>]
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
      hal.executable.export public @main_dispatch_106_matmul_8192x64x128_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_106_matmul_8192x64x128_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 128982272, umax = 128982272, udiv = 128982272>, <umin = 87039232, umax = 87039232, udiv = 87039232>, <umin = 44047616, umax = 44047616, udiv = 44047616>], 
              %4[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 38912, umax = 38912, udiv = 38912>], 
              %5[<umin = 97524992, umax = 97524992, udiv = 97524992>, <umin = 95852288, umax = 95852288, udiv = 95852288>, <umin = 99422464, umax = 99422464, udiv = 99422464>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>> -> tensor<8192x128xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf16>> -> tensor<64x128xf16>
          %12 = tensor.empty() : tensor<8192x64xf16>
          %13 = tensor.empty() : tensor<8192x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<8192x64xf32>) -> tensor<8192x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<8192x128xf32>, tensor<64x128xf16>) outs(%14 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<8192x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<8192x64xf32>) outs(%12 : tensor<8192x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<8192x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_107 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_107_matvec_like_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_107_matvec_like_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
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
              %5[<umin = 97524992, umax = 97524992, udiv = 97524992>, <umin = 60824832, umax = 60824832, udiv = 60824832>, <umin = 95852288, umax = 95852288, udiv = 95852288>, <umin = 48241920, umax = 48241920, udiv = 48241920>, <umin = 99422464, umax = 99422464, udiv = 99422464>, <umin = 5250304, umax = 5250304, udiv = 5250304>], 
              %6[<umin = 89136384, umax = 89136384, udiv = 89136384>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 46144768, umax = 46144768, udiv = 46144768>, <umin = 9575680, umax = 9575680, udiv = 9575680>, <umin = 3087616, umax = 3087616, udiv = 3087616>, <umin = 990464, umax = 990464, udiv = 990464>], 
              %7[<umin = 18521344, umax = 18521344, udiv = 18521344>, <umin = 18324736, umax = 18324736, udiv = 18324736>, <umin = 18259200, umax = 18259200, udiv = 18259200>, <umin = 18062592, umax = 18062592, udiv = 18062592>, <umin = 12754176, umax = 12754176, udiv = 12754176>, <umin = 5217536, umax = 5217536, udiv = 5217536>], 
              %8[<umin = 18488576, umax = 18488576, udiv = 18488576>, <umin = 18291968, umax = 18291968, udiv = 18291968>, <umin = 18226432, umax = 18226432, udiv = 18226432>, <umin = 18029824, umax = 18029824, udiv = 18029824>, <umin = 12721408, umax = 12721408, udiv = 12721408>, <umin = 5184768, umax = 5184768, udiv = 5184768>], 
              %9[<umin = 98998016, umax = 98998016, udiv = 98998016>, <umin = 98998016, umax = 98998016, udiv = 98998016>, <umin = 98998016, umax = 98998016, udiv = 98998016>, <umin = 98998016, umax = 98998016, udiv = 98998016>, <umin = 100471040, umax = 100471040, udiv = 100471040>, <umin = 6723328, umax = 6723328, udiv = 6723328>]
            : index, index, index, index, index
          %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>>
          %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>> -> tensor<8192x64xf16>
          %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %18 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0], sizes = [8192], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>> -> tensor<8192xf32>
          %19 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0], sizes = [8192], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>> -> tensor<8192xf32>
          %20 = tensor.empty() : tensor<8192x64xf32>
          %21 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%16 : tensor<8192x64xf16>) outs(%20 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f16, %out: f32):
            %26 = arith.extf %in : f16 to f32
            linalg.yield %26 : f32
          } -> tensor<8192x64xf32>
          %22 = tensor.empty() : tensor<8192xf32>
          %23 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%22 : tensor<8192xf32>) -> tensor<8192xf32>
          %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%17, %21 : tensor<8192x64xf32>, tensor<8192x64xf32>) outs(%23 : tensor<8192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_3: f32, %out: f32):
            %26 = arith.mulf %in, %in_3 : f32
            %27 = arith.addf %out, %26 : f32
            linalg.yield %27 : f32
          } -> tensor<8192xf32>
          %25 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%21, %18, %24, %19, %17 : tensor<8192x64xf32>, tensor<8192xf32>, tensor<8192xf32>, tensor<8192xf32>, tensor<8192x64xf32>) outs(%20 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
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
          } -> tensor<8192x64xf32>
          iree_tensor_ext.dispatch.tensor.store %25, %15, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_108 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_108_reduction_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_108_reduction_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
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
              %4[<umin = 98998016, umax = 98998016, udiv = 98998016>, <umin = 98998016, umax = 98998016, udiv = 98998016>, <umin = 98998016, umax = 98998016, udiv = 98998016>, <umin = 98998016, umax = 98998016, udiv = 98998016>, <umin = 100471040, umax = 100471040, udiv = 100471040>], 
              %5[<umin = 94379264, umax = 94379264, udiv = 94379264>, <umin = 89136384, umax = 89136384, udiv = 89136384>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 46144768, umax = 46144768, udiv = 46144768>, <umin = 9575680, umax = 9575680, udiv = 9575680>], 
              %6[<umin = 89136384, umax = 89136384, udiv = 89136384>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 46144768, umax = 46144768, udiv = 46144768>, <umin = 9575680, umax = 9575680, udiv = 9575680>, <umin = 3087616, umax = 3087616, udiv = 3087616>], 
              %7[<umin = 116399360, umax = 116399360, udiv = 116399360>, <umin = 91233536, umax = 91233536, udiv = 91233536>, <umin = 55581952, umax = 55581952, udiv = 55581952>, <umin = 48241920, umax = 48241920, udiv = 48241920>, <umin = 12721408, umax = 12721408, udiv = 12721408>]
            : index, index, index, index
          %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x8192xf32>>
          %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %15 = tensor.empty() : tensor<8192xf32>
          %16 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%15 : tensor<8192xf32>) -> tensor<8192xf32>
          %17 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%13 : tensor<8192x64xf32>) outs(%16 : tensor<8192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %21 = arith.negf %in : f32
            %22 = arith.addf %out, %21 : f32
            linalg.yield %22 : f32
          } -> tensor<8192xf32>
          %18 = tensor.empty() : tensor<8192x64xf32>
          %19 = tensor.empty() : tensor<64x8192xf32>
          %20:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%14, %13, %17 : tensor<8192x64xf32>, tensor<8192x64xf32>, tensor<8192xf32>) outs(%18, %19 : tensor<8192x64xf32>, tensor<64x8192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32, %out_3: f32):
            %21 = arith.divf %in_2, %cst_0 : f32
            %22 = arith.addf %21, %cst : f32
            %23 = arith.addf %in, %in_1 : f32
            %24 = arith.addf %23, %22 : f32
            linalg.yield %24, %24 : f32, f32
          } -> (tensor<8192x64xf32>, tensor<64x8192xf32>)
          iree_tensor_ext.dispatch.tensor.store %20#0, %11, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          iree_tensor_ext.dispatch.tensor.store %20#1, %12, offsets = [0, 0], sizes = [64, 8192], strides = [1, 1] : tensor<64x8192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x8192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_109 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_109_matmul_64x64x8192_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_109_matmul_64x64x8192_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 116399360, umax = 116399360, udiv = 116399360>, <umin = 55581952, umax = 55581952, udiv = 55581952>, <umin = 12721408, umax = 12721408, udiv = 12721408>], 
              %4[<umin = 96476416, umax = 96476416, udiv = 96476416>, <umin = 54533376, umax = 54533376, udiv = 54533376>, <umin = 11672832, umax = 11672832, udiv = 11672832>], 
              %5[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 18781952, umax = 18781952, udiv = 18781952>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x8192xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [64, 8192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x8192xf32>> -> tensor<64x8192xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>> -> tensor<8192x64xf16>
          %12 = tensor.empty() : tensor<64x64xf16>
          %13 = tensor.empty() : tensor<64x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<64x64xf32>) -> tensor<64x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x8192xf32>, tensor<8192x64xf16>) outs(%14 : tensor<64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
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
              %2[<umin = 169984, umax = 169984, udiv = 169984>, <umin = 104448, umax = 104448, udiv = 104448>, <umin = 18781952, umax = 18781952, udiv = 18781952>], 
              %3[<umin = 97864960, umax = 97864960, udiv = 97864960>, <umin = 96061184, umax = 96061184, udiv = 96061184>, <umin = 9653504, umax = 9653504, udiv = 9653504>]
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
      hal.executable.export public @main_dispatch_111_matmul_8192x64x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_111_matmul_8192x64x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 89136384, umax = 89136384, udiv = 89136384>, <umin = 46144768, umax = 46144768, udiv = 46144768>, <umin = 3087616, umax = 3087616, udiv = 3087616>], 
              %4[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 96256, umax = 96256, udiv = 96256>, <umin = 30720, umax = 30720, udiv = 30720>], 
              %5[<umin = 94379264, umax = 94379264, udiv = 94379264>, <umin = 96276736, umax = 96276736, udiv = 96276736>, <umin = 99422464, umax = 99422464, udiv = 99422464>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf16>> -> tensor<64x64xf16>
          %12 = tensor.empty() : tensor<8192x64xf16>
          %13 = tensor.empty() : tensor<8192x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<8192x64xf32>) -> tensor<8192x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<8192x64xf32>, tensor<64x64xf16>) outs(%14 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<8192x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<8192x64xf32>) outs(%12 : tensor<8192x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<8192x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_112 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_112_transpose_128x64x4x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_112_transpose_128x64x4x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 94379264, umax = 94379264, udiv = 94379264>, <umin = 96276736, umax = 96276736, udiv = 96276736>, <umin = 99422464, umax = 99422464, udiv = 99422464>], 
              %3[<umin = 95427840, umax = 95427840, udiv = 95427840>, <umin = 98998016, umax = 98998016, udiv = 98998016>, <umin = 100471040, umax = 100471040, udiv = 100471040>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x4x16xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x64x16xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [128, 64, 4, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x4x16xf16>> -> tensor<128x64x4x16xf16>
          %8 = tensor.empty() : tensor<128x4x64x16xf32>
          %9 = tensor.empty() : tensor<128x64x4x16xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<128x64x4x16xf16>) outs(%9 : tensor<128x64x4x16xf32>) {
          ^bb0(%in: f16, %out: f32):
            %12 = arith.extf %in : f16 to f32
            linalg.yield %12 : f32
          } -> tensor<128x64x4x16xf32>
          %11 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%10 : tensor<128x64x4x16xf32>) outs(%8 : tensor<128x4x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<128x4x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %11, %6, offsets = [0, 0, 0, 0], sizes = [128, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<128x4x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_113 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_113_transpose_128x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_113_transpose_128x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 94379264, umax = 94379264, udiv = 94379264>, <umin = 96276736, umax = 96276736, udiv = 96276736>, <umin = 99422464, umax = 99422464, udiv = 99422464>], 
              %3[<umin = 98998016, umax = 98998016, udiv = 98998016>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 10000128, umax = 10000128, udiv = 10000128>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf16>> -> tensor<128x64x64xf16>
          %8 = tensor.empty() : tensor<128x64x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%7 : tensor<128x64x64xf16>) outs(%8 : tensor<128x64x64xf32>) {
          ^bb0(%in: f16, %out: f32):
            %11 = arith.extf %in : f16 to f32
            linalg.yield %11 : f32
          } -> tensor<128x64x64xf32>
          %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%9 : tensor<128x64x64xf32>) outs(%8 : tensor<128x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 64], [1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<128x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %10, %6, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : tensor<128x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_114 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_114_batch_matmul_512x16x64x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_114_batch_matmul_512x16x64x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 98998016, umax = 98998016, udiv = 98998016>, <umin = 52436224, umax = 52436224, udiv = 52436224>, <umin = 10000128, umax = 10000128, udiv = 10000128>], 
              %4[<umin = 112205056, umax = 112205056, udiv = 112205056>, <umin = 70262016, umax = 70262016, udiv = 70262016>, <umin = 27270400, umax = 27270400, udiv = 27270400>], 
              %5[<umin = 94379264, umax = 94379264, udiv = 94379264>, <umin = 96276736, umax = 96276736, udiv = 96276736>, <umin = 99422464, umax = 99422464, udiv = 99422464>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x16x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x16x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [512, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x16x64xf32>> -> tensor<512x16x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf16>> -> tensor<512x64x64xf16>
          %12 = tensor.empty() : tensor<512x16x64xf16>
          %13 = tensor.empty() : tensor<512x16x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<512x16x64xf32>) -> tensor<512x16x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<512x16x64xf32>, tensor<512x64x64xf16>) outs(%14 : tensor<512x16x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 8, 32], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<512x16x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%15 : tensor<512x16x64xf32>) outs(%12 : tensor<512x16x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<512x16x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0, 0], sizes = [512, 16, 64], strides = [1, 1, 1] : tensor<512x16x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x16x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_116 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_116_batch_matmul_512x64x64x16_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_116_batch_matmul_512x64x64x16_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 95427840, umax = 95427840, udiv = 95427840>, <umin = 98998016, umax = 98998016, udiv = 98998016>, <umin = 100471040, umax = 100471040, udiv = 100471040>], 
              %4[<umin = 101095168, umax = 101095168, udiv = 101095168>, <umin = 101095168, umax = 101095168, udiv = 101095168>, <umin = 12097280, umax = 12097280, udiv = 12097280>], 
              %5[<umin = 112205056, umax = 112205056, udiv = 112205056>, <umin = 51387648, umax = 51387648, udiv = 51387648>, <umin = 13145856, umax = 13145856, udiv = 13145856>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x16x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [512, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf32>> -> tensor<512x64x16xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [512, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x16x64xf16>> -> tensor<512x16x64xf16>
          %12 = tensor.empty() : tensor<512x64x64xf16>
          %13 = tensor.empty() : tensor<512x64x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<512x64x64xf32>) -> tensor<512x64x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<512x64x16xf32>, tensor<512x16x64xf16>) outs(%14 : tensor<512x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 8, 32], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<512x64x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%15 : tensor<512x64x64xf32>) outs(%12 : tensor<512x64x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<512x64x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : tensor<512x64x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_117 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_117_elementwise_transpose_512x16x64_f16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_117_elementwise_transpose_512x16x64_f16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 94379264, umax = 94379264, udiv = 94379264>, <umin = 96276736, umax = 96276736, udiv = 96276736>, <umin = 99422464, umax = 99422464, udiv = 99422464>], 
              %3[<umin = 120593664, umax = 120593664, udiv = 120593664>, <umin = 59776256, umax = 59776256, udiv = 59776256>, <umin = 31464704, umax = 31464704, udiv = 31464704>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x16x64xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x16xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [512, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x16x64xf16>> -> tensor<512x16x64xf16>
          %8 = tensor.empty() : tensor<512x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%7 : tensor<512x16x64xf16>) outs(%8 : tensor<512x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 64], [1, 1, 4]]>} {
          ^bb0(%in: f16, %out: f32):
            %10 = arith.extf %in : f16 to f32
            linalg.yield %10 : f32
          } -> tensor<512x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0], sizes = [512, 64, 16], strides = [1, 1, 1] : tensor<512x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_118 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_118_elementwise_32768x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_118_elementwise_32768x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 1.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 112205056, umax = 112205056, udiv = 112205056>, <umin = 51387648, umax = 51387648, udiv = 51387648>, <umin = 13145856, umax = 13145856, udiv = 13145856>], 
              %4[<umin = 18357504, umax = 18357504, udiv = 18357504>, <umin = 18095360, umax = 18095360, udiv = 18095360>, <umin = 9444608, umax = 9444608, udiv = 9444608>], 
              %5[<umin = 122690816, umax = 122690816, udiv = 122690816>, <umin = 70262016, umax = 70262016, udiv = 70262016>, <umin = 33561856, umax = 33561856, udiv = 33561856>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x64xf16>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32768x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [32768, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x64xf16>> -> tensor<32768x64xf16>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [32768], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768xf32>> -> tensor<32768xf32>
          %12 = tensor.empty() : tensor<32768x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10 : tensor<32768x64xf16>) outs(%12 : tensor<32768x64xf32>) {
          ^bb0(%in: f16, %out: f32):
            %15 = arith.extf %in : f16 to f32
            linalg.yield %15 : f32
          } -> tensor<32768x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%13, %11 : tensor<32768x64xf32>, tensor<32768xf32>) outs(%12 : tensor<32768x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %15 = arith.mulf %in_0, %in_0 : f32
            %16 = arith.divf %cst, %15 : f32
            %17 = arith.mulf %in, %16 : f32
            linalg.yield %17 : f32
          } -> tensor<32768x64xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [32768, 64], strides = [1, 1] : tensor<32768x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32768x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_119 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_119_matvec_like_512x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_119_matvec_like_512x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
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
              %6[<umin = 112205056, umax = 112205056, udiv = 112205056>, <umin = 51387648, umax = 51387648, udiv = 51387648>, <umin = 13145856, umax = 13145856, udiv = 13145856>], 
              %7[<umin = 122690816, umax = 122690816, udiv = 122690816>, <umin = 70262016, umax = 70262016, udiv = 70262016>, <umin = 33561856, umax = 33561856, udiv = 33561856>], 
              %8[<umin = 103816448, umax = 103816448, udiv = 103816448>, <umin = 61873408, umax = 61873408, udiv = 61873408>, <umin = 18881792, umax = 18881792, udiv = 18881792>], 
              %9[<umin = 18357504, umax = 18357504, udiv = 18357504>, <umin = 18095360, umax = 18095360, udiv = 18095360>, <umin = 9444608, umax = 9444608, udiv = 9444608>], 
              %10[<umin = 131079424, umax = 131079424, udiv = 131079424>, <umin = 78650624, umax = 78650624, udiv = 78650624>, <umin = 41950464, umax = 41950464, udiv = 41950464>], 
              %11[<umin = 139468032, umax = 139468032, udiv = 139468032>, <umin = 87039232, umax = 87039232, udiv = 87039232>, <umin = 50339072, umax = 50339072, udiv = 50339072>]
            : index, index, index, index, index, index
          %13 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf16>>
          %14 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf32>>
          %16 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64xf32>>
          %17 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%12#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf32>>
          %18 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%12#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf32>>
          %19 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf16>> -> tensor<512x64x64xf16>
          %20 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf32>> -> tensor<512x64x64xf32>
          %21 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf32>> -> tensor<512x64x64xf32>
          %22 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [0, 0], sizes = [512, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64xf32>> -> tensor<512x64xf32>
          %23 = tensor.empty() : tensor<512x64x64xf32>
          %24 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%19 : tensor<512x64x64xf16>) outs(%23 : tensor<512x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f16, %out: f32):
            %29 = arith.extf %in : f16 to f32
            linalg.yield %29 : f32
          } -> tensor<512x64x64xf32>
          %25 = tensor.empty() : tensor<512x64xf32>
          %26 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst_0 : f32) outs(%25 : tensor<512x64xf32>) -> tensor<512x64xf32>
          %27 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%20, %21 : tensor<512x64x64xf32>, tensor<512x64x64xf32>) outs(%26 : tensor<512x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %29 = arith.mulf %in, %in_1 : f32
            %30 = arith.addf %out, %29 : f32
            linalg.yield %30 : f32
          } -> tensor<512x64xf32>
          %28:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%24, %22, %27, %21 : tensor<512x64x64xf32>, tensor<512x64xf32>, tensor<512x64xf32>, tensor<512x64x64xf32>) outs(%23, %23 : tensor<512x64x64xf32>, tensor<512x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %in_3: f32, %out: f32, %out_4: f32):
            %29 = arith.negf %in_2 : f32
            %30 = arith.addf %29, %cst_0 : f32
            %31 = arith.divf %in, %in_1 : f32
            %32 = arith.addf %31, %30 : f32
            %33 = arith.mulf %32, %in_3 : f32
            %34 = arith.divf %33, %cst : f32
            linalg.yield %34, %34 : f32, f32
          } -> (tensor<512x64x64xf32>, tensor<512x64x64xf32>)
          iree_tensor_ext.dispatch.tensor.store %28#0, %17, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : tensor<512x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf32>>
          iree_tensor_ext.dispatch.tensor.store %28#1, %18, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : tensor<512x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_120 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_120_batch_matmul_512x64x16x64_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_120_batch_matmul_512x64x16x64_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 139468032, umax = 139468032, udiv = 139468032>, <umin = 131079424, umax = 131079424, udiv = 131079424>, <umin = 87039232, umax = 87039232, udiv = 87039232>, <umin = 78650624, umax = 78650624, udiv = 78650624>, <umin = 50339072, umax = 50339072, udiv = 50339072>, <umin = 41950464, umax = 41950464, udiv = 41950464>], 
              %4[<umin = 91233536, umax = 91233536, udiv = 91233536>, <umin = 92282112, umax = 92282112, udiv = 92282112>, <umin = 49290496, umax = 49290496, udiv = 49290496>, <umin = 50339072, umax = 50339072, udiv = 50339072>, <umin = 6298880, umax = 6298880, udiv = 6298880>, <umin = 7347456, umax = 7347456, udiv = 7347456>], 
              %5[<umin = 98998016, umax = 98998016, udiv = 98998016>, <umin = 91233536, umax = 91233536, udiv = 91233536>, <umin = 96276736, umax = 96276736, udiv = 96276736>, <umin = 49290496, umax = 49290496, udiv = 49290496>, <umin = 8396032, umax = 8396032, udiv = 8396032>, <umin = 6298880, umax = 6298880, udiv = 6298880>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x16xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf32>> -> tensor<512x64x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [512, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf16>> -> tensor<512x64x16xf16>
          %12 = tensor.empty() : tensor<512x64x16xf16>
          %13 = tensor.empty() : tensor<512x64x16xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<512x64x16xf32>) -> tensor<512x64x16xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<512x64x64xf32>, tensor<512x64x16xf16>) outs(%14 : tensor<512x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 16, 16], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<512x64x16xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%15 : tensor<512x64x16xf32>) outs(%12 : tensor<512x64x16xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<512x64x16xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0, 0], sizes = [512, 64, 16], strides = [1, 1, 1] : tensor<512x64x16xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x16xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_121 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_121_elementwise_524288_f16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_121_elementwise_524288_f16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 98998016, umax = 98998016, udiv = 98998016>, <umin = 91233536, umax = 91233536, udiv = 91233536>, <umin = 96276736, umax = 96276736, udiv = 96276736>, <umin = 49290496, umax = 49290496, udiv = 49290496>, <umin = 8396032, umax = 8396032, udiv = 8396032>, <umin = 6298880, umax = 6298880, udiv = 6298880>], 
              %3[<umin = 124787968, umax = 124787968, udiv = 124787968>, <umin = 103616768, umax = 103616768, udiv = 103616768>, <umin = 63970560, umax = 63970560, udiv = 63970560>, <umin = 87039232, umax = 87039232, udiv = 87039232>, <umin = 12097280, umax = 12097280, udiv = 12097280>, <umin = 33561856, umax = 33561856, udiv = 33561856>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<524288xf16>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [524288], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<524288xf16>> -> tensor<524288xf16>
          %8 = tensor.empty() : tensor<524288xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%7 : tensor<524288xf16>) outs(%8 : tensor<524288xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[64], [4]]>} {
          ^bb0(%in: f16, %out: f32):
            %10 = arith.extf %in : f16 to f32
            linalg.yield %10 : f32
          } -> tensor<524288xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0], sizes = [524288], strides = [1] : tensor<524288xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<524288xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_124 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_124_elementwise_transpose_3x128x4x64x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_124_elementwise_transpose_3x128x4x64x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [16, 1, 1]>} {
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
              %5[<umin = 116399360, umax = 116399360, udiv = 116399360>, <umin = 55581952, umax = 55581952, udiv = 55581952>, <umin = 27270400, umax = 27270400, udiv = 27270400>], 
              %6[<umin = 122690816, umax = 122690816, udiv = 122690816>, <umin = 61873408, umax = 61873408, udiv = 61873408>, <umin = 10000128, umax = 10000128, udiv = 10000128>], 
              %7[<umin = 103616768, umax = 103616768, udiv = 103616768>, <umin = 87039232, umax = 87039232, udiv = 87039232>, <umin = 33561856, umax = 33561856, udiv = 33561856>], 
              %8[<umin = 91233536, umax = 91233536, udiv = 91233536>, <umin = 49290496, umax = 49290496, udiv = 49290496>, <umin = 18781952, umax = 18781952, udiv = 18781952>], 
              %9[<umin = 109908224, umax = 109908224, udiv = 109908224>, <umin = 68164864, umax = 68164864, udiv = 68164864>, <umin = 39853312, umax = 39853312, udiv = 39853312>]
            : index, index, index, index, index
          %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>>
          %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x3x4x16xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x4x16x128x64xf32>>
          %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0, 0, 0, 0], sizes = [3, 128, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>> -> tensor<3x128x4x64x16xf32>
          %17 = iree_tensor_ext.dispatch.tensor.load %12, offsets = [0, 0, 0, 0, 0], sizes = [3, 128, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>> -> tensor<3x128x4x64x16xf32>
          %18 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0, 0, 0, 0], sizes = [3, 128, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>> -> tensor<3x128x4x64x16xf32>
          %19 = tensor.empty() : tensor<3x4x16x128x64xf32>
          %20 = tensor.empty() : tensor<128x64x3x4x16xf32>
          %21:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d1, d3, d0, d2, d4)>, affine_map<(d0, d1, d2, d3, d4) -> (d0, d2, d4, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel"]} ins(%16, %17, %18 : tensor<3x128x4x64x16xf32>, tensor<3x128x4x64x16xf32>, tensor<3x128x4x64x16xf32>) outs(%20, %19 : tensor<128x64x3x4x16xf32>, tensor<3x4x16x128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[0, 0, 1, 1, 16], [0, 0, 1, 1, 1]]>} {
          ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32, %out_2: f32):
            %22 = arith.addf %in, %in_0 : f32
            %23 = arith.addf %22, %in_1 : f32
            linalg.yield %23, %23 : f32, f32
          } -> (tensor<128x64x3x4x16xf32>, tensor<3x4x16x128x64xf32>)
          iree_tensor_ext.dispatch.tensor.store %21#0, %14, offsets = [0, 0, 0, 0, 0], sizes = [128, 64, 3, 4, 16], strides = [1, 1, 1, 1, 1] : tensor<128x64x3x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x3x4x16xf32>>
          iree_tensor_ext.dispatch.tensor.store %21#1, %15, offsets = [0, 0, 0, 0, 0], sizes = [3, 4, 16, 128, 64], strides = [1, 1, 1, 1, 1] : tensor<3x4x16x128x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x4x16x128x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_125 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_125_matmul_192x64x8192_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_125_matmul_192x64x8192_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 109908224, umax = 109908224, udiv = 109908224>, <umin = 68164864, umax = 68164864, udiv = 68164864>, <umin = 39853312, umax = 39853312, udiv = 39853312>], 
              %4[<umin = 60824832, umax = 60824832, udiv = 60824832>, <umin = 48241920, umax = 48241920, udiv = 48241920>, <umin = 5250304, umax = 5250304, udiv = 5250304>], 
              %5[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 18781952, umax = 18781952, udiv = 18781952>, <umin = 30720, umax = 30720, udiv = 30720>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x8192xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<192x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [192, 8192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x8192xf32>> -> tensor<192x8192xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf16>> -> tensor<8192x64xf16>
          %12 = tensor.empty() : tensor<192x64xf16>
          %13 = tensor.empty() : tensor<192x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<192x64xf32>) -> tensor<192x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<192x8192xf32>, tensor<8192x64xf16>) outs(%14 : tensor<192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[12, 32], [6, 4], [0, 0, 4]]>} {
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
              %2[<umin = 161792, umax = 161792, udiv = 161792>, <umin = 18781952, umax = 18781952, udiv = 18781952>, <umin = 30720, umax = 30720, udiv = 30720>], 
              %3[<umin = 18648320, umax = 18648320, udiv = 18648320>, <umin = 96436480, umax = 96436480, udiv = 96436480>, <umin = 6327552, umax = 6327552, udiv = 6327552>]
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
      hal.executable.export public @main_dispatch_127_matmul_8192x64x192_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_127_matmul_8192x64x192_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 91233536, umax = 91233536, udiv = 91233536>, <umin = 49290496, umax = 49290496, udiv = 49290496>, <umin = 18781952, umax = 18781952, udiv = 18781952>], 
              %4[<umin = 137216, umax = 137216, udiv = 137216>, <umin = 71680, umax = 71680, udiv = 71680>, <umin = 6144, umax = 6144, udiv = 6144>], 
              %5[<umin = 60824832, umax = 60824832, udiv = 60824832>, <umin = 48241920, umax = 48241920, udiv = 48241920>, <umin = 5250304, umax = 5250304, udiv = 5250304>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x192xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf16>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x192xf32>> -> tensor<8192x192xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf16>> -> tensor<64x192xf16>
          %12 = tensor.empty() : tensor<8192x64xf16>
          %13 = tensor.empty() : tensor<8192x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<8192x64xf32>) -> tensor<8192x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<8192x192xf32>, tensor<64x192xf16>) outs(%14 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f16, %out: f32):
            %17 = arith.extf %in_0 : f16 to f32
            %18 = arith.mulf %in, %17 : f32
            %19 = arith.addf %out, %18 : f32
            linalg.yield %19 : f32
          } -> tensor<8192x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<8192x64xf32>) outs(%12 : tensor<8192x64xf16>) {
          ^bb0(%in: f32, %out: f16):
            %17 = arith.truncf %in : f32 to f16
            linalg.yield %17 : f16
          } -> tensor<8192x64xf16>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf16>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_187 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_187_reduction_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_187_reduction_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %c6723328 = arith.constant 6723328 : index
          %c3087616 = arith.constant 3087616 : index
          %c990464 = arith.constant 990464 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c6723328) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c3087616) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c990464) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %5 = tensor.empty() : tensor<8192xf32>
          %6 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst_0 : f32) outs(%5 : tensor<8192xf32>) -> tensor<8192xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%3 : tensor<8192x64xf32>) outs(%6 : tensor<8192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %10 = arith.negf %in : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<8192xf32>
          %8 = tensor.empty() : tensor<8192x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%4, %3, %7 : tensor<8192x64xf32>, tensor<8192x64xf32>, tensor<8192xf32>) outs(%8 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32):
            %10 = arith.divf %in_2, %cst : f32
            %11 = arith.addf %10, %cst_0 : f32
            %12 = arith.addf %in, %in_1 : f32
            %13 = arith.addf %12, %11 : f32
            linalg.yield %13 : f32
          } -> tensor<8192x64xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_188 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_188_reduction_4096x128_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_188_reduction_4096x128_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c990464 = arith.constant 990464 : index
          %c8832768 = arith.constant 8832768 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c990464) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4096xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c8832768) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [128, 4096], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4096xf32>> -> tensor<128x4096xf32>
          %3 = tensor.empty() : tensor<4096xf32>
          %4 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%3 : tensor<4096xf32>) -> tensor<4096xf32>
          %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d1, d0)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%2 : tensor<128x4096xf32>) outs(%4 : tensor<4096xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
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
      hal.executable.export public @main_dispatch_189_transpose_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_189_transpose_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c990464 = arith.constant 990464 : index
          %c6723328 = arith.constant 6723328 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c990464) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c6723328) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x8192xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %3 = tensor.empty() : tensor<64x8192xf32>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%2 : tensor<8192x64xf32>) outs(%3 : tensor<64x8192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<64x8192xf32>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0], sizes = [64, 8192], strides = [1, 1] : tensor<64x8192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x8192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_190 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_190_matmul_64x48x8192_f32xf16xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_190_matmul_64x48x8192_f32xf16xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c6723328 = arith.constant 6723328 : index
          %c204032 = arith.constant 204032 : index
          %c98373888 = arith.constant 98373888 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c6723328) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x8192xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c204032) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x48xf16>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c98373888) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x48xf16>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 8192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x8192xf32>> -> tensor<64x8192xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [8192, 48], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x48xf16>> -> tensor<8192x48xf16>
          %5 = tensor.empty() : tensor<64x48xf16>
          %6 = tensor.empty() : tensor<64x48xf32>
          %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<64x48xf32>) -> tensor<64x48xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<64x8192xf32>, tensor<8192x48xf16>) outs(%7 : tensor<64x48xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16, 16], [4, 4], [0, 0, 4]]>} {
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
          %c98373888 = arith.constant 98373888 : index
          %c99422464 = arith.constant 99422464 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c98373888) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x48xf16>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c99422464) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<48x64xf32>>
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
          %c102767872 = arith.constant 102767872 : index
          %c103192320 = arith.constant 103192320 : index
          %c98573568 = arith.constant 98573568 : index
          %c97524992 = arith.constant 97524992 : index
          %c18357504 = arith.constant 18357504 : index
          %c97949440 = arith.constant 97949440 : index
          %c95427840 = arith.constant 95427840 : index
          %c95852288 = arith.constant 95852288 : index
          %c96276736 = arith.constant 96276736 : index
          %c96701184 = arith.constant 96701184 : index
          %c98998016 = arith.constant 98998016 : index
          %c9575680 = arith.constant 9575680 : index
          %c6298880 = arith.constant 6298880 : index
          %c8820480 = arith.constant 8820480 : index
          %c99422464 = arith.constant 99422464 : index
          %c64 = arith.constant 64 : index
          %c424512 = arith.constant 424512 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c102767872) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c103192320) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c98573568) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %5 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c97524992) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %6 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c18357504) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %7 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c97949440) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %8 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c95427840) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %9 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c95852288) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %10 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c96276736) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %11 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c96701184) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %12 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c98998016) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %13 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c9575680) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %14 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c6298880) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %15 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c8820480) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %16 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c99422464) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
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
  util.func public @main(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view, %arg2: !hal.buffer_view, %arg3: !hal.buffer_view) -> (!hal.buffer_view, !hal.buffer_view, !hal.buffer_view) attributes {iree.abi.stub, iree.reflection = {iree.abi.declaration = "sync func @main(%input0: tensor<106112xf32>, %input1: tensor<106112xf32>, %input2: tensor<128x32x32x3xi8> {iree.abi.encoding = tensor<128x32x32x3xui8>}, %input3: tensor<128xi32>) -> (%output0: tensor<106112xf32>, %output1: tensor<106112xf32>, %output2: tensor<f32>)"}} {
    %c0 = arith.constant 0 : index
    %c147856640 = arith.constant 147856640 : index
    %c8820480 = arith.constant 8820480 : index
    %c33561856 = arith.constant 33561856 : index
    %c10000128 = arith.constant 10000128 : index
    %c99422464 = arith.constant 99422464 : index
    %c96701184 = arith.constant 96701184 : index
    %c96276736 = arith.constant 96276736 : index
    %c95852288 = arith.constant 95852288 : index
    %c97949440 = arith.constant 97949440 : index
    %c103616768 = arith.constant 103616768 : index
    %c122690816 = arith.constant 122690816 : index
    %c98998016 = arith.constant 98998016 : index
    %c103192320 = arith.constant 103192320 : index
    %c102767872 = arith.constant 102767872 : index
    %c116399360 = arith.constant 116399360 : index
    %c98573568 = arith.constant 98573568 : index
    %c18357504 = arith.constant 18357504 : index
    %c95427840 = arith.constant 95427840 : index
    %c97524992 = arith.constant 97524992 : index
    %c87039232 = arith.constant 87039232 : index
    %c61873408 = arith.constant 61873408 : index
    %c55581952 = arith.constant 55581952 : index
    %c9575680 = arith.constant 9575680 : index
    %c27270400 = arith.constant 27270400 : index
    %c6298880 = arith.constant 6298880 : index
    %c848960 = arith.constant 848960 : index
    %c424512 = arith.constant 424512 : index
    %c64 = arith.constant 64 : index
    %c106112 = arith.constant 106112 : index
    %c128 = arith.constant 128 : index
    %c32 = arith.constant 32 : index
    %c3 = arith.constant 3 : index
    %c0_i8 = arith.constant 0 : i8
    %c424448 = arith.constant 424448 : index
    %c393216 = arith.constant 393216 : index
    %c512 = arith.constant 512 : index
    %c6291456 = arith.constant 6291456 : index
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
    %c990464_i32 = arith.constant 990464 : i32
    %c3087616_i32 = arith.constant 3087616 : i32
    %c5184768_i32 = arith.constant 5184768 : i32
    %c5217536_i32 = arith.constant 5217536 : i32
    %c5250304_i32 = arith.constant 5250304 : i32
    %c6298880_i32 = arith.constant 6298880 : i32
    %c12590336_i32 = arith.constant 12590336 : i32
    %c7347456_i32 = arith.constant 7347456 : i32
    %c8396032_i32 = arith.constant 8396032 : i32
    %c9444608_i32 = arith.constant 9444608 : i32
    %c10493184_i32 = arith.constant 10493184 : i32
    %c18881792_i32 = arith.constant 18881792 : i32
    %c27270400_i32 = arith.constant 27270400 : i32
    %c9575680_i32 = arith.constant 9575680 : i32
    %c11672832_i32 = arith.constant 11672832 : i32
    %c12721408_i32 = arith.constant 12721408 : i32
    %c12754176_i32 = arith.constant 12754176 : i32
    %c12786944_i32 = arith.constant 12786944 : i32
    %c13835520_i32 = arith.constant 13835520 : i32
    %c31464704_i32 = arith.constant 31464704 : i32
    %c35659008_i32 = arith.constant 35659008 : i32
    %c39853312_i32 = arith.constant 39853312 : i32
    %c44047616_i32 = arith.constant 44047616 : i32
    %c46144768_i32 = arith.constant 46144768 : i32
    %c18029824_i32 = arith.constant 18029824 : i32
    %c18062592_i32 = arith.constant 18062592 : i32
    %c48241920_i32 = arith.constant 48241920 : i32
    %c49290496_i32 = arith.constant 49290496 : i32
    %c55581952_i32 = arith.constant 55581952 : i32
    %c50339072_i32 = arith.constant 50339072 : i32
    %c51387648_i32 = arith.constant 51387648 : i32
    %c52436224_i32 = arith.constant 52436224 : i32
    %c53484800_i32 = arith.constant 53484800 : i32
    %c61873408_i32 = arith.constant 61873408 : i32
    %c18095360_i32 = arith.constant 18095360 : i32
    %c70262016_i32 = arith.constant 70262016 : i32
    %c54533376_i32 = arith.constant 54533376 : i32
    %c18226432_i32 = arith.constant 18226432 : i32
    %c18259200_i32 = arith.constant 18259200 : i32
    %c56630528_i32 = arith.constant 56630528 : i32
    %c74456320_i32 = arith.constant 74456320 : i32
    %c78650624_i32 = arith.constant 78650624 : i32
    %c82844928_i32 = arith.constant 82844928 : i32
    %c87039232_i32 = arith.constant 87039232 : i32
    %c89136384_i32 = arith.constant 89136384 : i32
    %c18291968_i32 = arith.constant 18291968 : i32
    %c18324736_i32 = arith.constant 18324736 : i32
    %c60824832_i32 = arith.constant 60824832 : i32
    %c91233536_i32 = arith.constant 91233536 : i32
    %c97524992_i32 = arith.constant 97524992 : i32
    %c92282112_i32 = arith.constant 92282112 : i32
    %c93330688_i32 = arith.constant 93330688 : i32
    %c94379264_i32 = arith.constant 94379264 : i32
    %c95427840_i32 = arith.constant 95427840 : i32
    %c103816448_i32 = arith.constant 103816448 : i32
    %c18357504_i32 = arith.constant 18357504 : i32
    %c112205056_i32 = arith.constant 112205056 : i32
    %c96476416_i32 = arith.constant 96476416 : i32
    %c18488576_i32 = arith.constant 18488576 : i32
    %c18521344_i32 = arith.constant 18521344 : i32
    %c98573568_i32 = arith.constant 98573568 : i32
    %c116399360_i32 = arith.constant 116399360 : i32
    %c120593664_i32 = arith.constant 120593664 : i32
    %c124787968_i32 = arith.constant 124787968 : i32
    %c128982272_i32 = arith.constant 128982272 : i32
    %c131079424_i32 = arith.constant 131079424 : i32
    %c18554112_i32 = arith.constant 18554112 : i32
    %c18586880_i32 = arith.constant 18586880 : i32
    %c133176576_i32 = arith.constant 133176576 : i32
    %c103581440_i32 = arith.constant 103581440 : i32
    %c98929920_i32 = arith.constant 98929920 : i32
    %c98998016_i32 = arith.constant 98998016 : i32
    %c97864960_i32 = arith.constant 97864960 : i32
    %c101095168_i32 = arith.constant 101095168 : i32
    %c122690816_i32 = arith.constant 122690816 : i32
    %c139468032_i32 = arith.constant 139468032 : i32
    %c103616768_i32 = arith.constant 103616768 : i32
    %c109908224_i32 = arith.constant 109908224 : i32
    %c18648320_i32 = arith.constant 18648320 : i32
    %c98207488_i32 = arith.constant 98207488 : i32
    %c95653120_i32 = arith.constant 95653120 : i32
    %c95852288_i32 = arith.constant 95852288 : i32
    %c96061184_i32 = arith.constant 96061184 : i32
    %c96276736_i32 = arith.constant 96276736 : i32
    %c59776256_i32 = arith.constant 59776256 : i32
    %c63970560_i32 = arith.constant 63970560 : i32
    %c68164864_i32 = arith.constant 68164864 : i32
    %c18781952_i32 = arith.constant 18781952 : i32
    %c96436480_i32 = arith.constant 96436480 : i32
    %c96828160_i32 = arith.constant 96828160 : i32
    %c99092224_i32 = arith.constant 99092224 : i32
    %c99422464_i32 = arith.constant 99422464 : i32
    %c100471040_i32 = arith.constant 100471040 : i32
    %c9653504_i32 = arith.constant 9653504 : i32
    %c10000128_i32 = arith.constant 10000128 : i32
    %c12097280_i32 = arith.constant 12097280 : i32
    %c13145856_i32 = arith.constant 13145856 : i32
    %c33561856_i32 = arith.constant 33561856 : i32
    %c41950464_i32 = arith.constant 41950464 : i32
    %c6327552_i32 = arith.constant 6327552 : i32
    %c6723328_i32 = arith.constant 6723328 : i32
    %__hoisted_tensor_f32 = util.global.load immutable @__hoisted_tensor_f32 : !stream.resource<constant>
    %element_type_f32 = hal.element_type<f32> : i32
    %dense_row_major = hal.encoding_type<dense_row_major> : i32
    hal.buffer_view.assert<%arg0 : !hal.buffer_view> message("input0") shape([%c106112]) type(%element_type_f32) encoding(%dense_row_major)
    %0 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg0 : !hal.buffer_view -> tensor<106112xf32> in !stream.resource<external>{%c424448}
    hal.buffer_view.assert<%arg1 : !hal.buffer_view> message("input1") shape([%c106112]) type(%element_type_f32) encoding(%dense_row_major)
    %1 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg1 : !hal.buffer_view -> tensor<106112xf32> in !stream.resource<external>{%c424448}
    %element_type_ui8 = hal.element_type<ui8> : i32
    hal.buffer_view.assert<%arg2 : !hal.buffer_view> message("input2") shape([%c128, %c32, %c32, %c3]) type(%element_type_ui8) encoding(%dense_row_major)
    %2 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg2 : !hal.buffer_view -> tensor<128x32x32x3xui8> in !stream.resource<external>{%c393216}
    %element_type_i32 = hal.element_type<i32> : i32
    hal.buffer_view.assert<%arg3 : !hal.buffer_view> message("input3") shape([%c128]) type(%element_type_i32) encoding(%dense_row_major)
    %3 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg3 : !hal.buffer_view -> tensor<128xi32> in !stream.resource<external>{%c512}
    %result, %result_timepoint = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<external>{%c848960} => !stream.timepoint
    %result_0, %result_timepoint_1 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<transient>{%c147856640} => !stream.timepoint
    %4 = stream.timepoint.join max(%result_timepoint, %result_timepoint_1) => !stream.timepoint
    %5 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%4) => with(%0 as %arg4: !stream.resource<external>{%c424448}, %2 as %arg5: !stream.resource<external>{%c393216}, %3 as %arg6: !stream.resource<external>{%c512}, %__hoisted_tensor_f32 as %arg7: !stream.resource<constant>{%c4}, %1 as %arg8: !stream.resource<external>{%c424448}, %result as %arg9: !stream.resource<external>{%c848960}, %result_0 as %arg10: !stream.resource<transient>{%c147856640}) {
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_0::@vulkan_spirv_fb::@main_dispatch_0_elementwise_3072_f32xf16 {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_1::@vulkan_spirv_fb::@main_dispatch_1_elementwise_12288_f32xf16(%c28672_i32, %c6144_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_2::@vulkan_spirv_fb::@main_dispatch_2_elementwise_4096_f32xf16(%c77824_i32, %c30720_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c94208_i32, %c38912_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c126976_i32, %c55296_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_1::@vulkan_spirv_fb::@main_dispatch_1_elementwise_12288_f32xf16(%c159744_i32, %c71680_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_2::@vulkan_spirv_fb::@main_dispatch_2_elementwise_4096_f32xf16(%c208896_i32, %c96256_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c225280_i32, %c104448_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c258048_i32, %c120832_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_1::@vulkan_spirv_fb::@main_dispatch_1_elementwise_12288_f32xf16(%c290816_i32, %c137216_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_2::@vulkan_spirv_fb::@main_dispatch_2_elementwise_4096_f32xf16(%c339968_i32, %c161792_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c356352_i32, %c169984_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_elementwise_8192_f32xf16(%c389120_i32, %c186368_i32 : i32, i32) {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_13::@vulkan_spirv_fb::@main_dispatch_13_elementwise_640_f32xf16 {
          ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_14::@vulkan_spirv_fb::@main_dispatch_14_elementwise_transpose_1024x4x8x12_i8xf16 {
          ro %arg5[%c0 for %c393216] : !stream.resource<external>{%c393216},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_15::@vulkan_spirv_fb::@main_dispatch_15_matmul_8192x64x48_f16xf16xf32 {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_16::@vulkan_spirv_fb::@main_dispatch_16_elementwise_128x4096_f32 {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_8192x64_f32(%c3087616_i32, %c990464_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_8192x64_f32(%c990464_i32, %c5184768_i32, %c5217536_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_8192x64_f32xf32xf16(%c990464_i32, %c5217536_i32, %c5250304_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_matmul_8192x192x64_f16xf16xf32(%c5250304_i32, %c6144_i32, %c6298880_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_transpose_128x64x3x4x16_f32(%c6298880_i32, %c12590336_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@vulkan_spirv_fb::@main_dispatch_22_elementwise_128x4x64x16_f32xf16(%c12590336_i32, %c6298880_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_23::@vulkan_spirv_fb::@main_dispatch_23_elementwise_128x4x64x16_f32xf16(%c12590336_i32, %c7347456_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@vulkan_spirv_fb::@main_dispatch_24_elementwise_128x4x64x16_f32xf16(%c12590336_i32, %c8396032_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_512x64x16_f16(%c7347456_i32, %c9444608_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@vulkan_spirv_fb::@main_dispatch_26_batch_matmul_512x64x64x16_f16xf16xf32(%c6298880_i32, %c9444608_i32, %c10493184_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_27::@vulkan_spirv_fb::@main_dispatch_27_reduction_32768x64_f32(%c10493184_i32, %c18881792_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@vulkan_spirv_fb::@main_dispatch_28_reduction_32768x64_f32(%c18881792_i32, %c9444608_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_29::@vulkan_spirv_fb::@main_dispatch_29_softmax_128x4x64x64xf32_generic(%c10493184_i32, %c27270400_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@vulkan_spirv_fb::@main_dispatch_30_batch_matmul_512x64x16x64_f16xf16xf32(%c27270400_i32, %c8396032_i32, %c9575680_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_31::@vulkan_spirv_fb::@main_dispatch_31_elementwise_transpose_128x4x64x16_f32xf16(%c9575680_i32, %c11672832_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_32::@vulkan_spirv_fb::@main_dispatch_32_matmul_8192x64x64_f16xf16xf32(%c11672832_i32, %c30720_i32, %c3087616_i32, %c9575680_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_8192x64_f32(%c9575680_i32, %c3087616_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_8192x64_f32(%c3087616_i32, %c12721408_i32, %c12754176_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_8192x64_f32xf32xf16(%c3087616_i32, %c12754176_i32, %c12786944_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_36::@vulkan_spirv_fb::@main_dispatch_36_matmul_8192x128x64_f16xf16xf32(%c12786944_i32, %c38912_i32, %c13835520_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_37::@vulkan_spirv_fb::@main_dispatch_37_elementwise_1048576_f32xf32xf32xf32xf16(%c13835520_i32, %c31464704_i32, %c35659008_i32, %c39853312_i32, %c44047616_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_38::@vulkan_spirv_fb::@main_dispatch_38_matmul_8192x64x128_f16xf16xf32(%c44047616_i32, %c55296_i32, %c9575680_i32, %c46144768_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_8192x64_f32(%c46144768_i32, %c9575680_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_8192x64_f32(%c9575680_i32, %c18029824_i32, %c18062592_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_8192x64_f32xf32xf16(%c9575680_i32, %c18062592_i32, %c48241920_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_matmul_8192x192x64_f16xf16xf32(%c48241920_i32, %c71680_i32, %c49290496_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_transpose_128x64x3x4x16_f32(%c49290496_i32, %c55581952_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@vulkan_spirv_fb::@main_dispatch_22_elementwise_128x4x64x16_f32xf16(%c55581952_i32, %c49290496_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_23::@vulkan_spirv_fb::@main_dispatch_23_elementwise_128x4x64x16_f32xf16(%c55581952_i32, %c50339072_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@vulkan_spirv_fb::@main_dispatch_24_elementwise_128x4x64x16_f32xf16(%c55581952_i32, %c51387648_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_512x64x16_f16(%c50339072_i32, %c52436224_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@vulkan_spirv_fb::@main_dispatch_26_batch_matmul_512x64x64x16_f16xf16xf32(%c49290496_i32, %c52436224_i32, %c53484800_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_27::@vulkan_spirv_fb::@main_dispatch_27_reduction_32768x64_f32(%c53484800_i32, %c61873408_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@vulkan_spirv_fb::@main_dispatch_28_reduction_32768x64_f32(%c61873408_i32, %c18095360_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_29::@vulkan_spirv_fb::@main_dispatch_29_softmax_128x4x64x64xf32_generic(%c53484800_i32, %c70262016_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@vulkan_spirv_fb::@main_dispatch_30_batch_matmul_512x64x16x64_f16xf16xf32(%c70262016_i32, %c51387648_i32, %c52436224_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_31::@vulkan_spirv_fb::@main_dispatch_31_elementwise_transpose_128x4x64x16_f32xf16(%c52436224_i32, %c54533376_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_32::@vulkan_spirv_fb::@main_dispatch_32_matmul_8192x64x64_f16xf16xf32(%c54533376_i32, %c96256_i32, %c46144768_i32, %c52436224_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_8192x64_f32(%c52436224_i32, %c46144768_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_8192x64_f32(%c46144768_i32, %c18226432_i32, %c18259200_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_8192x64_f32xf32xf16(%c46144768_i32, %c18259200_i32, %c55581952_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_36::@vulkan_spirv_fb::@main_dispatch_36_matmul_8192x128x64_f16xf16xf32(%c55581952_i32, %c104448_i32, %c56630528_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_37::@vulkan_spirv_fb::@main_dispatch_37_elementwise_1048576_f32xf32xf32xf32xf16(%c56630528_i32, %c74456320_i32, %c78650624_i32, %c82844928_i32, %c87039232_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_38::@vulkan_spirv_fb::@main_dispatch_38_matmul_8192x64x128_f16xf16xf32(%c87039232_i32, %c120832_i32, %c52436224_i32, %c89136384_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_8192x64_f32(%c89136384_i32, %c52436224_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_8192x64_f32(%c52436224_i32, %c18291968_i32, %c18324736_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_8192x64_f32xf32xf16(%c52436224_i32, %c18324736_i32, %c60824832_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_matmul_8192x192x64_f16xf16xf32(%c60824832_i32, %c137216_i32, %c91233536_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_transpose_128x64x3x4x16_f32(%c91233536_i32, %c97524992_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_22::@vulkan_spirv_fb::@main_dispatch_22_elementwise_128x4x64x16_f32xf16(%c97524992_i32, %c91233536_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_23::@vulkan_spirv_fb::@main_dispatch_23_elementwise_128x4x64x16_f32xf16(%c97524992_i32, %c92282112_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_24::@vulkan_spirv_fb::@main_dispatch_24_elementwise_128x4x64x16_f32xf16(%c97524992_i32, %c93330688_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_512x64x16_f16(%c92282112_i32, %c94379264_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_26::@vulkan_spirv_fb::@main_dispatch_26_batch_matmul_512x64x64x16_f16xf16xf32(%c91233536_i32, %c94379264_i32, %c95427840_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_27::@vulkan_spirv_fb::@main_dispatch_27_reduction_32768x64_f32(%c95427840_i32, %c103816448_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_28::@vulkan_spirv_fb::@main_dispatch_28_reduction_32768x64_f32(%c103816448_i32, %c18357504_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_29::@vulkan_spirv_fb::@main_dispatch_29_softmax_128x4x64x64xf32_generic(%c95427840_i32, %c112205056_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_30::@vulkan_spirv_fb::@main_dispatch_30_batch_matmul_512x64x16x64_f16xf16xf32(%c112205056_i32, %c93330688_i32, %c94379264_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_31::@vulkan_spirv_fb::@main_dispatch_31_elementwise_transpose_128x4x64x16_f32xf16(%c94379264_i32, %c96476416_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_32::@vulkan_spirv_fb::@main_dispatch_32_matmul_8192x64x64_f16xf16xf32(%c96476416_i32, %c161792_i32, %c89136384_i32, %c94379264_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_8192x64_f32(%c94379264_i32, %c89136384_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_8192x64_f32(%c89136384_i32, %c18488576_i32, %c18521344_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_elementwise_8192x64_f32xf32xf16(%c89136384_i32, %c18521344_i32, %c97524992_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_36::@vulkan_spirv_fb::@main_dispatch_36_matmul_8192x128x64_f16xf16xf32(%c97524992_i32, %c169984_i32, %c98573568_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_37::@vulkan_spirv_fb::@main_dispatch_37_elementwise_1048576_f32xf32xf32xf32xf16(%c98573568_i32, %c116399360_i32, %c120593664_i32, %c124787968_i32, %c128982272_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_38::@vulkan_spirv_fb::@main_dispatch_38_matmul_8192x64x128_f16xf16xf32(%c128982272_i32, %c186368_i32, %c94379264_i32, %c131079424_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_17::@vulkan_spirv_fb::@main_dispatch_17_reduction_8192x64_f32(%c131079424_i32, %c94379264_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_18::@vulkan_spirv_fb::@main_dispatch_18_reduction_8192x64_f32(%c94379264_i32, %c18554112_i32, %c18586880_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_85::@vulkan_spirv_fb::@main_dispatch_85_matvec_like_128x64x64_f32 {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_86::@vulkan_spirv_fb::@main_dispatch_86_matmul_128x10x64_f16xf16xf32 {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_87::@vulkan_spirv_fb::@main_dispatch_87_reduction_128x10_f32 {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_88::@vulkan_spirv_fb::@main_dispatch_88_reduction_128x10_f32 {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_89::@vulkan_spirv_fb::@main_dispatch_89_elementwise_128x10_f32 {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_90::@vulkan_spirv_fb::@main_dispatch_90_elementwise_broadcast_128x10_i32xf32 {
          ro %arg6[%c0 for %c512] : !stream.resource<external>{%c512},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_91::@vulkan_spirv_fb::@main_dispatch_91_matvec_like_128x10_f32 {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_92::@vulkan_spirv_fb::@main_dispatch_92_reduction_128_f32 {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_93::@vulkan_spirv_fb::@main_dispatch_93_elementwise {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960}
        }
        stream.cmd.dispatch @main_dispatch_94::@vulkan_spirv_fb::@main_dispatch_94_elementwise_1280_f32 {
          ro %arg7[%c0 for %c4] : !stream.resource<constant>{%c4},
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_95::@vulkan_spirv_fb::@main_dispatch_95_reduction_128x10_f32 {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_96::@vulkan_spirv_fb::@main_dispatch_96_matmul_10x64x128_f32xf16xf32 {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c102767872 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_97::@vulkan_spirv_fb::@main_dispatch_97_elementwise_transpose_10x64_f16xf32 {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_98::@vulkan_spirv_fb::@main_dispatch_98_matmul_128x64x10_f32xf16xf32 {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_99::@vulkan_spirv_fb::@main_dispatch_99_matvec_like_128x64x64_f32 {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_100::@vulkan_spirv_fb::@main_dispatch_100_reduction_8192x64_f32 {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@vulkan_spirv_fb::@main_dispatch_101_matmul_64x128x8192_f32xf16xf32(%c133176576_i32, %c128982272_i32, %c18554112_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c103192320 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@vulkan_spirv_fb::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c18554112_i32, %c103581440_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_103::@vulkan_spirv_fb::@main_dispatch_103_matmul_8192x128x64_f32xf16xf32(%c94379264_i32, %c186368_i32, %c124787968_i32, %c98573568_i32, %c120593664_i32, %c116399360_i32, %c128982272_i32, %c133176576_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@vulkan_spirv_fb::@main_dispatch_104_matmul_128x64x8192_f32xf16xf32(%c133176576_i32, %c97524992_i32, %c186368_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c98573568 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@vulkan_spirv_fb::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c186368_i32, %c98929920_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_106::@vulkan_spirv_fb::@main_dispatch_106_matmul_8192x64x128_f32xf16xf32(%c128982272_i32, %c169984_i32, %c97524992_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_8192x64_f32(%c97524992_i32, %c89136384_i32, %c18521344_i32, %c18488576_i32, %c98998016_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_8192x64_f32(%c98998016_i32, %c94379264_i32, %c89136384_i32, %c116399360_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@vulkan_spirv_fb::@main_dispatch_109_matmul_64x64x8192_f32xf16xf32(%c116399360_i32, %c96476416_i32, %c169984_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c97524992 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@vulkan_spirv_fb::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c169984_i32, %c97864960_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_111::@vulkan_spirv_fb::@main_dispatch_111_matmul_8192x64x64_f32xf16xf32(%c89136384_i32, %c161792_i32, %c94379264_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@vulkan_spirv_fb::@main_dispatch_112_transpose_128x64x4x16_f32(%c94379264_i32, %c95427840_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_113::@vulkan_spirv_fb::@main_dispatch_113_transpose_128x64x64_f32(%c94379264_i32, %c98998016_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@vulkan_spirv_fb::@main_dispatch_114_batch_matmul_512x16x64x64_f32xf16xf32(%c98998016_i32, %c112205056_i32, %c94379264_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_512x64x16_f16(%c93330688_i32, %c101095168_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@vulkan_spirv_fb::@main_dispatch_116_batch_matmul_512x64x64x16_f32xf16xf32(%c95427840_i32, %c101095168_i32, %c112205056_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c116399360 for %c6291456] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@vulkan_spirv_fb::@main_dispatch_117_elementwise_transpose_512x16x64_f16xf32(%c94379264_i32, %c120593664_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_118::@vulkan_spirv_fb::@main_dispatch_118_elementwise_32768x64_f32(%c112205056_i32, %c18357504_i32, %c122690816_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@vulkan_spirv_fb::@main_dispatch_119_matvec_like_512x64x64_f32(%c112205056_i32, %c122690816_i32, %c103816448_i32, %c18357504_i32, %c131079424_i32, %c139468032_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_512x64x16x64_f32xf16xf32(%c139468032_i32, %c91233536_i32, %c98998016_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c122690816 for %c6291456] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_524288_f16xf32(%c98998016_i32, %c124787968_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_512x64x16x64_f32xf16xf32(%c131079424_i32, %c92282112_i32, %c91233536_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c103616768 for %c6291456] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_524288_f16xf32(%c91233536_i32, %c103616768_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_124::@vulkan_spirv_fb::@main_dispatch_124_elementwise_transpose_3x128x4x64x16_f32(%c116399360_i32, %c122690816_i32, %c103616768_i32, %c91233536_i32, %c109908224_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@vulkan_spirv_fb::@main_dispatch_125_matmul_192x64x8192_f32xf16xf32(%c109908224_i32, %c60824832_i32, %c161792_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c18357504 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@vulkan_spirv_fb::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c161792_i32, %c18648320_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_127::@vulkan_spirv_fb::@main_dispatch_127_matmul_8192x64x192_f32xf16xf32(%c91233536_i32, %c137216_i32, %c60824832_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_8192x64_f32(%c60824832_i32, %c52436224_i32, %c18324736_i32, %c18291968_i32, %c98998016_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_8192x64_f32(%c98998016_i32, %c89136384_i32, %c52436224_i32, %c91233536_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@vulkan_spirv_fb::@main_dispatch_101_matmul_64x128x8192_f32xf16xf32(%c91233536_i32, %c87039232_i32, %c18291968_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c97949440 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@vulkan_spirv_fb::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c18291968_i32, %c98207488_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_103::@vulkan_spirv_fb::@main_dispatch_103_matmul_8192x128x64_f32xf16xf32(%c52436224_i32, %c120832_i32, %c82844928_i32, %c56630528_i32, %c78650624_i32, %c74456320_i32, %c87039232_i32, %c91233536_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@vulkan_spirv_fb::@main_dispatch_104_matmul_128x64x8192_f32xf16xf32(%c91233536_i32, %c55581952_i32, %c18291968_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c95427840 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@vulkan_spirv_fb::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c18291968_i32, %c95653120_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_106::@vulkan_spirv_fb::@main_dispatch_106_matmul_8192x64x128_f32xf16xf32(%c87039232_i32, %c104448_i32, %c95852288_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_8192x64_f32(%c95852288_i32, %c46144768_i32, %c18259200_i32, %c18226432_i32, %c98998016_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_8192x64_f32(%c98998016_i32, %c52436224_i32, %c46144768_i32, %c55581952_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@vulkan_spirv_fb::@main_dispatch_109_matmul_64x64x8192_f32xf16xf32(%c55581952_i32, %c54533376_i32, %c104448_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c95852288 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@vulkan_spirv_fb::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c104448_i32, %c96061184_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_111::@vulkan_spirv_fb::@main_dispatch_111_matmul_8192x64x64_f32xf16xf32(%c46144768_i32, %c96256_i32, %c96276736_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@vulkan_spirv_fb::@main_dispatch_112_transpose_128x64x4x16_f32(%c96276736_i32, %c98998016_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_113::@vulkan_spirv_fb::@main_dispatch_113_transpose_128x64x64_f32(%c96276736_i32, %c52436224_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@vulkan_spirv_fb::@main_dispatch_114_batch_matmul_512x16x64x64_f32xf16xf32(%c52436224_i32, %c70262016_i32, %c96276736_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_512x64x16_f16(%c51387648_i32, %c101095168_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@vulkan_spirv_fb::@main_dispatch_116_batch_matmul_512x64x64x16_f32xf16xf32(%c98998016_i32, %c101095168_i32, %c51387648_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c55581952 for %c6291456] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@vulkan_spirv_fb::@main_dispatch_117_elementwise_transpose_512x16x64_f16xf32(%c96276736_i32, %c59776256_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_118::@vulkan_spirv_fb::@main_dispatch_118_elementwise_32768x64_f32(%c51387648_i32, %c18095360_i32, %c70262016_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@vulkan_spirv_fb::@main_dispatch_119_matvec_like_512x64x64_f32(%c51387648_i32, %c70262016_i32, %c61873408_i32, %c18095360_i32, %c78650624_i32, %c87039232_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_512x64x16x64_f32xf16xf32(%c87039232_i32, %c49290496_i32, %c96276736_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c61873408 for %c6291456] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_524288_f16xf32(%c96276736_i32, %c63970560_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_512x64x16x64_f32xf16xf32(%c78650624_i32, %c50339072_i32, %c49290496_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c87039232 for %c6291456] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_524288_f16xf32(%c49290496_i32, %c87039232_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_124::@vulkan_spirv_fb::@main_dispatch_124_elementwise_transpose_3x128x4x64x16_f32(%c55581952_i32, %c61873408_i32, %c87039232_i32, %c49290496_i32, %c68164864_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@vulkan_spirv_fb::@main_dispatch_125_matmul_192x64x8192_f32xf16xf32(%c68164864_i32, %c48241920_i32, %c18781952_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c96276736 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@vulkan_spirv_fb::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c18781952_i32, %c96436480_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_127::@vulkan_spirv_fb::@main_dispatch_127_matmul_8192x64x192_f32xf16xf32(%c49290496_i32, %c71680_i32, %c48241920_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_8192x64_f32(%c48241920_i32, %c9575680_i32, %c18062592_i32, %c18029824_i32, %c98998016_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_8192x64_f32(%c98998016_i32, %c46144768_i32, %c9575680_i32, %c48241920_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_101::@vulkan_spirv_fb::@main_dispatch_101_matmul_64x128x8192_f32xf16xf32(%c48241920_i32, %c44047616_i32, %c18781952_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c96701184 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_102::@vulkan_spirv_fb::@main_dispatch_102_elementwise_transpose_64x128_f16xf32(%c18781952_i32, %c96828160_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_103::@vulkan_spirv_fb::@main_dispatch_103_matmul_8192x128x64_f32xf16xf32(%c9575680_i32, %c55296_i32, %c39853312_i32, %c13835520_i32, %c35659008_i32, %c31464704_i32, %c44047616_i32, %c48241920_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_104::@vulkan_spirv_fb::@main_dispatch_104_matmul_128x64x8192_f32xf16xf32(%c48241920_i32, %c12786944_i32, %c18781952_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c98998016 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_105::@vulkan_spirv_fb::@main_dispatch_105_elementwise_transpose_128x64_f16xf32(%c18781952_i32, %c99092224_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_106::@vulkan_spirv_fb::@main_dispatch_106_matmul_8192x64x128_f32xf16xf32(%c44047616_i32, %c38912_i32, %c99422464_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_8192x64_f32(%c99422464_i32, %c3087616_i32, %c12754176_i32, %c12721408_i32, %c100471040_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_108::@vulkan_spirv_fb::@main_dispatch_108_reduction_8192x64_f32(%c100471040_i32, %c9575680_i32, %c3087616_i32, %c12721408_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_109::@vulkan_spirv_fb::@main_dispatch_109_matmul_64x64x8192_f32xf16xf32(%c12721408_i32, %c11672832_i32, %c18781952_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c9575680 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_110::@vulkan_spirv_fb::@main_dispatch_110_elementwise_transpose_64x64_f16xf32(%c18781952_i32, %c9653504_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_111::@vulkan_spirv_fb::@main_dispatch_111_matmul_8192x64x64_f32xf16xf32(%c3087616_i32, %c30720_i32, %c99422464_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_112::@vulkan_spirv_fb::@main_dispatch_112_transpose_128x64x4x16_f32(%c99422464_i32, %c100471040_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_113::@vulkan_spirv_fb::@main_dispatch_113_transpose_128x64x64_f32(%c99422464_i32, %c10000128_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_114::@vulkan_spirv_fb::@main_dispatch_114_batch_matmul_512x16x64x64_f32xf16xf32(%c10000128_i32, %c27270400_i32, %c99422464_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_25::@vulkan_spirv_fb::@main_dispatch_25_transpose_512x64x16_f16(%c8396032_i32, %c12097280_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_116::@vulkan_spirv_fb::@main_dispatch_116_batch_matmul_512x64x64x16_f32xf16xf32(%c100471040_i32, %c12097280_i32, %c13145856_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c27270400 for %c6291456] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_117::@vulkan_spirv_fb::@main_dispatch_117_elementwise_transpose_512x16x64_f16xf32(%c99422464_i32, %c31464704_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_118::@vulkan_spirv_fb::@main_dispatch_118_elementwise_32768x64_f32(%c13145856_i32, %c9444608_i32, %c33561856_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_119::@vulkan_spirv_fb::@main_dispatch_119_matvec_like_512x64x64_f32(%c13145856_i32, %c33561856_i32, %c18881792_i32, %c9444608_i32, %c41950464_i32, %c50339072_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_512x64x16x64_f32xf16xf32(%c50339072_i32, %c6298880_i32, %c8396032_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c10000128 for %c6291456] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_524288_f16xf32(%c8396032_i32, %c12097280_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_120::@vulkan_spirv_fb::@main_dispatch_120_batch_matmul_512x64x16x64_f32xf16xf32(%c41950464_i32, %c7347456_i32, %c6298880_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c33561856 for %c6291456] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_121::@vulkan_spirv_fb::@main_dispatch_121_elementwise_524288_f16xf32(%c6298880_i32, %c33561856_i32 : i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_124::@vulkan_spirv_fb::@main_dispatch_124_elementwise_transpose_3x128x4x64x16_f32(%c27270400_i32, %c10000128_i32, %c33561856_i32, %c18781952_i32, %c39853312_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_125::@vulkan_spirv_fb::@main_dispatch_125_matmul_192x64x8192_f32xf16xf32(%c39853312_i32, %c5250304_i32, %c30720_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c6298880 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_126::@vulkan_spirv_fb::@main_dispatch_126_elementwise_transpose_192x64_f16xf32(%c30720_i32, %c6327552_i32 : i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_127::@vulkan_spirv_fb::@main_dispatch_127_matmul_8192x64x192_f32xf16xf32(%c18781952_i32, %c6144_i32, %c5250304_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.dispatch @main_dispatch_107::@vulkan_spirv_fb::@main_dispatch_107_matvec_like_8192x64_f32(%c5250304_i32, %c990464_i32, %c5217536_i32, %c5184768_i32, %c6723328_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_187::@vulkan_spirv_fb::@main_dispatch_187_reduction_8192x64_f32 {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c8820480 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_188::@vulkan_spirv_fb::@main_dispatch_188_reduction_4096x128_f32 {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.dispatch @main_dispatch_189::@vulkan_spirv_fb::@main_dispatch_189_transpose_8192x64_f32 {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_190::@vulkan_spirv_fb::@main_dispatch_190_matmul_64x48x8192_f32xf16xf32 {
          ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
          wo %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
        }
        stream.cmd.fill %c0_i8, %arg10[%c99422464 for %c424448] : i8 -> !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_191::@vulkan_spirv_fb::@main_dispatch_191_elementwise_transpose_64x48_f16xf32 {
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        rw %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640}
      }
      stream.cmd.dispatch @main_dispatch_192::@vulkan_spirv_fb::@main_dispatch_192_elementwise_106112_f32 {
        ro %arg4[%c0 for %c424448] : !stream.resource<external>{%c424448},
        ro %arg8[%c0 for %c424448] : !stream.resource<external>{%c424448},
        ro %arg10[%c0 for %c147856640] : !stream.resource<transient>{%c147856640},
        wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960},
        wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960}
      }
    } => !stream.timepoint
    %6 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%5) => %result_0 : !stream.resource<transient>{%c147856640} => !stream.timepoint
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