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
      hal.executable.export public @main_dispatch_0_elementwise_transpose_1024x4x8x12_i8xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_0_elementwise_transpose_1024x4x8x12_i8xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [1, 8, 2]>} {
          %cst = arith.constant 0.00784313772 : f32
          %cst_0 = arith.constant 1.000000e+00 : f32
          %c0 = arith.constant 0 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x4x8x12xi8>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x8x4x12xf32>>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0, 0], sizes = [1024, 4, 8, 12], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x4x8x12xi8>> -> tensor<1024x4x8x12xi8>
          %3 = tensor.empty() : tensor<1024x8x4x12xf32>
          %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2 : tensor<1024x4x8x12xi8>) outs(%3 : tensor<1024x8x4x12xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 2, 8, 4], [0, 1, 1, 4]]>} {
          ^bb0(%in: i8, %out: f32):
            %5 = arith.uitofp %in : i8 to f32
            %6 = arith.mulf %5, %cst : f32
            %7 = arith.subf %6, %cst_0 : f32
            linalg.yield %7 : f32
          } -> tensor<1024x8x4x12xf32>
          iree_tensor_ext.dispatch.tensor.store %4, %1, offsets = [0, 0, 0, 0], sizes = [1024, 8, 4, 12], strides = [1, 1, 1, 1] : tensor<1024x8x4x12xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x8x4x12xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_1 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_1_matmul_8192x64x48_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_1_matmul_8192x64x48_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c0 = arith.constant 0 : index
          %c1572864 = arith.constant 1572864 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x48xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<48x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c1572864) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [8192, 48], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x48xf32>> -> tensor<8192x48xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [48, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<48x64xf32>> -> tensor<48x64xf32>
          %5 = tensor.empty() : tensor<8192x64xf32>
          %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<8192x64xf32>) -> tensor<8192x64xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<8192x48xf32>, tensor<48x64xf32>) outs(%6 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %8 = arith.mulf %in, %in_0 : f32
            %9 = arith.addf %out, %8 : f32
            linalg.yield %9 : f32
          } -> tensor<8192x64xf32>
          iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_2 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_2_elementwise_128x4096_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_2_elementwise_128x4096_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c1572864 = arith.constant 1572864 : index
          %c12288 = arith.constant 12288 : index
          %c3670016 = arith.constant 3670016 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1572864) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4096xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12288) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c3670016) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4096xf32>>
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
  hal.executable private @main_dispatch_3 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_3_reduction_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_3_reduction_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 3670016, umax = 3670016, udiv = 3670016>, <umin = 8060928, umax = 8060928, udiv = 8060928>, <umin = 26804224, umax = 26804224, udiv = 26804224>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 114884608, umax = 114884608, udiv = 114884608>, <umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 169410560, umax = 169410560, udiv = 169410560>], 
              %3[<umin = 1572864, umax = 1572864, udiv = 1572864>, <umin = 3670016, umax = 3670016, udiv = 3670016>, <umin = 8060928, umax = 8060928, udiv = 8060928>, <umin = 26804224, umax = 26804224, udiv = 26804224>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 114884608, umax = 114884608, udiv = 114884608>, <umin = 119078912, umax = 119078912, udiv = 119078912>]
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
  hal.executable private @main_dispatch_4 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_4_reduction_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_4_reduction_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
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
              %3[<umin = 1572864, umax = 1572864, udiv = 1572864>, <umin = 3670016, umax = 3670016, udiv = 3670016>, <umin = 8060928, umax = 8060928, udiv = 8060928>, <umin = 26804224, umax = 26804224, udiv = 26804224>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 114884608, umax = 114884608, udiv = 114884608>, <umin = 119078912, umax = 119078912, udiv = 119078912>], 
              %4[<umin = 5767168, umax = 5767168, udiv = 5767168>, <umin = 12255232, umax = 12255232, udiv = 12255232>, <umin = 12320768, umax = 12320768, udiv = 12320768>, <umin = 12517376, umax = 12517376, udiv = 12517376>, <umin = 12582912, umax = 12582912, udiv = 12582912>, <umin = 12779520, umax = 12779520, udiv = 12779520>, <umin = 12845056, umax = 12845056, udiv = 12845056>], 
              %5[<umin = 5799936, umax = 5799936, udiv = 5799936>, <umin = 12288000, umax = 12288000, udiv = 12288000>, <umin = 12353536, umax = 12353536, udiv = 12353536>, <umin = 12550144, umax = 12550144, udiv = 12550144>, <umin = 12615680, umax = 12615680, udiv = 12615680>, <umin = 12812288, umax = 12812288, udiv = 12812288>, <umin = 12877824, umax = 12877824, udiv = 12877824>]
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
  hal.executable private @main_dispatch_5 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_5_elementwise_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_5_elementwise_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 1572864, umax = 1572864, udiv = 1572864>, <umin = 3670016, umax = 3670016, udiv = 3670016>, <umin = 8060928, umax = 8060928, udiv = 8060928>, <umin = 26804224, umax = 26804224, udiv = 26804224>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 114884608, umax = 114884608, udiv = 114884608>], 
              %4[<umin = 5799936, umax = 5799936, udiv = 5799936>, <umin = 12288000, umax = 12288000, udiv = 12288000>, <umin = 12353536, umax = 12353536, udiv = 12353536>, <umin = 12550144, umax = 12550144, udiv = 12550144>, <umin = 12615680, umax = 12615680, udiv = 12615680>, <umin = 12812288, umax = 12812288, udiv = 12812288>], 
              %5[<umin = 5832704, umax = 5832704, udiv = 5832704>, <umin = 20512768, umax = 20512768, udiv = 20512768>, <umin = 62455808, umax = 62455808, udiv = 62455808>, <umin = 68747264, umax = 68747264, udiv = 68747264>, <umin = 116981760, umax = 116981760, udiv = 116981760>, <umin = 123273216, umax = 123273216, udiv = 123273216>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [8192], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>> -> tensor<8192xf32>
          %12 = tensor.empty() : tensor<8192x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10, %11 : tensor<8192x64xf32>, tensor<8192xf32>) outs(%12 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %14 = arith.mulf %in, %in_0 : f32
            linalg.yield %14 : f32
          } -> tensor<8192x64xf32>
          iree_tensor_ext.dispatch.tensor.store %13, %9, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_6 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_6_matmul_8192x192x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_6_matmul_8192x192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 5832704, umax = 5832704, udiv = 5832704>, <umin = 62455808, umax = 62455808, udiv = 62455808>, <umin = 116981760, umax = 116981760, udiv = 116981760>], 
              %4[<umin = 28672, umax = 28672, udiv = 28672>, <umin = 159744, umax = 159744, udiv = 159744>, <umin = 290816, umax = 290816, udiv = 290816>], 
              %5[<umin = 7929856, umax = 7929856, udiv = 7929856>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 119078912, umax = 119078912, udiv = 119078912>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x192xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf32>> -> tensor<64x192xf32>
          %12 = tensor.empty() : tensor<8192x192xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<8192x192xf32>) -> tensor<8192x192xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<8192x64xf32>, tensor<64x192xf32>) outs(%13 : tensor<8192x192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %15 = arith.mulf %in, %in_0 : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<8192x192xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [8192, 192], strides = [1, 1] : tensor<8192x192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_7 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_7_transpose_128x64x3x4x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_7_transpose_128x64x3x4x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 7929856, umax = 7929856, udiv = 7929856>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 119078912, umax = 119078912, udiv = 119078912>], 
              %3[<umin = 14221312, umax = 14221312, udiv = 14221312>, <umin = 70844416, umax = 70844416, udiv = 70844416>, <umin = 125370368, umax = 125370368, udiv = 125370368>]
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
  hal.executable private @main_dispatch_8 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_8_transpose_128x4x64x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_8_transpose_128x4x64x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 14221312, umax = 14221312, udiv = 14221312>, <umin = 70844416, umax = 70844416, udiv = 70844416>, <umin = 125370368, umax = 125370368, udiv = 125370368>], 
              %3[<umin = 7929856, umax = 7929856, udiv = 7929856>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 119078912, umax = 119078912, udiv = 119078912>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x16x64xf32>>
          %7 = tensor.empty() : tensor<128x4x16x64xf32>
          %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [1, 0, 0, 0, 0], sizes = [1, 128, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>> -> tensor<128x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d3, d2)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<128x4x64x16xf32>) outs(%7 : tensor<128x4x16x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<128x4x16x64xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [128, 4, 16, 64], strides = [1, 1, 1, 1] : tensor<128x4x16x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x16x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_9 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_9_batch_matmul_512x64x64x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_9_batch_matmul_512x64x64x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 4.000000e+00 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 14221312, umax = 14221312, udiv = 14221312>, <umin = 70844416, umax = 70844416, udiv = 70844416>, <umin = 125370368, umax = 125370368, udiv = 125370368>], 
              %4[<umin = 7929856, umax = 7929856, udiv = 7929856>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 119078912, umax = 119078912, udiv = 119078912>], 
              %5[<umin = 20512768, umax = 20512768, udiv = 20512768>, <umin = 77135872, umax = 77135872, udiv = 77135872>, <umin = 131661824, umax = 131661824, udiv = 131661824>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x16x64xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [512, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf32>> -> tensor<512x64x16xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [512, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x16x64xf32>> -> tensor<512x16x64xf32>
          %12 = tensor.empty() : tensor<512x64x64xf32>
          %13 = linalg.fill ins(%cst_0 : f32) outs(%12 : tensor<512x64x64xf32>) -> tensor<512x64x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<512x64x16xf32>, tensor<512x16x64xf32>) outs(%13 : tensor<512x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 8, 32], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %16 = arith.mulf %in, %in_1 : f32
            %17 = arith.addf %out, %16 : f32
            linalg.yield %17 : f32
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
  hal.executable private @main_dispatch_10 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_10_reduction_32768x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_10_reduction_32768x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0xFF800000 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 20512768, umax = 20512768, udiv = 20512768>, <umin = 77135872, umax = 77135872, udiv = 77135872>, <umin = 131661824, umax = 131661824, udiv = 131661824>], 
              %3[<umin = 28901376, umax = 28901376, udiv = 28901376>, <umin = 85524480, umax = 85524480, udiv = 85524480>, <umin = 140050432, umax = 140050432, udiv = 140050432>]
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
  hal.executable private @main_dispatch_11 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_11_reduction_32768x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_11_reduction_32768x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 28901376, umax = 28901376, udiv = 28901376>, <umin = 85524480, umax = 85524480, udiv = 85524480>, <umin = 140050432, umax = 140050432, udiv = 140050432>], 
              %3[<umin = 7929856, umax = 7929856, udiv = 7929856>, <umin = 12386304, umax = 12386304, udiv = 12386304>, <umin = 12648448, umax = 12648448, udiv = 12648448>]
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
  hal.executable private @main_dispatch_12 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_12_softmax_128x4x64x64xf32_dispatch_tensor_store ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_12_softmax_128x4x64x64xf32_dispatch_tensor_store() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %cst_0 = arith.constant 0xFFC00000 : f32
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 20512768, umax = 20512768, udiv = 20512768>, <umin = 77135872, umax = 77135872, udiv = 77135872>, <umin = 131661824, umax = 131661824, udiv = 131661824>], 
              %3[<umin = 37289984, umax = 37289984, udiv = 37289984>, <umin = 93913088, umax = 93913088, udiv = 93913088>, <umin = 148439040, umax = 148439040, udiv = 148439040>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4x64x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x64x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [128, 4, 64, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4x64x64xf32>> -> tensor<128x4x64x64xf32>
          %8 = tensor.empty() : tensor<128x4x64x64xf32>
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
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7, %11, %13 : tensor<128x4x64x64xf32>, tensor<128x4x64xf32>, tensor<128x4x64xf32>) outs(%8 : tensor<128x4x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 1], [0, 0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %out: f32):
            %15 = arith.subf %in, %in_1 : f32
            %16 = math.exp %15 : f32
            %17 = arith.divf %16, %in_2 : f32
            linalg.yield %17 : f32
          } -> tensor<128x4x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %6, offsets = [0, 0, 0, 0], sizes = [128, 4, 64, 64], strides = [1, 1, 1, 1] : tensor<128x4x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_13 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_13_batch_matmul_512x64x16x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_13_batch_matmul_512x64x16x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 37289984, umax = 37289984, udiv = 37289984>, <umin = 93913088, umax = 93913088, udiv = 93913088>, <umin = 148439040, umax = 148439040, udiv = 148439040>, <umin = 178223616, umax = 178223616, udiv = 178223616>, <umin = 169835008, umax = 169835008, udiv = 169835008>, <umin = 150960640, umax = 150960640, udiv = 150960640>, <umin = 142572032, umax = 142572032, udiv = 142572032>, <umin = 153482240, umax = 153482240, udiv = 153482240>, <umin = 145093632, umax = 145093632, udiv = 145093632>], 
              %4[<umin = 18415616, umax = 18415616, udiv = 18415616>, <umin = 75038720, umax = 75038720, udiv = 75038720>, <umin = 129564672, umax = 129564672, udiv = 129564672>, <umin = 125370368, umax = 125370368, udiv = 125370368>, <umin = 127467520, umax = 127467520, udiv = 127467520>, <umin = 70844416, umax = 70844416, udiv = 70844416>, <umin = 72941568, umax = 72941568, udiv = 72941568>, <umin = 14221312, umax = 14221312, udiv = 14221312>, <umin = 16318464, umax = 16318464, udiv = 16318464>], 
              %5[<umin = 8060928, umax = 8060928, udiv = 8060928>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 121176064, umax = 121176064, udiv = 121176064>, <umin = 163119104, umax = 163119104, udiv = 163119104>, <umin = 66650112, umax = 66650112, udiv = 66650112>, <umin = 134183424, umax = 134183424, udiv = 134183424>, <umin = 163968000, umax = 163968000, udiv = 163968000>, <umin = 136705024, umax = 136705024, udiv = 136705024>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x16xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf32>> -> tensor<512x64x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [512, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf32>> -> tensor<512x64x16xf32>
          %12 = tensor.empty() : tensor<512x64x16xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<512x64x16xf32>) -> tensor<512x64x16xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<512x64x64xf32>, tensor<512x64x16xf32>) outs(%13 : tensor<512x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 16, 16], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %15 = arith.mulf %in, %in_0 : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<512x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0, 0], sizes = [512, 64, 16], strides = [1, 1, 1] : tensor<512x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_14 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_14_transpose_128x4x64x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_14_transpose_128x4x64x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 8060928, umax = 8060928, udiv = 8060928>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 119078912, umax = 119078912, udiv = 119078912>], 
              %3[<umin = 10158080, umax = 10158080, udiv = 10158080>, <umin = 66650112, umax = 66650112, udiv = 66650112>, <umin = 121176064, umax = 121176064, udiv = 121176064>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x4x16xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [128, 4, 64, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4x64x16xf32>> -> tensor<128x4x64x16xf32>
          %8 = tensor.empty() : tensor<128x64x4x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<128x4x64x16xf32>) outs(%8 : tensor<128x64x4x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<128x64x4x16xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [128, 64, 4, 16], strides = [1, 1, 1, 1] : tensor<128x64x4x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x4x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_15 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_15_matmul_8192x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_15_matmul_8192x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
          %4 = arith.index_castui %0 : i32 to index
          %5 = arith.index_castui %1 : i32 to index
          %6 = arith.index_castui %2 : i32 to index
          %7 = arith.index_castui %3 : i32 to index
          %8:4 = util.assume.int 
              %4[<umin = 10158080, umax = 10158080, udiv = 10158080>, <umin = 66650112, umax = 66650112, udiv = 66650112>, <umin = 121176064, umax = 121176064, udiv = 121176064>], 
              %5[<umin = 3670016, umax = 3670016, udiv = 3670016>, <umin = 26804224, umax = 26804224, udiv = 26804224>, <umin = 114884608, umax = 114884608, udiv = 114884608>], 
              %6[<umin = 77824, umax = 77824, udiv = 77824>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 339968, umax = 339968, udiv = 339968>], 
              %7[<umin = 8060928, umax = 8060928, udiv = 8060928>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 119078912, umax = 119078912, udiv = 119078912>]
            : index, index, index, index
          %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
          %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
          %15 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %16 = tensor.empty() : tensor<8192x64xf32>
          %17 = linalg.fill ins(%cst : f32) outs(%16 : tensor<8192x64xf32>) -> tensor<8192x64xf32>
          %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%13, %14 : tensor<8192x64xf32>, tensor<64x64xf32>) outs(%17 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %20 = arith.mulf %in, %in_0 : f32
            %21 = arith.addf %out, %20 : f32
            linalg.yield %21 : f32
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
  hal.executable private @main_dispatch_19 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_19_matmul_8192x128x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_19_matmul_8192x128x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 20512768, umax = 20512768, udiv = 20512768>, <umin = 68747264, umax = 68747264, udiv = 68747264>, <umin = 123273216, umax = 123273216, udiv = 123273216>], 
              %4[<umin = 94208, umax = 94208, udiv = 94208>, <umin = 225280, umax = 225280, udiv = 225280>, <umin = 356352, umax = 356352, udiv = 356352>], 
              %5[<umin = 22609920, umax = 22609920, udiv = 22609920>, <umin = 77135872, umax = 77135872, udiv = 77135872>, <umin = 131661824, umax = 131661824, udiv = 131661824>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x128xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf32>> -> tensor<64x128xf32>
          %12 = tensor.empty() : tensor<8192x128xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<8192x128xf32>) -> tensor<8192x128xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<8192x64xf32>, tensor<64x128xf32>) outs(%13 : tensor<8192x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %15 = arith.mulf %in, %in_0 : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<8192x128xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : tensor<8192x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x128xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_20 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_20_elementwise_1048576_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_20_elementwise_1048576_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [16, 1, 1]>} {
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
              %5[<umin = 22609920, umax = 22609920, udiv = 22609920>, <umin = 77135872, umax = 77135872, udiv = 77135872>, <umin = 131661824, umax = 131661824, udiv = 131661824>], 
              %6[<umin = 45678592, umax = 45678592, udiv = 45678592>, <umin = 81330176, umax = 81330176, udiv = 81330176>, <umin = 135856128, umax = 135856128, udiv = 135856128>], 
              %7[<umin = 49872896, umax = 49872896, udiv = 49872896>, <umin = 102301696, umax = 102301696, udiv = 102301696>, <umin = 156827648, umax = 156827648, udiv = 156827648>], 
              %8[<umin = 54067200, umax = 54067200, udiv = 54067200>, <umin = 106496000, umax = 106496000, udiv = 106496000>, <umin = 161021952, umax = 161021952, udiv = 161021952>], 
              %9[<umin = 58261504, umax = 58261504, udiv = 58261504>, <umin = 110690304, umax = 110690304, udiv = 110690304>, <umin = 165216256, umax = 165216256, udiv = 165216256>]
            : index, index, index, index, index
          %11 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%10#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1048576xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%10#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf32>>
          %13 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%10#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%10#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(4) alignment(64) offset(%10#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf32>>
          %16 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0], sizes = [1048576], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1048576xf32>> -> tensor<1048576xf32>
          %17 = tensor.empty() : tensor<1048576xf32>
          %18:4 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%16 : tensor<1048576xf32>) outs(%17, %17, %17, %17 : tensor<1048576xf32>, tensor<1048576xf32>, tensor<1048576xf32>, tensor<1048576xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16], [1]]>} {
          ^bb0(%in: f32, %out: f32, %out_3: f32, %out_4: f32, %out_5: f32):
            %19 = arith.mulf %in, %in : f32
            %20 = arith.mulf %19, %in : f32
            %21 = arith.mulf %20, %cst_2 : f32
            %22 = arith.addf %in, %21 : f32
            %23 = arith.mulf %22, %cst_1 : f32
            %24 = math.tanh %23 : f32
            %25 = arith.addf %24, %cst_0 : f32
            %26 = arith.mulf %25, %cst : f32
            %27 = arith.mulf %in, %26 : f32
            linalg.yield %19, %24, %26, %27 : f32, f32, f32, f32
          } -> (tensor<1048576xf32>, tensor<1048576xf32>, tensor<1048576xf32>, tensor<1048576xf32>)
          iree_tensor_ext.dispatch.tensor.store %18#0, %12, offsets = [0], sizes = [1048576], strides = [1] : tensor<1048576xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf32>>
          iree_tensor_ext.dispatch.tensor.store %18#1, %13, offsets = [0], sizes = [1048576], strides = [1] : tensor<1048576xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf32>>
          iree_tensor_ext.dispatch.tensor.store %18#2, %14, offsets = [0], sizes = [1048576], strides = [1] : tensor<1048576xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf32>>
          iree_tensor_ext.dispatch.tensor.store %18#3, %15, offsets = [0], sizes = [1048576], strides = [1] : tensor<1048576xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1048576xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_21 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_21_matmul_8192x64x128_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_21_matmul_8192x64x128_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = hal.interface.constant.load layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
          %4 = arith.index_castui %0 : i32 to index
          %5 = arith.index_castui %1 : i32 to index
          %6 = arith.index_castui %2 : i32 to index
          %7 = arith.index_castui %3 : i32 to index
          %8:4 = util.assume.int 
              %4[<umin = 58261504, umax = 58261504, udiv = 58261504>, <umin = 110690304, umax = 110690304, udiv = 110690304>, <umin = 165216256, umax = 165216256, udiv = 165216256>], 
              %5[<umin = 8060928, umax = 8060928, udiv = 8060928>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 119078912, umax = 119078912, udiv = 119078912>], 
              %6[<umin = 126976, umax = 126976, udiv = 126976>, <umin = 258048, umax = 258048, udiv = 258048>, <umin = 389120, umax = 389120, udiv = 389120>], 
              %7[<umin = 26804224, umax = 26804224, udiv = 26804224>, <umin = 114884608, umax = 114884608, udiv = 114884608>, <umin = 169410560, umax = 169410560, udiv = 169410560>]
            : index, index, index, index
          %9 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>>
          %10 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%8#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>>
          %11 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%8#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %12 = hal.interface.binding.subspan layout(<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%8#3) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %13 = iree_tensor_ext.dispatch.tensor.load %9, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>> -> tensor<8192x128xf32>
          %14 = iree_tensor_ext.dispatch.tensor.load %10, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>> -> tensor<128x64xf32>
          %15 = iree_tensor_ext.dispatch.tensor.load %11, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %16 = tensor.empty() : tensor<8192x64xf32>
          %17 = linalg.fill ins(%cst : f32) outs(%16 : tensor<8192x64xf32>) -> tensor<8192x64xf32>
          %18 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%13, %14 : tensor<8192x128xf32>, tensor<128x64xf32>) outs(%17 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %20 = arith.mulf %in, %in_0 : f32
            %21 = arith.addf %out, %20 : f32
            linalg.yield %21 : f32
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
  hal.executable private @main_dispatch_62 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_62_matvec_like_128x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_62_matvec_like_128x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %cst_0 = arith.constant 6.400000e+01 : f32
          %c119078912 = arith.constant 119078912 : index
          %c12877824 = arith.constant 12877824 : index
          %c12910592 = arith.constant 12910592 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c119078912) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12877824) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12910592) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>> -> tensor<128x64x64xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>> -> tensor<128x64xf32>
          %5 = tensor.empty() : tensor<128x64xf32>
          %6 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst : f32) outs(%5 : tensor<128x64xf32>) -> tensor<128x64xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<128x64x64xf32>, tensor<128x64xf32>) outs(%6 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %9 = arith.mulf %in, %in_1 : f32
            %10 = arith.addf %out, %9 : f32
            linalg.yield %10 : f32
          } -> tensor<128x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7 : tensor<128x64xf32>) outs(%5 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %out: f32):
            %9 = arith.divf %in, %cst_0 : f32
            linalg.yield %9 : f32
          } -> tensor<128x64xf32>
          iree_tensor_ext.dispatch.tensor.store %8, %2, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : tensor<128x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_63 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_63_matmul_128x10x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_63_matmul_128x10x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c12910592 = arith.constant 12910592 : index
          %c421888 = arith.constant 421888 : index
          %c12943360 = arith.constant 12943360 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12910592) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c421888) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c12943360) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>> -> tensor<128x64xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
          %5 = tensor.empty() : tensor<128x10xf32>
          %6 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst : f32) outs(%5 : tensor<128x10xf32>) -> tensor<128x10xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<128x64xf32>, tensor<64x10xf32>) outs(%6 : tensor<128x10xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %8 = arith.mulf %in, %in_0 : f32
            %9 = arith.addf %out, %8 : f32
            linalg.yield %9 : f32
          } -> tensor<128x10xf32>
          iree_tensor_ext.dispatch.tensor.store %7, %2, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : tensor<128x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_64 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_64_reduction_128x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_64_reduction_128x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0xFF800000 : f32
          %c12943360 = arith.constant 12943360 : index
          %c12948480 = arith.constant 12948480 : index
          %c12953600 = arith.constant 12953600 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12943360) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12948480) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c12953600) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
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
  hal.executable private @main_dispatch_65 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_65_reduction_128x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_65_reduction_128x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c12953600 = arith.constant 12953600 : index
          %c12943360 = arith.constant 12943360 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12953600) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12943360) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128xf32>>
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
  hal.executable private @main_dispatch_66 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_66_elementwise_128x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_66_elementwise_128x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [2, 8, 1]>} {
          %c12948480 = arith.constant 12948480 : index
          %c12943360 = arith.constant 12943360 : index
          %c12958720 = arith.constant 12958720 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12948480) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12943360) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12958720) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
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
  hal.executable private @main_dispatch_67 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_67_elementwise_broadcast_128x10_i32xf32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_67_elementwise_broadcast_128x10_i32xf32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [2, 8, 1]>} {
          %c0 = arith.constant 0 : index
          %c12963840 = arith.constant 12963840 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xi32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12963840) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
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
  hal.executable private @main_dispatch_68 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_68_matvec_like_128x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_68_matvec_like_128x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c12958720 = arith.constant 12958720 : index
          %c12963840 = arith.constant 12963840 : index
          %c12943872 = arith.constant 12943872 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12958720) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12963840) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12943872) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128xf32>>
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
  hal.executable private @main_dispatch_69 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_69_reduction_128_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_69_reduction_128_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [32, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c12943872 = arith.constant 12943872 : index
          %c12958720 = arith.constant 12958720 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12943872) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12958720) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>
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
  hal.executable private @main_dispatch_70 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_70_elementwise ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %c1 = arith.constant 1 : index
        hal.return %c1, %c1, %c1 : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_70_elementwise() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseLowering workgroup_size = [1, 1, 1]>} {
          %cst = arith.constant 1.280000e+02 : f32
          %c12958720 = arith.constant 12958720 : index
          %c0 = arith.constant 0 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12958720) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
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
  hal.executable private @main_dispatch_71 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_71_elementwise_1280_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_71_elementwise_1280_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c0 = arith.constant 0 : index
          %c12963840 = arith.constant 12963840 : index
          %c12943872 = arith.constant 12943872 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags(ReadOnly) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12963840) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1280xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, ReadOnly>, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c12943872) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1280xf32>>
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
  hal.executable private @main_dispatch_72 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_72_reduction_128x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_72_reduction_128x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c12943872 = arith.constant 12943872 : index
          %c12943360 = arith.constant 12943360 : index
          %c12953600 = arith.constant 12953600 : index
          %c12958720 = arith.constant 12958720 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12943872) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12943360) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12953600) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c12958720) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x10xf32>>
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
  hal.executable private @main_dispatch_73 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_73_matmul_10x64x128_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_73_matmul_10x64x128_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c12958720 = arith.constant 12958720 : index
          %c12910592 = arith.constant 12910592 : index
          %c13385728 = arith.constant 13385728 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12958720) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12910592) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c13385728) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>> -> tensor<128x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>> -> tensor<128x64xf32>
          %5 = tensor.empty() : tensor<64x10xf32>
          %6 = tensor.empty() : tensor<10x64xf32>
          %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<10x64xf32>) -> tensor<10x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<128x10xf32>, tensor<128x64xf32>) outs(%7 : tensor<10x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[10, 32], [5, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %10 = arith.mulf %in, %in_0 : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<10x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<10x64xf32>) outs(%5 : tensor<64x10xf32>) {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<64x10xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : tensor<64x10xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_74 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_74_matmul_128x64x10_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_74_matmul_128x64x10_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %cst_0 = arith.constant 6.400000e+01 : f32
          %c12958720 = arith.constant 12958720 : index
          %c421888 = arith.constant 421888 : index
          %c13388288 = arith.constant 13388288 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12958720) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c421888) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c13388288) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [128, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x10xf32>> -> tensor<128x10xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [64, 10], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>> -> tensor<64x10xf32>
          %5 = tensor.empty() : tensor<128x64xf32>
          %6 = linalg.fill ins(%cst : f32) outs(%5 : tensor<128x64xf32>) -> tensor<128x64xf32>
          %7 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<128x10xf32>, tensor<64x10xf32>) outs(%6 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 2]]>} {
          ^bb0(%in: f32, %in_1: f32, %out: f32):
            %9 = arith.mulf %in, %in_1 : f32
            %10 = arith.addf %out, %9 : f32
            linalg.yield %10 : f32
          } -> tensor<128x64xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%7 : tensor<128x64xf32>) outs(%5 : tensor<128x64xf32>) {
          ^bb0(%in: f32, %out: f32):
            %9 = arith.divf %in, %cst_0 : f32
            linalg.yield %9 : f32
          } -> tensor<128x64xf32>
          iree_tensor_ext.dispatch.tensor.store %8, %2, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : tensor<128x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_75 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_75_matvec_like_128x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_75_matvec_like_128x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant -5.000000e-01 : f32
          %cst_0 = arith.constant 2.000000e+00 : f32
          %cst_1 = arith.constant 6.400000e+01 : f32
          %cst_2 = arith.constant 0.000000e+00 : f32
          %c119078912 = arith.constant 119078912 : index
          %c13388288 = arith.constant 13388288 : index
          %c12877824 = arith.constant 12877824 : index
          %c12845056 = arith.constant 12845056 : index
          %c169410560 = arith.constant 169410560 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c119078912) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c13388288) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12877824) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c12845056) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>>
          %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c169410560) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf32>>
          %5 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>> -> tensor<128x64x64xf32>
          %6 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>> -> tensor<128x64xf32>
          %7 = iree_tensor_ext.dispatch.tensor.load %2, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>> -> tensor<128x64xf32>
          %8 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>> -> tensor<128x64xf32>
          %9 = tensor.empty() : tensor<128x64x64xf32>
          %10 = tensor.empty() : tensor<128x64xf32>
          %11 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} ins(%cst_2 : f32) outs(%10 : tensor<128x64xf32>) -> tensor<128x64xf32>
          %12 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%5, %6 : tensor<128x64x64xf32>, tensor<128x64xf32>) outs(%11 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_3: f32, %out: f32):
            %14 = arith.mulf %in, %in_3 : f32
            %15 = arith.addf %out, %14 : f32
            linalg.yield %15 : f32
          } -> tensor<128x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%6, %7, %12, %8, %5 : tensor<128x64xf32>, tensor<128x64xf32>, tensor<128x64xf32>, tensor<128x64xf32>, tensor<128x64x64xf32>) outs(%9 : tensor<128x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1], [0, 0, 64]]>} {
          ^bb0(%in: f32, %in_3: f32, %in_4: f32, %in_5: f32, %in_6: f32, %out: f32):
            %14 = arith.divf %in_3, %in_5 : f32
            %15 = arith.mulf %14, %cst : f32
            %16 = arith.mulf %in_4, %15 : f32
            %17 = arith.mulf %in_6, %cst_0 : f32
            %18 = arith.divf %16, %cst_1 : f32
            %19 = arith.addf %18, %cst_2 : f32
            %20 = arith.mulf %19, %17 : f32
            %21 = arith.mulf %in, %in_3 : f32
            %22 = arith.addf %21, %20 : f32
            linalg.yield %22 : f32
          } -> tensor<128x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %13, %4, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : tensor<128x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_76 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_76_reduction_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_76_reduction_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %c169410560 = arith.constant 169410560 : index
          %c119078912 = arith.constant 119078912 : index
          %c171507712 = arith.constant 171507712 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c169410560) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c119078912) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c171507712) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x8192xf32>>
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
  hal.executable private @main_dispatch_77 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_77_matmul_64x128x8192_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_77_matmul_64x128x8192_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 171507712, umax = 171507712, udiv = 171507712>, <umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 134183424, umax = 134183424, udiv = 134183424>], 
              %4[<umin = 165216256, umax = 165216256, udiv = 165216256>, <umin = 110690304, umax = 110690304, udiv = 110690304>, <umin = 58261504, umax = 58261504, udiv = 58261504>], 
              %5[<umin = 13777408, umax = 13777408, udiv = 13777408>, <umin = 132344320, umax = 132344320, udiv = 132344320>, <umin = 136407552, umax = 136407552, udiv = 136407552>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x8192xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [64, 8192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x8192xf32>> -> tensor<64x8192xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>> -> tensor<8192x128xf32>
          %12 = tensor.empty() : tensor<128x64xf32>
          %13 = tensor.empty() : tensor<64x128xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<64x128xf32>) -> tensor<64x128xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x8192xf32>, tensor<8192x128xf32>) outs(%14 : tensor<64x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %17 = arith.mulf %in, %in_0 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<64x128xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<64x128xf32>) outs(%12 : tensor<128x64xf32>) {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<128x64xf32>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : tensor<128x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_78 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_78_matmul_8192x128x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_78_matmul_8192x128x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 4.471500e-02 : f32
          %cst_0 = arith.constant 3.000000e+00 : f32
          %cst_1 = arith.constant 0.797884583 : f32
          %cst_2 = arith.constant 5.000000e-01 : f32
          %cst_3 = arith.constant 1.000000e+00 : f32
          %cst_4 = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
          %4 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
          %5 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
          %6 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(6) : i32
          %7 = hal.interface.constant.load layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(7) : i32
          %8 = arith.index_castui %0 : i32 to index
          %9 = arith.index_castui %1 : i32 to index
          %10 = arith.index_castui %2 : i32 to index
          %11 = arith.index_castui %3 : i32 to index
          %12 = arith.index_castui %4 : i32 to index
          %13 = arith.index_castui %5 : i32 to index
          %14 = arith.index_castui %6 : i32 to index
          %15 = arith.index_castui %7 : i32 to index
          %16:8 = util.assume.int 
              %8[<umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 8060928, umax = 8060928, udiv = 8060928>], 
              %9[<umin = 161021952, umax = 161021952, udiv = 161021952>, <umin = 106496000, umax = 106496000, udiv = 106496000>, <umin = 54067200, umax = 54067200, udiv = 54067200>], 
              %10[<umin = 131661824, umax = 131661824, udiv = 131661824>, <umin = 77135872, umax = 77135872, udiv = 77135872>, <umin = 22609920, umax = 22609920, udiv = 22609920>], 
              %11[<umin = 156827648, umax = 156827648, udiv = 156827648>, <umin = 102301696, umax = 102301696, udiv = 102301696>, <umin = 49872896, umax = 49872896, udiv = 49872896>], 
              %12[<umin = 135856128, umax = 135856128, udiv = 135856128>, <umin = 81330176, umax = 81330176, udiv = 81330176>, <umin = 45678592, umax = 45678592, udiv = 45678592>], 
              %13[<umin = 389120, umax = 389120, udiv = 389120>, <umin = 258048, umax = 258048, udiv = 258048>, <umin = 126976, umax = 126976, udiv = 126976>], 
              %14[<umin = 173604864, umax = 173604864, udiv = 173604864>, <umin = 114884608, umax = 114884608, udiv = 114884608>, <umin = 136705024, umax = 136705024, udiv = 136705024>], 
              %15[<umin = 177799168, umax = 177799168, udiv = 177799168>, <umin = 121176064, umax = 121176064, udiv = 121176064>, <umin = 140899328, umax = 140899328, udiv = 140899328>]
            : index, index, index, index, index, index, index, index
          %17 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %18 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%16#5) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>>
          %19 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>>
          %20 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>>
          %21 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>>
          %22 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%16#4) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>>
          %23 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%16#6) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x128xf32>>
          %24 = hal.interface.binding.subspan layout(<constants = 8, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(3) alignment(64) offset(%16#7) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x8192xf32>>
          %25 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %26 = iree_tensor_ext.dispatch.tensor.load %18, offsets = [0, 0], sizes = [128, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64xf32>> -> tensor<128x64xf32>
          %27 = iree_tensor_ext.dispatch.tensor.load %19, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>> -> tensor<8192x128xf32>
          %28 = iree_tensor_ext.dispatch.tensor.load %20, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>> -> tensor<8192x128xf32>
          %29 = iree_tensor_ext.dispatch.tensor.load %21, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>> -> tensor<8192x128xf32>
          %30 = iree_tensor_ext.dispatch.tensor.load %22, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>> -> tensor<8192x128xf32>
          %31 = tensor.empty() : tensor<128x8192xf32>
          %32 = tensor.empty() : tensor<8192x128xf32>
          %33 = linalg.fill ins(%cst_4 : f32) outs(%32 : tensor<8192x128xf32>) -> tensor<8192x128xf32>
          %34 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%25, %26 : tensor<8192x64xf32>, tensor<128x64xf32>) outs(%33 : tensor<8192x128xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_5: f32, %out: f32):
            %36 = arith.mulf %in, %in_5 : f32
            %37 = arith.addf %out, %36 : f32
            linalg.yield %37 : f32
          } -> tensor<8192x128xf32>
          %35:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%34, %27, %28, %29, %30 : tensor<8192x128xf32>, tensor<8192x128xf32>, tensor<8192x128xf32>, tensor<8192x128xf32>, tensor<8192x128xf32>) outs(%32, %31 : tensor<8192x128xf32>, tensor<128x8192xf32>) {
          ^bb0(%in: f32, %in_5: f32, %in_6: f32, %in_7: f32, %in_8: f32, %out: f32, %out_9: f32):
            %36 = arith.subf %cst_3, %in_7 : f32
            %37 = arith.mulf %in_6, %in : f32
            %38 = arith.mulf %37, %cst_2 : f32
            %39 = arith.mulf %38, %36 : f32
            %40 = arith.mulf %39, %in_7 : f32
            %41 = arith.addf %39, %40 : f32
            %42 = arith.mulf %41, %cst_1 : f32
            %43 = arith.mulf %in_8, %cst_0 : f32
            %44 = arith.mulf %42, %cst : f32
            %45 = arith.mulf %in, %in_5 : f32
            %46 = arith.mulf %44, %43 : f32
            %47 = arith.addf %45, %42 : f32
            %48 = arith.addf %47, %46 : f32
            linalg.yield %48, %48 : f32, f32
          } -> (tensor<8192x128xf32>, tensor<128x8192xf32>)
          iree_tensor_ext.dispatch.tensor.store %35#0, %23, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : tensor<8192x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x128xf32>>
          iree_tensor_ext.dispatch.tensor.store %35#1, %24, offsets = [0, 0], sizes = [128, 8192], strides = [1, 1] : tensor<128x8192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x8192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_79 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_79_matmul_128x64x8192_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_79_matmul_128x64x8192_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 177799168, umax = 177799168, udiv = 177799168>, <umin = 121176064, umax = 121176064, udiv = 121176064>, <umin = 140899328, umax = 140899328, udiv = 140899328>], 
              %4[<umin = 123273216, umax = 123273216, udiv = 123273216>, <umin = 68747264, umax = 68747264, udiv = 68747264>, <umin = 20512768, umax = 20512768, udiv = 20512768>], 
              %5[<umin = 169766912, umax = 169766912, udiv = 169766912>, <umin = 132736000, umax = 132736000, udiv = 132736000>, <umin = 26898432, umax = 26898432, udiv = 26898432>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x8192xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [128, 8192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x8192xf32>> -> tensor<128x8192xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %12 = tensor.empty() : tensor<64x128xf32>
          %13 = tensor.empty() : tensor<128x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<128x64xf32>) -> tensor<128x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<128x8192xf32>, tensor<8192x64xf32>) outs(%14 : tensor<128x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %17 = arith.mulf %in, %in_0 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<128x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<128x64xf32>) outs(%12 : tensor<64x128xf32>) {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<64x128xf32>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : tensor<64x128xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x128xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_80 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_80_matmul_8192x64x128_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_80_matmul_8192x64x128_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 173604864, umax = 173604864, udiv = 173604864>, <umin = 114884608, umax = 114884608, udiv = 114884608>, <umin = 136705024, umax = 136705024, udiv = 136705024>], 
              %4[<umin = 356352, umax = 356352, udiv = 356352>, <umin = 225280, umax = 225280, udiv = 225280>, <umin = 94208, umax = 94208, udiv = 94208>], 
              %5[<umin = 169835008, umax = 169835008, udiv = 169835008>, <umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 134183424, umax = 134183424, udiv = 134183424>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x128xf32>> -> tensor<8192x128xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 128], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x128xf32>> -> tensor<64x128xf32>
          %12 = tensor.empty() : tensor<8192x64xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<8192x64xf32>) -> tensor<8192x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<8192x128xf32>, tensor<64x128xf32>) outs(%13 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %15 = arith.mulf %in, %in_0 : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<8192x64xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_81 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_81_matvec_like_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_81_matvec_like_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 114884608, umax = 114884608, udiv = 114884608>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 26804224, umax = 26804224, udiv = 26804224>, <umin = 8060928, umax = 8060928, udiv = 8060928>, <umin = 3670016, umax = 3670016, udiv = 3670016>, <umin = 1572864, umax = 1572864, udiv = 1572864>], 
              %4[<umin = 169835008, umax = 169835008, udiv = 169835008>, <umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 134183424, umax = 134183424, udiv = 134183424>, <umin = 134183424, umax = 134183424, udiv = 134183424>], 
              %5[<umin = 12845056, umax = 12845056, udiv = 12845056>, <umin = 12648448, umax = 12648448, udiv = 12648448>, <umin = 12582912, umax = 12582912, udiv = 12582912>, <umin = 12386304, umax = 12386304, udiv = 12386304>, <umin = 12320768, umax = 12320768, udiv = 12320768>, <umin = 133359616, umax = 133359616, udiv = 133359616>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %12 = tensor.empty() : tensor<8192xf32>
          %13 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%12 : tensor<8192xf32>) -> tensor<8192xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%10, %11 : tensor<8192x64xf32>, tensor<8192x64xf32>) outs(%13 : tensor<8192xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %15 = arith.mulf %in, %in_0 : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<8192xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0], sizes = [8192], strides = [1] : tensor<8192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_82 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_82_elementwise_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_82_elementwise_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %cst_0 = arith.constant 6.400000e+01 : f32
          %cst_1 = arith.constant 2.000000e+00 : f32
          %cst_2 = arith.constant -5.000000e-01 : f32
          %0 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(3) : i32
          %4 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(4) : i32
          %5 = hal.interface.constant.load layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(5) : i32
          %6 = arith.index_castui %0 : i32 to index
          %7 = arith.index_castui %1 : i32 to index
          %8 = arith.index_castui %2 : i32 to index
          %9 = arith.index_castui %3 : i32 to index
          %10 = arith.index_castui %4 : i32 to index
          %11 = arith.index_castui %5 : i32 to index
          %12:6 = util.assume.int 
              %6[<umin = 169835008, umax = 169835008, udiv = 169835008>, <umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 134183424, umax = 134183424, udiv = 134183424>, <umin = 134183424, umax = 134183424, udiv = 134183424>], 
              %7[<umin = 12812288, umax = 12812288, udiv = 12812288>, <umin = 12615680, umax = 12615680, udiv = 12615680>, <umin = 12550144, umax = 12550144, udiv = 12550144>, <umin = 12353536, umax = 12353536, udiv = 12353536>, <umin = 12288000, umax = 12288000, udiv = 12288000>, <umin = 5799936, umax = 5799936, udiv = 5799936>], 
              %8[<umin = 12845056, umax = 12845056, udiv = 12845056>, <umin = 12648448, umax = 12648448, udiv = 12648448>, <umin = 12582912, umax = 12582912, udiv = 12582912>, <umin = 12386304, umax = 12386304, udiv = 12386304>, <umin = 12320768, umax = 12320768, udiv = 12320768>, <umin = 133359616, umax = 133359616, udiv = 133359616>], 
              %9[<umin = 12779520, umax = 12779520, udiv = 12779520>, <umin = 12582912, umax = 12582912, udiv = 12582912>, <umin = 12517376, umax = 12517376, udiv = 12517376>, <umin = 12320768, umax = 12320768, udiv = 12320768>, <umin = 12255232, umax = 12255232, udiv = 12255232>, <umin = 5767168, umax = 5767168, udiv = 5767168>], 
              %10[<umin = 114884608, umax = 114884608, udiv = 114884608>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 26804224, umax = 26804224, udiv = 26804224>, <umin = 8060928, umax = 8060928, udiv = 8060928>, <umin = 3670016, umax = 3670016, udiv = 3670016>, <umin = 1572864, umax = 1572864, udiv = 1572864>], 
              %11[<umin = 123273216, umax = 123273216, udiv = 123273216>, <umin = 116981760, umax = 116981760, udiv = 116981760>, <umin = 68747264, umax = 68747264, udiv = 68747264>, <umin = 62455808, umax = 62455808, udiv = 62455808>, <umin = 20512768, umax = 20512768, udiv = 20512768>, <umin = 5832704, umax = 5832704, udiv = 5832704>]
            : index, index, index, index, index, index
          %13 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>>
          %16 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>>
          %17 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#4) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %18 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%12#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %19 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %20 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0], sizes = [8192], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>> -> tensor<8192xf32>
          %21 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0], sizes = [8192], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>> -> tensor<8192xf32>
          %22 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [0], sizes = [8192], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192xf32>> -> tensor<8192xf32>
          %23 = iree_tensor_ext.dispatch.tensor.load %17, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %24 = tensor.empty() : tensor<8192x64xf32>
          %25 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%19, %20, %21, %22, %23 : tensor<8192x64xf32>, tensor<8192xf32>, tensor<8192xf32>, tensor<8192xf32>, tensor<8192x64xf32>) outs(%24 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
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
          iree_tensor_ext.dispatch.tensor.store %25, %18, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_83 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_83_reduction_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 4, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_83_reduction_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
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
              %4[<umin = 123273216, umax = 123273216, udiv = 123273216>, <umin = 116981760, umax = 116981760, udiv = 116981760>, <umin = 68747264, umax = 68747264, udiv = 68747264>, <umin = 62455808, umax = 62455808, udiv = 62455808>, <umin = 20512768, umax = 20512768, udiv = 20512768>], 
              %5[<umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 114884608, umax = 114884608, udiv = 114884608>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 26804224, umax = 26804224, udiv = 26804224>, <umin = 8060928, umax = 8060928, udiv = 8060928>], 
              %6[<umin = 114884608, umax = 114884608, udiv = 114884608>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 26804224, umax = 26804224, udiv = 26804224>, <umin = 8060928, umax = 8060928, udiv = 8060928>, <umin = 3670016, umax = 3670016, udiv = 3670016>], 
              %7[<umin = 131661824, umax = 131661824, udiv = 131661824>, <umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 77135872, umax = 77135872, udiv = 77135872>, <umin = 134183424, umax = 134183424, udiv = 134183424>, <umin = 134183424, umax = 134183424, udiv = 134183424>]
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
  hal.executable private @main_dispatch_84 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_84_matmul_64x64x8192_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_84_matmul_64x64x8192_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 131661824, umax = 131661824, udiv = 131661824>, <umin = 77135872, umax = 77135872, udiv = 77135872>, <umin = 134183424, umax = 134183424, udiv = 134183424>], 
              %4[<umin = 121176064, umax = 121176064, udiv = 121176064>, <umin = 66650112, umax = 66650112, udiv = 66650112>, <umin = 10158080, umax = 10158080, udiv = 10158080>], 
              %5[<umin = 134098944, umax = 134098944, udiv = 134098944>, <umin = 12726272, umax = 12726272, udiv = 12726272>, <umin = 27306496, umax = 27306496, udiv = 27306496>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x8192xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [64, 8192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x8192xf32>> -> tensor<64x8192xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %12 = tensor.empty() : tensor<64x64xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<64x64xf32>) -> tensor<64x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<64x8192xf32>, tensor<8192x64xf32>) outs(%13 : tensor<64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %16 = arith.mulf %in, %in_0 : f32
            %17 = arith.addf %out, %16 : f32
            linalg.yield %17 : f32
          } -> tensor<64x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%14 : tensor<64x64xf32>) outs(%12 : tensor<64x64xf32>) {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %15, %9, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : tensor<64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_85 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_85_matmul_8192x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_85_matmul_8192x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 114884608, umax = 114884608, udiv = 114884608>, <umin = 26804224, umax = 26804224, udiv = 26804224>, <umin = 3670016, umax = 3670016, udiv = 3670016>], 
              %4[<umin = 339968, umax = 339968, udiv = 339968>, <umin = 208896, umax = 208896, udiv = 208896>, <umin = 77824, umax = 77824, udiv = 77824>], 
              %5[<umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 8060928, umax = 8060928, udiv = 8060928>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x64xf32>> -> tensor<64x64xf32>
          %12 = tensor.empty() : tensor<8192x64xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<8192x64xf32>) -> tensor<8192x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<8192x64xf32>, tensor<64x64xf32>) outs(%13 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %15 = arith.mulf %in, %in_0 : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<8192x64xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_86 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_86_transpose_128x64x4x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_86_transpose_128x64x4x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 8060928, umax = 8060928, udiv = 8060928>], 
              %3[<umin = 131661824, umax = 131661824, udiv = 131661824>, <umin = 66650112, umax = 66650112, udiv = 66650112>, <umin = 134183424, umax = 134183424, udiv = 134183424>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x4x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x64x16xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0, 0], sizes = [128, 64, 4, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x4x16xf32>> -> tensor<128x64x4x16xf32>
          %8 = tensor.empty() : tensor<128x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<128x64x4x16xf32>) outs(%8 : tensor<128x4x64x16xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<128x4x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [128, 4, 64, 16], strides = [1, 1, 1, 1] : tensor<128x4x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_87 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_87_transpose_128x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_87_transpose_128x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 8060928, umax = 8060928, udiv = 8060928>], 
              %3[<umin = 121176064, umax = 121176064, udiv = 121176064>, <umin = 68747264, umax = 68747264, udiv = 68747264>, <umin = 10158080, umax = 10158080, udiv = 10158080>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf32>>
          %7 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x64x64xf32>> -> tensor<128x64x64xf32>
          %8 = tensor.empty() : tensor<128x64x64xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%7 : tensor<128x64x64xf32>) outs(%8 : tensor<128x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 64], [1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<128x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0], sizes = [128, 64, 64], strides = [1, 1, 1] : tensor<128x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_88 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_88_batch_matmul_512x16x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_88_batch_matmul_512x16x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 121176064, umax = 121176064, udiv = 121176064>, <umin = 68747264, umax = 68747264, udiv = 68747264>, <umin = 10158080, umax = 10158080, udiv = 10158080>], 
              %4[<umin = 148439040, umax = 148439040, udiv = 148439040>, <umin = 93913088, umax = 93913088, udiv = 93913088>, <umin = 37289984, umax = 37289984, udiv = 37289984>], 
              %5[<umin = 161021952, umax = 161021952, udiv = 161021952>, <umin = 81330176, umax = 81330176, udiv = 81330176>, <umin = 24707072, umax = 24707072, udiv = 24707072>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x16x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x16xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [512, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x16x64xf32>> -> tensor<512x16x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf32>> -> tensor<512x64x64xf32>
          %12 = tensor.empty() : tensor<512x64x16xf32>
          %13 = tensor.empty() : tensor<512x16x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<512x16x64xf32>) -> tensor<512x16x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<512x16x64xf32>, tensor<512x64x64xf32>) outs(%14 : tensor<512x16x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 8, 32], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %17 = arith.mulf %in, %in_0 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<512x16x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%15 : tensor<512x16x64xf32>) outs(%12 : tensor<512x64x16xf32>) {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<512x64x16xf32>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0, 0], sizes = [512, 64, 16], strides = [1, 1, 1] : tensor<512x64x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x16xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_89 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_89_transpose_128x4x64x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_89_transpose_128x4x64x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %0 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = arith.index_castui %0 : i32 to index
          %3 = arith.index_castui %1 : i32 to index
          %4:2 = util.assume.int 
              %2[<umin = 125370368, umax = 125370368, udiv = 125370368>, <umin = 70844416, umax = 70844416, udiv = 70844416>, <umin = 14221312, umax = 14221312, udiv = 14221312>], 
              %3[<umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 8060928, umax = 8060928, udiv = 8060928>]
            : index, index
          %5 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%4#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>>
          %6 = hal.interface.binding.subspan layout(<constants = 2, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%4#1) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x16x64xf32>>
          %7 = tensor.empty() : tensor<128x4x16x64xf32>
          %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [2, 0, 0, 0, 0], sizes = [1, 128, 4, 64, 16], strides = [1, 1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<3x128x4x64x16xf32>> -> tensor<128x4x64x16xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d3, d2)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%8 : tensor<128x4x64x16xf32>) outs(%7 : tensor<128x4x16x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 4, 16], [0, 1, 1, 4]]>} {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<128x4x16x64xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0, 0, 0], sizes = [128, 4, 16, 64], strides = [1, 1, 1, 1] : tensor<128x4x16x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<128x4x16x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_90 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_90_batch_matmul_512x64x64x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_90_batch_matmul_512x64x64x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 131661824, umax = 131661824, udiv = 131661824>, <umin = 66650112, umax = 66650112, udiv = 66650112>, <umin = 134183424, umax = 134183424, udiv = 134183424>], 
              %4[<umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 8060928, umax = 8060928, udiv = 8060928>], 
              %5[<umin = 148439040, umax = 148439040, udiv = 148439040>, <umin = 134183424, umax = 134183424, udiv = 134183424>, <umin = 136705024, umax = 136705024, udiv = 136705024>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x16x64xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0, 0], sizes = [512, 64, 16], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x16xf32>> -> tensor<512x64x16xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0, 0], sizes = [512, 16, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x16x64xf32>> -> tensor<512x16x64xf32>
          %12 = tensor.empty() : tensor<512x64x64xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<512x64x64xf32>) -> tensor<512x64x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<512x64x16xf32>, tensor<512x16x64xf32>) outs(%13 : tensor<512x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 8, 32], [1, 4, 4], [0, 0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %15 = arith.mulf %in, %in_0 : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<512x64x64xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : tensor<512x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_91 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_91_elementwise_32768x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_91_elementwise_32768x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 1.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 148439040, umax = 148439040, udiv = 148439040>, <umin = 134183424, umax = 134183424, udiv = 134183424>, <umin = 136705024, umax = 136705024, udiv = 136705024>], 
              %4[<umin = 12648448, umax = 12648448, udiv = 12648448>, <umin = 12386304, umax = 12386304, udiv = 12386304>, <umin = 7929856, umax = 7929856, udiv = 7929856>], 
              %5[<umin = 169835008, umax = 169835008, udiv = 169835008>, <umin = 142572032, umax = 142572032, udiv = 142572032>, <umin = 145093632, umax = 145093632, udiv = 145093632>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32768x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [32768, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x64xf32>> -> tensor<32768x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0], sizes = [32768], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768xf32>> -> tensor<32768xf32>
          %12 = tensor.empty() : tensor<32768x64xf32>
          %13 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%10, %11 : tensor<32768x64xf32>, tensor<32768xf32>) outs(%12 : tensor<32768x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 64], [1, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %14 = arith.mulf %in_0, %in_0 : f32
            %15 = arith.divf %cst, %14 : f32
            %16 = arith.mulf %in, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<32768x64xf32>
          iree_tensor_ext.dispatch.tensor.store %13, %9, offsets = [0, 0], sizes = [32768, 64], strides = [1, 1] : tensor<32768x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32768x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_92 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_92_matvec_like_32768x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_92_matvec_like_32768x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 169835008, umax = 169835008, udiv = 169835008>, <umin = 142572032, umax = 142572032, udiv = 142572032>, <umin = 145093632, umax = 145093632, udiv = 145093632>], 
              %4[<umin = 140050432, umax = 140050432, udiv = 140050432>, <umin = 85524480, umax = 85524480, udiv = 85524480>, <umin = 28901376, umax = 28901376, udiv = 28901376>], 
              %5[<umin = 12779520, umax = 12779520, udiv = 12779520>, <umin = 13812736, umax = 13812736, udiv = 13812736>, <umin = 133359616, umax = 133359616, udiv = 133359616>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x64xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x64xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32768xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [32768, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x64xf32>> -> tensor<32768x64xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [32768, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32768x64xf32>> -> tensor<32768x64xf32>
          %12 = tensor.empty() : tensor<32768xf32>
          %13 = linalg.fill {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} ins(%cst : f32) outs(%12 : tensor<32768xf32>) -> tensor<32768xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%10, %11 : tensor<32768x64xf32>, tensor<32768x64xf32>) outs(%13 : tensor<32768xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1], [0, 64]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %15 = arith.mulf %in, %in_0 : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<32768xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0], sizes = [32768], strides = [1] : tensor<32768xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32768xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_93 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_93_elementwise_transpose_512x64x64_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_93_elementwise_transpose_512x64x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [16, 1, 1]>} {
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
              %6[<umin = 148439040, umax = 148439040, udiv = 148439040>, <umin = 134183424, umax = 134183424, udiv = 134183424>, <umin = 136705024, umax = 136705024, udiv = 136705024>], 
              %7[<umin = 12648448, umax = 12648448, udiv = 12648448>, <umin = 12386304, umax = 12386304, udiv = 12386304>, <umin = 7929856, umax = 7929856, udiv = 7929856>], 
              %8[<umin = 12779520, umax = 12779520, udiv = 12779520>, <umin = 13812736, umax = 13812736, udiv = 13812736>, <umin = 133359616, umax = 133359616, udiv = 133359616>], 
              %9[<umin = 140050432, umax = 140050432, udiv = 140050432>, <umin = 85524480, umax = 85524480, udiv = 85524480>, <umin = 28901376, umax = 28901376, udiv = 28901376>], 
              %10[<umin = 169835008, umax = 169835008, udiv = 169835008>, <umin = 142572032, umax = 142572032, udiv = 142572032>, <umin = 145093632, umax = 145093632, udiv = 145093632>], 
              %11[<umin = 178223616, umax = 178223616, udiv = 178223616>, <umin = 150960640, umax = 150960640, udiv = 150960640>, <umin = 153482240, umax = 153482240, udiv = 153482240>]
            : index, index, index, index, index, index
          %13 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf32>>
          %14 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64xf32>>
          %15 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#2) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64xf32>>
          %16 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%12#3) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf32>>
          %17 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%12#4) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf32>>
          %18 = hal.interface.binding.subspan layout(<constants = 6, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%12#5) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf32>>
          %19 = iree_tensor_ext.dispatch.tensor.load %13, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf32>> -> tensor<512x64x64xf32>
          %20 = iree_tensor_ext.dispatch.tensor.load %14, offsets = [0, 0], sizes = [512, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64xf32>> -> tensor<512x64xf32>
          %21 = iree_tensor_ext.dispatch.tensor.load %15, offsets = [0, 0], sizes = [512, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64xf32>> -> tensor<512x64xf32>
          %22 = iree_tensor_ext.dispatch.tensor.load %16, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<512x64x64xf32>> -> tensor<512x64x64xf32>
          %23 = tensor.empty() : tensor<512x64x64xf32>
          %24:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d2, d1)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%19, %20, %21, %22 : tensor<512x64x64xf32>, tensor<512x64xf32>, tensor<512x64xf32>, tensor<512x64x64xf32>) outs(%23, %23 : tensor<512x64x64xf32>, tensor<512x64x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[1, 1, 16], [1, 1, 1]]>} {
          ^bb0(%in: f32, %in_1: f32, %in_2: f32, %in_3: f32, %out: f32, %out_4: f32):
            %25 = arith.negf %in_2 : f32
            %26 = arith.addf %25, %cst_0 : f32
            %27 = arith.divf %in, %in_1 : f32
            %28 = arith.addf %27, %26 : f32
            %29 = arith.mulf %28, %in_3 : f32
            %30 = arith.divf %29, %cst : f32
            linalg.yield %30, %30 : f32, f32
          } -> (tensor<512x64x64xf32>, tensor<512x64x64xf32>)
          iree_tensor_ext.dispatch.tensor.store %24#0, %17, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : tensor<512x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf32>>
          iree_tensor_ext.dispatch.tensor.store %24#1, %18, offsets = [0, 0, 0], sizes = [512, 64, 64], strides = [1, 1, 1] : tensor<512x64x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<512x64x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_96 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_96_elementwise_transpose_3x128x4x64x16_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 5, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_96_elementwise_transpose_3x128x4x64x16_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [16, 1, 1]>} {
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
              %5[<umin = 156827648, umax = 156827648, udiv = 156827648>, <umin = 77135872, umax = 77135872, udiv = 77135872>, <umin = 20512768, umax = 20512768, udiv = 20512768>], 
              %6[<umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 161870848, umax = 161870848, udiv = 161870848>], 
              %7[<umin = 163119104, umax = 163119104, udiv = 163119104>, <umin = 134183424, umax = 134183424, udiv = 134183424>, <umin = 136705024, umax = 136705024, udiv = 136705024>], 
              %8[<umin = 125370368, umax = 125370368, udiv = 125370368>, <umin = 70844416, umax = 70844416, udiv = 70844416>, <umin = 13812736, umax = 13812736, udiv = 13812736>], 
              %9[<umin = 134183424, umax = 134183424, udiv = 134183424>, <umin = 140474880, umax = 140474880, udiv = 140474880>, <umin = 142996480, umax = 142996480, udiv = 142996480>]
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
  hal.executable private @main_dispatch_97 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_97_matmul_192x64x8192_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_97_matmul_192x64x8192_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 134183424, umax = 134183424, udiv = 134183424>, <umin = 140474880, umax = 140474880, udiv = 140474880>, <umin = 142996480, umax = 142996480, udiv = 142996480>], 
              %4[<umin = 116981760, umax = 116981760, udiv = 116981760>, <umin = 62455808, umax = 62455808, udiv = 62455808>, <umin = 5832704, umax = 5832704, udiv = 5832704>], 
              %5[<umin = 131952640, umax = 131952640, udiv = 131952640>, <umin = 133094912, umax = 133094912, udiv = 133094912>, <umin = 168190976, umax = 168190976, udiv = 168190976>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x8192xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x192xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [192, 8192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<192x8192xf32>> -> tensor<192x8192xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>> -> tensor<8192x64xf32>
          %12 = tensor.empty() : tensor<64x192xf32>
          %13 = tensor.empty() : tensor<192x64xf32>
          %14 = linalg.fill ins(%cst : f32) outs(%13 : tensor<192x64xf32>) -> tensor<192x64xf32>
          %15 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<192x8192xf32>, tensor<8192x64xf32>) outs(%14 : tensor<192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[12, 32], [6, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %17 = arith.mulf %in, %in_0 : f32
            %18 = arith.addf %out, %17 : f32
            linalg.yield %18 : f32
          } -> tensor<192x64xf32>
          %16 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%15 : tensor<192x64xf32>) outs(%12 : tensor<64x192xf32>) {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<64x192xf32>
          iree_tensor_ext.dispatch.tensor.store %16, %9, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : tensor<64x192xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x192xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_98 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_98_matmul_8192x64x192_f32 ordinal(0) layout(#hal.pipeline.layout<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_98_matmul_8192x64x192_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [8, 2, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %0 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(0) : i32
          %1 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(1) : i32
          %2 = hal.interface.constant.load layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) ordinal(2) : i32
          %3 = arith.index_castui %0 : i32 to index
          %4 = arith.index_castui %1 : i32 to index
          %5 = arith.index_castui %2 : i32 to index
          %6:3 = util.assume.int 
              %3[<umin = 125370368, umax = 125370368, udiv = 125370368>, <umin = 70844416, umax = 70844416, udiv = 70844416>, <umin = 13812736, umax = 13812736, udiv = 13812736>], 
              %4[<umin = 290816, umax = 290816, udiv = 290816>, <umin = 159744, umax = 159744, udiv = 159744>, <umin = 28672, umax = 28672, udiv = 28672>], 
              %5[<umin = 119078912, umax = 119078912, udiv = 119078912>, <umin = 64552960, umax = 64552960, udiv = 64552960>, <umin = 134183424, umax = 134183424, udiv = 134183424>]
            : index, index, index
          %7 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%6#0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x192xf32>>
          %8 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%6#1) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf32>>
          %9 = hal.interface.binding.subspan layout(<constants = 3, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%6#2) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          %10 = iree_tensor_ext.dispatch.tensor.load %7, offsets = [0, 0], sizes = [8192, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x192xf32>> -> tensor<8192x192xf32>
          %11 = iree_tensor_ext.dispatch.tensor.load %8, offsets = [0, 0], sizes = [64, 192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x192xf32>> -> tensor<64x192xf32>
          %12 = tensor.empty() : tensor<8192x64xf32>
          %13 = linalg.fill ins(%cst : f32) outs(%12 : tensor<8192x64xf32>) -> tensor<8192x64xf32>
          %14 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%10, %11 : tensor<8192x192xf32>, tensor<64x192xf32>) outs(%13 : tensor<8192x64xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[8, 32], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %15 = arith.mulf %in, %in_0 : f32
            %16 = arith.addf %out, %15 : f32
            linalg.yield %16 : f32
          } -> tensor<8192x64xf32>
          iree_tensor_ext.dispatch.tensor.store %14, %9, offsets = [0, 0], sizes = [8192, 64], strides = [1, 1] : tensor<8192x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_151 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_151_reduction_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_151_reduction_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 6.400000e+01 : f32
          %cst_0 = arith.constant 0.000000e+00 : f32
          %c5832704 = arith.constant 5832704 : index
          %c3670016 = arith.constant 3670016 : index
          %c1572864 = arith.constant 1572864 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c5832704) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c3670016) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c1572864) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8192x64xf32>>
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
  hal.executable private @main_dispatch_152 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_152_reduction_4096x128_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_152_reduction_4096x128_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVSubgroupReduce workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c1572864 = arith.constant 1572864 : index
          %c168599040 = arith.constant 168599040 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1572864) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<128x4096xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c168599040) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096xf32>>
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
  hal.executable private @main_dispatch_153 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_153_transpose_8192x64_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_153_transpose_8192x64_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [16, 1, 1]>} {
          %c1572864 = arith.constant 1572864 : index
          %c134183424 = arith.constant 134183424 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c1572864) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x64xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c134183424) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x8192xf32>>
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
  hal.executable private @main_dispatch_154 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_154_matmul_64x48x8192_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_154_matmul_64x48x8192_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseVectorize workgroup_size = [4, 4, 1]>} {
          %cst = arith.constant 0.000000e+00 : f32
          %c134183424 = arith.constant 134183424 : index
          %c0 = arith.constant 0 : index
          %c3670016 = arith.constant 3670016 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c134183424) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x8192xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x48xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c3670016) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<48x64xf32>>
          %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0], sizes = [64, 8192], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x8192xf32>> -> tensor<64x8192xf32>
          %4 = iree_tensor_ext.dispatch.tensor.load %1, offsets = [0, 0], sizes = [8192, 48], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8192x48xf32>> -> tensor<8192x48xf32>
          %5 = tensor.empty() : tensor<48x64xf32>
          %6 = tensor.empty() : tensor<64x48xf32>
          %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<64x48xf32>) -> tensor<64x48xf32>
          %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%3, %4 : tensor<64x8192xf32>, tensor<8192x48xf32>) outs(%7 : tensor<64x48xf32>) attrs =  {lowering_config = #iree_codegen.lowering_config<tile_sizes = [[16, 16], [4, 4], [0, 0, 4]]>} {
          ^bb0(%in: f32, %in_0: f32, %out: f32):
            %10 = arith.mulf %in, %in_0 : f32
            %11 = arith.addf %out, %10 : f32
            linalg.yield %11 : f32
          } -> tensor<64x48xf32>
          %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%8 : tensor<64x48xf32>) outs(%5 : tensor<48x64xf32>) {
          ^bb0(%in: f32, %out: f32):
            linalg.yield %in : f32
          } -> tensor<48x64xf32>
          iree_tensor_ext.dispatch.tensor.store %9, %2, offsets = [0, 0], sizes = [48, 64], strides = [1, 1] : tensor<48x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<48x64xf32>>
          return
        }
      }
    }
  }
  hal.executable private @main_dispatch_155 {
    hal.executable.variant public @vulkan_spirv_fb target(<"vulkan-spirv", "vulkan-spirv-fb", {iree_codegen.target_info = #iree_gpu.target<arch = "valhall1", features = "spirv:v1.6,cap:Shader", wgp = <compute = fp32|fp16|int32|int16|int8, storage = b64|b32|b16|b8, subgroup = shuffle|arithmetic, dot = dp4xi8toi32, subgroup_size_choices = [16], max_workgroup_sizes = [512, 512, 512], max_thread_count_per_workgroup = 512, max_workgroup_memory_bytes = 32768, max_workgroup_counts = [65535, 65535, 65535]>>}>) {
      hal.executable.export public @main_dispatch_155_elementwise_106112_f32 ordinal(0) layout(#hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) count(%arg0: !hal.device) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
        hal.return %x, %y, %z : index, index, index
      }
      builtin.module {
        func.func @main_dispatch_155_elementwise_106112_f32() attributes {translation_info = #iree_codegen.translation_info<pipeline = SPIRVBaseDistribute workgroup_size = [16, 1, 1]>} {
          %cst = arith.constant 0.899999976 : f32
          %cst_0 = arith.constant 0.00999999977 : f32
          %c0 = arith.constant 0 : index
          %c12963840 = arith.constant 12963840 : index
          %c13388288 = arith.constant 13388288 : index
          %c169410560 = arith.constant 169410560 : index
          %c133758976 = arith.constant 133758976 : index
          %c131661824 = arith.constant 131661824 : index
          %c132086272 = arith.constant 132086272 : index
          %c132510720 = arith.constant 132510720 : index
          %c12517376 = arith.constant 12517376 : index
          %c132935168 = arith.constant 132935168 : index
          %c136280576 = arith.constant 136280576 : index
          %c26804224 = arith.constant 26804224 : index
          %c27228672 = arith.constant 27228672 : index
          %c168162304 = arith.constant 168162304 : index
          %c168586752 = arith.constant 168586752 : index
          %c3670016 = arith.constant 3670016 : index
          %c64 = arith.constant 64 : index
          %c424512 = arith.constant 424512 : index
          %0 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %1 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %2 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c12963840) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %3 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c13388288) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %4 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c169410560) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %5 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c133758976) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %6 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c131661824) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %7 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c132086272) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %8 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c132510720) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %9 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c12517376) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %10 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c132935168) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %11 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c136280576) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %12 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c26804224) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %13 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c27228672) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %14 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c168162304) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %15 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c168586752) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
          %16 = hal.interface.binding.subspan layout(<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>) binding(2) alignment(64) offset(%c3670016) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<106112xf32>>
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
    %c186612224 = arith.constant 186612224 : index
    %c168586752 = arith.constant 168586752 : index
    %c168162304 = arith.constant 168162304 : index
    %c161870848 = arith.constant 161870848 : index
    %c27228672 = arith.constant 27228672 : index
    %c136705024 = arith.constant 136705024 : index
    %c136280576 = arith.constant 136280576 : index
    %c132935168 = arith.constant 132935168 : index
    %c132510720 = arith.constant 132510720 : index
    %c132086272 = arith.constant 132086272 : index
    %c134183424 = arith.constant 134183424 : index
    %c163119104 = arith.constant 163119104 : index
    %c133758976 = arith.constant 133758976 : index
    %c13388288 = arith.constant 13388288 : index
    %c12963840 = arith.constant 12963840 : index
    %c169410560 = arith.constant 169410560 : index
    %c156827648 = arith.constant 156827648 : index
    %c131661824 = arith.constant 131661824 : index
    %c119078912 = arith.constant 119078912 : index
    %c12517376 = arith.constant 12517376 : index
    %c77135872 = arith.constant 77135872 : index
    %c64552960 = arith.constant 64552960 : index
    %c26804224 = arith.constant 26804224 : index
    %c20512768 = arith.constant 20512768 : index
    %c3670016 = arith.constant 3670016 : index
    %c848960 = arith.constant 848960 : index
    %c424512 = arith.constant 424512 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %c106112 = arith.constant 106112 : index
    %c32 = arith.constant 32 : index
    %c3 = arith.constant 3 : index
    %c0_i8 = arith.constant 0 : i8
    %c424448 = arith.constant 424448 : index
    %c393216 = arith.constant 393216 : index
    %c512 = arith.constant 512 : index
    %c6291456 = arith.constant 6291456 : index
    %c4 = arith.constant 4 : index
    %c1572864_i32 = arith.constant 1572864 : i32
    %c3670016_i32 = arith.constant 3670016 : i32
    %c5767168_i32 = arith.constant 5767168 : i32
    %c5799936_i32 = arith.constant 5799936 : i32
    %c5832704_i32 = arith.constant 5832704 : i32
    %c28672_i32 = arith.constant 28672 : i32
    %c7929856_i32 = arith.constant 7929856 : i32
    %c14221312_i32 = arith.constant 14221312 : i32
    %c20512768_i32 = arith.constant 20512768 : i32
    %c28901376_i32 = arith.constant 28901376 : i32
    %c37289984_i32 = arith.constant 37289984 : i32
    %c18415616_i32 = arith.constant 18415616 : i32
    %c8060928_i32 = arith.constant 8060928 : i32
    %c10158080_i32 = arith.constant 10158080 : i32
    %c77824_i32 = arith.constant 77824 : i32
    %c12255232_i32 = arith.constant 12255232 : i32
    %c12288000_i32 = arith.constant 12288000 : i32
    %c94208_i32 = arith.constant 94208 : i32
    %c22609920_i32 = arith.constant 22609920 : i32
    %c45678592_i32 = arith.constant 45678592 : i32
    %c49872896_i32 = arith.constant 49872896 : i32
    %c54067200_i32 = arith.constant 54067200 : i32
    %c58261504_i32 = arith.constant 58261504 : i32
    %c126976_i32 = arith.constant 126976 : i32
    %c26804224_i32 = arith.constant 26804224 : i32
    %c12320768_i32 = arith.constant 12320768 : i32
    %c12353536_i32 = arith.constant 12353536 : i32
    %c62455808_i32 = arith.constant 62455808 : i32
    %c159744_i32 = arith.constant 159744 : i32
    %c64552960_i32 = arith.constant 64552960 : i32
    %c70844416_i32 = arith.constant 70844416 : i32
    %c77135872_i32 = arith.constant 77135872 : i32
    %c85524480_i32 = arith.constant 85524480 : i32
    %c12386304_i32 = arith.constant 12386304 : i32
    %c93913088_i32 = arith.constant 93913088 : i32
    %c75038720_i32 = arith.constant 75038720 : i32
    %c66650112_i32 = arith.constant 66650112 : i32
    %c208896_i32 = arith.constant 208896 : i32
    %c12517376_i32 = arith.constant 12517376 : i32
    %c12550144_i32 = arith.constant 12550144 : i32
    %c68747264_i32 = arith.constant 68747264 : i32
    %c225280_i32 = arith.constant 225280 : i32
    %c81330176_i32 = arith.constant 81330176 : i32
    %c102301696_i32 = arith.constant 102301696 : i32
    %c106496000_i32 = arith.constant 106496000 : i32
    %c110690304_i32 = arith.constant 110690304 : i32
    %c258048_i32 = arith.constant 258048 : i32
    %c114884608_i32 = arith.constant 114884608 : i32
    %c12582912_i32 = arith.constant 12582912 : i32
    %c12615680_i32 = arith.constant 12615680 : i32
    %c116981760_i32 = arith.constant 116981760 : i32
    %c290816_i32 = arith.constant 290816 : i32
    %c119078912_i32 = arith.constant 119078912 : i32
    %c125370368_i32 = arith.constant 125370368 : i32
    %c131661824_i32 = arith.constant 131661824 : i32
    %c140050432_i32 = arith.constant 140050432 : i32
    %c12648448_i32 = arith.constant 12648448 : i32
    %c148439040_i32 = arith.constant 148439040 : i32
    %c129564672_i32 = arith.constant 129564672 : i32
    %c121176064_i32 = arith.constant 121176064 : i32
    %c339968_i32 = arith.constant 339968 : i32
    %c12779520_i32 = arith.constant 12779520 : i32
    %c12812288_i32 = arith.constant 12812288 : i32
    %c123273216_i32 = arith.constant 123273216 : i32
    %c356352_i32 = arith.constant 356352 : i32
    %c135856128_i32 = arith.constant 135856128 : i32
    %c156827648_i32 = arith.constant 156827648 : i32
    %c161021952_i32 = arith.constant 161021952 : i32
    %c165216256_i32 = arith.constant 165216256 : i32
    %c389120_i32 = arith.constant 389120 : i32
    %c169410560_i32 = arith.constant 169410560 : i32
    %c12845056_i32 = arith.constant 12845056 : i32
    %c12877824_i32 = arith.constant 12877824 : i32
    %c171507712_i32 = arith.constant 171507712 : i32
    %c13777408_i32 = arith.constant 13777408 : i32
    %c173604864_i32 = arith.constant 173604864 : i32
    %c177799168_i32 = arith.constant 177799168 : i32
    %c169766912_i32 = arith.constant 169766912 : i32
    %c169835008_i32 = arith.constant 169835008 : i32
    %c134098944_i32 = arith.constant 134098944 : i32
    %c178223616_i32 = arith.constant 178223616 : i32
    %c127467520_i32 = arith.constant 127467520 : i32
    %c163119104_i32 = arith.constant 163119104 : i32
    %c134183424_i32 = arith.constant 134183424 : i32
    %c131952640_i32 = arith.constant 131952640 : i32
    %c132344320_i32 = arith.constant 132344320 : i32
    %c132736000_i32 = arith.constant 132736000 : i32
    %c12726272_i32 = arith.constant 12726272 : i32
    %c142572032_i32 = arith.constant 142572032 : i32
    %c13812736_i32 = arith.constant 13812736 : i32
    %c150960640_i32 = arith.constant 150960640 : i32
    %c72941568_i32 = arith.constant 72941568 : i32
    %c140474880_i32 = arith.constant 140474880 : i32
    %c133094912_i32 = arith.constant 133094912 : i32
    %c136407552_i32 = arith.constant 136407552 : i32
    %c136705024_i32 = arith.constant 136705024 : i32
    %c140899328_i32 = arith.constant 140899328 : i32
    %c26898432_i32 = arith.constant 26898432 : i32
    %c27306496_i32 = arith.constant 27306496 : i32
    %c24707072_i32 = arith.constant 24707072 : i32
    %c145093632_i32 = arith.constant 145093632 : i32
    %c133359616_i32 = arith.constant 133359616 : i32
    %c153482240_i32 = arith.constant 153482240 : i32
    %c163968000_i32 = arith.constant 163968000 : i32
    %c16318464_i32 = arith.constant 16318464 : i32
    %c161870848_i32 = arith.constant 161870848 : i32
    %c142996480_i32 = arith.constant 142996480 : i32
    %c168190976_i32 = arith.constant 168190976 : i32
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
    %result_0, %result_timepoint_1 = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<transient>{%c186612224} => !stream.timepoint
    %4 = stream.timepoint.join max(%result_timepoint, %result_timepoint_1) => !stream.timepoint
    %5 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%4) => with(%2 as %arg4: !stream.resource<external>{%c393216}, %0 as %arg5: !stream.resource<external>{%c424448}, %3 as %arg6: !stream.resource<external>{%c512}, %__hoisted_tensor_f32 as %arg7: !stream.resource<constant>{%c4}, %1 as %arg8: !stream.resource<external>{%c424448}, %result as %arg9: !stream.resource<external>{%c848960}, %result_0 as %arg10: !stream.resource<transient>{%c186612224}) {
      stream.cmd.dispatch @main_dispatch_0::@vulkan_spirv_fb::@main_dispatch_0_elementwise_transpose_1024x4x8x12_i8xf32 {
        ro %arg4[%c0 for %c393216] : !stream.resource<external>{%c393216},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_1::@vulkan_spirv_fb::@main_dispatch_1_matmul_8192x64x48_f32 {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_2::@vulkan_spirv_fb::@main_dispatch_2_elementwise_128x4096_f32 {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_reduction_8192x64_f32(%c3670016_i32, %c1572864_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_4::@vulkan_spirv_fb::@main_dispatch_4_reduction_8192x64_f32(%c1572864_i32, %c5767168_i32, %c5799936_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_5::@vulkan_spirv_fb::@main_dispatch_5_elementwise_8192x64_f32(%c1572864_i32, %c5799936_i32, %c5832704_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_6::@vulkan_spirv_fb::@main_dispatch_6_matmul_8192x192x64_f32(%c5832704_i32, %c28672_i32, %c7929856_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_7::@vulkan_spirv_fb::@main_dispatch_7_transpose_128x64x3x4x16_f32(%c7929856_i32, %c14221312_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_8::@vulkan_spirv_fb::@main_dispatch_8_transpose_128x4x64x16_f32(%c14221312_i32, %c7929856_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_9::@vulkan_spirv_fb::@main_dispatch_9_batch_matmul_512x64x64x16_f32(%c14221312_i32, %c7929856_i32, %c20512768_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_10::@vulkan_spirv_fb::@main_dispatch_10_reduction_32768x64_f32(%c20512768_i32, %c28901376_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_11::@vulkan_spirv_fb::@main_dispatch_11_reduction_32768x64_f32(%c28901376_i32, %c7929856_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_12::@vulkan_spirv_fb::@main_dispatch_12_softmax_128x4x64x64xf32_dispatch_tensor_store(%c20512768_i32, %c37289984_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.dispatch @main_dispatch_13::@vulkan_spirv_fb::@main_dispatch_13_batch_matmul_512x64x16x64_f32(%c37289984_i32, %c18415616_i32, %c8060928_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_14::@vulkan_spirv_fb::@main_dispatch_14_transpose_128x4x64x16_f32(%c8060928_i32, %c10158080_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_15::@vulkan_spirv_fb::@main_dispatch_15_matmul_8192x64x64_f32(%c10158080_i32, %c3670016_i32, %c77824_i32, %c8060928_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_reduction_8192x64_f32(%c8060928_i32, %c3670016_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_4::@vulkan_spirv_fb::@main_dispatch_4_reduction_8192x64_f32(%c3670016_i32, %c12255232_i32, %c12288000_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_5::@vulkan_spirv_fb::@main_dispatch_5_elementwise_8192x64_f32(%c3670016_i32, %c12288000_i32, %c20512768_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_matmul_8192x128x64_f32(%c20512768_i32, %c94208_i32, %c22609920_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_elementwise_1048576_f32(%c22609920_i32, %c45678592_i32, %c49872896_i32, %c54067200_i32, %c58261504_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_matmul_8192x64x128_f32(%c58261504_i32, %c8060928_i32, %c126976_i32, %c26804224_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_reduction_8192x64_f32(%c26804224_i32, %c8060928_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_4::@vulkan_spirv_fb::@main_dispatch_4_reduction_8192x64_f32(%c8060928_i32, %c12320768_i32, %c12353536_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_5::@vulkan_spirv_fb::@main_dispatch_5_elementwise_8192x64_f32(%c8060928_i32, %c12353536_i32, %c62455808_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_6::@vulkan_spirv_fb::@main_dispatch_6_matmul_8192x192x64_f32(%c62455808_i32, %c159744_i32, %c64552960_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_7::@vulkan_spirv_fb::@main_dispatch_7_transpose_128x64x3x4x16_f32(%c64552960_i32, %c70844416_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_8::@vulkan_spirv_fb::@main_dispatch_8_transpose_128x4x64x16_f32(%c70844416_i32, %c64552960_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_9::@vulkan_spirv_fb::@main_dispatch_9_batch_matmul_512x64x64x16_f32(%c70844416_i32, %c64552960_i32, %c77135872_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_10::@vulkan_spirv_fb::@main_dispatch_10_reduction_32768x64_f32(%c77135872_i32, %c85524480_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_11::@vulkan_spirv_fb::@main_dispatch_11_reduction_32768x64_f32(%c85524480_i32, %c12386304_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_12::@vulkan_spirv_fb::@main_dispatch_12_softmax_128x4x64x64xf32_dispatch_tensor_store(%c77135872_i32, %c93913088_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.dispatch @main_dispatch_13::@vulkan_spirv_fb::@main_dispatch_13_batch_matmul_512x64x16x64_f32(%c93913088_i32, %c75038720_i32, %c64552960_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_14::@vulkan_spirv_fb::@main_dispatch_14_transpose_128x4x64x16_f32(%c64552960_i32, %c66650112_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_15::@vulkan_spirv_fb::@main_dispatch_15_matmul_8192x64x64_f32(%c66650112_i32, %c26804224_i32, %c208896_i32, %c64552960_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_reduction_8192x64_f32(%c64552960_i32, %c26804224_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_4::@vulkan_spirv_fb::@main_dispatch_4_reduction_8192x64_f32(%c26804224_i32, %c12517376_i32, %c12550144_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_5::@vulkan_spirv_fb::@main_dispatch_5_elementwise_8192x64_f32(%c26804224_i32, %c12550144_i32, %c68747264_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_matmul_8192x128x64_f32(%c68747264_i32, %c225280_i32, %c77135872_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_elementwise_1048576_f32(%c77135872_i32, %c81330176_i32, %c102301696_i32, %c106496000_i32, %c110690304_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_matmul_8192x64x128_f32(%c110690304_i32, %c64552960_i32, %c258048_i32, %c114884608_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_reduction_8192x64_f32(%c114884608_i32, %c64552960_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_4::@vulkan_spirv_fb::@main_dispatch_4_reduction_8192x64_f32(%c64552960_i32, %c12582912_i32, %c12615680_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_5::@vulkan_spirv_fb::@main_dispatch_5_elementwise_8192x64_f32(%c64552960_i32, %c12615680_i32, %c116981760_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_6::@vulkan_spirv_fb::@main_dispatch_6_matmul_8192x192x64_f32(%c116981760_i32, %c290816_i32, %c119078912_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_7::@vulkan_spirv_fb::@main_dispatch_7_transpose_128x64x3x4x16_f32(%c119078912_i32, %c125370368_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_8::@vulkan_spirv_fb::@main_dispatch_8_transpose_128x4x64x16_f32(%c125370368_i32, %c119078912_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_9::@vulkan_spirv_fb::@main_dispatch_9_batch_matmul_512x64x64x16_f32(%c125370368_i32, %c119078912_i32, %c131661824_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_10::@vulkan_spirv_fb::@main_dispatch_10_reduction_32768x64_f32(%c131661824_i32, %c140050432_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_11::@vulkan_spirv_fb::@main_dispatch_11_reduction_32768x64_f32(%c140050432_i32, %c12648448_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_12::@vulkan_spirv_fb::@main_dispatch_12_softmax_128x4x64x64xf32_dispatch_tensor_store(%c131661824_i32, %c148439040_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.dispatch @main_dispatch_13::@vulkan_spirv_fb::@main_dispatch_13_batch_matmul_512x64x16x64_f32(%c148439040_i32, %c129564672_i32, %c119078912_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_14::@vulkan_spirv_fb::@main_dispatch_14_transpose_128x4x64x16_f32(%c119078912_i32, %c121176064_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_15::@vulkan_spirv_fb::@main_dispatch_15_matmul_8192x64x64_f32(%c121176064_i32, %c114884608_i32, %c339968_i32, %c119078912_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_reduction_8192x64_f32(%c119078912_i32, %c114884608_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_4::@vulkan_spirv_fb::@main_dispatch_4_reduction_8192x64_f32(%c114884608_i32, %c12779520_i32, %c12812288_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_5::@vulkan_spirv_fb::@main_dispatch_5_elementwise_8192x64_f32(%c114884608_i32, %c12812288_i32, %c123273216_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_19::@vulkan_spirv_fb::@main_dispatch_19_matmul_8192x128x64_f32(%c123273216_i32, %c356352_i32, %c131661824_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_20::@vulkan_spirv_fb::@main_dispatch_20_elementwise_1048576_f32(%c131661824_i32, %c135856128_i32, %c156827648_i32, %c161021952_i32, %c165216256_i32 : i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_21::@vulkan_spirv_fb::@main_dispatch_21_matmul_8192x64x128_f32(%c165216256_i32, %c119078912_i32, %c389120_i32, %c169410560_i32 : i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_3::@vulkan_spirv_fb::@main_dispatch_3_reduction_8192x64_f32(%c169410560_i32, %c119078912_i32 : i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_4::@vulkan_spirv_fb::@main_dispatch_4_reduction_8192x64_f32(%c119078912_i32, %c12845056_i32, %c12877824_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_62::@vulkan_spirv_fb::@main_dispatch_62_matvec_like_128x64x64_f32 {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_63::@vulkan_spirv_fb::@main_dispatch_63_matmul_128x10x64_f32 {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_64::@vulkan_spirv_fb::@main_dispatch_64_reduction_128x10_f32 {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_65::@vulkan_spirv_fb::@main_dispatch_65_reduction_128x10_f32 {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_66::@vulkan_spirv_fb::@main_dispatch_66_elementwise_128x10_f32 {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_67::@vulkan_spirv_fb::@main_dispatch_67_elementwise_broadcast_128x10_i32xf32 {
          ro %arg6[%c0 for %c512] : !stream.resource<external>{%c512},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.dispatch @main_dispatch_68::@vulkan_spirv_fb::@main_dispatch_68_matvec_like_128x10_f32 {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_69::@vulkan_spirv_fb::@main_dispatch_69_reduction_128_f32 {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_70::@vulkan_spirv_fb::@main_dispatch_70_elementwise {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960}
        }
        stream.cmd.dispatch @main_dispatch_71::@vulkan_spirv_fb::@main_dispatch_71_elementwise_1280_f32 {
          ro %arg7[%c0 for %c4] : !stream.resource<constant>{%c4},
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_72::@vulkan_spirv_fb::@main_dispatch_72_reduction_128x10_f32 {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c12963840 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_73::@vulkan_spirv_fb::@main_dispatch_73_matmul_10x64x128_f32 {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_74::@vulkan_spirv_fb::@main_dispatch_74_matmul_128x64x10_f32 {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.dispatch @main_dispatch_75::@vulkan_spirv_fb::@main_dispatch_75_matvec_like_128x64x64_f32 {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_76::@vulkan_spirv_fb::@main_dispatch_76_reduction_8192x64_f32 {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c13388288 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_77::@vulkan_spirv_fb::@main_dispatch_77_matmul_64x128x8192_f32(%c171507712_i32, %c165216256_i32, %c13777408_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_78::@vulkan_spirv_fb::@main_dispatch_78_matmul_8192x128x64_f32(%c119078912_i32, %c161021952_i32, %c131661824_i32, %c156827648_i32, %c135856128_i32, %c389120_i32, %c173604864_i32, %c177799168_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c169410560 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_79::@vulkan_spirv_fb::@main_dispatch_79_matmul_128x64x8192_f32(%c177799168_i32, %c123273216_i32, %c169766912_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_80::@vulkan_spirv_fb::@main_dispatch_80_matmul_8192x64x128_f32(%c173604864_i32, %c356352_i32, %c169835008_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.dispatch @main_dispatch_81::@vulkan_spirv_fb::@main_dispatch_81_matvec_like_8192x64_f32(%c114884608_i32, %c169835008_i32, %c12845056_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_82::@vulkan_spirv_fb::@main_dispatch_82_elementwise_8192x64_f32(%c169835008_i32, %c12812288_i32, %c12845056_i32, %c12779520_i32, %c114884608_i32, %c123273216_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_83::@vulkan_spirv_fb::@main_dispatch_83_reduction_8192x64_f32(%c123273216_i32, %c119078912_i32, %c114884608_i32, %c131661824_i32 : i32, i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c133758976 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_84::@vulkan_spirv_fb::@main_dispatch_84_matmul_64x64x8192_f32(%c131661824_i32, %c121176064_i32, %c134098944_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_85::@vulkan_spirv_fb::@main_dispatch_85_matmul_8192x64x64_f32(%c114884608_i32, %c339968_i32, %c119078912_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_86::@vulkan_spirv_fb::@main_dispatch_86_transpose_128x64x4x16_f32(%c119078912_i32, %c131661824_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_87::@vulkan_spirv_fb::@main_dispatch_87_transpose_128x64x64_f32(%c119078912_i32, %c121176064_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c156827648 for %c6291456] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_88::@vulkan_spirv_fb::@main_dispatch_88_batch_matmul_512x16x64x64_f32(%c121176064_i32, %c148439040_i32, %c161021952_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_89::@vulkan_spirv_fb::@main_dispatch_89_transpose_128x4x64x16_f32(%c125370368_i32, %c119078912_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.dispatch @main_dispatch_90::@vulkan_spirv_fb::@main_dispatch_90_batch_matmul_512x64x64x16_f32(%c131661824_i32, %c119078912_i32, %c148439040_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_91::@vulkan_spirv_fb::@main_dispatch_91_elementwise_32768x64_f32(%c148439040_i32, %c12648448_i32, %c169835008_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_92::@vulkan_spirv_fb::@main_dispatch_92_matvec_like_32768x64_f32(%c169835008_i32, %c140050432_i32, %c12779520_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_93::@vulkan_spirv_fb::@main_dispatch_93_elementwise_transpose_512x64x64_f32(%c148439040_i32, %c12648448_i32, %c12779520_i32, %c140050432_i32, %c169835008_i32, %c178223616_i32 : i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c119078912 for %c6291456] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_13::@vulkan_spirv_fb::@main_dispatch_13_batch_matmul_512x64x16x64_f32(%c178223616_i32, %c125370368_i32, %c121176064_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c163119104 for %c6291456] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_13::@vulkan_spirv_fb::@main_dispatch_13_batch_matmul_512x64x16x64_f32(%c169835008_i32, %c127467520_i32, %c163119104_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_96::@vulkan_spirv_fb::@main_dispatch_96_elementwise_transpose_3x128x4x64x16_f32(%c156827648_i32, %c119078912_i32, %c163119104_i32, %c125370368_i32, %c134183424_i32 : i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c131661824 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_97::@vulkan_spirv_fb::@main_dispatch_97_matmul_192x64x8192_f32(%c134183424_i32, %c116981760_i32, %c131952640_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_98::@vulkan_spirv_fb::@main_dispatch_98_matmul_8192x64x192_f32(%c125370368_i32, %c290816_i32, %c119078912_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.dispatch @main_dispatch_81::@vulkan_spirv_fb::@main_dispatch_81_matvec_like_8192x64_f32(%c64552960_i32, %c119078912_i32, %c12648448_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_82::@vulkan_spirv_fb::@main_dispatch_82_elementwise_8192x64_f32(%c119078912_i32, %c12615680_i32, %c12648448_i32, %c12582912_i32, %c64552960_i32, %c116981760_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_83::@vulkan_spirv_fb::@main_dispatch_83_reduction_8192x64_f32(%c116981760_i32, %c114884608_i32, %c64552960_i32, %c119078912_i32 : i32, i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c132086272 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_77::@vulkan_spirv_fb::@main_dispatch_77_matmul_64x128x8192_f32(%c119078912_i32, %c110690304_i32, %c132344320_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_78::@vulkan_spirv_fb::@main_dispatch_78_matmul_8192x128x64_f32(%c64552960_i32, %c106496000_i32, %c77135872_i32, %c102301696_i32, %c81330176_i32, %c258048_i32, %c114884608_i32, %c121176064_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c132510720 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_79::@vulkan_spirv_fb::@main_dispatch_79_matmul_128x64x8192_f32(%c121176064_i32, %c68747264_i32, %c132736000_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_80::@vulkan_spirv_fb::@main_dispatch_80_matmul_8192x64x128_f32(%c114884608_i32, %c225280_i32, %c119078912_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.dispatch @main_dispatch_81::@vulkan_spirv_fb::@main_dispatch_81_matvec_like_8192x64_f32(%c26804224_i32, %c119078912_i32, %c12582912_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_82::@vulkan_spirv_fb::@main_dispatch_82_elementwise_8192x64_f32(%c119078912_i32, %c12550144_i32, %c12582912_i32, %c12517376_i32, %c26804224_i32, %c68747264_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_83::@vulkan_spirv_fb::@main_dispatch_83_reduction_8192x64_f32(%c68747264_i32, %c64552960_i32, %c26804224_i32, %c77135872_i32 : i32, i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c12517376 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_84::@vulkan_spirv_fb::@main_dispatch_84_matmul_64x64x8192_f32(%c77135872_i32, %c66650112_i32, %c12726272_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_85::@vulkan_spirv_fb::@main_dispatch_85_matmul_8192x64x64_f32(%c26804224_i32, %c208896_i32, %c64552960_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_86::@vulkan_spirv_fb::@main_dispatch_86_transpose_128x64x4x16_f32(%c64552960_i32, %c66650112_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_87::@vulkan_spirv_fb::@main_dispatch_87_transpose_128x64x64_f32(%c64552960_i32, %c68747264_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c77135872 for %c6291456] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_88::@vulkan_spirv_fb::@main_dispatch_88_batch_matmul_512x16x64x64_f32(%c68747264_i32, %c93913088_i32, %c81330176_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_89::@vulkan_spirv_fb::@main_dispatch_89_transpose_128x4x64x16_f32(%c70844416_i32, %c64552960_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.dispatch @main_dispatch_90::@vulkan_spirv_fb::@main_dispatch_90_batch_matmul_512x64x64x16_f32(%c66650112_i32, %c64552960_i32, %c134183424_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_91::@vulkan_spirv_fb::@main_dispatch_91_elementwise_32768x64_f32(%c134183424_i32, %c12386304_i32, %c142572032_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_92::@vulkan_spirv_fb::@main_dispatch_92_matvec_like_32768x64_f32(%c142572032_i32, %c85524480_i32, %c13812736_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_93::@vulkan_spirv_fb::@main_dispatch_93_elementwise_transpose_512x64x64_f32(%c134183424_i32, %c12386304_i32, %c13812736_i32, %c85524480_i32, %c142572032_i32, %c150960640_i32 : i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c64552960 for %c6291456] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_13::@vulkan_spirv_fb::@main_dispatch_13_batch_matmul_512x64x16x64_f32(%c150960640_i32, %c70844416_i32, %c66650112_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c134183424 for %c6291456] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_13::@vulkan_spirv_fb::@main_dispatch_13_batch_matmul_512x64x16x64_f32(%c142572032_i32, %c72941568_i32, %c134183424_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_96::@vulkan_spirv_fb::@main_dispatch_96_elementwise_transpose_3x128x4x64x16_f32(%c77135872_i32, %c64552960_i32, %c134183424_i32, %c70844416_i32, %c140474880_i32 : i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c132935168 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_97::@vulkan_spirv_fb::@main_dispatch_97_matmul_192x64x8192_f32(%c140474880_i32, %c62455808_i32, %c133094912_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_98::@vulkan_spirv_fb::@main_dispatch_98_matmul_8192x64x192_f32(%c70844416_i32, %c159744_i32, %c64552960_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.dispatch @main_dispatch_81::@vulkan_spirv_fb::@main_dispatch_81_matvec_like_8192x64_f32(%c8060928_i32, %c64552960_i32, %c12386304_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_82::@vulkan_spirv_fb::@main_dispatch_82_elementwise_8192x64_f32(%c64552960_i32, %c12353536_i32, %c12386304_i32, %c12320768_i32, %c8060928_i32, %c62455808_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_83::@vulkan_spirv_fb::@main_dispatch_83_reduction_8192x64_f32(%c62455808_i32, %c26804224_i32, %c8060928_i32, %c134183424_i32 : i32, i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c136280576 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_77::@vulkan_spirv_fb::@main_dispatch_77_matmul_64x128x8192_f32(%c134183424_i32, %c58261504_i32, %c136407552_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_78::@vulkan_spirv_fb::@main_dispatch_78_matmul_8192x128x64_f32(%c8060928_i32, %c54067200_i32, %c22609920_i32, %c49872896_i32, %c45678592_i32, %c126976_i32, %c136705024_i32, %c140899328_i32 : i32, i32, i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c26804224 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_79::@vulkan_spirv_fb::@main_dispatch_79_matmul_128x64x8192_f32(%c140899328_i32, %c20512768_i32, %c26898432_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_80::@vulkan_spirv_fb::@main_dispatch_80_matmul_8192x64x128_f32(%c136705024_i32, %c94208_i32, %c134183424_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.dispatch @main_dispatch_81::@vulkan_spirv_fb::@main_dispatch_81_matvec_like_8192x64_f32(%c3670016_i32, %c134183424_i32, %c12320768_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_82::@vulkan_spirv_fb::@main_dispatch_82_elementwise_8192x64_f32(%c134183424_i32, %c12288000_i32, %c12320768_i32, %c12255232_i32, %c3670016_i32, %c20512768_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_83::@vulkan_spirv_fb::@main_dispatch_83_reduction_8192x64_f32(%c20512768_i32, %c8060928_i32, %c3670016_i32, %c134183424_i32 : i32, i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c27228672 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_84::@vulkan_spirv_fb::@main_dispatch_84_matmul_64x64x8192_f32(%c134183424_i32, %c10158080_i32, %c27306496_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_85::@vulkan_spirv_fb::@main_dispatch_85_matmul_8192x64x64_f32(%c3670016_i32, %c77824_i32, %c8060928_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_86::@vulkan_spirv_fb::@main_dispatch_86_transpose_128x64x4x16_f32(%c8060928_i32, %c134183424_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_87::@vulkan_spirv_fb::@main_dispatch_87_transpose_128x64x64_f32(%c8060928_i32, %c10158080_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c20512768 for %c6291456] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_88::@vulkan_spirv_fb::@main_dispatch_88_batch_matmul_512x16x64x64_f32(%c10158080_i32, %c37289984_i32, %c24707072_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_89::@vulkan_spirv_fb::@main_dispatch_89_transpose_128x4x64x16_f32(%c14221312_i32, %c8060928_i32 : i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.dispatch @main_dispatch_90::@vulkan_spirv_fb::@main_dispatch_90_batch_matmul_512x64x64x16_f32(%c134183424_i32, %c8060928_i32, %c136705024_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_91::@vulkan_spirv_fb::@main_dispatch_91_elementwise_32768x64_f32(%c136705024_i32, %c7929856_i32, %c145093632_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_92::@vulkan_spirv_fb::@main_dispatch_92_matvec_like_32768x64_f32(%c145093632_i32, %c28901376_i32, %c133359616_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_93::@vulkan_spirv_fb::@main_dispatch_93_elementwise_transpose_512x64x64_f32(%c136705024_i32, %c7929856_i32, %c133359616_i32, %c28901376_i32, %c145093632_i32, %c153482240_i32 : i32, i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c161870848 for %c6291456] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_13::@vulkan_spirv_fb::@main_dispatch_13_batch_matmul_512x64x16x64_f32(%c153482240_i32, %c14221312_i32, %c163968000_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c136705024 for %c6291456] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_13::@vulkan_spirv_fb::@main_dispatch_13_batch_matmul_512x64x16x64_f32(%c145093632_i32, %c16318464_i32, %c136705024_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_96::@vulkan_spirv_fb::@main_dispatch_96_elementwise_transpose_3x128x4x64x16_f32(%c20512768_i32, %c161870848_i32, %c136705024_i32, %c13812736_i32, %c142996480_i32 : i32, i32, i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c168162304 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_97::@vulkan_spirv_fb::@main_dispatch_97_matmul_192x64x8192_f32(%c142996480_i32, %c5832704_i32, %c168190976_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_98::@vulkan_spirv_fb::@main_dispatch_98_matmul_8192x64x192_f32(%c13812736_i32, %c28672_i32, %c134183424_i32 : i32, i32, i32) {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
      }
      stream.cmd.dispatch @main_dispatch_81::@vulkan_spirv_fb::@main_dispatch_81_matvec_like_8192x64_f32(%c1572864_i32, %c134183424_i32, %c133359616_i32 : i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_82::@vulkan_spirv_fb::@main_dispatch_82_elementwise_8192x64_f32(%c134183424_i32, %c5799936_i32, %c133359616_i32, %c5767168_i32, %c1572864_i32, %c5832704_i32 : i32, i32, i32, i32, i32, i32) {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_151::@vulkan_spirv_fb::@main_dispatch_151_reduction_8192x64_f32 {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c168586752 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.concurrent {
        stream.cmd.dispatch @main_dispatch_152::@vulkan_spirv_fb::@main_dispatch_152_reduction_4096x128_f32 {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.dispatch @main_dispatch_153::@vulkan_spirv_fb::@main_dispatch_153_transpose_8192x64_f32 {
          ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
          wo %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
        }
        stream.cmd.fill %c0_i8, %arg10[%c3670016 for %c424448] : i8 -> !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_154::@vulkan_spirv_fb::@main_dispatch_154_matmul_64x48x8192_f32 {
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        rw %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224}
      }
      stream.cmd.dispatch @main_dispatch_155::@vulkan_spirv_fb::@main_dispatch_155_elementwise_106112_f32 {
        ro %arg5[%c0 for %c424448] : !stream.resource<external>{%c424448},
        ro %arg8[%c0 for %c424448] : !stream.resource<external>{%c424448},
        ro %arg10[%c0 for %c186612224] : !stream.resource<transient>{%c186612224},
        wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960},
        wo %arg9[%c0 for %c848960] : !stream.resource<external>{%c848960}
      }
    } => !stream.timepoint
    %6 = stream.resource.dealloca on(#hal.device.affinity<@__device_0>) await(%5) => %result_0 : !stream.resource<transient>{%c186612224} => !stream.timepoint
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