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
    flow.executable.export public @main_dispatch_2_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_2_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>> -> tensor<16x32x32x3xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : tensor<16x32x32x3xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_3 {
    flow.executable.export public @main_dispatch_3_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_3_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 1, 0], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>> -> tensor<16x32x32x3xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 3], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : tensor<16x32x32x3xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>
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
      func.func @main_dispatch_4_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 2, 0], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>> -> tensor<16x32x32x3xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 6], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : tensor<16x32x32x3xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_5 {
    flow.executable.export public @main_dispatch_5_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_5_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 0, 0], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>> -> tensor<16x32x32x3xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 9], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : tensor<16x32x32x3xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_6 {
    flow.executable.export public @main_dispatch_6_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_6_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x3xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x3xf32>> -> tensor<16x32x32x3xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 12], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : tensor<16x32x32x3xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_7 {
    flow.executable.export public @main_dispatch_7_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_7_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 2, 0], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>> -> tensor<16x32x32x3xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 15], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : tensor<16x32x32x3xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_8 {
    flow.executable.export public @main_dispatch_8_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_8_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 0, 0], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>> -> tensor<16x32x32x3xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 18], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : tensor<16x32x32x3xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>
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
      func.func @main_dispatch_9_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 1, 0], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>> -> tensor<16x32x32x3xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 21], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : tensor<16x32x32x3xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_10 {
    flow.executable.export public @main_dispatch_10_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_10_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 2, 0], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x3xf32>> -> tensor<16x32x32x3xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 24], sizes = [16, 32, 32, 3], strides = [1, 1, 1, 1] : tensor<16x32x32x3xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x27xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_11 {
    flow.executable.export public @main_dispatch_11_matmul_16384x16x27_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_11_matmul_16384x16x27_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x27xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<27x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16384, 27], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x27xf32>> -> tensor<16384x27xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [27, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<27x16xf32>> -> tensor<27x16xf32>
        %2 = tensor.empty() : tensor<16384x16xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16384x16xf32>) -> tensor<16384x16xf32>
        %4 = linalg.matmul ins(%0, %1 : tensor<16384x27xf32>, tensor<27x16xf32>) outs(%3 : tensor<16384x16xf32>) -> tensor<16384x16xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [16384, 16], strides = [1, 1] : tensor<16384x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_12 {
    flow.executable.export public @main_dispatch_12_elementwise_262144_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_12_elementwise_262144_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>) {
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
  flow.executable private @main_dispatch_13 {
    flow.executable.export public @main_dispatch_13_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_13_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 1, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>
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
      func.func @main_dispatch_14_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_15 {
    flow.executable.export public @main_dispatch_15_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_15_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 1, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 16], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>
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
      func.func @main_dispatch_16_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 2, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 32], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_17 {
    flow.executable.export public @main_dispatch_17_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_17_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 48], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>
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
      func.func @main_dispatch_18_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 64], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_19 {
    flow.executable.export public @main_dispatch_19_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_19_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 2, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 80], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_20 {
    flow.executable.export public @main_dispatch_20_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_20_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 96], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>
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
      func.func @main_dispatch_21_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 1, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 112], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_22 {
    flow.executable.export public @main_dispatch_22_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_22_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 2, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 128], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_23 {
    flow.executable.export public @main_dispatch_23_matmul_16384x16x144_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_23_matmul_16384x16x144_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<144x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16384, 144], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x144xf32>> -> tensor<16384x144xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [144, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<144x16xf32>> -> tensor<144x16xf32>
        %2 = tensor.empty() : tensor<16384x16xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16384x16xf32>) -> tensor<16384x16xf32>
        %4 = linalg.matmul ins(%0, %1 : tensor<16384x144xf32>, tensor<144x16xf32>) outs(%3 : tensor<16384x16xf32>) -> tensor<16384x16xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [16384, 16], strides = [1, 1] : tensor<16384x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_35 {
    flow.executable.export public @main_dispatch_35_matmul_16384x16x144_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_35_matmul_16384x16x144_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<144x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x16xf32>>, %arg4: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16384, 144], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x144xf32>> -> tensor<16384x144xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [144, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<144x16xf32>> -> tensor<144x16xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0], sizes = [16384, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x16xf32>> -> tensor<16384x16xf32>
        %3 = tensor.empty() : tensor<16384x16xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<16384x16xf32>) -> tensor<16384x16xf32>
        %5 = linalg.matmul ins(%0, %1 : tensor<16384x144xf32>, tensor<144x16xf32>) outs(%4 : tensor<16384x16xf32>) -> tensor<16384x16xf32>
        %6:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%2, %5 : tensor<16384x16xf32>, tensor<16384x16xf32>) outs(%3, %3 : tensor<16384x16xf32>, tensor<16384x16xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32, %out_1: f32):
          %7 = arith.addf %in, %in_0 : f32
          %8 = arith.maximumf %7, %cst : f32
          linalg.yield %7, %8 : f32, f32
        } -> (tensor<16384x16xf32>, tensor<16384x16xf32>)
        iree_tensor_ext.dispatch.tensor.store %6#0, %arg3, offsets = [0, 0], sizes = [16384, 16], strides = [1, 1] : tensor<16384x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x16xf32>>
        iree_tensor_ext.dispatch.tensor.store %6#1, %arg4, offsets = [0, 0], sizes = [16384, 16], strides = [1, 1] : tensor<16384x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_36 {
    flow.executable.export public @main_dispatch_36_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_36_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_37 {
    flow.executable.export public @main_dispatch_37_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_37_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_38 {
    flow.executable.export public @main_dispatch_38_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_38_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_39 {
    flow.executable.export public @main_dispatch_39_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_39_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 1, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 16], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_40 {
    flow.executable.export public @main_dispatch_40_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_40_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 2, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 32], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_41 {
    flow.executable.export public @main_dispatch_41_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_41_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 48], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_42 {
    flow.executable.export public @main_dispatch_42_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_42_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 1, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 64], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_43 {
    flow.executable.export public @main_dispatch_43_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_43_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 2, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 80], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_44 {
    flow.executable.export public @main_dispatch_44_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_44_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 96], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>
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
      func.func @main_dispatch_45_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 1, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 112], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_46 {
    flow.executable.export public @main_dispatch_46_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_46_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 2, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 128], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_47 {
    flow.executable.export public @main_dispatch_47_matmul_4096x32x144_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_47_matmul_4096x32x144_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<144x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [4096, 144], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x144xf32>> -> tensor<4096x144xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [144, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<144x32xf32>> -> tensor<144x32xf32>
        %2 = tensor.empty() : tensor<4096x32xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<4096x32xf32>) -> tensor<4096x32xf32>
        %4 = linalg.matmul ins(%0, %1 : tensor<4096x144xf32>, tensor<144x32xf32>) outs(%3 : tensor<4096x32xf32>) -> tensor<4096x32xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [4096, 32], strides = [1, 1] : tensor<4096x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_48 {
    flow.executable.export public @main_dispatch_48_elementwise_131072_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_48_elementwise_131072_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>) {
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
  flow.executable private @main_dispatch_49 {
    flow.executable.export public @main_dispatch_49_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_49_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 1, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_50 {
    flow.executable.export public @main_dispatch_50_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_50_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_51 {
    flow.executable.export public @main_dispatch_51_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_51_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 1, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 32], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_52 {
    flow.executable.export public @main_dispatch_52_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_52_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 2, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 64], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_53 {
    flow.executable.export public @main_dispatch_53_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_53_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 96], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_54 {
    flow.executable.export public @main_dispatch_54_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_54_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 128], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_55 {
    flow.executable.export public @main_dispatch_55_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_55_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 2, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 160], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_56 {
    flow.executable.export public @main_dispatch_56_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_56_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 192], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_57 {
    flow.executable.export public @main_dispatch_57_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_57_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 1, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 224], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_58 {
    flow.executable.export public @main_dispatch_58_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_58_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 2, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 256], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_59 {
    flow.executable.export public @main_dispatch_59_matmul_4096x32x288_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_59_matmul_4096x32x288_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<288x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [4096, 288], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x288xf32>> -> tensor<4096x288xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [288, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<288x32xf32>> -> tensor<288x32xf32>
        %2 = tensor.empty() : tensor<4096x32xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<4096x32xf32>) -> tensor<4096x32xf32>
        %4 = linalg.matmul ins(%0, %1 : tensor<4096x288xf32>, tensor<288x32xf32>) outs(%3 : tensor<4096x32xf32>) -> tensor<4096x32xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [4096, 32], strides = [1, 1] : tensor<4096x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_60 {
    flow.executable.export public @main_dispatch_60_matmul_4096x32x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_60_matmul_4096x32x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x32xf32>>, %arg4: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [4096, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x16xf32>> -> tensor<4096x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [16, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32xf32>> -> tensor<16x32xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0], sizes = [4096, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>> -> tensor<4096x32xf32>
        %3 = tensor.empty() : tensor<4096x32xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<4096x32xf32>) -> tensor<4096x32xf32>
        %5 = linalg.matmul ins(%0, %1 : tensor<4096x16xf32>, tensor<16x32xf32>) outs(%4 : tensor<4096x32xf32>) -> tensor<4096x32xf32>
        %6:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%5, %2 : tensor<4096x32xf32>, tensor<4096x32xf32>) outs(%3, %3 : tensor<4096x32xf32>, tensor<4096x32xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32, %out_1: f32):
          %7 = arith.addf %in, %in_0 : f32
          %8 = arith.maximumf %7, %cst : f32
          linalg.yield %7, %8 : f32, f32
        } -> (tensor<4096x32xf32>, tensor<4096x32xf32>)
        iree_tensor_ext.dispatch.tensor.store %6#0, %arg3, offsets = [0, 0], sizes = [4096, 32], strides = [1, 1] : tensor<4096x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x32xf32>>
        iree_tensor_ext.dispatch.tensor.store %6#1, %arg4, offsets = [0, 0], sizes = [4096, 32], strides = [1, 1] : tensor<4096x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x32xf32>>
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
      func.func @main_dispatch_61_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x8x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x8x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_62 {
    flow.executable.export public @main_dispatch_62_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_62_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_63 {
    flow.executable.export public @main_dispatch_63_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_63_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_64 {
    flow.executable.export public @main_dispatch_64_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_64_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 1, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 32], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_65 {
    flow.executable.export public @main_dispatch_65_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_65_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 2, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 64], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_66 {
    flow.executable.export public @main_dispatch_66_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_66_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 96], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_67 {
    flow.executable.export public @main_dispatch_67_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_67_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 1, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 128], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_68 {
    flow.executable.export public @main_dispatch_68_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_68_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 2, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 160], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_69 {
    flow.executable.export public @main_dispatch_69_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_69_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 192], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_70 {
    flow.executable.export public @main_dispatch_70_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_70_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 1, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 224], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_71 {
    flow.executable.export public @main_dispatch_71_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_71_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 2, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 256], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_72 {
    flow.executable.export public @main_dispatch_72_matmul_1024x64x288_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_72_matmul_1024x64x288_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<288x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [1024, 288], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x288xf32>> -> tensor<1024x288xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [288, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<288x64xf32>> -> tensor<288x64xf32>
        %2 = tensor.empty() : tensor<1024x64xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<1024x64xf32>) -> tensor<1024x64xf32>
        %4 = linalg.matmul ins(%0, %1 : tensor<1024x288xf32>, tensor<288x64xf32>) outs(%3 : tensor<1024x64xf32>) -> tensor<1024x64xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_73 {
    flow.executable.export public @main_dispatch_73_elementwise_65536_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_73_elementwise_65536_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<65536xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<65536xf32>>) {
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
  flow.executable private @main_dispatch_74 {
    flow.executable.export public @main_dispatch_74_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_74_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 1, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_75 {
    flow.executable.export public @main_dispatch_75_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_75_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_76 {
    flow.executable.export public @main_dispatch_76_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_76_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 1, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 64], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_77 {
    flow.executable.export public @main_dispatch_77_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_77_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 2, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 128], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_78 {
    flow.executable.export public @main_dispatch_78_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_78_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 192], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_79 {
    flow.executable.export public @main_dispatch_79_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_79_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x64xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 256], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_80 {
    flow.executable.export public @main_dispatch_80_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_80_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 2, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 320], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_81 {
    flow.executable.export public @main_dispatch_81_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_81_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 384], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_82 {
    flow.executable.export public @main_dispatch_82_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_82_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 1, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 448], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_83 {
    flow.executable.export public @main_dispatch_83_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_83_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 2, 2, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 512], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x8x8x576xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_84 {
    flow.executable.export public @main_dispatch_84_matmul_1024x64x576_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_84_matmul_1024x64x576_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x576xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<576x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [1024, 576], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x576xf32>> -> tensor<1024x576xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [576, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576x64xf32>> -> tensor<576x64xf32>
        %2 = tensor.empty() : tensor<1024x64xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<1024x64xf32>) -> tensor<1024x64xf32>
        %4 = linalg.matmul ins(%0, %1 : tensor<1024x576xf32>, tensor<576x64xf32>) outs(%3 : tensor<1024x64xf32>) -> tensor<1024x64xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_85 {
    flow.executable.export public @main_dispatch_85_matmul_1024x64x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_85_matmul_1024x64x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [1024, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x32xf32>> -> tensor<1024x32xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [32, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>> -> tensor<32x64xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
        %3 = tensor.empty() : tensor<1024x64xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<1024x64xf32>) -> tensor<1024x64xf32>
        %5 = linalg.matmul ins(%0, %1 : tensor<1024x32xf32>, tensor<32x64xf32>) outs(%4 : tensor<1024x64xf32>) -> tensor<1024x64xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%5, %2 : tensor<1024x64xf32>, tensor<1024x64xf32>) outs(%3 : tensor<1024x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %7 = arith.addf %in, %in_0 : f32
          linalg.yield %7 : f32
        } -> tensor<1024x64xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg3, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : tensor<1024x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_86 {
    flow.executable.export public @main_dispatch_86_reduction_16x64x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_86_reduction_16x64x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64xf32>>) {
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
  flow.executable private @main_dispatch_87 {
    flow.executable.export public @main_dispatch_87_matmul_16x10x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_87_matmul_16x10x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>) {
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
  flow.executable private @main_dispatch_88 {
    flow.executable.export public @main_dispatch_88_reduction_16x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_88_reduction_16x10_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>) {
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
  flow.executable private @main_dispatch_89 {
    flow.executable.export public @main_dispatch_89_reduction_16x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_89_reduction_16x10_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>) {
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
  flow.executable private @main_dispatch_90 {
    flow.executable.export public @main_dispatch_90_elementwise_16x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_90_elementwise_16x10_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>) {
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
  flow.executable private @main_dispatch_91 {
    flow.executable.export public @main_dispatch_91_elementwise_broadcast_16x10_i32xf32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_91_elementwise_broadcast_16x10_i32xf32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>) {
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
  flow.executable private @main_dispatch_92 {
    flow.executable.export public @main_dispatch_92_matvec_like_16x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_92_matvec_like_16x10_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16xf32>>) {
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
  flow.executable private @main_dispatch_93 {
    flow.executable.export public @main_dispatch_93_reduction_16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_93_reduction_16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>) {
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
  flow.executable private @main_dispatch_94 {
    flow.executable.export public @main_dispatch_94_elementwise workgroups() -> (index, index, index) {
      %c1 = arith.constant 1 : index
      flow.return %c1, %c1, %c1 : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_94_elementwise(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<f32>>) {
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
  flow.executable private @main_dispatch_95 {
    flow.executable.export public @main_dispatch_95_elementwise_160_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_95_elementwise_160_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<f32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<160xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<160xf32>>) {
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
  flow.executable private @main_dispatch_96 {
    flow.executable.export public @main_dispatch_96_reduction_16x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_96_reduction_16x10_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x10xf32>>) {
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
  flow.executable private @main_dispatch_97 {
    flow.executable.export public @main_dispatch_97_matmul_10x64x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_97_matmul_10x64x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x10xf32>>) {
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
  flow.executable private @main_dispatch_98 {
    flow.executable.export public @main_dispatch_98_matmul_16x64x10_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_98_matmul_16x64x10_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x10xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64xf32>>) {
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
  flow.executable private @main_dispatch_99 {
    flow.executable.export public @main_dispatch_99_elementwise_16x64x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_99_elementwise_16x64x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x64x64xf32>>) {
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
  flow.executable private @main_dispatch_100 {
    flow.executable.export public @main_dispatch_100_matmul_64x576x1024_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_100_matmul_64x576x1024_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x576xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<576x64xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [1024, 576], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x576xf32>> -> tensor<1024x576xf32>
        %2 = tensor.empty() : tensor<576x64xf32>
        %3 = tensor.empty() : tensor<64x576xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<64x576xf32>) -> tensor<64x576xf32>
        %5 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<1024x64xf32>, tensor<1024x576xf32>) outs(%4 : tensor<64x576xf32>) -> tensor<64x576xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<64x576xf32>) outs(%2 : tensor<576x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<576x64xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0], sizes = [576, 64], strides = [1, 1] : tensor<576x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<576x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_101 {
    flow.executable.export public @main_dispatch_101_matmul_1024x576x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_101_matmul_1024x576x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<576x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x576xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [576, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<576x64xf32>> -> tensor<576x64xf32>
        %2 = tensor.empty() : tensor<1024x576xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<1024x576xf32>) -> tensor<1024x576xf32>
        %4 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<1024x64xf32>, tensor<576x64xf32>) outs(%3 : tensor<1024x576xf32>) -> tensor<1024x576xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [1024, 576], strides = [1, 1] : tensor<1024x576xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x576xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_102 {
    flow.executable.export public @main_dispatch_102_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_102_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 512], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 2, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_103 {
    flow.executable.export public @main_dispatch_103_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_103_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 448], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 1, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_104 {
    flow.executable.export public @main_dispatch_104_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_104_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 384], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_105 {
    flow.executable.export public @main_dispatch_105_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_105_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 320], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 2, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_106 {
    flow.executable.export public @main_dispatch_106_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_106_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 256], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 1, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_107 {
    flow.executable.export public @main_dispatch_107_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_107_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 192], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_108 {
    flow.executable.export public @main_dispatch_108_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_108_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 128], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 2, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_109 {
    flow.executable.export public @main_dispatch_109_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_109_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 64], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 1, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_110 {
    flow.executable.export public @main_dispatch_110_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_110_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x576xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x10x10x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_111 {
    flow.executable.export public @main_dispatch_111_elementwise_16x10x10x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_111_elementwise_16x10x10x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg4: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg5: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg6: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg7: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg8: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>>, %arg9: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x11x11x64xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 10, 10, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x10x10x64xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 10, 10, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x10x10x64xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0, 0], sizes = [16, 10, 10, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x10x10x64xf32>
        %3 = iree_tensor_ext.dispatch.tensor.load %arg3, offsets = [0, 0, 0, 0], sizes = [16, 10, 10, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x10x10x64xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %arg4, offsets = [0, 0, 0, 0], sizes = [16, 10, 10, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x10x10x64xf32>
        %5 = iree_tensor_ext.dispatch.tensor.load %arg5, offsets = [0, 0, 0, 0], sizes = [16, 10, 10, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x10x10x64xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %arg6, offsets = [0, 0, 0, 0], sizes = [16, 10, 10, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x10x10x64xf32>
        %7 = iree_tensor_ext.dispatch.tensor.load %arg7, offsets = [0, 0, 0, 0], sizes = [16, 10, 10, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x10x10x64xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %arg8, offsets = [0, 0, 0, 0], sizes = [16, 10, 10, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x10x10x64xf32>> -> tensor<16x10x10x64xf32>
        %9 = tensor.empty() : tensor<16x10x10x64xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%0, %1, %2, %3, %4, %5, %6, %7, %8 : tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>) outs(%9 : tensor<16x10x10x64xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %in_2: f32, %in_3: f32, %in_4: f32, %in_5: f32, %in_6: f32, %in_7: f32, %out: f32):
          %11 = arith.addf %in, %in_0 : f32
          %12 = arith.addf %11, %in_1 : f32
          %13 = arith.addf %12, %in_2 : f32
          %14 = arith.addf %13, %in_3 : f32
          %15 = arith.addf %14, %in_4 : f32
          %16 = arith.addf %15, %in_5 : f32
          %17 = arith.addf %16, %in_6 : f32
          %18 = arith.addf %17, %in_7 : f32
          linalg.yield %18 : f32
        } -> tensor<16x10x10x64xf32>
        iree_tensor_ext.dispatch.tensor.store %10, %arg9, offsets = [0, 0, 0, 0], sizes = [16, 10, 10, 64], strides = [1, 1, 1, 1] : tensor<16x10x10x64xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x11x11x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_112 {
    flow.executable.export public @main_dispatch_112_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_112_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x11x11x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x8x64xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 1, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x11x11x64xf32>> -> tensor<16x8x8x64xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 64], strides = [1, 1, 1, 1] : tensor<16x8x8x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x8x8x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_113 {
    flow.executable.export public @main_dispatch_113_elementwise_65536_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_113_elementwise_65536_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<65536xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<65536xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<65536xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [65536], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<65536xf32>> -> tensor<65536xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0], sizes = [65536], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<65536xf32>> -> tensor<65536xf32>
        %2 = tensor.empty() : tensor<65536xf32>
        %3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%0, %1 : tensor<65536xf32>, tensor<65536xf32>) outs(%2 : tensor<65536xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %4 = arith.cmpf ogt, %in, %cst : f32
          %5 = arith.select %4, %in_0, %cst : f32
          linalg.yield %5 : f32
        } -> tensor<65536xf32>
        iree_tensor_ext.dispatch.tensor.store %3, %arg2, offsets = [0], sizes = [65536], strides = [1] : tensor<65536xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<65536xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_114 {
    flow.executable.export public @main_dispatch_114_matmul_64x288x1024_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_114_matmul_64x288x1024_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x288xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<288x64xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [1024, 288], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x288xf32>> -> tensor<1024x288xf32>
        %2 = tensor.empty() : tensor<288x64xf32>
        %3 = tensor.empty() : tensor<64x288xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<64x288xf32>) -> tensor<64x288xf32>
        %5 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<1024x64xf32>, tensor<1024x288xf32>) outs(%4 : tensor<64x288xf32>) -> tensor<64x288xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<64x288xf32>) outs(%2 : tensor<288x64xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<288x64xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0], sizes = [288, 64], strides = [1, 1] : tensor<288x64xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<288x64xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_115 {
    flow.executable.export public @main_dispatch_115_matmul_1024x288x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_115_matmul_1024x288x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<288x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x288xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [1024, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>> -> tensor<1024x64xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [288, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<288x64xf32>> -> tensor<288x64xf32>
        %2 = tensor.empty() : tensor<1024x288xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<1024x288xf32>) -> tensor<1024x288xf32>
        %4 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<1024x64xf32>, tensor<288x64xf32>) outs(%3 : tensor<1024x288xf32>) -> tensor<1024x288xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [1024, 288], strides = [1, 1] : tensor<1024x288xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_116 {
    flow.executable.export public @main_dispatch_116_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_116_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 256], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 2, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_117 {
    flow.executable.export public @main_dispatch_117_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_117_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 224], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 1, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_118 {
    flow.executable.export public @main_dispatch_118_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_118_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 192], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_119 {
    flow.executable.export public @main_dispatch_119_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_119_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 160], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 2, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_120 {
    flow.executable.export public @main_dispatch_120_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_120_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 128], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 1, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_121 {
    flow.executable.export public @main_dispatch_121_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_121_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 96], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_122 {
    flow.executable.export public @main_dispatch_122_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_122_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 64], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 2, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_123 {
    flow.executable.export public @main_dispatch_123_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_123_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 32], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 1, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_124 {
    flow.executable.export public @main_dispatch_124_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_124_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x288xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x17x17x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_125 {
    flow.executable.export public @main_dispatch_125_elementwise_16x17x17x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_125_elementwise_16x17x17x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg4: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg5: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg6: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg7: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg8: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>>, %arg9: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 17, 17, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x17x17x32xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 17, 17, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x17x17x32xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0, 0], sizes = [16, 17, 17, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x17x17x32xf32>
        %3 = iree_tensor_ext.dispatch.tensor.load %arg3, offsets = [0, 0, 0, 0], sizes = [16, 17, 17, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x17x17x32xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %arg4, offsets = [0, 0, 0, 0], sizes = [16, 17, 17, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x17x17x32xf32>
        %5 = iree_tensor_ext.dispatch.tensor.load %arg5, offsets = [0, 0, 0, 0], sizes = [16, 17, 17, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x17x17x32xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %arg6, offsets = [0, 0, 0, 0], sizes = [16, 17, 17, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x17x17x32xf32>
        %7 = iree_tensor_ext.dispatch.tensor.load %arg7, offsets = [0, 0, 0, 0], sizes = [16, 17, 17, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x17x17x32xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %arg8, offsets = [0, 0, 0, 0], sizes = [16, 17, 17, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x17x17x32xf32>> -> tensor<16x17x17x32xf32>
        %9 = tensor.empty() : tensor<16x17x17x32xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%0, %1, %2, %3, %4, %5, %6, %7, %8 : tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>) outs(%9 : tensor<16x17x17x32xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %in_2: f32, %in_3: f32, %in_4: f32, %in_5: f32, %in_6: f32, %in_7: f32, %out: f32):
          %11 = arith.addf %in, %in_0 : f32
          %12 = arith.addf %11, %in_1 : f32
          %13 = arith.addf %12, %in_2 : f32
          %14 = arith.addf %13, %in_3 : f32
          %15 = arith.addf %14, %in_4 : f32
          %16 = arith.addf %15, %in_5 : f32
          %17 = arith.addf %16, %in_6 : f32
          %18 = arith.addf %17, %in_7 : f32
          linalg.yield %18 : f32
        } -> tensor<16x17x17x32xf32>
        iree_tensor_ext.dispatch.tensor.store %10, %arg9, offsets = [0, 0, 0, 0], sizes = [16, 17, 17, 32], strides = [1, 1, 1, 1] : tensor<16x17x17x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_126 {
    flow.executable.export public @main_dispatch_126_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_126_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_127 {
    flow.executable.export public @main_dispatch_127_transpose_1024x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_127_transpose_1024x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<64x1024xf32>>) {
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
  flow.executable private @main_dispatch_128 {
    flow.executable.export public @main_dispatch_128_matmul_64x32x1024_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_128_matmul_64x32x1024_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<64x1024xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x64xf32>>) {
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
  flow.executable private @main_dispatch_129 {
    flow.executable.export public @main_dispatch_129_matmul_1024x32x64_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_129_matmul_1024x32x64_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<1024x64xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x64xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1024x32xf32>>) {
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
  flow.executable private @main_dispatch_130 {
    flow.executable.export public @main_dispatch_130_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_130_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x8x8x32xf32>> -> tensor<16x8x8x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 8, 8, 32], strides = [1, 2, 2, 1] : tensor<16x8x8x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x16x16x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_131 {
    flow.executable.export public @main_dispatch_131_elementwise_131072_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_131_elementwise_131072_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [131072], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>> -> tensor<131072xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0], sizes = [131072], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>> -> tensor<131072xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0], sizes = [131072], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>> -> tensor<131072xf32>
        %3 = tensor.empty() : tensor<131072xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%0, %1, %2 : tensor<131072xf32>, tensor<131072xf32>, tensor<131072xf32>) outs(%3 : tensor<131072xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
          %5 = arith.addf %in_0, %in_1 : f32
          %6 = arith.cmpf ogt, %in, %cst : f32
          %7 = arith.select %6, %5, %cst : f32
          linalg.yield %7 : f32
        } -> tensor<131072xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg3, offsets = [0], sizes = [131072], strides = [1] : tensor<131072xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_132 {
    flow.executable.export public @main_dispatch_132_matmul_32x288x4096_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_132_matmul_32x288x4096_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x288xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<288x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [4096, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>> -> tensor<4096x32xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [4096, 288], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x288xf32>> -> tensor<4096x288xf32>
        %2 = tensor.empty() : tensor<288x32xf32>
        %3 = tensor.empty() : tensor<32x288xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<32x288xf32>) -> tensor<32x288xf32>
        %5 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<4096x32xf32>, tensor<4096x288xf32>) outs(%4 : tensor<32x288xf32>) -> tensor<32x288xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<32x288xf32>) outs(%2 : tensor<288x32xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<288x32xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0], sizes = [288, 32], strides = [1, 1] : tensor<288x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<288x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_133 {
    flow.executable.export public @main_dispatch_133_matmul_4096x288x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_133_matmul_4096x288x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<288x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x288xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [4096, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>> -> tensor<4096x32xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [288, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<288x32xf32>> -> tensor<288x32xf32>
        %2 = tensor.empty() : tensor<4096x288xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<4096x288xf32>) -> tensor<4096x288xf32>
        %4 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<4096x32xf32>, tensor<288x32xf32>) outs(%3 : tensor<4096x288xf32>) -> tensor<4096x288xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [4096, 288], strides = [1, 1] : tensor<4096x288xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x288xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_134 {
    flow.executable.export public @main_dispatch_134_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_134_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 256], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 2, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_135 {
    flow.executable.export public @main_dispatch_135_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_135_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 224], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 1, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_136 {
    flow.executable.export public @main_dispatch_136_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_136_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 192], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_137 {
    flow.executable.export public @main_dispatch_137_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_137_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 160], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 2, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_138 {
    flow.executable.export public @main_dispatch_138_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_138_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 128], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 1, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_139 {
    flow.executable.export public @main_dispatch_139_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_139_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 96], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_140 {
    flow.executable.export public @main_dispatch_140_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_140_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 64], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 2, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_141 {
    flow.executable.export public @main_dispatch_141_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_141_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 32], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 1, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_142 {
    flow.executable.export public @main_dispatch_142_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_142_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x288xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x18x18x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_143 {
    flow.executable.export public @main_dispatch_143_elementwise_16x18x18x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_143_elementwise_16x18x18x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg4: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg5: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg6: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg7: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg8: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>>, %arg9: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x19x19x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 18, 18, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x18x18x32xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 18, 18, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x18x18x32xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0, 0], sizes = [16, 18, 18, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x18x18x32xf32>
        %3 = iree_tensor_ext.dispatch.tensor.load %arg3, offsets = [0, 0, 0, 0], sizes = [16, 18, 18, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x18x18x32xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %arg4, offsets = [0, 0, 0, 0], sizes = [16, 18, 18, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x18x18x32xf32>
        %5 = iree_tensor_ext.dispatch.tensor.load %arg5, offsets = [0, 0, 0, 0], sizes = [16, 18, 18, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x18x18x32xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %arg6, offsets = [0, 0, 0, 0], sizes = [16, 18, 18, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x18x18x32xf32>
        %7 = iree_tensor_ext.dispatch.tensor.load %arg7, offsets = [0, 0, 0, 0], sizes = [16, 18, 18, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x18x18x32xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %arg8, offsets = [0, 0, 0, 0], sizes = [16, 18, 18, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x18x18x32xf32>> -> tensor<16x18x18x32xf32>
        %9 = tensor.empty() : tensor<16x18x18x32xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%0, %1, %2, %3, %4, %5, %6, %7, %8 : tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>) outs(%9 : tensor<16x18x18x32xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %in_2: f32, %in_3: f32, %in_4: f32, %in_5: f32, %in_6: f32, %in_7: f32, %out: f32):
          %11 = arith.addf %in, %in_0 : f32
          %12 = arith.addf %11, %in_1 : f32
          %13 = arith.addf %12, %in_2 : f32
          %14 = arith.addf %13, %in_3 : f32
          %15 = arith.addf %14, %in_4 : f32
          %16 = arith.addf %15, %in_5 : f32
          %17 = arith.addf %16, %in_6 : f32
          %18 = arith.addf %17, %in_7 : f32
          linalg.yield %18 : f32
        } -> tensor<16x18x18x32xf32>
        iree_tensor_ext.dispatch.tensor.store %10, %arg9, offsets = [0, 0, 0, 0], sizes = [16, 18, 18, 32], strides = [1, 1, 1, 1] : tensor<16x18x18x32xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x19x19x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_144 {
    flow.executable.export public @main_dispatch_144_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_144_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x19x19x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x32xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 1, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x19x19x32xf32>> -> tensor<16x16x16x32xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 32], strides = [1, 1, 1, 1] : tensor<16x16x16x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x16x16x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_145 {
    flow.executable.export public @main_dispatch_145_elementwise_131072_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_145_elementwise_131072_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [131072], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>> -> tensor<131072xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0], sizes = [131072], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<131072xf32>> -> tensor<131072xf32>
        %2 = tensor.empty() : tensor<131072xf32>
        %3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%0, %1 : tensor<131072xf32>, tensor<131072xf32>) outs(%2 : tensor<131072xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %4 = arith.cmpf ogt, %in, %cst : f32
          %5 = arith.select %4, %in_0, %cst : f32
          linalg.yield %5 : f32
        } -> tensor<131072xf32>
        iree_tensor_ext.dispatch.tensor.store %3, %arg2, offsets = [0], sizes = [131072], strides = [1] : tensor<131072xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<131072xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_146 {
    flow.executable.export public @main_dispatch_146_matmul_32x144x4096_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_146_matmul_32x144x4096_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x144xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<144x32xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [4096, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>> -> tensor<4096x32xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [4096, 144], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x144xf32>> -> tensor<4096x144xf32>
        %2 = tensor.empty() : tensor<144x32xf32>
        %3 = tensor.empty() : tensor<32x144xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<32x144xf32>) -> tensor<32x144xf32>
        %5 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<4096x32xf32>, tensor<4096x144xf32>) outs(%4 : tensor<32x144xf32>) -> tensor<32x144xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<32x144xf32>) outs(%2 : tensor<144x32xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<144x32xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0], sizes = [144, 32], strides = [1, 1] : tensor<144x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<144x32xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_147 {
    flow.executable.export public @main_dispatch_147_matmul_4096x144x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_147_matmul_4096x144x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<144x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x144xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [4096, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>> -> tensor<4096x32xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [144, 32], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<144x32xf32>> -> tensor<144x32xf32>
        %2 = tensor.empty() : tensor<4096x144xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<4096x144xf32>) -> tensor<4096x144xf32>
        %4 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<4096x32xf32>, tensor<144x32xf32>) outs(%3 : tensor<4096x144xf32>) -> tensor<4096x144xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [4096, 144], strides = [1, 1] : tensor<4096x144xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_148 {
    flow.executable.export public @main_dispatch_148_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_148_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 128], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 2, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_149 {
    flow.executable.export public @main_dispatch_149_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_149_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 112], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 1, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_150 {
    flow.executable.export public @main_dispatch_150_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_150_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 96], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_151 {
    flow.executable.export public @main_dispatch_151_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_151_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 80], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 2, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_152 {
    flow.executable.export public @main_dispatch_152_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_152_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 64], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 1, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_153 {
    flow.executable.export public @main_dispatch_153_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_153_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 48], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_154 {
    flow.executable.export public @main_dispatch_154_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_154_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 32], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 2, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_155 {
    flow.executable.export public @main_dispatch_155_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_155_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 16], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 1, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_156 {
    flow.executable.export public @main_dispatch_156_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_156_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x144xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x33x33x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_157 {
    flow.executable.export public @main_dispatch_157_elementwise_16x33x33x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_157_elementwise_16x33x33x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg4: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg5: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg6: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg7: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg8: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>>, %arg9: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 33, 33, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x33x33x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 33, 33, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x33x33x16xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0, 0], sizes = [16, 33, 33, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x33x33x16xf32>
        %3 = iree_tensor_ext.dispatch.tensor.load %arg3, offsets = [0, 0, 0, 0], sizes = [16, 33, 33, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x33x33x16xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %arg4, offsets = [0, 0, 0, 0], sizes = [16, 33, 33, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x33x33x16xf32>
        %5 = iree_tensor_ext.dispatch.tensor.load %arg5, offsets = [0, 0, 0, 0], sizes = [16, 33, 33, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x33x33x16xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %arg6, offsets = [0, 0, 0, 0], sizes = [16, 33, 33, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x33x33x16xf32>
        %7 = iree_tensor_ext.dispatch.tensor.load %arg7, offsets = [0, 0, 0, 0], sizes = [16, 33, 33, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x33x33x16xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %arg8, offsets = [0, 0, 0, 0], sizes = [16, 33, 33, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x33x33x16xf32>> -> tensor<16x33x33x16xf32>
        %9 = tensor.empty() : tensor<16x33x33x16xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%0, %1, %2, %3, %4, %5, %6, %7, %8 : tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>) outs(%9 : tensor<16x33x33x16xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %in_2: f32, %in_3: f32, %in_4: f32, %in_5: f32, %in_6: f32, %in_7: f32, %out: f32):
          %11 = arith.addf %in, %in_0 : f32
          %12 = arith.addf %11, %in_1 : f32
          %13 = arith.addf %12, %in_2 : f32
          %14 = arith.addf %13, %in_3 : f32
          %15 = arith.addf %14, %in_4 : f32
          %16 = arith.addf %15, %in_5 : f32
          %17 = arith.addf %16, %in_6 : f32
          %18 = arith.addf %17, %in_7 : f32
          linalg.yield %18 : f32
        } -> tensor<16x33x33x16xf32>
        iree_tensor_ext.dispatch.tensor.store %10, %arg9, offsets = [0, 0, 0, 0], sizes = [16, 33, 33, 16], strides = [1, 1, 1, 1] : tensor<16x33x33x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_158 {
    flow.executable.export public @main_dispatch_158_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_158_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_159 {
    flow.executable.export public @main_dispatch_159_transpose_4096x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_159_transpose_4096x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<32x4096xf32>>) {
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
  flow.executable private @main_dispatch_160 {
    flow.executable.export public @main_dispatch_160_matmul_32x16x4096_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_160_matmul_32x16x4096_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<32x4096xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32xf32>>) {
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
  flow.executable private @main_dispatch_161 {
    flow.executable.export public @main_dispatch_161_matmul_4096x16x32_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_161_matmul_4096x16x32_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<4096x32xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4096x16xf32>>) {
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
  flow.executable private @main_dispatch_162 {
    flow.executable.export public @main_dispatch_162_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_162_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x16x16x16xf32>> -> tensor<16x16x16x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 16, 16, 16], strides = [1, 2, 2, 1] : tensor<16x16x16x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x32x32x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_163 {
    flow.executable.export public @main_dispatch_163_elementwise_262144_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_163_elementwise_262144_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [262144], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>> -> tensor<262144xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0], sizes = [262144], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>> -> tensor<262144xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0], sizes = [262144], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>> -> tensor<262144xf32>
        %3 = tensor.empty() : tensor<262144xf32>
        %4 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%0, %1, %2 : tensor<262144xf32>, tensor<262144xf32>, tensor<262144xf32>) outs(%3 : tensor<262144xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %out: f32):
          %5 = arith.addf %in_0, %in_1 : f32
          %6 = arith.cmpf ogt, %in, %cst : f32
          %7 = arith.select %6, %5, %cst : f32
          linalg.yield %7 : f32
        } -> tensor<262144xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg3, offsets = [0], sizes = [262144], strides = [1] : tensor<262144xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_164 {
    flow.executable.export public @main_dispatch_164_matmul_16x144x16384_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_164_matmul_16x144x16384_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x144xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<144x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16384, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x16xf32>> -> tensor<16384x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [16384, 144], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x144xf32>> -> tensor<16384x144xf32>
        %2 = tensor.empty() : tensor<144x16xf32>
        %3 = tensor.empty() : tensor<16x144xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<16x144xf32>) -> tensor<16x144xf32>
        %5 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<16384x16xf32>, tensor<16384x144xf32>) outs(%4 : tensor<16x144xf32>) -> tensor<16x144xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<16x144xf32>) outs(%2 : tensor<144x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<144x16xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0], sizes = [144, 16], strides = [1, 1] : tensor<144x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<144x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_165 {
    flow.executable.export public @main_dispatch_165_matmul_16384x144x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_165_matmul_16384x144x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<144x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x144xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16384, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x16xf32>> -> tensor<16384x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [144, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<144x16xf32>> -> tensor<144x16xf32>
        %2 = tensor.empty() : tensor<16384x144xf32>
        %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<16384x144xf32>) -> tensor<16384x144xf32>
        %4 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<16384x16xf32>, tensor<144x16xf32>) outs(%3 : tensor<16384x144xf32>) -> tensor<16384x144xf32>
        iree_tensor_ext.dispatch.tensor.store %4, %arg2, offsets = [0, 0], sizes = [16384, 144], strides = [1, 1] : tensor<16384x144xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16384x144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_166 {
    flow.executable.export public @main_dispatch_166_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_166_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 128], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 2, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_167 {
    flow.executable.export public @main_dispatch_167_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_167_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 112], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 1, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_168 {
    flow.executable.export public @main_dispatch_168_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_168_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 96], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 2, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_169 {
    flow.executable.export public @main_dispatch_169_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_169_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 80], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 2, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_170 {
    flow.executable.export public @main_dispatch_170_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_170_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 64], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 1, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_171 {
    flow.executable.export public @main_dispatch_171_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_171_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 48], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 1, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_172 {
    flow.executable.export public @main_dispatch_172_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_172_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 32], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 2, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_173 {
    flow.executable.export public @main_dispatch_173_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_173_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 16], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 1, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_174 {
    flow.executable.export public @main_dispatch_174_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_174_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x32x32x144xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x34x34x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_175 {
    flow.executable.export public @main_dispatch_175_elementwise_16x34x34x16_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_175_elementwise_16x34x34x16_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg4: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg5: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg6: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg7: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg8: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>>, %arg9: !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x35x35x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x34x34x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x34x34x16xf32>
        %2 = iree_tensor_ext.dispatch.tensor.load %arg2, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x34x34x16xf32>
        %3 = iree_tensor_ext.dispatch.tensor.load %arg3, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x34x34x16xf32>
        %4 = iree_tensor_ext.dispatch.tensor.load %arg4, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x34x34x16xf32>
        %5 = iree_tensor_ext.dispatch.tensor.load %arg5, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x34x34x16xf32>
        %6 = iree_tensor_ext.dispatch.tensor.load %arg6, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x34x34x16xf32>
        %7 = iree_tensor_ext.dispatch.tensor.load %arg7, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x34x34x16xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %arg8, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x34x34x16xf32>> -> tensor<16x34x34x16xf32>
        %9 = tensor.empty() : tensor<16x34x34x16xf32>
        %10 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%0, %1, %2, %3, %4, %5, %6, %7, %8 : tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>) outs(%9 : tensor<16x34x34x16xf32>) {
        ^bb0(%in: f32, %in_0: f32, %in_1: f32, %in_2: f32, %in_3: f32, %in_4: f32, %in_5: f32, %in_6: f32, %in_7: f32, %out: f32):
          %11 = arith.addf %in, %in_0 : f32
          %12 = arith.addf %11, %in_1 : f32
          %13 = arith.addf %12, %in_2 : f32
          %14 = arith.addf %13, %in_3 : f32
          %15 = arith.addf %14, %in_4 : f32
          %16 = arith.addf %15, %in_5 : f32
          %17 = arith.addf %16, %in_6 : f32
          %18 = arith.addf %17, %in_7 : f32
          linalg.yield %18 : f32
        } -> tensor<16x34x34x16xf32>
        iree_tensor_ext.dispatch.tensor.store %10, %arg9, offsets = [0, 0, 0, 0], sizes = [16, 34, 34, 16], strides = [1, 1, 1, 1] : tensor<16x34x34x16xf32> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16x35x35x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_176 {
    flow.executable.export public @main_dispatch_176_slow_memcpy workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_176_slow_memcpy(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x35x35x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>) {
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 1, 1, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16x35x35x16xf32>> -> tensor<16x32x32x16xf32>
        iree_tensor_ext.dispatch.tensor.store %0, %arg1, offsets = [0, 0, 0, 0], sizes = [16, 32, 32, 16], strides = [1, 1, 1, 1] : tensor<16x32x32x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<16x32x32x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_177 {
    flow.executable.export public @main_dispatch_177_elementwise_262144_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_177_elementwise_262144_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0], sizes = [262144], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>> -> tensor<262144xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0], sizes = [262144], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<262144xf32>> -> tensor<262144xf32>
        %2 = tensor.empty() : tensor<262144xf32>
        %3 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%0, %1 : tensor<262144xf32>, tensor<262144xf32>) outs(%2 : tensor<262144xf32>) {
        ^bb0(%in: f32, %in_0: f32, %out: f32):
          %4 = arith.cmpf ogt, %in, %cst : f32
          %5 = arith.select %4, %in_0, %cst : f32
          linalg.yield %5 : f32
        } -> tensor<262144xf32>
        iree_tensor_ext.dispatch.tensor.store %3, %arg2, offsets = [0], sizes = [262144], strides = [1] : tensor<262144xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<262144xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_192 {
    flow.executable.export public @main_dispatch_192_matmul_16x27x16384_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_192_matmul_16x27x16384_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x16xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x27xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<27x16xf32>>) {
        %cst = arith.constant 0.000000e+00 : f32
        %0 = iree_tensor_ext.dispatch.tensor.load %arg0, offsets = [0, 0], sizes = [16384, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x16xf32>> -> tensor<16384x16xf32>
        %1 = iree_tensor_ext.dispatch.tensor.load %arg1, offsets = [0, 0], sizes = [16384, 27], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16384x27xf32>> -> tensor<16384x27xf32>
        %2 = tensor.empty() : tensor<27x16xf32>
        %3 = tensor.empty() : tensor<16x27xf32>
        %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<16x27xf32>) -> tensor<16x27xf32>
        %5 = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d2, d0)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%0, %1 : tensor<16384x16xf32>, tensor<16384x27xf32>) outs(%4 : tensor<16x27xf32>) -> tensor<16x27xf32>
        %6 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<16x27xf32>) outs(%2 : tensor<27x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          linalg.yield %in : f32
        } -> tensor<27x16xf32>
        iree_tensor_ext.dispatch.tensor.store %6, %arg2, offsets = [0, 0], sizes = [27, 16], strides = [1, 1] : tensor<27x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<27x16xf32>>
        return
      }
    }
  }
  flow.executable private @main_dispatch_193 {
    flow.executable.export public @main_dispatch_193_elementwise_77360_f32 workgroups() -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice()
      flow.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @main_dispatch_193_elementwise_77360_f32(%arg0: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg1: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg2: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg3: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg4: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg5: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg6: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg7: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg8: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg9: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg10: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg11: !iree_tensor_ext.dispatch.tensor<readonly:tensor<77360xf32>>, %arg12: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<77360xf32>>, %arg13: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<77360xf32>>) {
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
    %5 = flow.tensor.slice %0[%c432 for %c2304] : tensor<77360xf32> -> tensor<2304xf32>
    %6 = flow.tensor.slice %0[%c2736 for %c2304] : tensor<77360xf32> -> tensor<2304xf32>
    %7 = flow.tensor.slice %0[%c5040 for %c4608] : tensor<77360xf32> -> tensor<4608xf32>
    %8 = flow.tensor.slice %0[%c9648 for %c9216] : tensor<77360xf32> -> tensor<9216xf32>
    %9 = flow.tensor.slice %0[%c18864 for %c512] : tensor<77360xf32> -> tensor<512xf32>
    %10 = flow.tensor.slice %0[%c19376 for %c18432] : tensor<77360xf32> -> tensor<18432xf32>
    %11 = flow.tensor.slice %0[%c37808 for %c36864] : tensor<77360xf32> -> tensor<36864xf32>
    %12 = flow.tensor.slice %0[%c74672 for %c2048] : tensor<77360xf32> -> tensor<2048xf32>
    %13 = flow.tensor.slice %0[%c76720 for %c640] : tensor<77360xf32> -> tensor<640xf32>
    %14 = flow.tensor.reshape %13 : tensor<640xf32> -> tensor<64x10xf32>
    %15 = flow.tensor.reshape %2 : tensor<16x32x32x3xi8> -> tensor<49152xi8>
    %16 = flow.dispatch @main_dispatch_0::@main_dispatch_0_elementwise_49152_i8xf32(%15) : (tensor<49152xi8>) -> tensor<49152xf32>
    %17 = flow.tensor.reshape %16 : tensor<49152xf32> -> tensor<16x32x32x3xf32>
    %18 = flow.tensor.splat %cst : tensor<16x34x34x3xf32>
    %19 = flow.dispatch @main_dispatch_1::@main_dispatch_1_slow_memcpy(%17, %18) : (tensor<16x32x32x3xf32>, tensor<16x34x34x3xf32>) -> %18
    %20 = flow.tensor.empty : tensor<16x32x32x27xf32>
    %21 = flow.dispatch @main_dispatch_2::@main_dispatch_2_slow_memcpy(%19, %20) : (tensor<16x34x34x3xf32>, tensor<16x32x32x27xf32>) -> %20
    %22 = flow.dispatch @main_dispatch_3::@main_dispatch_3_slow_memcpy(%19, %21) : (tensor<16x34x34x3xf32>, tensor<16x32x32x27xf32>) -> %21
    %23 = flow.dispatch @main_dispatch_4::@main_dispatch_4_slow_memcpy(%19, %22) : (tensor<16x34x34x3xf32>, tensor<16x32x32x27xf32>) -> %22
    %24 = flow.dispatch @main_dispatch_5::@main_dispatch_5_slow_memcpy(%19, %23) : (tensor<16x34x34x3xf32>, tensor<16x32x32x27xf32>) -> %23
    %25 = flow.dispatch @main_dispatch_6::@main_dispatch_6_slow_memcpy(%17, %24) : (tensor<16x32x32x3xf32>, tensor<16x32x32x27xf32>) -> %24
    %26 = flow.dispatch @main_dispatch_7::@main_dispatch_7_slow_memcpy(%19, %25) : (tensor<16x34x34x3xf32>, tensor<16x32x32x27xf32>) -> %25
    %27 = flow.dispatch @main_dispatch_8::@main_dispatch_8_slow_memcpy(%19, %26) : (tensor<16x34x34x3xf32>, tensor<16x32x32x27xf32>) -> %26
    %28 = flow.dispatch @main_dispatch_9::@main_dispatch_9_slow_memcpy(%19, %27) : (tensor<16x34x34x3xf32>, tensor<16x32x32x27xf32>) -> %27
    %29 = flow.dispatch @main_dispatch_10::@main_dispatch_10_slow_memcpy(%19, %28) : (tensor<16x34x34x3xf32>, tensor<16x32x32x27xf32>) -> %28
    %30 = flow.tensor.reshape %29 : tensor<16x32x32x27xf32> -> tensor<16384x27xf32>
    %31 = flow.tensor.reshape %4 : tensor<432xf32> -> tensor<27x16xf32>
    %32 = flow.dispatch @main_dispatch_11::@main_dispatch_11_matmul_16384x16x27_f32(%30, %31) : (tensor<16384x27xf32>, tensor<27x16xf32>) -> tensor<16384x16xf32>
    %33 = flow.tensor.reshape %32 : tensor<16384x16xf32> -> tensor<262144xf32>
    %34 = flow.dispatch @main_dispatch_12::@main_dispatch_12_elementwise_262144_f32(%33) : (tensor<262144xf32>) -> tensor<262144xf32>
    %35 = flow.tensor.reshape %34 : tensor<262144xf32> -> tensor<16384x16xf32>
    %36 = flow.tensor.reshape %34 : tensor<262144xf32> -> tensor<16x32x32x16xf32>
    %37 = flow.tensor.splat %cst : tensor<16x34x34x16xf32>
    %38 = flow.dispatch @main_dispatch_13::@main_dispatch_13_slow_memcpy(%36, %37) : (tensor<16x32x32x16xf32>, tensor<16x34x34x16xf32>) -> %37
    %39 = flow.tensor.empty : tensor<16x32x32x144xf32>
    %40 = flow.dispatch @main_dispatch_14::@main_dispatch_14_slow_memcpy(%38, %39) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %39
    %41 = flow.dispatch @main_dispatch_15::@main_dispatch_15_slow_memcpy(%38, %40) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %40
    %42 = flow.dispatch @main_dispatch_16::@main_dispatch_16_slow_memcpy(%38, %41) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %41
    %43 = flow.dispatch @main_dispatch_17::@main_dispatch_17_slow_memcpy(%38, %42) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %42
    %44 = flow.dispatch @main_dispatch_18::@main_dispatch_18_slow_memcpy(%36, %43) : (tensor<16x32x32x16xf32>, tensor<16x32x32x144xf32>) -> %43
    %45 = flow.dispatch @main_dispatch_19::@main_dispatch_19_slow_memcpy(%38, %44) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %44
    %46 = flow.dispatch @main_dispatch_20::@main_dispatch_20_slow_memcpy(%38, %45) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %45
    %47 = flow.dispatch @main_dispatch_21::@main_dispatch_21_slow_memcpy(%38, %46) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %46
    %48 = flow.dispatch @main_dispatch_22::@main_dispatch_22_slow_memcpy(%38, %47) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %47
    %49 = flow.tensor.reshape %48 : tensor<16x32x32x144xf32> -> tensor<16384x144xf32>
    %50 = flow.tensor.reshape %5 : tensor<2304xf32> -> tensor<144x16xf32>
    %51 = flow.dispatch @main_dispatch_23::@main_dispatch_23_matmul_16384x16x144_f32(%49, %50) : (tensor<16384x144xf32>, tensor<144x16xf32>) -> tensor<16384x16xf32>
    %52 = flow.tensor.reshape %51 : tensor<16384x16xf32> -> tensor<262144xf32>
    %53 = flow.dispatch @main_dispatch_12::@main_dispatch_12_elementwise_262144_f32(%52) : (tensor<262144xf32>) -> tensor<262144xf32>
    %54 = flow.tensor.reshape %53 : tensor<262144xf32> -> tensor<16x32x32x16xf32>
    %55 = flow.dispatch @main_dispatch_13::@main_dispatch_13_slow_memcpy(%54, %37) : (tensor<16x32x32x16xf32>, tensor<16x34x34x16xf32>) -> %37
    %56 = flow.dispatch @main_dispatch_14::@main_dispatch_14_slow_memcpy(%55, %39) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %39
    %57 = flow.dispatch @main_dispatch_15::@main_dispatch_15_slow_memcpy(%55, %56) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %56
    %58 = flow.dispatch @main_dispatch_16::@main_dispatch_16_slow_memcpy(%55, %57) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %57
    %59 = flow.dispatch @main_dispatch_17::@main_dispatch_17_slow_memcpy(%55, %58) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %58
    %60 = flow.dispatch @main_dispatch_18::@main_dispatch_18_slow_memcpy(%54, %59) : (tensor<16x32x32x16xf32>, tensor<16x32x32x144xf32>) -> %59
    %61 = flow.dispatch @main_dispatch_19::@main_dispatch_19_slow_memcpy(%55, %60) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %60
    %62 = flow.dispatch @main_dispatch_20::@main_dispatch_20_slow_memcpy(%55, %61) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %61
    %63 = flow.dispatch @main_dispatch_21::@main_dispatch_21_slow_memcpy(%55, %62) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %62
    %64 = flow.dispatch @main_dispatch_22::@main_dispatch_22_slow_memcpy(%55, %63) : (tensor<16x34x34x16xf32>, tensor<16x32x32x144xf32>) -> %63
    %65 = flow.tensor.reshape %64 : tensor<16x32x32x144xf32> -> tensor<16384x144xf32>
    %66 = flow.tensor.reshape %6 : tensor<2304xf32> -> tensor<144x16xf32>
    %67:2 = flow.dispatch @main_dispatch_35::@main_dispatch_35_matmul_16384x16x144_f32(%65, %66, %35) : (tensor<16384x144xf32>, tensor<144x16xf32>, tensor<16384x16xf32>) -> (tensor<16384x16xf32>, tensor<16384x16xf32>)
    %68 = flow.tensor.reshape %67#1 : tensor<16384x16xf32> -> tensor<16x32x32x16xf32>
    %69 = flow.dispatch @main_dispatch_36::@main_dispatch_36_slow_memcpy(%68) : (tensor<16x32x32x16xf32>) -> tensor<16x16x16x16xf32>
    %70 = flow.tensor.reshape %9 : tensor<512xf32> -> tensor<16x32xf32>
    %71 = flow.tensor.reshape %69 : tensor<16x16x16x16xf32> -> tensor<4096x16xf32>
    %72 = flow.tensor.splat %cst : tensor<16x33x33x16xf32>
    %73 = flow.dispatch @main_dispatch_37::@main_dispatch_37_slow_memcpy(%68, %72) : (tensor<16x32x32x16xf32>, tensor<16x33x33x16xf32>) -> %72
    %74 = flow.tensor.empty : tensor<16x16x16x144xf32>
    %75 = flow.dispatch @main_dispatch_38::@main_dispatch_38_slow_memcpy(%73, %74) : (tensor<16x33x33x16xf32>, tensor<16x16x16x144xf32>) -> %74
    %76 = flow.dispatch @main_dispatch_39::@main_dispatch_39_slow_memcpy(%73, %75) : (tensor<16x33x33x16xf32>, tensor<16x16x16x144xf32>) -> %75
    %77 = flow.dispatch @main_dispatch_40::@main_dispatch_40_slow_memcpy(%73, %76) : (tensor<16x33x33x16xf32>, tensor<16x16x16x144xf32>) -> %76
    %78 = flow.dispatch @main_dispatch_41::@main_dispatch_41_slow_memcpy(%73, %77) : (tensor<16x33x33x16xf32>, tensor<16x16x16x144xf32>) -> %77
    %79 = flow.dispatch @main_dispatch_42::@main_dispatch_42_slow_memcpy(%73, %78) : (tensor<16x33x33x16xf32>, tensor<16x16x16x144xf32>) -> %78
    %80 = flow.dispatch @main_dispatch_43::@main_dispatch_43_slow_memcpy(%73, %79) : (tensor<16x33x33x16xf32>, tensor<16x16x16x144xf32>) -> %79
    %81 = flow.dispatch @main_dispatch_44::@main_dispatch_44_slow_memcpy(%73, %80) : (tensor<16x33x33x16xf32>, tensor<16x16x16x144xf32>) -> %80
    %82 = flow.dispatch @main_dispatch_45::@main_dispatch_45_slow_memcpy(%73, %81) : (tensor<16x33x33x16xf32>, tensor<16x16x16x144xf32>) -> %81
    %83 = flow.dispatch @main_dispatch_46::@main_dispatch_46_slow_memcpy(%73, %82) : (tensor<16x33x33x16xf32>, tensor<16x16x16x144xf32>) -> %82
    %84 = flow.tensor.reshape %83 : tensor<16x16x16x144xf32> -> tensor<4096x144xf32>
    %85 = flow.tensor.reshape %7 : tensor<4608xf32> -> tensor<144x32xf32>
    %86 = flow.dispatch @main_dispatch_47::@main_dispatch_47_matmul_4096x32x144_f32(%84, %85) : (tensor<4096x144xf32>, tensor<144x32xf32>) -> tensor<4096x32xf32>
    %87 = flow.tensor.reshape %86 : tensor<4096x32xf32> -> tensor<131072xf32>
    %88 = flow.dispatch @main_dispatch_48::@main_dispatch_48_elementwise_131072_f32(%87) : (tensor<131072xf32>) -> tensor<131072xf32>
    %89 = flow.tensor.reshape %88 : tensor<131072xf32> -> tensor<16x16x16x32xf32>
    %90 = flow.tensor.splat %cst : tensor<16x18x18x32xf32>
    %91 = flow.dispatch @main_dispatch_49::@main_dispatch_49_slow_memcpy(%89, %90) : (tensor<16x16x16x32xf32>, tensor<16x18x18x32xf32>) -> %90
    %92 = flow.tensor.empty : tensor<16x16x16x288xf32>
    %93 = flow.dispatch @main_dispatch_50::@main_dispatch_50_slow_memcpy(%91, %92) : (tensor<16x18x18x32xf32>, tensor<16x16x16x288xf32>) -> %92
    %94 = flow.dispatch @main_dispatch_51::@main_dispatch_51_slow_memcpy(%91, %93) : (tensor<16x18x18x32xf32>, tensor<16x16x16x288xf32>) -> %93
    %95 = flow.dispatch @main_dispatch_52::@main_dispatch_52_slow_memcpy(%91, %94) : (tensor<16x18x18x32xf32>, tensor<16x16x16x288xf32>) -> %94
    %96 = flow.dispatch @main_dispatch_53::@main_dispatch_53_slow_memcpy(%91, %95) : (tensor<16x18x18x32xf32>, tensor<16x16x16x288xf32>) -> %95
    %97 = flow.dispatch @main_dispatch_54::@main_dispatch_54_slow_memcpy(%89, %96) : (tensor<16x16x16x32xf32>, tensor<16x16x16x288xf32>) -> %96
    %98 = flow.dispatch @main_dispatch_55::@main_dispatch_55_slow_memcpy(%91, %97) : (tensor<16x18x18x32xf32>, tensor<16x16x16x288xf32>) -> %97
    %99 = flow.dispatch @main_dispatch_56::@main_dispatch_56_slow_memcpy(%91, %98) : (tensor<16x18x18x32xf32>, tensor<16x16x16x288xf32>) -> %98
    %100 = flow.dispatch @main_dispatch_57::@main_dispatch_57_slow_memcpy(%91, %99) : (tensor<16x18x18x32xf32>, tensor<16x16x16x288xf32>) -> %99
    %101 = flow.dispatch @main_dispatch_58::@main_dispatch_58_slow_memcpy(%91, %100) : (tensor<16x18x18x32xf32>, tensor<16x16x16x288xf32>) -> %100
    %102 = flow.tensor.reshape %101 : tensor<16x16x16x288xf32> -> tensor<4096x288xf32>
    %103 = flow.tensor.reshape %8 : tensor<9216xf32> -> tensor<288x32xf32>
    %104 = flow.dispatch @main_dispatch_59::@main_dispatch_59_matmul_4096x32x288_f32(%102, %103) : (tensor<4096x288xf32>, tensor<288x32xf32>) -> tensor<4096x32xf32>
    %105:2 = flow.dispatch @main_dispatch_60::@main_dispatch_60_matmul_4096x32x16_f32(%71, %70, %104) : (tensor<4096x16xf32>, tensor<16x32xf32>, tensor<4096x32xf32>) -> (tensor<4096x32xf32>, tensor<4096x32xf32>)
    %106 = flow.tensor.reshape %105#1 : tensor<4096x32xf32> -> tensor<16x16x16x32xf32>
    %107 = flow.dispatch @main_dispatch_61::@main_dispatch_61_slow_memcpy(%106) : (tensor<16x16x16x32xf32>) -> tensor<16x8x8x32xf32>
    %108 = flow.tensor.reshape %12 : tensor<2048xf32> -> tensor<32x64xf32>
    %109 = flow.tensor.reshape %107 : tensor<16x8x8x32xf32> -> tensor<1024x32xf32>
    %110 = flow.tensor.splat %cst : tensor<16x17x17x32xf32>
    %111 = flow.dispatch @main_dispatch_62::@main_dispatch_62_slow_memcpy(%106, %110) : (tensor<16x16x16x32xf32>, tensor<16x17x17x32xf32>) -> %110
    %112 = flow.tensor.empty : tensor<16x8x8x288xf32>
    %113 = flow.dispatch @main_dispatch_63::@main_dispatch_63_slow_memcpy(%111, %112) : (tensor<16x17x17x32xf32>, tensor<16x8x8x288xf32>) -> %112
    %114 = flow.dispatch @main_dispatch_64::@main_dispatch_64_slow_memcpy(%111, %113) : (tensor<16x17x17x32xf32>, tensor<16x8x8x288xf32>) -> %113
    %115 = flow.dispatch @main_dispatch_65::@main_dispatch_65_slow_memcpy(%111, %114) : (tensor<16x17x17x32xf32>, tensor<16x8x8x288xf32>) -> %114
    %116 = flow.dispatch @main_dispatch_66::@main_dispatch_66_slow_memcpy(%111, %115) : (tensor<16x17x17x32xf32>, tensor<16x8x8x288xf32>) -> %115
    %117 = flow.dispatch @main_dispatch_67::@main_dispatch_67_slow_memcpy(%111, %116) : (tensor<16x17x17x32xf32>, tensor<16x8x8x288xf32>) -> %116
    %118 = flow.dispatch @main_dispatch_68::@main_dispatch_68_slow_memcpy(%111, %117) : (tensor<16x17x17x32xf32>, tensor<16x8x8x288xf32>) -> %117
    %119 = flow.dispatch @main_dispatch_69::@main_dispatch_69_slow_memcpy(%111, %118) : (tensor<16x17x17x32xf32>, tensor<16x8x8x288xf32>) -> %118
    %120 = flow.dispatch @main_dispatch_70::@main_dispatch_70_slow_memcpy(%111, %119) : (tensor<16x17x17x32xf32>, tensor<16x8x8x288xf32>) -> %119
    %121 = flow.dispatch @main_dispatch_71::@main_dispatch_71_slow_memcpy(%111, %120) : (tensor<16x17x17x32xf32>, tensor<16x8x8x288xf32>) -> %120
    %122 = flow.tensor.reshape %121 : tensor<16x8x8x288xf32> -> tensor<1024x288xf32>
    %123 = flow.tensor.reshape %10 : tensor<18432xf32> -> tensor<288x64xf32>
    %124 = flow.dispatch @main_dispatch_72::@main_dispatch_72_matmul_1024x64x288_f32(%122, %123) : (tensor<1024x288xf32>, tensor<288x64xf32>) -> tensor<1024x64xf32>
    %125 = flow.tensor.reshape %124 : tensor<1024x64xf32> -> tensor<65536xf32>
    %126 = flow.dispatch @main_dispatch_73::@main_dispatch_73_elementwise_65536_f32(%125) : (tensor<65536xf32>) -> tensor<65536xf32>
    %127 = flow.tensor.reshape %126 : tensor<65536xf32> -> tensor<16x8x8x64xf32>
    %128 = flow.tensor.splat %cst : tensor<16x10x10x64xf32>
    %129 = flow.dispatch @main_dispatch_74::@main_dispatch_74_slow_memcpy(%127, %128) : (tensor<16x8x8x64xf32>, tensor<16x10x10x64xf32>) -> %128
    %130 = flow.tensor.empty : tensor<16x8x8x576xf32>
    %131 = flow.dispatch @main_dispatch_75::@main_dispatch_75_slow_memcpy(%129, %130) : (tensor<16x10x10x64xf32>, tensor<16x8x8x576xf32>) -> %130
    %132 = flow.dispatch @main_dispatch_76::@main_dispatch_76_slow_memcpy(%129, %131) : (tensor<16x10x10x64xf32>, tensor<16x8x8x576xf32>) -> %131
    %133 = flow.dispatch @main_dispatch_77::@main_dispatch_77_slow_memcpy(%129, %132) : (tensor<16x10x10x64xf32>, tensor<16x8x8x576xf32>) -> %132
    %134 = flow.dispatch @main_dispatch_78::@main_dispatch_78_slow_memcpy(%129, %133) : (tensor<16x10x10x64xf32>, tensor<16x8x8x576xf32>) -> %133
    %135 = flow.dispatch @main_dispatch_79::@main_dispatch_79_slow_memcpy(%127, %134) : (tensor<16x8x8x64xf32>, tensor<16x8x8x576xf32>) -> %134
    %136 = flow.dispatch @main_dispatch_80::@main_dispatch_80_slow_memcpy(%129, %135) : (tensor<16x10x10x64xf32>, tensor<16x8x8x576xf32>) -> %135
    %137 = flow.dispatch @main_dispatch_81::@main_dispatch_81_slow_memcpy(%129, %136) : (tensor<16x10x10x64xf32>, tensor<16x8x8x576xf32>) -> %136
    %138 = flow.dispatch @main_dispatch_82::@main_dispatch_82_slow_memcpy(%129, %137) : (tensor<16x10x10x64xf32>, tensor<16x8x8x576xf32>) -> %137
    %139 = flow.dispatch @main_dispatch_83::@main_dispatch_83_slow_memcpy(%129, %138) : (tensor<16x10x10x64xf32>, tensor<16x8x8x576xf32>) -> %138
    %140 = flow.tensor.reshape %139 : tensor<16x8x8x576xf32> -> tensor<1024x576xf32>
    %141 = flow.tensor.reshape %11 : tensor<36864xf32> -> tensor<576x64xf32>
    %142 = flow.dispatch @main_dispatch_84::@main_dispatch_84_matmul_1024x64x576_f32(%140, %141) : (tensor<1024x576xf32>, tensor<576x64xf32>) -> tensor<1024x64xf32>
    %143 = flow.dispatch @main_dispatch_85::@main_dispatch_85_matmul_1024x64x32_f32(%109, %108, %142) : (tensor<1024x32xf32>, tensor<32x64xf32>, tensor<1024x64xf32>) -> tensor<1024x64xf32>
    %144 = flow.tensor.reshape %143 : tensor<1024x64xf32> -> tensor<16x64x64xf32>
    %145 = flow.dispatch @main_dispatch_86::@main_dispatch_86_reduction_16x64x64_f32(%144) : (tensor<16x64x64xf32>) -> tensor<16x64xf32>
    %146 = flow.dispatch @main_dispatch_87::@main_dispatch_87_matmul_16x10x64_f32(%145, %14) : (tensor<16x64xf32>, tensor<64x10xf32>) -> tensor<16x10xf32>
    %147:2 = flow.dispatch @main_dispatch_88::@main_dispatch_88_reduction_16x10_f32(%146) : (tensor<16x10xf32>) -> (tensor<16x10xf32>, tensor<16x10xf32>)
    %148 = flow.dispatch @main_dispatch_89::@main_dispatch_89_reduction_16x10_f32(%147#1) : (tensor<16x10xf32>) -> tensor<16xf32>
    %149 = flow.dispatch @main_dispatch_90::@main_dispatch_90_elementwise_16x10_f32(%147#0, %148) : (tensor<16x10xf32>, tensor<16xf32>) -> tensor<16x10xf32>
    %150 = flow.dispatch @main_dispatch_91::@main_dispatch_91_elementwise_broadcast_16x10_i32xf32(%3) : (tensor<16xi32>) -> tensor<16x10xf32>
    %151 = flow.dispatch @main_dispatch_92::@main_dispatch_92_matvec_like_16x10_f32(%149, %150) : (tensor<16x10xf32>, tensor<16x10xf32>) -> tensor<16xf32>
    %152 = flow.dispatch @main_dispatch_93::@main_dispatch_93_reduction_16_f32(%151) : (tensor<16xf32>) -> tensor<f32>
    %153 = flow.dispatch @main_dispatch_94::@main_dispatch_94_elementwise(%152) : (tensor<f32>) -> tensor<f32>
    %154 = flow.tensor.reshape %150 : tensor<16x10xf32> -> tensor<160xf32>
    %155 = flow.dispatch @main_dispatch_95::@main_dispatch_95_elementwise_160_f32(%__hoisted_tensor_f32, %154) : (tensor<f32>, tensor<160xf32>) -> tensor<160xf32>
    %156 = flow.tensor.reshape %155 : tensor<160xf32> -> tensor<16x10xf32>
    %157 = flow.dispatch @main_dispatch_96::@main_dispatch_96_reduction_16x10_f32(%156, %148, %147#1) : (tensor<16x10xf32>, tensor<16xf32>, tensor<16x10xf32>) -> tensor<16x10xf32>
    %158 = flow.dispatch @main_dispatch_97::@main_dispatch_97_matmul_10x64x16_f32(%157, %145) : (tensor<16x10xf32>, tensor<16x64xf32>) -> tensor<64x10xf32>
    %159 = flow.dispatch @main_dispatch_98::@main_dispatch_98_matmul_16x64x10_f32(%157, %14) : (tensor<16x10xf32>, tensor<64x10xf32>) -> tensor<16x64xf32>
    %160 = flow.tensor.reshape %158 : tensor<64x10xf32> -> tensor<640xf32>
    %161 = flow.tensor.splat %cst : tensor<77360xf32>
    %162 = flow.tensor.update %160, %161[%c76720] : tensor<640xf32> -> %161 as tensor<77360xf32>
    %163 = flow.dispatch @main_dispatch_99::@main_dispatch_99_elementwise_16x64x64_f32(%144, %159) : (tensor<16x64x64xf32>, tensor<16x64xf32>) -> tensor<16x64x64xf32>
    %164 = flow.tensor.reshape %163 : tensor<16x64x64xf32> -> tensor<1024x64xf32>
    %165 = flow.dispatch @main_dispatch_100::@main_dispatch_100_matmul_64x576x1024_f32(%164, %140) : (tensor<1024x64xf32>, tensor<1024x576xf32>) -> tensor<576x64xf32>
    %166 = flow.dispatch @main_dispatch_101::@main_dispatch_101_matmul_1024x576x64_f32(%164, %141) : (tensor<1024x64xf32>, tensor<576x64xf32>) -> tensor<1024x576xf32>
    %167 = flow.tensor.reshape %165 : tensor<576x64xf32> -> tensor<36864xf32>
    %168 = flow.tensor.update %167, %161[%c37808] : tensor<36864xf32> -> %161 as tensor<77360xf32>
    %169 = flow.tensor.reshape %166 : tensor<1024x576xf32> -> tensor<16x8x8x576xf32>
    %170 = flow.dispatch @main_dispatch_102::@main_dispatch_102_slow_memcpy(%169, %128) : (tensor<16x8x8x576xf32>, tensor<16x10x10x64xf32>) -> %128
    %171 = flow.dispatch @main_dispatch_103::@main_dispatch_103_slow_memcpy(%169, %128) : (tensor<16x8x8x576xf32>, tensor<16x10x10x64xf32>) -> %128
    %172 = flow.dispatch @main_dispatch_104::@main_dispatch_104_slow_memcpy(%169, %128) : (tensor<16x8x8x576xf32>, tensor<16x10x10x64xf32>) -> %128
    %173 = flow.dispatch @main_dispatch_105::@main_dispatch_105_slow_memcpy(%169, %128) : (tensor<16x8x8x576xf32>, tensor<16x10x10x64xf32>) -> %128
    %174 = flow.dispatch @main_dispatch_106::@main_dispatch_106_slow_memcpy(%169, %128) : (tensor<16x8x8x576xf32>, tensor<16x10x10x64xf32>) -> %128
    %175 = flow.dispatch @main_dispatch_107::@main_dispatch_107_slow_memcpy(%169, %128) : (tensor<16x8x8x576xf32>, tensor<16x10x10x64xf32>) -> %128
    %176 = flow.dispatch @main_dispatch_108::@main_dispatch_108_slow_memcpy(%169, %128) : (tensor<16x8x8x576xf32>, tensor<16x10x10x64xf32>) -> %128
    %177 = flow.dispatch @main_dispatch_109::@main_dispatch_109_slow_memcpy(%169, %128) : (tensor<16x8x8x576xf32>, tensor<16x10x10x64xf32>) -> %128
    %178 = flow.dispatch @main_dispatch_110::@main_dispatch_110_slow_memcpy(%169, %128) : (tensor<16x8x8x576xf32>, tensor<16x10x10x64xf32>) -> %128
    %179 = flow.tensor.splat %cst : tensor<16x11x11x64xf32>
    %180 = flow.dispatch @main_dispatch_111::@main_dispatch_111_elementwise_16x10x10x64_f32(%170, %171, %172, %173, %174, %175, %176, %177, %178, %179) : (tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x10x10x64xf32>, tensor<16x11x11x64xf32>) -> %179
    %181 = flow.dispatch @main_dispatch_112::@main_dispatch_112_slow_memcpy(%180) : (tensor<16x11x11x64xf32>) -> tensor<16x8x8x64xf32>
    %182 = flow.tensor.reshape %181 : tensor<16x8x8x64xf32> -> tensor<65536xf32>
    %183 = flow.dispatch @main_dispatch_113::@main_dispatch_113_elementwise_65536_f32(%125, %182) : (tensor<65536xf32>, tensor<65536xf32>) -> tensor<65536xf32>
    %184 = flow.tensor.reshape %183 : tensor<65536xf32> -> tensor<1024x64xf32>
    %185 = flow.dispatch @main_dispatch_114::@main_dispatch_114_matmul_64x288x1024_f32(%184, %122) : (tensor<1024x64xf32>, tensor<1024x288xf32>) -> tensor<288x64xf32>
    %186 = flow.dispatch @main_dispatch_115::@main_dispatch_115_matmul_1024x288x64_f32(%184, %123) : (tensor<1024x64xf32>, tensor<288x64xf32>) -> tensor<1024x288xf32>
    %187 = flow.tensor.reshape %185 : tensor<288x64xf32> -> tensor<18432xf32>
    %188 = flow.tensor.update %187, %161[%c19376] : tensor<18432xf32> -> %161 as tensor<77360xf32>
    %189 = flow.tensor.reshape %186 : tensor<1024x288xf32> -> tensor<16x8x8x288xf32>
    %190 = flow.dispatch @main_dispatch_116::@main_dispatch_116_slow_memcpy(%189, %110) : (tensor<16x8x8x288xf32>, tensor<16x17x17x32xf32>) -> %110
    %191 = flow.dispatch @main_dispatch_117::@main_dispatch_117_slow_memcpy(%189, %110) : (tensor<16x8x8x288xf32>, tensor<16x17x17x32xf32>) -> %110
    %192 = flow.dispatch @main_dispatch_118::@main_dispatch_118_slow_memcpy(%189, %110) : (tensor<16x8x8x288xf32>, tensor<16x17x17x32xf32>) -> %110
    %193 = flow.dispatch @main_dispatch_119::@main_dispatch_119_slow_memcpy(%189, %110) : (tensor<16x8x8x288xf32>, tensor<16x17x17x32xf32>) -> %110
    %194 = flow.dispatch @main_dispatch_120::@main_dispatch_120_slow_memcpy(%189, %110) : (tensor<16x8x8x288xf32>, tensor<16x17x17x32xf32>) -> %110
    %195 = flow.dispatch @main_dispatch_121::@main_dispatch_121_slow_memcpy(%189, %110) : (tensor<16x8x8x288xf32>, tensor<16x17x17x32xf32>) -> %110
    %196 = flow.dispatch @main_dispatch_122::@main_dispatch_122_slow_memcpy(%189, %110) : (tensor<16x8x8x288xf32>, tensor<16x17x17x32xf32>) -> %110
    %197 = flow.dispatch @main_dispatch_123::@main_dispatch_123_slow_memcpy(%189, %110) : (tensor<16x8x8x288xf32>, tensor<16x17x17x32xf32>) -> %110
    %198 = flow.dispatch @main_dispatch_124::@main_dispatch_124_slow_memcpy(%189, %110) : (tensor<16x8x8x288xf32>, tensor<16x17x17x32xf32>) -> %110
    %199 = flow.dispatch @main_dispatch_125::@main_dispatch_125_elementwise_16x17x17x32_f32(%190, %191, %192, %193, %194, %195, %196, %197, %198, %90) : (tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x17x17x32xf32>, tensor<16x18x18x32xf32>) -> %90
    %200 = flow.dispatch @main_dispatch_126::@main_dispatch_126_slow_memcpy(%199) : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %201 = flow.dispatch @main_dispatch_127::@main_dispatch_127_transpose_1024x64_f32(%164) : (tensor<1024x64xf32>) -> tensor<64x1024xf32>
    %202 = flow.dispatch @main_dispatch_128::@main_dispatch_128_matmul_64x32x1024_f32(%201, %109) : (tensor<64x1024xf32>, tensor<1024x32xf32>) -> tensor<32x64xf32>
    %203 = flow.dispatch @main_dispatch_129::@main_dispatch_129_matmul_1024x32x64_f32(%164, %108) : (tensor<1024x64xf32>, tensor<32x64xf32>) -> tensor<1024x32xf32>
    %204 = flow.tensor.reshape %203 : tensor<1024x32xf32> -> tensor<16x8x8x32xf32>
    %205 = flow.tensor.reshape %202 : tensor<32x64xf32> -> tensor<2048xf32>
    %206 = flow.tensor.update %205, %161[%c74672] : tensor<2048xf32> -> %161 as tensor<77360xf32>
    %207 = flow.tensor.splat %cst : tensor<16x16x16x32xf32>
    %208 = flow.dispatch @main_dispatch_130::@main_dispatch_130_slow_memcpy(%204, %207) : (tensor<16x8x8x32xf32>, tensor<16x16x16x32xf32>) -> %207
    %209 = flow.tensor.reshape %105#0 : tensor<4096x32xf32> -> tensor<131072xf32>
    %210 = flow.tensor.reshape %200 : tensor<16x16x16x32xf32> -> tensor<131072xf32>
    %211 = flow.tensor.reshape %208 : tensor<16x16x16x32xf32> -> tensor<131072xf32>
    %212 = flow.dispatch @main_dispatch_131::@main_dispatch_131_elementwise_131072_f32(%209, %210, %211) : (tensor<131072xf32>, tensor<131072xf32>, tensor<131072xf32>) -> tensor<131072xf32>
    %213 = flow.tensor.reshape %212 : tensor<131072xf32> -> tensor<4096x32xf32>
    %214 = flow.dispatch @main_dispatch_132::@main_dispatch_132_matmul_32x288x4096_f32(%213, %102) : (tensor<4096x32xf32>, tensor<4096x288xf32>) -> tensor<288x32xf32>
    %215 = flow.dispatch @main_dispatch_133::@main_dispatch_133_matmul_4096x288x32_f32(%213, %103) : (tensor<4096x32xf32>, tensor<288x32xf32>) -> tensor<4096x288xf32>
    %216 = flow.tensor.reshape %214 : tensor<288x32xf32> -> tensor<9216xf32>
    %217 = flow.tensor.update %216, %161[%c9648] : tensor<9216xf32> -> %161 as tensor<77360xf32>
    %218 = flow.tensor.reshape %215 : tensor<4096x288xf32> -> tensor<16x16x16x288xf32>
    %219 = flow.dispatch @main_dispatch_134::@main_dispatch_134_slow_memcpy(%218, %90) : (tensor<16x16x16x288xf32>, tensor<16x18x18x32xf32>) -> %90
    %220 = flow.dispatch @main_dispatch_135::@main_dispatch_135_slow_memcpy(%218, %90) : (tensor<16x16x16x288xf32>, tensor<16x18x18x32xf32>) -> %90
    %221 = flow.dispatch @main_dispatch_136::@main_dispatch_136_slow_memcpy(%218, %90) : (tensor<16x16x16x288xf32>, tensor<16x18x18x32xf32>) -> %90
    %222 = flow.dispatch @main_dispatch_137::@main_dispatch_137_slow_memcpy(%218, %90) : (tensor<16x16x16x288xf32>, tensor<16x18x18x32xf32>) -> %90
    %223 = flow.dispatch @main_dispatch_138::@main_dispatch_138_slow_memcpy(%218, %90) : (tensor<16x16x16x288xf32>, tensor<16x18x18x32xf32>) -> %90
    %224 = flow.dispatch @main_dispatch_139::@main_dispatch_139_slow_memcpy(%218, %90) : (tensor<16x16x16x288xf32>, tensor<16x18x18x32xf32>) -> %90
    %225 = flow.dispatch @main_dispatch_140::@main_dispatch_140_slow_memcpy(%218, %90) : (tensor<16x16x16x288xf32>, tensor<16x18x18x32xf32>) -> %90
    %226 = flow.dispatch @main_dispatch_141::@main_dispatch_141_slow_memcpy(%218, %90) : (tensor<16x16x16x288xf32>, tensor<16x18x18x32xf32>) -> %90
    %227 = flow.dispatch @main_dispatch_142::@main_dispatch_142_slow_memcpy(%218, %90) : (tensor<16x16x16x288xf32>, tensor<16x18x18x32xf32>) -> %90
    %228 = flow.tensor.splat %cst : tensor<16x19x19x32xf32>
    %229 = flow.dispatch @main_dispatch_143::@main_dispatch_143_elementwise_16x18x18x32_f32(%219, %220, %221, %222, %223, %224, %225, %226, %227, %228) : (tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x18x18x32xf32>, tensor<16x19x19x32xf32>) -> %228
    %230 = flow.dispatch @main_dispatch_144::@main_dispatch_144_slow_memcpy(%229) : (tensor<16x19x19x32xf32>) -> tensor<16x16x16x32xf32>
    %231 = flow.tensor.reshape %230 : tensor<16x16x16x32xf32> -> tensor<131072xf32>
    %232 = flow.dispatch @main_dispatch_145::@main_dispatch_145_elementwise_131072_f32(%87, %231) : (tensor<131072xf32>, tensor<131072xf32>) -> tensor<131072xf32>
    %233 = flow.tensor.reshape %232 : tensor<131072xf32> -> tensor<4096x32xf32>
    %234 = flow.dispatch @main_dispatch_146::@main_dispatch_146_matmul_32x144x4096_f32(%233, %84) : (tensor<4096x32xf32>, tensor<4096x144xf32>) -> tensor<144x32xf32>
    %235 = flow.dispatch @main_dispatch_147::@main_dispatch_147_matmul_4096x144x32_f32(%233, %85) : (tensor<4096x32xf32>, tensor<144x32xf32>) -> tensor<4096x144xf32>
    %236 = flow.tensor.reshape %234 : tensor<144x32xf32> -> tensor<4608xf32>
    %237 = flow.tensor.update %236, %161[%c5040] : tensor<4608xf32> -> %161 as tensor<77360xf32>
    %238 = flow.tensor.reshape %235 : tensor<4096x144xf32> -> tensor<16x16x16x144xf32>
    %239 = flow.dispatch @main_dispatch_148::@main_dispatch_148_slow_memcpy(%238, %72) : (tensor<16x16x16x144xf32>, tensor<16x33x33x16xf32>) -> %72
    %240 = flow.dispatch @main_dispatch_149::@main_dispatch_149_slow_memcpy(%238, %72) : (tensor<16x16x16x144xf32>, tensor<16x33x33x16xf32>) -> %72
    %241 = flow.dispatch @main_dispatch_150::@main_dispatch_150_slow_memcpy(%238, %72) : (tensor<16x16x16x144xf32>, tensor<16x33x33x16xf32>) -> %72
    %242 = flow.dispatch @main_dispatch_151::@main_dispatch_151_slow_memcpy(%238, %72) : (tensor<16x16x16x144xf32>, tensor<16x33x33x16xf32>) -> %72
    %243 = flow.dispatch @main_dispatch_152::@main_dispatch_152_slow_memcpy(%238, %72) : (tensor<16x16x16x144xf32>, tensor<16x33x33x16xf32>) -> %72
    %244 = flow.dispatch @main_dispatch_153::@main_dispatch_153_slow_memcpy(%238, %72) : (tensor<16x16x16x144xf32>, tensor<16x33x33x16xf32>) -> %72
    %245 = flow.dispatch @main_dispatch_154::@main_dispatch_154_slow_memcpy(%238, %72) : (tensor<16x16x16x144xf32>, tensor<16x33x33x16xf32>) -> %72
    %246 = flow.dispatch @main_dispatch_155::@main_dispatch_155_slow_memcpy(%238, %72) : (tensor<16x16x16x144xf32>, tensor<16x33x33x16xf32>) -> %72
    %247 = flow.dispatch @main_dispatch_156::@main_dispatch_156_slow_memcpy(%238, %72) : (tensor<16x16x16x144xf32>, tensor<16x33x33x16xf32>) -> %72
    %248 = flow.dispatch @main_dispatch_157::@main_dispatch_157_elementwise_16x33x33x16_f32(%239, %240, %241, %242, %243, %244, %245, %246, %247, %37) : (tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x33x33x16xf32>, tensor<16x34x34x16xf32>) -> %37
    %249 = flow.dispatch @main_dispatch_158::@main_dispatch_158_slow_memcpy(%248) : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %250 = flow.dispatch @main_dispatch_159::@main_dispatch_159_transpose_4096x32_f32(%213) : (tensor<4096x32xf32>) -> tensor<32x4096xf32>
    %251 = flow.dispatch @main_dispatch_160::@main_dispatch_160_matmul_32x16x4096_f32(%250, %71) : (tensor<32x4096xf32>, tensor<4096x16xf32>) -> tensor<16x32xf32>
    %252 = flow.dispatch @main_dispatch_161::@main_dispatch_161_matmul_4096x16x32_f32(%213, %70) : (tensor<4096x32xf32>, tensor<16x32xf32>) -> tensor<4096x16xf32>
    %253 = flow.tensor.reshape %252 : tensor<4096x16xf32> -> tensor<16x16x16x16xf32>
    %254 = flow.tensor.reshape %251 : tensor<16x32xf32> -> tensor<512xf32>
    %255 = flow.tensor.update %254, %161[%c18864] : tensor<512xf32> -> %161 as tensor<77360xf32>
    %256 = flow.tensor.splat %cst : tensor<16x32x32x16xf32>
    %257 = flow.dispatch @main_dispatch_162::@main_dispatch_162_slow_memcpy(%253, %256) : (tensor<16x16x16x16xf32>, tensor<16x32x32x16xf32>) -> %256
    %258 = flow.tensor.reshape %67#0 : tensor<16384x16xf32> -> tensor<262144xf32>
    %259 = flow.tensor.reshape %249 : tensor<16x32x32x16xf32> -> tensor<262144xf32>
    %260 = flow.tensor.reshape %257 : tensor<16x32x32x16xf32> -> tensor<262144xf32>
    %261 = flow.dispatch @main_dispatch_163::@main_dispatch_163_elementwise_262144_f32(%258, %259, %260) : (tensor<262144xf32>, tensor<262144xf32>, tensor<262144xf32>) -> tensor<262144xf32>
    %262 = flow.tensor.reshape %261 : tensor<262144xf32> -> tensor<16384x16xf32>
    %263 = flow.dispatch @main_dispatch_164::@main_dispatch_164_matmul_16x144x16384_f32(%262, %65) : (tensor<16384x16xf32>, tensor<16384x144xf32>) -> tensor<144x16xf32>
    %264 = flow.dispatch @main_dispatch_165::@main_dispatch_165_matmul_16384x144x16_f32(%262, %66) : (tensor<16384x16xf32>, tensor<144x16xf32>) -> tensor<16384x144xf32>
    %265 = flow.tensor.reshape %263 : tensor<144x16xf32> -> tensor<2304xf32>
    %266 = flow.tensor.update %265, %161[%c2736] : tensor<2304xf32> -> %161 as tensor<77360xf32>
    %267 = flow.tensor.reshape %264 : tensor<16384x144xf32> -> tensor<16x32x32x144xf32>
    %268 = flow.dispatch @main_dispatch_166::@main_dispatch_166_slow_memcpy(%267, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %269 = flow.dispatch @main_dispatch_167::@main_dispatch_167_slow_memcpy(%267, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %270 = flow.dispatch @main_dispatch_168::@main_dispatch_168_slow_memcpy(%267, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %271 = flow.dispatch @main_dispatch_169::@main_dispatch_169_slow_memcpy(%267, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %272 = flow.dispatch @main_dispatch_170::@main_dispatch_170_slow_memcpy(%267, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %273 = flow.dispatch @main_dispatch_171::@main_dispatch_171_slow_memcpy(%267, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %274 = flow.dispatch @main_dispatch_172::@main_dispatch_172_slow_memcpy(%267, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %275 = flow.dispatch @main_dispatch_173::@main_dispatch_173_slow_memcpy(%267, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %276 = flow.dispatch @main_dispatch_174::@main_dispatch_174_slow_memcpy(%267, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %277 = flow.tensor.splat %cst : tensor<16x35x35x16xf32>
    %278 = flow.dispatch @main_dispatch_175::@main_dispatch_175_elementwise_16x34x34x16_f32(%268, %269, %270, %271, %272, %273, %274, %275, %276, %277) : (tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x35x35x16xf32>) -> %277
    %279 = flow.dispatch @main_dispatch_176::@main_dispatch_176_slow_memcpy(%278) : (tensor<16x35x35x16xf32>) -> tensor<16x32x32x16xf32>
    %280 = flow.tensor.reshape %279 : tensor<16x32x32x16xf32> -> tensor<262144xf32>
    %281 = flow.dispatch @main_dispatch_177::@main_dispatch_177_elementwise_262144_f32(%52, %280) : (tensor<262144xf32>, tensor<262144xf32>) -> tensor<262144xf32>
    %282 = flow.tensor.reshape %281 : tensor<262144xf32> -> tensor<16384x16xf32>
    %283 = flow.dispatch @main_dispatch_164::@main_dispatch_164_matmul_16x144x16384_f32(%282, %49) : (tensor<16384x16xf32>, tensor<16384x144xf32>) -> tensor<144x16xf32>
    %284 = flow.dispatch @main_dispatch_165::@main_dispatch_165_matmul_16384x144x16_f32(%282, %50) : (tensor<16384x16xf32>, tensor<144x16xf32>) -> tensor<16384x144xf32>
    %285 = flow.tensor.reshape %283 : tensor<144x16xf32> -> tensor<2304xf32>
    %286 = flow.tensor.update %285, %161[%c432] : tensor<2304xf32> -> %161 as tensor<77360xf32>
    %287 = flow.tensor.reshape %284 : tensor<16384x144xf32> -> tensor<16x32x32x144xf32>
    %288 = flow.dispatch @main_dispatch_166::@main_dispatch_166_slow_memcpy(%287, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %289 = flow.dispatch @main_dispatch_167::@main_dispatch_167_slow_memcpy(%287, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %290 = flow.dispatch @main_dispatch_168::@main_dispatch_168_slow_memcpy(%287, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %291 = flow.dispatch @main_dispatch_169::@main_dispatch_169_slow_memcpy(%287, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %292 = flow.dispatch @main_dispatch_170::@main_dispatch_170_slow_memcpy(%287, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %293 = flow.dispatch @main_dispatch_171::@main_dispatch_171_slow_memcpy(%287, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %294 = flow.dispatch @main_dispatch_172::@main_dispatch_172_slow_memcpy(%287, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %295 = flow.dispatch @main_dispatch_173::@main_dispatch_173_slow_memcpy(%287, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %296 = flow.dispatch @main_dispatch_174::@main_dispatch_174_slow_memcpy(%287, %37) : (tensor<16x32x32x144xf32>, tensor<16x34x34x16xf32>) -> %37
    %297 = flow.dispatch @main_dispatch_175::@main_dispatch_175_elementwise_16x34x34x16_f32(%288, %289, %290, %291, %292, %293, %294, %295, %296, %277) : (tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x34x34x16xf32>, tensor<16x35x35x16xf32>) -> %277
    %298 = flow.dispatch @main_dispatch_176::@main_dispatch_176_slow_memcpy(%297) : (tensor<16x35x35x16xf32>) -> tensor<16x32x32x16xf32>
    %299 = flow.tensor.reshape %298 : tensor<16x32x32x16xf32> -> tensor<262144xf32>
    %300 = flow.dispatch @main_dispatch_163::@main_dispatch_163_elementwise_262144_f32(%33, %261, %299) : (tensor<262144xf32>, tensor<262144xf32>, tensor<262144xf32>) -> tensor<262144xf32>
    %301 = flow.tensor.reshape %300 : tensor<262144xf32> -> tensor<16384x16xf32>
    %302 = flow.dispatch @main_dispatch_192::@main_dispatch_192_matmul_16x27x16384_f32(%301, %30) : (tensor<16384x16xf32>, tensor<16384x27xf32>) -> tensor<27x16xf32>
    %303 = flow.tensor.reshape %302 : tensor<27x16xf32> -> tensor<432xf32>
    %304 = flow.tensor.update %303, %161[%c0] : tensor<432xf32> -> %161 as tensor<77360xf32>
    %305:2 = flow.dispatch @main_dispatch_193::@main_dispatch_193_elementwise_77360_f32(%0, %1, %162, %168, %188, %206, %217, %237, %255, %266, %286, %304) : (tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>, tensor<77360xf32>) -> (tensor<77360xf32>, tensor<77360xf32>)
    %306 = hal.tensor.export %305#1 "output0" : tensor<77360xf32> -> !hal.buffer_view
    %307 = hal.tensor.export %305#0 "output1" : tensor<77360xf32> -> !hal.buffer_view
    %308 = hal.tensor.export %153 "output2" : tensor<f32> -> !hal.buffer_view
    util.return %306, %307, %308 : !hal.buffer_view, !hal.buffer_view, !hal.buffer_view
  }
}