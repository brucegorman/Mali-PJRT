module @jit_weight_grad attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<16384x16xf32> {mhlo.sharding = "{replicated}"}, %arg1: tensor<16384x27xf32> {mhlo.sharding = "{replicated}"}) -> (tensor<27x16xf32> {jax.result_info = "result"}) {
    %0 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<16384x16xf32>) -> tensor<16x16384xf32>
    %1 = stablehlo.dot_general %0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x16384xf32>, tensor<16384x27xf32>) -> tensor<16x27xf32>
    %2 = stablehlo.transpose %1, dims = [1, 0] : (tensor<16x27xf32>) -> tensor<27x16xf32>
    return %2 : tensor<27x16xf32>
  }
}
