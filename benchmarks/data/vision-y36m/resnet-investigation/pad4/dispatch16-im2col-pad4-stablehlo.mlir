module @jit_step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<77504xf32> {mhlo.sharding = "{replicated}"}, %arg1: tensor<77504xf32> {mhlo.sharding = "{replicated}"}, %arg2: tensor<16x32x32x3xui8> {mhlo.sharding = "{replicated}"}, %arg3: tensor<16xi32> {mhlo.sharding = "{replicated}"}) -> (tensor<77504xf32> {jax.result_info = "result[0][0]"}, tensor<77504xf32> {jax.result_info = "result[0][1]"}, tensor<f32> {jax.result_info = "result[1]"}) {
    %0 = stablehlo.slice %arg0 [0:576] : (tensor<77504xf32>) -> tensor<576xf32>
    %1 = stablehlo.reshape %0 : (tensor<576xf32>) -> tensor<3x3x4x16xf32>
    %2 = stablehlo.slice %arg0 [576:2880] : (tensor<77504xf32>) -> tensor<2304xf32>
    %3 = stablehlo.reshape %2 : (tensor<2304xf32>) -> tensor<3x3x16x16xf32>
    %4 = stablehlo.slice %arg0 [2880:5184] : (tensor<77504xf32>) -> tensor<2304xf32>
    %5 = stablehlo.reshape %4 : (tensor<2304xf32>) -> tensor<3x3x16x16xf32>
    %6 = stablehlo.slice %arg0 [5184:9792] : (tensor<77504xf32>) -> tensor<4608xf32>
    %7 = stablehlo.reshape %6 : (tensor<4608xf32>) -> tensor<3x3x16x32xf32>
    %8 = stablehlo.slice %arg0 [9792:19008] : (tensor<77504xf32>) -> tensor<9216xf32>
    %9 = stablehlo.reshape %8 : (tensor<9216xf32>) -> tensor<3x3x32x32xf32>
    %10 = stablehlo.slice %arg0 [19008:19520] : (tensor<77504xf32>) -> tensor<512xf32>
    %11 = stablehlo.reshape %10 : (tensor<512xf32>) -> tensor<1x1x16x32xf32>
    %12 = stablehlo.slice %arg0 [19520:37952] : (tensor<77504xf32>) -> tensor<18432xf32>
    %13 = stablehlo.reshape %12 : (tensor<18432xf32>) -> tensor<3x3x32x64xf32>
    %14 = stablehlo.slice %arg0 [37952:74816] : (tensor<77504xf32>) -> tensor<36864xf32>
    %15 = stablehlo.reshape %14 : (tensor<36864xf32>) -> tensor<3x3x64x64xf32>
    %16 = stablehlo.slice %arg0 [74816:76864] : (tensor<77504xf32>) -> tensor<2048xf32>
    %17 = stablehlo.reshape %16 : (tensor<2048xf32>) -> tensor<1x1x32x64xf32>
    %18 = stablehlo.slice %arg0 [76864:77504] : (tensor<77504xf32>) -> tensor<640xf32>
    %19 = stablehlo.reshape %18 : (tensor<640xf32>) -> tensor<64x10xf32>
    %20 = stablehlo.convert %arg2 : (tensor<16x32x32x3xui8>) -> tensor<16x32x32x3xf32>
    %cst = stablehlo.constant dense<0.00784313772> : tensor<f32>
    %21 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<16x32x32x3xf32>
    %22 = stablehlo.multiply %20, %21 : tensor<16x32x32x3xf32>
    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %23 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<16x32x32x3xf32>
    %24 = stablehlo.subtract %22, %23 : tensor<16x32x32x3xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %25 = stablehlo.pad %24, %cst_1, low = [0, 0, 0, 0], high = [0, 0, 0, 1], interior = [0, 0, 0, 0] : (tensor<16x32x32x3xf32>, tensor<f32>) -> tensor<16x32x32x4xf32>
    %26 = stablehlo.pad %25, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x4xf32>, tensor<f32>) -> tensor<16x34x34x4xf32>
    %27 = stablehlo.slice %26 [0:16, 0:32, 0:32, 0:4] : (tensor<16x34x34x4xf32>) -> tensor<16x32x32x4xf32>
    %28 = stablehlo.slice %26 [0:16, 0:32, 1:33, 0:4] : (tensor<16x34x34x4xf32>) -> tensor<16x32x32x4xf32>
    %29 = stablehlo.slice %26 [0:16, 0:32, 2:34, 0:4] : (tensor<16x34x34x4xf32>) -> tensor<16x32x32x4xf32>
    %30 = stablehlo.slice %26 [0:16, 1:33, 0:32, 0:4] : (tensor<16x34x34x4xf32>) -> tensor<16x32x32x4xf32>
    %31 = stablehlo.slice %26 [0:16, 1:33, 1:33, 0:4] : (tensor<16x34x34x4xf32>) -> tensor<16x32x32x4xf32>
    %32 = stablehlo.slice %26 [0:16, 1:33, 2:34, 0:4] : (tensor<16x34x34x4xf32>) -> tensor<16x32x32x4xf32>
    %33 = stablehlo.slice %26 [0:16, 2:34, 0:32, 0:4] : (tensor<16x34x34x4xf32>) -> tensor<16x32x32x4xf32>
    %34 = stablehlo.slice %26 [0:16, 2:34, 1:33, 0:4] : (tensor<16x34x34x4xf32>) -> tensor<16x32x32x4xf32>
    %35 = stablehlo.slice %26 [0:16, 2:34, 2:34, 0:4] : (tensor<16x34x34x4xf32>) -> tensor<16x32x32x4xf32>
    %36 = stablehlo.concatenate %27, %28, %29, %30, %31, %32, %33, %34, %35, dim = 3 : (tensor<16x32x32x4xf32>, tensor<16x32x32x4xf32>, tensor<16x32x32x4xf32>, tensor<16x32x32x4xf32>, tensor<16x32x32x4xf32>, tensor<16x32x32x4xf32>, tensor<16x32x32x4xf32>, tensor<16x32x32x4xf32>, tensor<16x32x32x4xf32>) -> tensor<16x32x32x36xf32>
    %37 = stablehlo.reshape %36 : (tensor<16x32x32x36xf32>) -> tensor<16384x36xf32>
    %38 = stablehlo.reshape %1 : (tensor<3x3x4x16xf32>) -> tensor<36x16xf32>
    %39 = stablehlo.dot_general %37, %38, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16384x36xf32>, tensor<36x16xf32>) -> tensor<16384x16xf32>
    %40 = stablehlo.reshape %39 : (tensor<16384x16xf32>) -> tensor<16x32x32x16xf32>
    %41 = call @relu(%40) : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %42 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %43 = stablehlo.compare  GT, %40, %42,  FLOAT : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xi1>
    %44 = stablehlo.pad %41, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %45 = stablehlo.slice %44 [0:16, 0:32, 0:32, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %46 = stablehlo.slice %44 [0:16, 0:32, 1:33, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %47 = stablehlo.slice %44 [0:16, 0:32, 2:34, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %48 = stablehlo.slice %44 [0:16, 1:33, 0:32, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %49 = stablehlo.slice %44 [0:16, 1:33, 1:33, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %50 = stablehlo.slice %44 [0:16, 1:33, 2:34, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %51 = stablehlo.slice %44 [0:16, 2:34, 0:32, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %52 = stablehlo.slice %44 [0:16, 2:34, 1:33, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %53 = stablehlo.slice %44 [0:16, 2:34, 2:34, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %54 = stablehlo.concatenate %45, %46, %47, %48, %49, %50, %51, %52, %53, dim = 3 : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x144xf32>
    %55 = stablehlo.reshape %54 : (tensor<16x32x32x144xf32>) -> tensor<16384x144xf32>
    %56 = stablehlo.reshape %3 : (tensor<3x3x16x16xf32>) -> tensor<144x16xf32>
    %57 = stablehlo.dot_general %55, %56, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16384x144xf32>, tensor<144x16xf32>) -> tensor<16384x16xf32>
    %58 = stablehlo.reshape %57 : (tensor<16384x16xf32>) -> tensor<16x32x32x16xf32>
    %59 = call @relu(%58) : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %60 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %61 = stablehlo.compare  GT, %58, %60,  FLOAT : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xi1>
    %62 = stablehlo.pad %59, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %63 = stablehlo.slice %62 [0:16, 0:32, 0:32, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %64 = stablehlo.slice %62 [0:16, 0:32, 1:33, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %65 = stablehlo.slice %62 [0:16, 0:32, 2:34, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %66 = stablehlo.slice %62 [0:16, 1:33, 0:32, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %67 = stablehlo.slice %62 [0:16, 1:33, 1:33, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %68 = stablehlo.slice %62 [0:16, 1:33, 2:34, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %69 = stablehlo.slice %62 [0:16, 2:34, 0:32, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %70 = stablehlo.slice %62 [0:16, 2:34, 1:33, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %71 = stablehlo.slice %62 [0:16, 2:34, 2:34, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %72 = stablehlo.concatenate %63, %64, %65, %66, %67, %68, %69, %70, %71, dim = 3 : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x144xf32>
    %73 = stablehlo.reshape %72 : (tensor<16x32x32x144xf32>) -> tensor<16384x144xf32>
    %74 = stablehlo.reshape %5 : (tensor<3x3x16x16xf32>) -> tensor<144x16xf32>
    %75 = stablehlo.dot_general %73, %74, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16384x144xf32>, tensor<144x16xf32>) -> tensor<16384x16xf32>
    %76 = stablehlo.reshape %75 : (tensor<16384x16xf32>) -> tensor<16x32x32x16xf32>
    %77 = stablehlo.add %41, %76 : tensor<16x32x32x16xf32>
    %78 = call @relu(%77) : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %79 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %80 = stablehlo.compare  GT, %77, %79,  FLOAT : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xi1>
    %81 = stablehlo.slice %78 [0:16, 0:32:2, 0:32:2, 0:16] : (tensor<16x32x32x16xf32>) -> tensor<16x16x16x16xf32>
    %82 = stablehlo.slice %11 [0:1, 0:1, 0:16, 0:32] : (tensor<1x1x16x32xf32>) -> tensor<1x1x16x32xf32>
    %83 = stablehlo.reshape %82 : (tensor<1x1x16x32xf32>) -> tensor<16x32xf32>
    %84 = stablehlo.dot_general %81, %83, contracting_dims = [3] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x16x16x16xf32>, tensor<16x32xf32>) -> tensor<16x16x16x32xf32>
    %85 = stablehlo.pad %78, %cst_1, low = [0, 0, 0, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %86 = stablehlo.slice %85 [0:16, 0:31:2, 0:31:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %87 = stablehlo.slice %85 [0:16, 0:31:2, 1:32:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %88 = stablehlo.slice %85 [0:16, 0:31:2, 2:33:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %89 = stablehlo.slice %85 [0:16, 1:32:2, 0:31:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %90 = stablehlo.slice %85 [0:16, 1:32:2, 1:32:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %91 = stablehlo.slice %85 [0:16, 1:32:2, 2:33:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %92 = stablehlo.slice %85 [0:16, 2:33:2, 0:31:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %93 = stablehlo.slice %85 [0:16, 2:33:2, 1:32:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %94 = stablehlo.slice %85 [0:16, 2:33:2, 2:33:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %95 = stablehlo.concatenate %86, %87, %88, %89, %90, %91, %92, %93, %94, dim = 3 : (tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>) -> tensor<16x16x16x144xf32>
    %96 = stablehlo.reshape %95 : (tensor<16x16x16x144xf32>) -> tensor<4096x144xf32>
    %97 = stablehlo.reshape %7 : (tensor<3x3x16x32xf32>) -> tensor<144x32xf32>
    %98 = stablehlo.dot_general %96, %97, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4096x144xf32>, tensor<144x32xf32>) -> tensor<4096x32xf32>
    %99 = stablehlo.reshape %98 : (tensor<4096x32xf32>) -> tensor<16x16x16x32xf32>
    %100 = call @relu_0(%99) : (tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
    %101 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x16x16x32xf32>
    %102 = stablehlo.compare  GT, %99, %101,  FLOAT : (tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xi1>
    %103 = stablehlo.pad %100, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %104 = stablehlo.slice %103 [0:16, 0:16, 0:16, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %105 = stablehlo.slice %103 [0:16, 0:16, 1:17, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %106 = stablehlo.slice %103 [0:16, 0:16, 2:18, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %107 = stablehlo.slice %103 [0:16, 1:17, 0:16, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %108 = stablehlo.slice %103 [0:16, 1:17, 1:17, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %109 = stablehlo.slice %103 [0:16, 1:17, 2:18, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %110 = stablehlo.slice %103 [0:16, 2:18, 0:16, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %111 = stablehlo.slice %103 [0:16, 2:18, 1:17, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %112 = stablehlo.slice %103 [0:16, 2:18, 2:18, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %113 = stablehlo.concatenate %104, %105, %106, %107, %108, %109, %110, %111, %112, dim = 3 : (tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>) -> tensor<16x16x16x288xf32>
    %114 = stablehlo.reshape %113 : (tensor<16x16x16x288xf32>) -> tensor<4096x288xf32>
    %115 = stablehlo.reshape %9 : (tensor<3x3x32x32xf32>) -> tensor<288x32xf32>
    %116 = stablehlo.dot_general %114, %115, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4096x288xf32>, tensor<288x32xf32>) -> tensor<4096x32xf32>
    %117 = stablehlo.reshape %116 : (tensor<4096x32xf32>) -> tensor<16x16x16x32xf32>
    %118 = stablehlo.add %84, %117 : tensor<16x16x16x32xf32>
    %119 = call @relu_0(%118) : (tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
    %120 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x16x16x32xf32>
    %121 = stablehlo.compare  GT, %118, %120,  FLOAT : (tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xi1>
    %122 = stablehlo.slice %119 [0:16, 0:16:2, 0:16:2, 0:32] : (tensor<16x16x16x32xf32>) -> tensor<16x8x8x32xf32>
    %123 = stablehlo.slice %17 [0:1, 0:1, 0:32, 0:64] : (tensor<1x1x32x64xf32>) -> tensor<1x1x32x64xf32>
    %124 = stablehlo.reshape %123 : (tensor<1x1x32x64xf32>) -> tensor<32x64xf32>
    %125 = stablehlo.dot_general %122, %124, contracting_dims = [3] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x8x8x32xf32>, tensor<32x64xf32>) -> tensor<16x8x8x64xf32>
    %126 = stablehlo.pad %119, %cst_1, low = [0, 0, 0, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %127 = stablehlo.slice %126 [0:16, 0:15:2, 0:15:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %128 = stablehlo.slice %126 [0:16, 0:15:2, 1:16:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %129 = stablehlo.slice %126 [0:16, 0:15:2, 2:17:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %130 = stablehlo.slice %126 [0:16, 1:16:2, 0:15:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %131 = stablehlo.slice %126 [0:16, 1:16:2, 1:16:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %132 = stablehlo.slice %126 [0:16, 1:16:2, 2:17:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %133 = stablehlo.slice %126 [0:16, 2:17:2, 0:15:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %134 = stablehlo.slice %126 [0:16, 2:17:2, 1:16:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %135 = stablehlo.slice %126 [0:16, 2:17:2, 2:17:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %136 = stablehlo.concatenate %127, %128, %129, %130, %131, %132, %133, %134, %135, dim = 3 : (tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>) -> tensor<16x8x8x288xf32>
    %137 = stablehlo.reshape %136 : (tensor<16x8x8x288xf32>) -> tensor<1024x288xf32>
    %138 = stablehlo.reshape %13 : (tensor<3x3x32x64xf32>) -> tensor<288x64xf32>
    %139 = stablehlo.dot_general %137, %138, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1024x288xf32>, tensor<288x64xf32>) -> tensor<1024x64xf32>
    %140 = stablehlo.reshape %139 : (tensor<1024x64xf32>) -> tensor<16x8x8x64xf32>
    %141 = call @relu_1(%140) : (tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xf32>
    %142 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x8x8x64xf32>
    %143 = stablehlo.compare  GT, %140, %142,  FLOAT : (tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xi1>
    %144 = stablehlo.pad %141, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %145 = stablehlo.slice %144 [0:16, 0:8, 0:8, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %146 = stablehlo.slice %144 [0:16, 0:8, 1:9, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %147 = stablehlo.slice %144 [0:16, 0:8, 2:10, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %148 = stablehlo.slice %144 [0:16, 1:9, 0:8, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %149 = stablehlo.slice %144 [0:16, 1:9, 1:9, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %150 = stablehlo.slice %144 [0:16, 1:9, 2:10, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %151 = stablehlo.slice %144 [0:16, 2:10, 0:8, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %152 = stablehlo.slice %144 [0:16, 2:10, 1:9, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %153 = stablehlo.slice %144 [0:16, 2:10, 2:10, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %154 = stablehlo.concatenate %145, %146, %147, %148, %149, %150, %151, %152, %153, dim = 3 : (tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>) -> tensor<16x8x8x576xf32>
    %155 = stablehlo.reshape %154 : (tensor<16x8x8x576xf32>) -> tensor<1024x576xf32>
    %156 = stablehlo.reshape %15 : (tensor<3x3x64x64xf32>) -> tensor<576x64xf32>
    %157 = stablehlo.dot_general %155, %156, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1024x576xf32>, tensor<576x64xf32>) -> tensor<1024x64xf32>
    %158 = stablehlo.reshape %157 : (tensor<1024x64xf32>) -> tensor<16x8x8x64xf32>
    %159 = stablehlo.add %125, %158 : tensor<16x8x8x64xf32>
    %160 = call @relu_1(%159) : (tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xf32>
    %161 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x8x8x64xf32>
    %162 = stablehlo.compare  GT, %159, %161,  FLOAT : (tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xi1>
    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %163 = stablehlo.reduce(%160 init: %cst_2) applies stablehlo.add across dimensions = [1, 2] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x64xf32>
    %cst_3 = stablehlo.constant dense<6.400000e+01> : tensor<f32>
    %164 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<16x64xf32>
    %165 = stablehlo.divide %163, %164 : tensor<16x64xf32>
    %166 = stablehlo.dot_general %165, %19, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x64xf32>, tensor<64x10xf32>) -> tensor<16x10xf32>
    %167:3 = call @log_softmax(%166) : (tensor<16x10xf32>) -> (tensor<16x10xf32>, tensor<16x10xf32>, tensor<16x1xf32>)
    %168 = call @_one_hot(%arg3) : (tensor<16xi32>) -> tensor<16x10xf32>
    %169 = stablehlo.multiply %167#0, %168 : tensor<16x10xf32>
    %cst_4 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %170 = stablehlo.reduce(%169 init: %cst_4) applies stablehlo.add across dimensions = [1] : (tensor<16x10xf32>, tensor<f32>) -> tensor<16xf32>
    %171 = stablehlo.negate %170 : tensor<16xf32>
    %cst_5 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %172 = stablehlo.reduce(%171 init: %cst_5) applies stablehlo.add across dimensions = [0] : (tensor<16xf32>, tensor<f32>) -> tensor<f32>
    %cst_6 = stablehlo.constant dense<1.600000e+01> : tensor<f32>
    %173 = stablehlo.divide %172, %cst_6 : tensor<f32>
    %174 = stablehlo.divide %cst_0, %cst_6 : tensor<f32>
    %175 = stablehlo.broadcast_in_dim %174, dims = [] : (tensor<f32>) -> tensor<16xf32>
    %176 = stablehlo.negate %175 : tensor<16xf32>
    %177 = stablehlo.broadcast_in_dim %176, dims = [0] : (tensor<16xf32>) -> tensor<16x10xf32>
    %178 = stablehlo.multiply %177, %168 : tensor<16x10xf32>
    %179 = call @log_softmax_2(%167#1, %167#2, %178) : (tensor<16x10xf32>, tensor<16x1xf32>, tensor<16x10xf32>) -> tensor<16x10xf32>
    %180 = stablehlo.dot_general %179, %165, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x10xf32>, tensor<16x64xf32>) -> tensor<10x64xf32>
    %181 = stablehlo.transpose %180, dims = [1, 0] : (tensor<10x64xf32>) -> tensor<64x10xf32>
    %182 = stablehlo.dot_general %179, %19, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16x10xf32>, tensor<64x10xf32>) -> tensor<16x64xf32>
    %183 = stablehlo.reshape %181 : (tensor<64x10xf32>) -> tensor<640xf32>
    %184 = stablehlo.pad %183, %cst_1, low = [76864], high = [0], interior = [0] : (tensor<640xf32>, tensor<f32>) -> tensor<77504xf32>
    %185 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<16x64xf32>
    %186 = stablehlo.divide %182, %185 : tensor<16x64xf32>
    %187 = stablehlo.broadcast_in_dim %186, dims = [0, 3] : (tensor<16x64xf32>) -> tensor<16x8x8x64xf32>
    %188 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x8x8x64xf32>
    %189 = stablehlo.select %162, %187, %188 : tensor<16x8x8x64xi1>, tensor<16x8x8x64xf32>
    %190 = stablehlo.reshape %189 : (tensor<16x8x8x64xf32>) -> tensor<1024x64xf32>
    %191 = stablehlo.dot_general %190, %155, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1024x64xf32>, tensor<1024x576xf32>) -> tensor<64x576xf32>
    %192 = stablehlo.transpose %191, dims = [1, 0] : (tensor<64x576xf32>) -> tensor<576x64xf32>
    %193 = stablehlo.dot_general %190, %156, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<1024x64xf32>, tensor<576x64xf32>) -> tensor<1024x576xf32>
    %194 = stablehlo.reshape %192 : (tensor<576x64xf32>) -> tensor<3x3x64x64xf32>
    %195 = stablehlo.reshape %194 : (tensor<3x3x64x64xf32>) -> tensor<36864xf32>
    %196 = stablehlo.pad %195, %cst_1, low = [37952], high = [2688], interior = [0] : (tensor<36864xf32>, tensor<f32>) -> tensor<77504xf32>
    %197 = stablehlo.add %184, %196 : tensor<77504xf32>
    %198 = stablehlo.reshape %193 : (tensor<1024x576xf32>) -> tensor<16x8x8x576xf32>
    %199 = stablehlo.slice %198 [0:16, 0:8, 0:8, 0:64] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %200 = stablehlo.slice %198 [0:16, 0:8, 0:8, 64:128] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %201 = stablehlo.slice %198 [0:16, 0:8, 0:8, 128:192] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %202 = stablehlo.slice %198 [0:16, 0:8, 0:8, 192:256] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %203 = stablehlo.slice %198 [0:16, 0:8, 0:8, 256:320] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %204 = stablehlo.slice %198 [0:16, 0:8, 0:8, 320:384] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %205 = stablehlo.slice %198 [0:16, 0:8, 0:8, 384:448] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %206 = stablehlo.slice %198 [0:16, 0:8, 0:8, 448:512] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %207 = stablehlo.slice %198 [0:16, 0:8, 0:8, 512:576] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %208 = stablehlo.pad %207, %cst_1, low = [0, 2, 2, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %209 = stablehlo.pad %206, %cst_1, low = [0, 2, 1, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %210 = stablehlo.add %208, %209 : tensor<16x10x10x64xf32>
    %211 = stablehlo.pad %205, %cst_1, low = [0, 2, 0, 0], high = [0, 0, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %212 = stablehlo.add %210, %211 : tensor<16x10x10x64xf32>
    %213 = stablehlo.pad %204, %cst_1, low = [0, 1, 2, 0], high = [0, 1, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %214 = stablehlo.add %212, %213 : tensor<16x10x10x64xf32>
    %215 = stablehlo.pad %203, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %216 = stablehlo.add %214, %215 : tensor<16x10x10x64xf32>
    %217 = stablehlo.pad %202, %cst_1, low = [0, 1, 0, 0], high = [0, 1, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %218 = stablehlo.add %216, %217 : tensor<16x10x10x64xf32>
    %219 = stablehlo.pad %201, %cst_1, low = [0, 0, 2, 0], high = [0, 2, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %220 = stablehlo.add %218, %219 : tensor<16x10x10x64xf32>
    %221 = stablehlo.pad %200, %cst_1, low = [0, 0, 1, 0], high = [0, 2, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %222 = stablehlo.add %220, %221 : tensor<16x10x10x64xf32>
    %223 = stablehlo.pad %199, %cst_1, low = [0, 0, 0, 0], high = [0, 2, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %224 = stablehlo.add %222, %223 : tensor<16x10x10x64xf32>
    %225 = stablehlo.pad %224, %cst_1, low = [0, -1, -1, 0], high = [0, -1, -1, 0], interior = [0, 0, 0, 0] : (tensor<16x10x10x64xf32>, tensor<f32>) -> tensor<16x8x8x64xf32>
    %226 = stablehlo.slice %225 [0:16, 0:8, 0:8, 0:64] : (tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xf32>
    %227 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x8x8x64xf32>
    %228 = stablehlo.select %143, %226, %227 : tensor<16x8x8x64xi1>, tensor<16x8x8x64xf32>
    %229 = stablehlo.reshape %228 : (tensor<16x8x8x64xf32>) -> tensor<1024x64xf32>
    %230 = stablehlo.dot_general %229, %137, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1024x64xf32>, tensor<1024x288xf32>) -> tensor<64x288xf32>
    %231 = stablehlo.transpose %230, dims = [1, 0] : (tensor<64x288xf32>) -> tensor<288x64xf32>
    %232 = stablehlo.dot_general %229, %138, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<1024x64xf32>, tensor<288x64xf32>) -> tensor<1024x288xf32>
    %233 = stablehlo.reshape %231 : (tensor<288x64xf32>) -> tensor<3x3x32x64xf32>
    %234 = stablehlo.reshape %233 : (tensor<3x3x32x64xf32>) -> tensor<18432xf32>
    %235 = stablehlo.pad %234, %cst_1, low = [19520], high = [39552], interior = [0] : (tensor<18432xf32>, tensor<f32>) -> tensor<77504xf32>
    %236 = stablehlo.add %197, %235 : tensor<77504xf32>
    %237 = stablehlo.reshape %232 : (tensor<1024x288xf32>) -> tensor<16x8x8x288xf32>
    %238 = stablehlo.slice %237 [0:16, 0:8, 0:8, 0:32] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %239 = stablehlo.slice %237 [0:16, 0:8, 0:8, 32:64] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %240 = stablehlo.slice %237 [0:16, 0:8, 0:8, 64:96] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %241 = stablehlo.slice %237 [0:16, 0:8, 0:8, 96:128] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %242 = stablehlo.slice %237 [0:16, 0:8, 0:8, 128:160] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %243 = stablehlo.slice %237 [0:16, 0:8, 0:8, 160:192] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %244 = stablehlo.slice %237 [0:16, 0:8, 0:8, 192:224] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %245 = stablehlo.slice %237 [0:16, 0:8, 0:8, 224:256] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %246 = stablehlo.slice %237 [0:16, 0:8, 0:8, 256:288] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %247 = stablehlo.pad %246, %cst_1, low = [0, 2, 2, 0], high = [0, 0, 0, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %248 = stablehlo.pad %245, %cst_1, low = [0, 2, 1, 0], high = [0, 0, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %249 = stablehlo.add %247, %248 : tensor<16x17x17x32xf32>
    %250 = stablehlo.pad %244, %cst_1, low = [0, 2, 0, 0], high = [0, 0, 2, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %251 = stablehlo.add %249, %250 : tensor<16x17x17x32xf32>
    %252 = stablehlo.pad %243, %cst_1, low = [0, 1, 2, 0], high = [0, 1, 0, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %253 = stablehlo.add %251, %252 : tensor<16x17x17x32xf32>
    %254 = stablehlo.pad %242, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %255 = stablehlo.add %253, %254 : tensor<16x17x17x32xf32>
    %256 = stablehlo.pad %241, %cst_1, low = [0, 1, 0, 0], high = [0, 1, 2, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %257 = stablehlo.add %255, %256 : tensor<16x17x17x32xf32>
    %258 = stablehlo.pad %240, %cst_1, low = [0, 0, 2, 0], high = [0, 2, 0, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %259 = stablehlo.add %257, %258 : tensor<16x17x17x32xf32>
    %260 = stablehlo.pad %239, %cst_1, low = [0, 0, 1, 0], high = [0, 2, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %261 = stablehlo.add %259, %260 : tensor<16x17x17x32xf32>
    %262 = stablehlo.pad %238, %cst_1, low = [0, 0, 0, 0], high = [0, 2, 2, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %263 = stablehlo.add %261, %262 : tensor<16x17x17x32xf32>
    %264 = stablehlo.pad %263, %cst_1, low = [0, 0, 0, 0], high = [0, -1, -1, 0], interior = [0, 0, 0, 0] : (tensor<16x17x17x32xf32>, tensor<f32>) -> tensor<16x16x16x32xf32>
    %265 = stablehlo.slice %264 [0:16, 0:16, 0:16, 0:32] : (tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
    %266 = stablehlo.dot_general %189, %122, contracting_dims = [0, 1, 2] x [0, 1, 2], precision = [DEFAULT, DEFAULT] : (tensor<16x8x8x64xf32>, tensor<16x8x8x32xf32>) -> tensor<64x32xf32>
    %267 = stablehlo.transpose %266, dims = [1, 0] : (tensor<64x32xf32>) -> tensor<32x64xf32>
    %268 = stablehlo.dot_general %189, %124, contracting_dims = [3] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16x8x8x64xf32>, tensor<32x64xf32>) -> tensor<16x8x8x32xf32>
    %269 = stablehlo.broadcast_in_dim %267, dims = [2, 3] : (tensor<32x64xf32>) -> tensor<1x1x32x64xf32>
    %270 = stablehlo.pad %269, %cst_1, low = [0, 0, 0, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<1x1x32x64xf32>, tensor<f32>) -> tensor<1x1x32x64xf32>
    %271 = stablehlo.reshape %270 : (tensor<1x1x32x64xf32>) -> tensor<2048xf32>
    %272 = stablehlo.pad %271, %cst_1, low = [74816], high = [640], interior = [0] : (tensor<2048xf32>, tensor<f32>) -> tensor<77504xf32>
    %273 = stablehlo.add %236, %272 : tensor<77504xf32>
    %274 = stablehlo.pad %268, %cst_1, low = [0, 0, 0, 0], high = [0, 1, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x16x16x32xf32>
    %275 = stablehlo.add %265, %274 : tensor<16x16x16x32xf32>
    %276 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x16x16x32xf32>
    %277 = stablehlo.select %121, %275, %276 : tensor<16x16x16x32xi1>, tensor<16x16x16x32xf32>
    %278 = stablehlo.reshape %277 : (tensor<16x16x16x32xf32>) -> tensor<4096x32xf32>
    %279 = stablehlo.dot_general %278, %114, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4096x32xf32>, tensor<4096x288xf32>) -> tensor<32x288xf32>
    %280 = stablehlo.transpose %279, dims = [1, 0] : (tensor<32x288xf32>) -> tensor<288x32xf32>
    %281 = stablehlo.dot_general %278, %115, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<4096x32xf32>, tensor<288x32xf32>) -> tensor<4096x288xf32>
    %282 = stablehlo.reshape %280 : (tensor<288x32xf32>) -> tensor<3x3x32x32xf32>
    %283 = stablehlo.reshape %282 : (tensor<3x3x32x32xf32>) -> tensor<9216xf32>
    %284 = stablehlo.pad %283, %cst_1, low = [9792], high = [58496], interior = [0] : (tensor<9216xf32>, tensor<f32>) -> tensor<77504xf32>
    %285 = stablehlo.add %273, %284 : tensor<77504xf32>
    %286 = stablehlo.reshape %281 : (tensor<4096x288xf32>) -> tensor<16x16x16x288xf32>
    %287 = stablehlo.slice %286 [0:16, 0:16, 0:16, 0:32] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %288 = stablehlo.slice %286 [0:16, 0:16, 0:16, 32:64] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %289 = stablehlo.slice %286 [0:16, 0:16, 0:16, 64:96] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %290 = stablehlo.slice %286 [0:16, 0:16, 0:16, 96:128] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %291 = stablehlo.slice %286 [0:16, 0:16, 0:16, 128:160] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %292 = stablehlo.slice %286 [0:16, 0:16, 0:16, 160:192] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %293 = stablehlo.slice %286 [0:16, 0:16, 0:16, 192:224] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %294 = stablehlo.slice %286 [0:16, 0:16, 0:16, 224:256] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %295 = stablehlo.slice %286 [0:16, 0:16, 0:16, 256:288] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %296 = stablehlo.pad %295, %cst_1, low = [0, 2, 2, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %297 = stablehlo.pad %294, %cst_1, low = [0, 2, 1, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %298 = stablehlo.add %296, %297 : tensor<16x18x18x32xf32>
    %299 = stablehlo.pad %293, %cst_1, low = [0, 2, 0, 0], high = [0, 0, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %300 = stablehlo.add %298, %299 : tensor<16x18x18x32xf32>
    %301 = stablehlo.pad %292, %cst_1, low = [0, 1, 2, 0], high = [0, 1, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %302 = stablehlo.add %300, %301 : tensor<16x18x18x32xf32>
    %303 = stablehlo.pad %291, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %304 = stablehlo.add %302, %303 : tensor<16x18x18x32xf32>
    %305 = stablehlo.pad %290, %cst_1, low = [0, 1, 0, 0], high = [0, 1, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %306 = stablehlo.add %304, %305 : tensor<16x18x18x32xf32>
    %307 = stablehlo.pad %289, %cst_1, low = [0, 0, 2, 0], high = [0, 2, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %308 = stablehlo.add %306, %307 : tensor<16x18x18x32xf32>
    %309 = stablehlo.pad %288, %cst_1, low = [0, 0, 1, 0], high = [0, 2, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %310 = stablehlo.add %308, %309 : tensor<16x18x18x32xf32>
    %311 = stablehlo.pad %287, %cst_1, low = [0, 0, 0, 0], high = [0, 2, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %312 = stablehlo.add %310, %311 : tensor<16x18x18x32xf32>
    %313 = stablehlo.pad %312, %cst_1, low = [0, -1, -1, 0], high = [0, -1, -1, 0], interior = [0, 0, 0, 0] : (tensor<16x18x18x32xf32>, tensor<f32>) -> tensor<16x16x16x32xf32>
    %314 = stablehlo.slice %313 [0:16, 0:16, 0:16, 0:32] : (tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
    %315 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x16x16x32xf32>
    %316 = stablehlo.select %102, %314, %315 : tensor<16x16x16x32xi1>, tensor<16x16x16x32xf32>
    %317 = stablehlo.reshape %316 : (tensor<16x16x16x32xf32>) -> tensor<4096x32xf32>
    %318 = stablehlo.dot_general %317, %96, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4096x32xf32>, tensor<4096x144xf32>) -> tensor<32x144xf32>
    %319 = stablehlo.transpose %318, dims = [1, 0] : (tensor<32x144xf32>) -> tensor<144x32xf32>
    %320 = stablehlo.dot_general %317, %97, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<4096x32xf32>, tensor<144x32xf32>) -> tensor<4096x144xf32>
    %321 = stablehlo.reshape %319 : (tensor<144x32xf32>) -> tensor<3x3x16x32xf32>
    %322 = stablehlo.reshape %321 : (tensor<3x3x16x32xf32>) -> tensor<4608xf32>
    %323 = stablehlo.pad %322, %cst_1, low = [5184], high = [67712], interior = [0] : (tensor<4608xf32>, tensor<f32>) -> tensor<77504xf32>
    %324 = stablehlo.add %285, %323 : tensor<77504xf32>
    %325 = stablehlo.reshape %320 : (tensor<4096x144xf32>) -> tensor<16x16x16x144xf32>
    %326 = stablehlo.slice %325 [0:16, 0:16, 0:16, 0:16] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %327 = stablehlo.slice %325 [0:16, 0:16, 0:16, 16:32] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %328 = stablehlo.slice %325 [0:16, 0:16, 0:16, 32:48] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %329 = stablehlo.slice %325 [0:16, 0:16, 0:16, 48:64] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %330 = stablehlo.slice %325 [0:16, 0:16, 0:16, 64:80] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %331 = stablehlo.slice %325 [0:16, 0:16, 0:16, 80:96] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %332 = stablehlo.slice %325 [0:16, 0:16, 0:16, 96:112] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %333 = stablehlo.slice %325 [0:16, 0:16, 0:16, 112:128] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %334 = stablehlo.slice %325 [0:16, 0:16, 0:16, 128:144] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %335 = stablehlo.pad %334, %cst_1, low = [0, 2, 2, 0], high = [0, 0, 0, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %336 = stablehlo.pad %333, %cst_1, low = [0, 2, 1, 0], high = [0, 0, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %337 = stablehlo.add %335, %336 : tensor<16x33x33x16xf32>
    %338 = stablehlo.pad %332, %cst_1, low = [0, 2, 0, 0], high = [0, 0, 2, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %339 = stablehlo.add %337, %338 : tensor<16x33x33x16xf32>
    %340 = stablehlo.pad %331, %cst_1, low = [0, 1, 2, 0], high = [0, 1, 0, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %341 = stablehlo.add %339, %340 : tensor<16x33x33x16xf32>
    %342 = stablehlo.pad %330, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %343 = stablehlo.add %341, %342 : tensor<16x33x33x16xf32>
    %344 = stablehlo.pad %329, %cst_1, low = [0, 1, 0, 0], high = [0, 1, 2, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %345 = stablehlo.add %343, %344 : tensor<16x33x33x16xf32>
    %346 = stablehlo.pad %328, %cst_1, low = [0, 0, 2, 0], high = [0, 2, 0, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %347 = stablehlo.add %345, %346 : tensor<16x33x33x16xf32>
    %348 = stablehlo.pad %327, %cst_1, low = [0, 0, 1, 0], high = [0, 2, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %349 = stablehlo.add %347, %348 : tensor<16x33x33x16xf32>
    %350 = stablehlo.pad %326, %cst_1, low = [0, 0, 0, 0], high = [0, 2, 2, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %351 = stablehlo.add %349, %350 : tensor<16x33x33x16xf32>
    %352 = stablehlo.pad %351, %cst_1, low = [0, 0, 0, 0], high = [0, -1, -1, 0], interior = [0, 0, 0, 0] : (tensor<16x33x33x16xf32>, tensor<f32>) -> tensor<16x32x32x16xf32>
    %353 = stablehlo.slice %352 [0:16, 0:32, 0:32, 0:16] : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %354 = stablehlo.dot_general %277, %81, contracting_dims = [0, 1, 2] x [0, 1, 2], precision = [DEFAULT, DEFAULT] : (tensor<16x16x16x32xf32>, tensor<16x16x16x16xf32>) -> tensor<32x16xf32>
    %355 = stablehlo.transpose %354, dims = [1, 0] : (tensor<32x16xf32>) -> tensor<16x32xf32>
    %356 = stablehlo.dot_general %277, %83, contracting_dims = [3] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16x16x16x32xf32>, tensor<16x32xf32>) -> tensor<16x16x16x16xf32>
    %357 = stablehlo.broadcast_in_dim %355, dims = [2, 3] : (tensor<16x32xf32>) -> tensor<1x1x16x32xf32>
    %358 = stablehlo.pad %357, %cst_1, low = [0, 0, 0, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<1x1x16x32xf32>, tensor<f32>) -> tensor<1x1x16x32xf32>
    %359 = stablehlo.reshape %358 : (tensor<1x1x16x32xf32>) -> tensor<512xf32>
    %360 = stablehlo.pad %359, %cst_1, low = [19008], high = [57984], interior = [0] : (tensor<512xf32>, tensor<f32>) -> tensor<77504xf32>
    %361 = stablehlo.add %324, %360 : tensor<77504xf32>
    %362 = stablehlo.pad %356, %cst_1, low = [0, 0, 0, 0], high = [0, 1, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x32x32x16xf32>
    %363 = stablehlo.add %353, %362 : tensor<16x32x32x16xf32>
    %364 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %365 = stablehlo.select %80, %363, %364 : tensor<16x32x32x16xi1>, tensor<16x32x32x16xf32>
    %366 = stablehlo.reshape %365 : (tensor<16x32x32x16xf32>) -> tensor<16384x16xf32>
    %367 = stablehlo.dot_general %366, %73, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16384x16xf32>, tensor<16384x144xf32>) -> tensor<16x144xf32>
    %368 = stablehlo.transpose %367, dims = [1, 0] : (tensor<16x144xf32>) -> tensor<144x16xf32>
    %369 = stablehlo.dot_general %366, %74, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16384x16xf32>, tensor<144x16xf32>) -> tensor<16384x144xf32>
    %370 = stablehlo.reshape %368 : (tensor<144x16xf32>) -> tensor<3x3x16x16xf32>
    %371 = stablehlo.reshape %370 : (tensor<3x3x16x16xf32>) -> tensor<2304xf32>
    %372 = stablehlo.pad %371, %cst_1, low = [2880], high = [72320], interior = [0] : (tensor<2304xf32>, tensor<f32>) -> tensor<77504xf32>
    %373 = stablehlo.add %361, %372 : tensor<77504xf32>
    %374 = stablehlo.reshape %369 : (tensor<16384x144xf32>) -> tensor<16x32x32x144xf32>
    %375 = stablehlo.slice %374 [0:16, 0:32, 0:32, 0:16] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %376 = stablehlo.slice %374 [0:16, 0:32, 0:32, 16:32] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %377 = stablehlo.slice %374 [0:16, 0:32, 0:32, 32:48] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %378 = stablehlo.slice %374 [0:16, 0:32, 0:32, 48:64] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %379 = stablehlo.slice %374 [0:16, 0:32, 0:32, 64:80] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %380 = stablehlo.slice %374 [0:16, 0:32, 0:32, 80:96] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %381 = stablehlo.slice %374 [0:16, 0:32, 0:32, 96:112] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %382 = stablehlo.slice %374 [0:16, 0:32, 0:32, 112:128] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %383 = stablehlo.slice %374 [0:16, 0:32, 0:32, 128:144] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %384 = stablehlo.pad %383, %cst_1, low = [0, 2, 2, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %385 = stablehlo.pad %382, %cst_1, low = [0, 2, 1, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %386 = stablehlo.add %384, %385 : tensor<16x34x34x16xf32>
    %387 = stablehlo.pad %381, %cst_1, low = [0, 2, 0, 0], high = [0, 0, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %388 = stablehlo.add %386, %387 : tensor<16x34x34x16xf32>
    %389 = stablehlo.pad %380, %cst_1, low = [0, 1, 2, 0], high = [0, 1, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %390 = stablehlo.add %388, %389 : tensor<16x34x34x16xf32>
    %391 = stablehlo.pad %379, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %392 = stablehlo.add %390, %391 : tensor<16x34x34x16xf32>
    %393 = stablehlo.pad %378, %cst_1, low = [0, 1, 0, 0], high = [0, 1, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %394 = stablehlo.add %392, %393 : tensor<16x34x34x16xf32>
    %395 = stablehlo.pad %377, %cst_1, low = [0, 0, 2, 0], high = [0, 2, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %396 = stablehlo.add %394, %395 : tensor<16x34x34x16xf32>
    %397 = stablehlo.pad %376, %cst_1, low = [0, 0, 1, 0], high = [0, 2, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %398 = stablehlo.add %396, %397 : tensor<16x34x34x16xf32>
    %399 = stablehlo.pad %375, %cst_1, low = [0, 0, 0, 0], high = [0, 2, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %400 = stablehlo.add %398, %399 : tensor<16x34x34x16xf32>
    %401 = stablehlo.pad %400, %cst_1, low = [0, -1, -1, 0], high = [0, -1, -1, 0], interior = [0, 0, 0, 0] : (tensor<16x34x34x16xf32>, tensor<f32>) -> tensor<16x32x32x16xf32>
    %402 = stablehlo.slice %401 [0:16, 0:32, 0:32, 0:16] : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %403 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %404 = stablehlo.select %61, %402, %403 : tensor<16x32x32x16xi1>, tensor<16x32x32x16xf32>
    %405 = stablehlo.reshape %404 : (tensor<16x32x32x16xf32>) -> tensor<16384x16xf32>
    %406 = stablehlo.dot_general %405, %55, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16384x16xf32>, tensor<16384x144xf32>) -> tensor<16x144xf32>
    %407 = stablehlo.transpose %406, dims = [1, 0] : (tensor<16x144xf32>) -> tensor<144x16xf32>
    %408 = stablehlo.dot_general %405, %56, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16384x16xf32>, tensor<144x16xf32>) -> tensor<16384x144xf32>
    %409 = stablehlo.reshape %407 : (tensor<144x16xf32>) -> tensor<3x3x16x16xf32>
    %410 = stablehlo.reshape %409 : (tensor<3x3x16x16xf32>) -> tensor<2304xf32>
    %411 = stablehlo.pad %410, %cst_1, low = [576], high = [74624], interior = [0] : (tensor<2304xf32>, tensor<f32>) -> tensor<77504xf32>
    %412 = stablehlo.add %373, %411 : tensor<77504xf32>
    %413 = stablehlo.reshape %408 : (tensor<16384x144xf32>) -> tensor<16x32x32x144xf32>
    %414 = stablehlo.slice %413 [0:16, 0:32, 0:32, 0:16] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %415 = stablehlo.slice %413 [0:16, 0:32, 0:32, 16:32] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %416 = stablehlo.slice %413 [0:16, 0:32, 0:32, 32:48] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %417 = stablehlo.slice %413 [0:16, 0:32, 0:32, 48:64] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %418 = stablehlo.slice %413 [0:16, 0:32, 0:32, 64:80] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %419 = stablehlo.slice %413 [0:16, 0:32, 0:32, 80:96] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %420 = stablehlo.slice %413 [0:16, 0:32, 0:32, 96:112] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %421 = stablehlo.slice %413 [0:16, 0:32, 0:32, 112:128] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %422 = stablehlo.slice %413 [0:16, 0:32, 0:32, 128:144] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %423 = stablehlo.pad %422, %cst_1, low = [0, 2, 2, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %424 = stablehlo.pad %421, %cst_1, low = [0, 2, 1, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %425 = stablehlo.add %423, %424 : tensor<16x34x34x16xf32>
    %426 = stablehlo.pad %420, %cst_1, low = [0, 2, 0, 0], high = [0, 0, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %427 = stablehlo.add %425, %426 : tensor<16x34x34x16xf32>
    %428 = stablehlo.pad %419, %cst_1, low = [0, 1, 2, 0], high = [0, 1, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %429 = stablehlo.add %427, %428 : tensor<16x34x34x16xf32>
    %430 = stablehlo.pad %418, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %431 = stablehlo.add %429, %430 : tensor<16x34x34x16xf32>
    %432 = stablehlo.pad %417, %cst_1, low = [0, 1, 0, 0], high = [0, 1, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %433 = stablehlo.add %431, %432 : tensor<16x34x34x16xf32>
    %434 = stablehlo.pad %416, %cst_1, low = [0, 0, 2, 0], high = [0, 2, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %435 = stablehlo.add %433, %434 : tensor<16x34x34x16xf32>
    %436 = stablehlo.pad %415, %cst_1, low = [0, 0, 1, 0], high = [0, 2, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %437 = stablehlo.add %435, %436 : tensor<16x34x34x16xf32>
    %438 = stablehlo.pad %414, %cst_1, low = [0, 0, 0, 0], high = [0, 2, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %439 = stablehlo.add %437, %438 : tensor<16x34x34x16xf32>
    %440 = stablehlo.pad %439, %cst_1, low = [0, -1, -1, 0], high = [0, -1, -1, 0], interior = [0, 0, 0, 0] : (tensor<16x34x34x16xf32>, tensor<f32>) -> tensor<16x32x32x16xf32>
    %441 = stablehlo.slice %440 [0:16, 0:32, 0:32, 0:16] : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %442 = stablehlo.add %365, %441 : tensor<16x32x32x16xf32>
    %443 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %444 = stablehlo.select %43, %442, %443 : tensor<16x32x32x16xi1>, tensor<16x32x32x16xf32>
    %445 = stablehlo.reshape %444 : (tensor<16x32x32x16xf32>) -> tensor<16384x16xf32>
    %446 = stablehlo.dot_general %445, %37, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16384x16xf32>, tensor<16384x36xf32>) -> tensor<16x36xf32>
    %447 = stablehlo.transpose %446, dims = [1, 0] : (tensor<16x36xf32>) -> tensor<36x16xf32>
    %448 = stablehlo.reshape %447 : (tensor<36x16xf32>) -> tensor<3x3x4x16xf32>
    %449 = stablehlo.reshape %448 : (tensor<3x3x4x16xf32>) -> tensor<576xf32>
    %450 = stablehlo.pad %449, %cst_1, low = [0], high = [76928], interior = [0] : (tensor<576xf32>, tensor<f32>) -> tensor<77504xf32>
    %451 = stablehlo.add %412, %450 : tensor<77504xf32>
    %cst_7 = stablehlo.constant dense<0.899999976> : tensor<f32>
    %452 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<77504xf32>
    %453 = stablehlo.multiply %452, %arg1 : tensor<77504xf32>
    %454 = stablehlo.add %453, %451 : tensor<77504xf32>
    %cst_8 = stablehlo.constant dense<0.00999999977> : tensor<f32>
    %455 = stablehlo.broadcast_in_dim %cst_8, dims = [] : (tensor<f32>) -> tensor<77504xf32>
    %456 = stablehlo.multiply %455, %454 : tensor<77504xf32>
    %457 = stablehlo.subtract %arg0, %456 : tensor<77504xf32>
    return %457, %454, %173 : tensor<77504xf32>, tensor<77504xf32>, tensor<f32>
  }
  func.func private @relu(%arg0: tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %1 = stablehlo.maximum %arg0, %0 : tensor<16x32x32x16xf32>
    return %1 : tensor<16x32x32x16xf32>
  }
  func.func private @relu_0(%arg0: tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<16x16x16x32xf32>
    %1 = stablehlo.maximum %arg0, %0 : tensor<16x16x16x32xf32>
    return %1 : tensor<16x16x16x32xf32>
  }
  func.func private @relu_1(%arg0: tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xf32> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<16x8x8x64xf32>
    %1 = stablehlo.maximum %arg0, %0 : tensor<16x8x8x64xf32>
    return %1 : tensor<16x8x8x64xf32>
  }
  func.func private @log_softmax(%arg0: tensor<16x10xf32>) -> (tensor<16x10xf32>, tensor<16x10xf32>, tensor<16x1xf32>) {
    %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %0 = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.maximum across dimensions = [1] : (tensor<16x10xf32>, tensor<f32>) -> tensor<16xf32>
    %cst_0 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %1 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<16xf32>
    %2 = stablehlo.maximum %1, %0 : tensor<16xf32>
    %3 = stablehlo.broadcast_in_dim %2, dims = [0] : (tensor<16xf32>) -> tensor<16x1xf32>
    %4 = stablehlo.broadcast_in_dim %3, dims = [0, 1] : (tensor<16x1xf32>) -> tensor<16x10xf32>
    %5 = stablehlo.subtract %arg0, %4 : tensor<16x10xf32>
    %6 = stablehlo.exponential %5 : tensor<16x10xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %7 = stablehlo.reduce(%6 init: %cst_1) applies stablehlo.add across dimensions = [1] : (tensor<16x10xf32>, tensor<f32>) -> tensor<16xf32>
    %8 = stablehlo.broadcast_in_dim %7, dims = [0] : (tensor<16xf32>) -> tensor<16x1xf32>
    %9 = stablehlo.log %8 : tensor<16x1xf32>
    %10 = stablehlo.broadcast_in_dim %9, dims = [0, 1] : (tensor<16x1xf32>) -> tensor<16x10xf32>
    %11 = stablehlo.subtract %5, %10 : tensor<16x10xf32>
    return %11, %6, %8 : tensor<16x10xf32>, tensor<16x10xf32>, tensor<16x1xf32>
  }
  func.func private @_one_hot(%arg0: tensor<16xi32>) -> tensor<16x10xf32> {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<16xi32>) -> tensor<16x1xi32>
    %1 = stablehlo.iota dim = 1 : tensor<1x10xi32>
    %2 = stablehlo.broadcast_in_dim %0, dims = [0, 1] : (tensor<16x1xi32>) -> tensor<16x10xi32>
    %3 = stablehlo.broadcast_in_dim %1, dims = [0, 1] : (tensor<1x10xi32>) -> tensor<16x10xi32>
    %4 = stablehlo.compare  EQ, %2, %3,  SIGNED : (tensor<16x10xi32>, tensor<16x10xi32>) -> tensor<16x10xi1>
    %5 = stablehlo.convert %4 : (tensor<16x10xi1>) -> tensor<16x10xf32>
    return %5 : tensor<16x10xf32>
  }
  func.func private @log_softmax_2(%arg0: tensor<16x10xf32>, %arg1: tensor<16x1xf32>, %arg2: tensor<16x10xf32>) -> tensor<16x10xf32> {
    %0 = stablehlo.negate %arg2 : tensor<16x10xf32>
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %1 = stablehlo.reduce(%0 init: %cst) applies stablehlo.add across dimensions = [1] : (tensor<16x10xf32>, tensor<f32>) -> tensor<16xf32>
    %2 = stablehlo.reshape %1 : (tensor<16xf32>) -> tensor<16x1xf32>
    %3 = stablehlo.divide %2, %arg1 : tensor<16x1xf32>
    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %4 = stablehlo.reduce(%3 init: %cst_0) applies stablehlo.add across dimensions = [1] : (tensor<16x1xf32>, tensor<f32>) -> tensor<16xf32>
    %5 = stablehlo.broadcast_in_dim %4, dims = [0] : (tensor<16xf32>) -> tensor<16x10xf32>
    %6 = stablehlo.multiply %5, %arg0 : tensor<16x10xf32>
    %7 = stablehlo.add %arg2, %6 : tensor<16x10xf32>
    return %7 : tensor<16x10xf32>
  }
}
