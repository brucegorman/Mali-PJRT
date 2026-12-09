module @jit_step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<77360xf32> {mhlo.sharding = "{replicated}"}, %arg1: tensor<77360xf32> {mhlo.sharding = "{replicated}"}, %arg2: tensor<16x32x32x3xui8> {mhlo.sharding = "{replicated}"}, %arg3: tensor<16xi32> {mhlo.sharding = "{replicated}"}) -> (tensor<77360xf32> {jax.result_info = "result[0][0]"}, tensor<77360xf32> {jax.result_info = "result[0][1]"}, tensor<f32> {jax.result_info = "result[1]"}) {
    %0 = stablehlo.slice %arg0 [0:432] : (tensor<77360xf32>) -> tensor<432xf32>
    %1 = stablehlo.reshape %0 : (tensor<432xf32>) -> tensor<3x3x3x16xf32>
    %2 = stablehlo.slice %arg0 [432:2736] : (tensor<77360xf32>) -> tensor<2304xf32>
    %3 = stablehlo.reshape %2 : (tensor<2304xf32>) -> tensor<3x3x16x16xf32>
    %4 = stablehlo.slice %arg0 [2736:5040] : (tensor<77360xf32>) -> tensor<2304xf32>
    %5 = stablehlo.reshape %4 : (tensor<2304xf32>) -> tensor<3x3x16x16xf32>
    %6 = stablehlo.slice %arg0 [5040:9648] : (tensor<77360xf32>) -> tensor<4608xf32>
    %7 = stablehlo.reshape %6 : (tensor<4608xf32>) -> tensor<3x3x16x32xf32>
    %8 = stablehlo.slice %arg0 [9648:18864] : (tensor<77360xf32>) -> tensor<9216xf32>
    %9 = stablehlo.reshape %8 : (tensor<9216xf32>) -> tensor<3x3x32x32xf32>
    %10 = stablehlo.slice %arg0 [18864:19376] : (tensor<77360xf32>) -> tensor<512xf32>
    %11 = stablehlo.reshape %10 : (tensor<512xf32>) -> tensor<1x1x16x32xf32>
    %12 = stablehlo.slice %arg0 [19376:37808] : (tensor<77360xf32>) -> tensor<18432xf32>
    %13 = stablehlo.reshape %12 : (tensor<18432xf32>) -> tensor<3x3x32x64xf32>
    %14 = stablehlo.slice %arg0 [37808:74672] : (tensor<77360xf32>) -> tensor<36864xf32>
    %15 = stablehlo.reshape %14 : (tensor<36864xf32>) -> tensor<3x3x64x64xf32>
    %16 = stablehlo.slice %arg0 [74672:76720] : (tensor<77360xf32>) -> tensor<2048xf32>
    %17 = stablehlo.reshape %16 : (tensor<2048xf32>) -> tensor<1x1x32x64xf32>
    %18 = stablehlo.slice %arg0 [76720:77360] : (tensor<77360xf32>) -> tensor<640xf32>
    %19 = stablehlo.reshape %18 : (tensor<640xf32>) -> tensor<64x10xf32>
    %20 = stablehlo.convert %arg2 : (tensor<16x32x32x3xui8>) -> tensor<16x32x32x3xf32>
    %cst = stablehlo.constant dense<0.00784313772> : tensor<f32>
    %21 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<16x32x32x3xf32>
    %22 = stablehlo.multiply %20, %21 : tensor<16x32x32x3xf32>
    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %23 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<16x32x32x3xf32>
    %24 = stablehlo.subtract %22, %23 : tensor<16x32x32x3xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %25 = stablehlo.pad %24, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x3xf32>, tensor<f32>) -> tensor<16x34x34x3xf32>
    %26 = stablehlo.slice %25 [0:16, 0:32, 0:32, 0:3] : (tensor<16x34x34x3xf32>) -> tensor<16x32x32x3xf32>
    %27 = stablehlo.slice %25 [0:16, 0:32, 1:33, 0:3] : (tensor<16x34x34x3xf32>) -> tensor<16x32x32x3xf32>
    %28 = stablehlo.slice %25 [0:16, 0:32, 2:34, 0:3] : (tensor<16x34x34x3xf32>) -> tensor<16x32x32x3xf32>
    %29 = stablehlo.slice %25 [0:16, 1:33, 0:32, 0:3] : (tensor<16x34x34x3xf32>) -> tensor<16x32x32x3xf32>
    %30 = stablehlo.slice %25 [0:16, 1:33, 1:33, 0:3] : (tensor<16x34x34x3xf32>) -> tensor<16x32x32x3xf32>
    %31 = stablehlo.slice %25 [0:16, 1:33, 2:34, 0:3] : (tensor<16x34x34x3xf32>) -> tensor<16x32x32x3xf32>
    %32 = stablehlo.slice %25 [0:16, 2:34, 0:32, 0:3] : (tensor<16x34x34x3xf32>) -> tensor<16x32x32x3xf32>
    %33 = stablehlo.slice %25 [0:16, 2:34, 1:33, 0:3] : (tensor<16x34x34x3xf32>) -> tensor<16x32x32x3xf32>
    %34 = stablehlo.slice %25 [0:16, 2:34, 2:34, 0:3] : (tensor<16x34x34x3xf32>) -> tensor<16x32x32x3xf32>
    %35 = stablehlo.concatenate %26, %27, %28, %29, %30, %31, %32, %33, %34, dim = 3 : (tensor<16x32x32x3xf32>, tensor<16x32x32x3xf32>, tensor<16x32x32x3xf32>, tensor<16x32x32x3xf32>, tensor<16x32x32x3xf32>, tensor<16x32x32x3xf32>, tensor<16x32x32x3xf32>, tensor<16x32x32x3xf32>, tensor<16x32x32x3xf32>) -> tensor<16x32x32x27xf32>
    %36 = stablehlo.reshape %35 : (tensor<16x32x32x27xf32>) -> tensor<16384x27xf32>
    %37 = stablehlo.reshape %1 : (tensor<3x3x3x16xf32>) -> tensor<27x16xf32>
    %38 = stablehlo.dot_general %36, %37, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16384x27xf32>, tensor<27x16xf32>) -> tensor<16384x16xf32>
    %39 = stablehlo.reshape %38 : (tensor<16384x16xf32>) -> tensor<16x32x32x16xf32>
    %40 = call @relu(%39) : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %41 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %42 = stablehlo.compare  GT, %39, %41,  FLOAT : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xi1>
    %43 = stablehlo.pad %40, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %44 = stablehlo.slice %43 [0:16, 0:32, 0:32, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %45 = stablehlo.slice %43 [0:16, 0:32, 1:33, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %46 = stablehlo.slice %43 [0:16, 0:32, 2:34, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %47 = stablehlo.slice %43 [0:16, 1:33, 0:32, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %48 = stablehlo.slice %43 [0:16, 1:33, 1:33, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %49 = stablehlo.slice %43 [0:16, 1:33, 2:34, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %50 = stablehlo.slice %43 [0:16, 2:34, 0:32, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %51 = stablehlo.slice %43 [0:16, 2:34, 1:33, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %52 = stablehlo.slice %43 [0:16, 2:34, 2:34, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %53 = stablehlo.concatenate %44, %45, %46, %47, %48, %49, %50, %51, %52, dim = 3 : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x144xf32>
    %54 = stablehlo.reshape %53 : (tensor<16x32x32x144xf32>) -> tensor<16384x144xf32>
    %55 = stablehlo.reshape %3 : (tensor<3x3x16x16xf32>) -> tensor<144x16xf32>
    %56 = stablehlo.dot_general %54, %55, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16384x144xf32>, tensor<144x16xf32>) -> tensor<16384x16xf32>
    %57 = stablehlo.reshape %56 : (tensor<16384x16xf32>) -> tensor<16x32x32x16xf32>
    %58 = call @relu(%57) : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %59 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %60 = stablehlo.compare  GT, %57, %59,  FLOAT : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xi1>
    %61 = stablehlo.pad %58, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %62 = stablehlo.slice %61 [0:16, 0:32, 0:32, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %63 = stablehlo.slice %61 [0:16, 0:32, 1:33, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %64 = stablehlo.slice %61 [0:16, 0:32, 2:34, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %65 = stablehlo.slice %61 [0:16, 1:33, 0:32, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %66 = stablehlo.slice %61 [0:16, 1:33, 1:33, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %67 = stablehlo.slice %61 [0:16, 1:33, 2:34, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %68 = stablehlo.slice %61 [0:16, 2:34, 0:32, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %69 = stablehlo.slice %61 [0:16, 2:34, 1:33, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %70 = stablehlo.slice %61 [0:16, 2:34, 2:34, 0:16] : (tensor<16x34x34x16xf32>) -> tensor<16x32x32x16xf32>
    %71 = stablehlo.concatenate %62, %63, %64, %65, %66, %67, %68, %69, %70, dim = 3 : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x144xf32>
    %72 = stablehlo.reshape %71 : (tensor<16x32x32x144xf32>) -> tensor<16384x144xf32>
    %73 = stablehlo.reshape %5 : (tensor<3x3x16x16xf32>) -> tensor<144x16xf32>
    %74 = stablehlo.dot_general %72, %73, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16384x144xf32>, tensor<144x16xf32>) -> tensor<16384x16xf32>
    %75 = stablehlo.reshape %74 : (tensor<16384x16xf32>) -> tensor<16x32x32x16xf32>
    %76 = stablehlo.add %40, %75 : tensor<16x32x32x16xf32>
    %77 = call @relu(%76) : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %78 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %79 = stablehlo.compare  GT, %76, %78,  FLOAT : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xi1>
    %80 = stablehlo.slice %77 [0:16, 0:32:2, 0:32:2, 0:16] : (tensor<16x32x32x16xf32>) -> tensor<16x16x16x16xf32>
    %81 = stablehlo.slice %11 [0:1, 0:1, 0:16, 0:32] : (tensor<1x1x16x32xf32>) -> tensor<1x1x16x32xf32>
    %82 = stablehlo.reshape %81 : (tensor<1x1x16x32xf32>) -> tensor<16x32xf32>
    %83 = stablehlo.dot_general %80, %82, contracting_dims = [3] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x16x16x16xf32>, tensor<16x32xf32>) -> tensor<16x16x16x32xf32>
    %84 = stablehlo.pad %77, %cst_1, low = [0, 0, 0, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %85 = stablehlo.slice %84 [0:16, 0:31:2, 0:31:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %86 = stablehlo.slice %84 [0:16, 0:31:2, 1:32:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %87 = stablehlo.slice %84 [0:16, 0:31:2, 2:33:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %88 = stablehlo.slice %84 [0:16, 1:32:2, 0:31:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %89 = stablehlo.slice %84 [0:16, 1:32:2, 1:32:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %90 = stablehlo.slice %84 [0:16, 1:32:2, 2:33:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %91 = stablehlo.slice %84 [0:16, 2:33:2, 0:31:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %92 = stablehlo.slice %84 [0:16, 2:33:2, 1:32:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %93 = stablehlo.slice %84 [0:16, 2:33:2, 2:33:2, 0:16] : (tensor<16x33x33x16xf32>) -> tensor<16x16x16x16xf32>
    %94 = stablehlo.concatenate %85, %86, %87, %88, %89, %90, %91, %92, %93, dim = 3 : (tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>, tensor<16x16x16x16xf32>) -> tensor<16x16x16x144xf32>
    %95 = stablehlo.reshape %94 : (tensor<16x16x16x144xf32>) -> tensor<4096x144xf32>
    %96 = stablehlo.reshape %7 : (tensor<3x3x16x32xf32>) -> tensor<144x32xf32>
    %97 = stablehlo.dot_general %95, %96, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4096x144xf32>, tensor<144x32xf32>) -> tensor<4096x32xf32>
    %98 = stablehlo.reshape %97 : (tensor<4096x32xf32>) -> tensor<16x16x16x32xf32>
    %99 = call @relu_0(%98) : (tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
    %100 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x16x16x32xf32>
    %101 = stablehlo.compare  GT, %98, %100,  FLOAT : (tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xi1>
    %102 = stablehlo.pad %99, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %103 = stablehlo.slice %102 [0:16, 0:16, 0:16, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %104 = stablehlo.slice %102 [0:16, 0:16, 1:17, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %105 = stablehlo.slice %102 [0:16, 0:16, 2:18, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %106 = stablehlo.slice %102 [0:16, 1:17, 0:16, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %107 = stablehlo.slice %102 [0:16, 1:17, 1:17, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %108 = stablehlo.slice %102 [0:16, 1:17, 2:18, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %109 = stablehlo.slice %102 [0:16, 2:18, 0:16, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %110 = stablehlo.slice %102 [0:16, 2:18, 1:17, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %111 = stablehlo.slice %102 [0:16, 2:18, 2:18, 0:32] : (tensor<16x18x18x32xf32>) -> tensor<16x16x16x32xf32>
    %112 = stablehlo.concatenate %103, %104, %105, %106, %107, %108, %109, %110, %111, dim = 3 : (tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>) -> tensor<16x16x16x288xf32>
    %113 = stablehlo.reshape %112 : (tensor<16x16x16x288xf32>) -> tensor<4096x288xf32>
    %114 = stablehlo.reshape %9 : (tensor<3x3x32x32xf32>) -> tensor<288x32xf32>
    %115 = stablehlo.dot_general %113, %114, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4096x288xf32>, tensor<288x32xf32>) -> tensor<4096x32xf32>
    %116 = stablehlo.reshape %115 : (tensor<4096x32xf32>) -> tensor<16x16x16x32xf32>
    %117 = stablehlo.add %83, %116 : tensor<16x16x16x32xf32>
    %118 = call @relu_0(%117) : (tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
    %119 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x16x16x32xf32>
    %120 = stablehlo.compare  GT, %117, %119,  FLOAT : (tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xi1>
    %121 = stablehlo.slice %118 [0:16, 0:16:2, 0:16:2, 0:32] : (tensor<16x16x16x32xf32>) -> tensor<16x8x8x32xf32>
    %122 = stablehlo.slice %17 [0:1, 0:1, 0:32, 0:64] : (tensor<1x1x32x64xf32>) -> tensor<1x1x32x64xf32>
    %123 = stablehlo.reshape %122 : (tensor<1x1x32x64xf32>) -> tensor<32x64xf32>
    %124 = stablehlo.dot_general %121, %123, contracting_dims = [3] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x8x8x32xf32>, tensor<32x64xf32>) -> tensor<16x8x8x64xf32>
    %125 = stablehlo.pad %118, %cst_1, low = [0, 0, 0, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %126 = stablehlo.slice %125 [0:16, 0:15:2, 0:15:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %127 = stablehlo.slice %125 [0:16, 0:15:2, 1:16:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %128 = stablehlo.slice %125 [0:16, 0:15:2, 2:17:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %129 = stablehlo.slice %125 [0:16, 1:16:2, 0:15:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %130 = stablehlo.slice %125 [0:16, 1:16:2, 1:16:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %131 = stablehlo.slice %125 [0:16, 1:16:2, 2:17:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %132 = stablehlo.slice %125 [0:16, 2:17:2, 0:15:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %133 = stablehlo.slice %125 [0:16, 2:17:2, 1:16:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %134 = stablehlo.slice %125 [0:16, 2:17:2, 2:17:2, 0:32] : (tensor<16x17x17x32xf32>) -> tensor<16x8x8x32xf32>
    %135 = stablehlo.concatenate %126, %127, %128, %129, %130, %131, %132, %133, %134, dim = 3 : (tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>, tensor<16x8x8x32xf32>) -> tensor<16x8x8x288xf32>
    %136 = stablehlo.reshape %135 : (tensor<16x8x8x288xf32>) -> tensor<1024x288xf32>
    %137 = stablehlo.reshape %13 : (tensor<3x3x32x64xf32>) -> tensor<288x64xf32>
    %138 = stablehlo.dot_general %136, %137, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1024x288xf32>, tensor<288x64xf32>) -> tensor<1024x64xf32>
    %139 = stablehlo.reshape %138 : (tensor<1024x64xf32>) -> tensor<16x8x8x64xf32>
    %140 = call @relu_1(%139) : (tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xf32>
    %141 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x8x8x64xf32>
    %142 = stablehlo.compare  GT, %139, %141,  FLOAT : (tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xi1>
    %143 = stablehlo.pad %140, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %144 = stablehlo.slice %143 [0:16, 0:8, 0:8, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %145 = stablehlo.slice %143 [0:16, 0:8, 1:9, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %146 = stablehlo.slice %143 [0:16, 0:8, 2:10, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %147 = stablehlo.slice %143 [0:16, 1:9, 0:8, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %148 = stablehlo.slice %143 [0:16, 1:9, 1:9, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %149 = stablehlo.slice %143 [0:16, 1:9, 2:10, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %150 = stablehlo.slice %143 [0:16, 2:10, 0:8, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %151 = stablehlo.slice %143 [0:16, 2:10, 1:9, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %152 = stablehlo.slice %143 [0:16, 2:10, 2:10, 0:64] : (tensor<16x10x10x64xf32>) -> tensor<16x8x8x64xf32>
    %153 = stablehlo.concatenate %144, %145, %146, %147, %148, %149, %150, %151, %152, dim = 3 : (tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>) -> tensor<16x8x8x576xf32>
    %154 = stablehlo.reshape %153 : (tensor<16x8x8x576xf32>) -> tensor<1024x576xf32>
    %155 = stablehlo.reshape %15 : (tensor<3x3x64x64xf32>) -> tensor<576x64xf32>
    %156 = stablehlo.dot_general %154, %155, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1024x576xf32>, tensor<576x64xf32>) -> tensor<1024x64xf32>
    %157 = stablehlo.reshape %156 : (tensor<1024x64xf32>) -> tensor<16x8x8x64xf32>
    %158 = stablehlo.add %124, %157 : tensor<16x8x8x64xf32>
    %159 = call @relu_1(%158) : (tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xf32>
    %160 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x8x8x64xf32>
    %161 = stablehlo.compare  GT, %158, %160,  FLOAT : (tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xi1>
    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %162 = stablehlo.reduce(%159 init: %cst_2) applies stablehlo.add across dimensions = [1, 2] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x64xf32>
    %cst_3 = stablehlo.constant dense<6.400000e+01> : tensor<f32>
    %163 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<16x64xf32>
    %164 = stablehlo.divide %162, %163 : tensor<16x64xf32>
    %165 = stablehlo.dot_general %164, %19, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x64xf32>, tensor<64x10xf32>) -> tensor<16x10xf32>
    %166:3 = call @log_softmax(%165) : (tensor<16x10xf32>) -> (tensor<16x10xf32>, tensor<16x10xf32>, tensor<16x1xf32>)
    %167 = call @_one_hot(%arg3) : (tensor<16xi32>) -> tensor<16x10xf32>
    %168 = stablehlo.multiply %166#0, %167 : tensor<16x10xf32>
    %cst_4 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %169 = stablehlo.reduce(%168 init: %cst_4) applies stablehlo.add across dimensions = [1] : (tensor<16x10xf32>, tensor<f32>) -> tensor<16xf32>
    %170 = stablehlo.negate %169 : tensor<16xf32>
    %cst_5 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %171 = stablehlo.reduce(%170 init: %cst_5) applies stablehlo.add across dimensions = [0] : (tensor<16xf32>, tensor<f32>) -> tensor<f32>
    %cst_6 = stablehlo.constant dense<1.600000e+01> : tensor<f32>
    %172 = stablehlo.divide %171, %cst_6 : tensor<f32>
    %173 = stablehlo.divide %cst_0, %cst_6 : tensor<f32>
    %174 = stablehlo.broadcast_in_dim %173, dims = [] : (tensor<f32>) -> tensor<16xf32>
    %175 = stablehlo.negate %174 : tensor<16xf32>
    %176 = stablehlo.broadcast_in_dim %175, dims = [0] : (tensor<16xf32>) -> tensor<16x10xf32>
    %177 = stablehlo.multiply %176, %167 : tensor<16x10xf32>
    %178 = call @log_softmax_2(%166#1, %166#2, %177) : (tensor<16x10xf32>, tensor<16x1xf32>, tensor<16x10xf32>) -> tensor<16x10xf32>
    %179 = stablehlo.dot_general %178, %164, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x10xf32>, tensor<16x64xf32>) -> tensor<10x64xf32>
    %180 = stablehlo.transpose %179, dims = [1, 0] : (tensor<10x64xf32>) -> tensor<64x10xf32>
    %181 = stablehlo.dot_general %178, %19, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16x10xf32>, tensor<64x10xf32>) -> tensor<16x64xf32>
    %182 = stablehlo.reshape %180 : (tensor<64x10xf32>) -> tensor<640xf32>
    %183 = stablehlo.pad %182, %cst_1, low = [76720], high = [0], interior = [0] : (tensor<640xf32>, tensor<f32>) -> tensor<77360xf32>
    %184 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<16x64xf32>
    %185 = stablehlo.divide %181, %184 : tensor<16x64xf32>
    %186 = stablehlo.broadcast_in_dim %185, dims = [0, 3] : (tensor<16x64xf32>) -> tensor<16x8x8x64xf32>
    %187 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x8x8x64xf32>
    %188 = stablehlo.select %161, %186, %187 : tensor<16x8x8x64xi1>, tensor<16x8x8x64xf32>
    %189 = stablehlo.reshape %188 : (tensor<16x8x8x64xf32>) -> tensor<1024x64xf32>
    %190 = stablehlo.dot_general %189, %154, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1024x64xf32>, tensor<1024x576xf32>) -> tensor<64x576xf32>
    %191 = stablehlo.transpose %190, dims = [1, 0] : (tensor<64x576xf32>) -> tensor<576x64xf32>
    %192 = stablehlo.dot_general %189, %155, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<1024x64xf32>, tensor<576x64xf32>) -> tensor<1024x576xf32>
    %193 = stablehlo.reshape %191 : (tensor<576x64xf32>) -> tensor<3x3x64x64xf32>
    %194 = stablehlo.reshape %193 : (tensor<3x3x64x64xf32>) -> tensor<36864xf32>
    %195 = stablehlo.pad %194, %cst_1, low = [37808], high = [2688], interior = [0] : (tensor<36864xf32>, tensor<f32>) -> tensor<77360xf32>
    %196 = stablehlo.add %183, %195 : tensor<77360xf32>
    %197 = stablehlo.reshape %192 : (tensor<1024x576xf32>) -> tensor<16x8x8x576xf32>
    %198 = stablehlo.slice %197 [0:16, 0:8, 0:8, 0:64] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %199 = stablehlo.slice %197 [0:16, 0:8, 0:8, 64:128] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %200 = stablehlo.slice %197 [0:16, 0:8, 0:8, 128:192] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %201 = stablehlo.slice %197 [0:16, 0:8, 0:8, 192:256] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %202 = stablehlo.slice %197 [0:16, 0:8, 0:8, 256:320] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %203 = stablehlo.slice %197 [0:16, 0:8, 0:8, 320:384] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %204 = stablehlo.slice %197 [0:16, 0:8, 0:8, 384:448] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %205 = stablehlo.slice %197 [0:16, 0:8, 0:8, 448:512] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %206 = stablehlo.slice %197 [0:16, 0:8, 0:8, 512:576] : (tensor<16x8x8x576xf32>) -> tensor<16x8x8x64xf32>
    %207 = stablehlo.pad %206, %cst_1, low = [0, 2, 2, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %208 = stablehlo.pad %205, %cst_1, low = [0, 2, 1, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %209 = stablehlo.add %207, %208 : tensor<16x10x10x64xf32>
    %210 = stablehlo.pad %204, %cst_1, low = [0, 2, 0, 0], high = [0, 0, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %211 = stablehlo.add %209, %210 : tensor<16x10x10x64xf32>
    %212 = stablehlo.pad %203, %cst_1, low = [0, 1, 2, 0], high = [0, 1, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %213 = stablehlo.add %211, %212 : tensor<16x10x10x64xf32>
    %214 = stablehlo.pad %202, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %215 = stablehlo.add %213, %214 : tensor<16x10x10x64xf32>
    %216 = stablehlo.pad %201, %cst_1, low = [0, 1, 0, 0], high = [0, 1, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %217 = stablehlo.add %215, %216 : tensor<16x10x10x64xf32>
    %218 = stablehlo.pad %200, %cst_1, low = [0, 0, 2, 0], high = [0, 2, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %219 = stablehlo.add %217, %218 : tensor<16x10x10x64xf32>
    %220 = stablehlo.pad %199, %cst_1, low = [0, 0, 1, 0], high = [0, 2, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %221 = stablehlo.add %219, %220 : tensor<16x10x10x64xf32>
    %222 = stablehlo.pad %198, %cst_1, low = [0, 0, 0, 0], high = [0, 2, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x10x10x64xf32>
    %223 = stablehlo.add %221, %222 : tensor<16x10x10x64xf32>
    %224 = stablehlo.pad %223, %cst_1, low = [0, -1, -1, 0], high = [0, -1, -1, 0], interior = [0, 0, 0, 0] : (tensor<16x10x10x64xf32>, tensor<f32>) -> tensor<16x8x8x64xf32>
    %225 = stablehlo.slice %224 [0:16, 0:8, 0:8, 0:64] : (tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xf32>
    %226 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x8x8x64xf32>
    %227 = stablehlo.select %142, %225, %226 : tensor<16x8x8x64xi1>, tensor<16x8x8x64xf32>
    %228 = stablehlo.reshape %227 : (tensor<16x8x8x64xf32>) -> tensor<1024x64xf32>
    %229 = stablehlo.dot_general %228, %136, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<1024x64xf32>, tensor<1024x288xf32>) -> tensor<64x288xf32>
    %230 = stablehlo.transpose %229, dims = [1, 0] : (tensor<64x288xf32>) -> tensor<288x64xf32>
    %231 = stablehlo.dot_general %228, %137, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<1024x64xf32>, tensor<288x64xf32>) -> tensor<1024x288xf32>
    %232 = stablehlo.reshape %230 : (tensor<288x64xf32>) -> tensor<3x3x32x64xf32>
    %233 = stablehlo.reshape %232 : (tensor<3x3x32x64xf32>) -> tensor<18432xf32>
    %234 = stablehlo.pad %233, %cst_1, low = [19376], high = [39552], interior = [0] : (tensor<18432xf32>, tensor<f32>) -> tensor<77360xf32>
    %235 = stablehlo.add %196, %234 : tensor<77360xf32>
    %236 = stablehlo.reshape %231 : (tensor<1024x288xf32>) -> tensor<16x8x8x288xf32>
    %237 = stablehlo.slice %236 [0:16, 0:8, 0:8, 0:32] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %238 = stablehlo.slice %236 [0:16, 0:8, 0:8, 32:64] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %239 = stablehlo.slice %236 [0:16, 0:8, 0:8, 64:96] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %240 = stablehlo.slice %236 [0:16, 0:8, 0:8, 96:128] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %241 = stablehlo.slice %236 [0:16, 0:8, 0:8, 128:160] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %242 = stablehlo.slice %236 [0:16, 0:8, 0:8, 160:192] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %243 = stablehlo.slice %236 [0:16, 0:8, 0:8, 192:224] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %244 = stablehlo.slice %236 [0:16, 0:8, 0:8, 224:256] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %245 = stablehlo.slice %236 [0:16, 0:8, 0:8, 256:288] : (tensor<16x8x8x288xf32>) -> tensor<16x8x8x32xf32>
    %246 = stablehlo.pad %245, %cst_1, low = [0, 2, 2, 0], high = [0, 0, 0, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %247 = stablehlo.pad %244, %cst_1, low = [0, 2, 1, 0], high = [0, 0, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %248 = stablehlo.add %246, %247 : tensor<16x17x17x32xf32>
    %249 = stablehlo.pad %243, %cst_1, low = [0, 2, 0, 0], high = [0, 0, 2, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %250 = stablehlo.add %248, %249 : tensor<16x17x17x32xf32>
    %251 = stablehlo.pad %242, %cst_1, low = [0, 1, 2, 0], high = [0, 1, 0, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %252 = stablehlo.add %250, %251 : tensor<16x17x17x32xf32>
    %253 = stablehlo.pad %241, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %254 = stablehlo.add %252, %253 : tensor<16x17x17x32xf32>
    %255 = stablehlo.pad %240, %cst_1, low = [0, 1, 0, 0], high = [0, 1, 2, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %256 = stablehlo.add %254, %255 : tensor<16x17x17x32xf32>
    %257 = stablehlo.pad %239, %cst_1, low = [0, 0, 2, 0], high = [0, 2, 0, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %258 = stablehlo.add %256, %257 : tensor<16x17x17x32xf32>
    %259 = stablehlo.pad %238, %cst_1, low = [0, 0, 1, 0], high = [0, 2, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %260 = stablehlo.add %258, %259 : tensor<16x17x17x32xf32>
    %261 = stablehlo.pad %237, %cst_1, low = [0, 0, 0, 0], high = [0, 2, 2, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x17x17x32xf32>
    %262 = stablehlo.add %260, %261 : tensor<16x17x17x32xf32>
    %263 = stablehlo.pad %262, %cst_1, low = [0, 0, 0, 0], high = [0, -1, -1, 0], interior = [0, 0, 0, 0] : (tensor<16x17x17x32xf32>, tensor<f32>) -> tensor<16x16x16x32xf32>
    %264 = stablehlo.slice %263 [0:16, 0:16, 0:16, 0:32] : (tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
    %265 = stablehlo.dot_general %188, %121, contracting_dims = [0, 1, 2] x [0, 1, 2], precision = [DEFAULT, DEFAULT] : (tensor<16x8x8x64xf32>, tensor<16x8x8x32xf32>) -> tensor<64x32xf32>
    %266 = stablehlo.transpose %265, dims = [1, 0] : (tensor<64x32xf32>) -> tensor<32x64xf32>
    %267 = stablehlo.dot_general %188, %123, contracting_dims = [3] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16x8x8x64xf32>, tensor<32x64xf32>) -> tensor<16x8x8x32xf32>
    %268 = stablehlo.broadcast_in_dim %266, dims = [2, 3] : (tensor<32x64xf32>) -> tensor<1x1x32x64xf32>
    %269 = stablehlo.pad %268, %cst_1, low = [0, 0, 0, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<1x1x32x64xf32>, tensor<f32>) -> tensor<1x1x32x64xf32>
    %270 = stablehlo.reshape %269 : (tensor<1x1x32x64xf32>) -> tensor<2048xf32>
    %271 = stablehlo.pad %270, %cst_1, low = [74672], high = [640], interior = [0] : (tensor<2048xf32>, tensor<f32>) -> tensor<77360xf32>
    %272 = stablehlo.add %235, %271 : tensor<77360xf32>
    %273 = stablehlo.pad %267, %cst_1, low = [0, 0, 0, 0], high = [0, 1, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x16x16x32xf32>
    %274 = stablehlo.add %264, %273 : tensor<16x16x16x32xf32>
    %275 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x16x16x32xf32>
    %276 = stablehlo.select %120, %274, %275 : tensor<16x16x16x32xi1>, tensor<16x16x16x32xf32>
    %277 = stablehlo.reshape %276 : (tensor<16x16x16x32xf32>) -> tensor<4096x32xf32>
    %278 = stablehlo.dot_general %277, %113, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4096x32xf32>, tensor<4096x288xf32>) -> tensor<32x288xf32>
    %279 = stablehlo.transpose %278, dims = [1, 0] : (tensor<32x288xf32>) -> tensor<288x32xf32>
    %280 = stablehlo.dot_general %277, %114, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<4096x32xf32>, tensor<288x32xf32>) -> tensor<4096x288xf32>
    %281 = stablehlo.reshape %279 : (tensor<288x32xf32>) -> tensor<3x3x32x32xf32>
    %282 = stablehlo.reshape %281 : (tensor<3x3x32x32xf32>) -> tensor<9216xf32>
    %283 = stablehlo.pad %282, %cst_1, low = [9648], high = [58496], interior = [0] : (tensor<9216xf32>, tensor<f32>) -> tensor<77360xf32>
    %284 = stablehlo.add %272, %283 : tensor<77360xf32>
    %285 = stablehlo.reshape %280 : (tensor<4096x288xf32>) -> tensor<16x16x16x288xf32>
    %286 = stablehlo.slice %285 [0:16, 0:16, 0:16, 0:32] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %287 = stablehlo.slice %285 [0:16, 0:16, 0:16, 32:64] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %288 = stablehlo.slice %285 [0:16, 0:16, 0:16, 64:96] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %289 = stablehlo.slice %285 [0:16, 0:16, 0:16, 96:128] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %290 = stablehlo.slice %285 [0:16, 0:16, 0:16, 128:160] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %291 = stablehlo.slice %285 [0:16, 0:16, 0:16, 160:192] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %292 = stablehlo.slice %285 [0:16, 0:16, 0:16, 192:224] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %293 = stablehlo.slice %285 [0:16, 0:16, 0:16, 224:256] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %294 = stablehlo.slice %285 [0:16, 0:16, 0:16, 256:288] : (tensor<16x16x16x288xf32>) -> tensor<16x16x16x32xf32>
    %295 = stablehlo.pad %294, %cst_1, low = [0, 2, 2, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %296 = stablehlo.pad %293, %cst_1, low = [0, 2, 1, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %297 = stablehlo.add %295, %296 : tensor<16x18x18x32xf32>
    %298 = stablehlo.pad %292, %cst_1, low = [0, 2, 0, 0], high = [0, 0, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %299 = stablehlo.add %297, %298 : tensor<16x18x18x32xf32>
    %300 = stablehlo.pad %291, %cst_1, low = [0, 1, 2, 0], high = [0, 1, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %301 = stablehlo.add %299, %300 : tensor<16x18x18x32xf32>
    %302 = stablehlo.pad %290, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %303 = stablehlo.add %301, %302 : tensor<16x18x18x32xf32>
    %304 = stablehlo.pad %289, %cst_1, low = [0, 1, 0, 0], high = [0, 1, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %305 = stablehlo.add %303, %304 : tensor<16x18x18x32xf32>
    %306 = stablehlo.pad %288, %cst_1, low = [0, 0, 2, 0], high = [0, 2, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %307 = stablehlo.add %305, %306 : tensor<16x18x18x32xf32>
    %308 = stablehlo.pad %287, %cst_1, low = [0, 0, 1, 0], high = [0, 2, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %309 = stablehlo.add %307, %308 : tensor<16x18x18x32xf32>
    %310 = stablehlo.pad %286, %cst_1, low = [0, 0, 0, 0], high = [0, 2, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x16x16x32xf32>, tensor<f32>) -> tensor<16x18x18x32xf32>
    %311 = stablehlo.add %309, %310 : tensor<16x18x18x32xf32>
    %312 = stablehlo.pad %311, %cst_1, low = [0, -1, -1, 0], high = [0, -1, -1, 0], interior = [0, 0, 0, 0] : (tensor<16x18x18x32xf32>, tensor<f32>) -> tensor<16x16x16x32xf32>
    %313 = stablehlo.slice %312 [0:16, 0:16, 0:16, 0:32] : (tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
    %314 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x16x16x32xf32>
    %315 = stablehlo.select %101, %313, %314 : tensor<16x16x16x32xi1>, tensor<16x16x16x32xf32>
    %316 = stablehlo.reshape %315 : (tensor<16x16x16x32xf32>) -> tensor<4096x32xf32>
    %317 = stablehlo.dot_general %316, %95, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<4096x32xf32>, tensor<4096x144xf32>) -> tensor<32x144xf32>
    %318 = stablehlo.transpose %317, dims = [1, 0] : (tensor<32x144xf32>) -> tensor<144x32xf32>
    %319 = stablehlo.dot_general %316, %96, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<4096x32xf32>, tensor<144x32xf32>) -> tensor<4096x144xf32>
    %320 = stablehlo.reshape %318 : (tensor<144x32xf32>) -> tensor<3x3x16x32xf32>
    %321 = stablehlo.reshape %320 : (tensor<3x3x16x32xf32>) -> tensor<4608xf32>
    %322 = stablehlo.pad %321, %cst_1, low = [5040], high = [67712], interior = [0] : (tensor<4608xf32>, tensor<f32>) -> tensor<77360xf32>
    %323 = stablehlo.add %284, %322 : tensor<77360xf32>
    %324 = stablehlo.reshape %319 : (tensor<4096x144xf32>) -> tensor<16x16x16x144xf32>
    %325 = stablehlo.slice %324 [0:16, 0:16, 0:16, 0:16] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %326 = stablehlo.slice %324 [0:16, 0:16, 0:16, 16:32] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %327 = stablehlo.slice %324 [0:16, 0:16, 0:16, 32:48] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %328 = stablehlo.slice %324 [0:16, 0:16, 0:16, 48:64] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %329 = stablehlo.slice %324 [0:16, 0:16, 0:16, 64:80] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %330 = stablehlo.slice %324 [0:16, 0:16, 0:16, 80:96] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %331 = stablehlo.slice %324 [0:16, 0:16, 0:16, 96:112] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %332 = stablehlo.slice %324 [0:16, 0:16, 0:16, 112:128] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %333 = stablehlo.slice %324 [0:16, 0:16, 0:16, 128:144] : (tensor<16x16x16x144xf32>) -> tensor<16x16x16x16xf32>
    %334 = stablehlo.pad %333, %cst_1, low = [0, 2, 2, 0], high = [0, 0, 0, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %335 = stablehlo.pad %332, %cst_1, low = [0, 2, 1, 0], high = [0, 0, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %336 = stablehlo.add %334, %335 : tensor<16x33x33x16xf32>
    %337 = stablehlo.pad %331, %cst_1, low = [0, 2, 0, 0], high = [0, 0, 2, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %338 = stablehlo.add %336, %337 : tensor<16x33x33x16xf32>
    %339 = stablehlo.pad %330, %cst_1, low = [0, 1, 2, 0], high = [0, 1, 0, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %340 = stablehlo.add %338, %339 : tensor<16x33x33x16xf32>
    %341 = stablehlo.pad %329, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %342 = stablehlo.add %340, %341 : tensor<16x33x33x16xf32>
    %343 = stablehlo.pad %328, %cst_1, low = [0, 1, 0, 0], high = [0, 1, 2, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %344 = stablehlo.add %342, %343 : tensor<16x33x33x16xf32>
    %345 = stablehlo.pad %327, %cst_1, low = [0, 0, 2, 0], high = [0, 2, 0, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %346 = stablehlo.add %344, %345 : tensor<16x33x33x16xf32>
    %347 = stablehlo.pad %326, %cst_1, low = [0, 0, 1, 0], high = [0, 2, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %348 = stablehlo.add %346, %347 : tensor<16x33x33x16xf32>
    %349 = stablehlo.pad %325, %cst_1, low = [0, 0, 0, 0], high = [0, 2, 2, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x33x33x16xf32>
    %350 = stablehlo.add %348, %349 : tensor<16x33x33x16xf32>
    %351 = stablehlo.pad %350, %cst_1, low = [0, 0, 0, 0], high = [0, -1, -1, 0], interior = [0, 0, 0, 0] : (tensor<16x33x33x16xf32>, tensor<f32>) -> tensor<16x32x32x16xf32>
    %352 = stablehlo.slice %351 [0:16, 0:32, 0:32, 0:16] : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %353 = stablehlo.dot_general %276, %80, contracting_dims = [0, 1, 2] x [0, 1, 2], precision = [DEFAULT, DEFAULT] : (tensor<16x16x16x32xf32>, tensor<16x16x16x16xf32>) -> tensor<32x16xf32>
    %354 = stablehlo.transpose %353, dims = [1, 0] : (tensor<32x16xf32>) -> tensor<16x32xf32>
    %355 = stablehlo.dot_general %276, %82, contracting_dims = [3] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16x16x16x32xf32>, tensor<16x32xf32>) -> tensor<16x16x16x16xf32>
    %356 = stablehlo.broadcast_in_dim %354, dims = [2, 3] : (tensor<16x32xf32>) -> tensor<1x1x16x32xf32>
    %357 = stablehlo.pad %356, %cst_1, low = [0, 0, 0, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<1x1x16x32xf32>, tensor<f32>) -> tensor<1x1x16x32xf32>
    %358 = stablehlo.reshape %357 : (tensor<1x1x16x32xf32>) -> tensor<512xf32>
    %359 = stablehlo.pad %358, %cst_1, low = [18864], high = [57984], interior = [0] : (tensor<512xf32>, tensor<f32>) -> tensor<77360xf32>
    %360 = stablehlo.add %323, %359 : tensor<77360xf32>
    %361 = stablehlo.pad %355, %cst_1, low = [0, 0, 0, 0], high = [0, 1, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x32x32x16xf32>
    %362 = stablehlo.add %352, %361 : tensor<16x32x32x16xf32>
    %363 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %364 = stablehlo.select %79, %362, %363 : tensor<16x32x32x16xi1>, tensor<16x32x32x16xf32>
    %365 = stablehlo.reshape %364 : (tensor<16x32x32x16xf32>) -> tensor<16384x16xf32>
    %366 = stablehlo.dot_general %365, %72, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16384x16xf32>, tensor<16384x144xf32>) -> tensor<16x144xf32>
    %367 = stablehlo.transpose %366, dims = [1, 0] : (tensor<16x144xf32>) -> tensor<144x16xf32>
    %368 = stablehlo.dot_general %365, %73, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16384x16xf32>, tensor<144x16xf32>) -> tensor<16384x144xf32>
    %369 = stablehlo.reshape %367 : (tensor<144x16xf32>) -> tensor<3x3x16x16xf32>
    %370 = stablehlo.reshape %369 : (tensor<3x3x16x16xf32>) -> tensor<2304xf32>
    %371 = stablehlo.pad %370, %cst_1, low = [2736], high = [72320], interior = [0] : (tensor<2304xf32>, tensor<f32>) -> tensor<77360xf32>
    %372 = stablehlo.add %360, %371 : tensor<77360xf32>
    %373 = stablehlo.reshape %368 : (tensor<16384x144xf32>) -> tensor<16x32x32x144xf32>
    %374 = stablehlo.slice %373 [0:16, 0:32, 0:32, 0:16] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %375 = stablehlo.slice %373 [0:16, 0:32, 0:32, 16:32] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %376 = stablehlo.slice %373 [0:16, 0:32, 0:32, 32:48] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %377 = stablehlo.slice %373 [0:16, 0:32, 0:32, 48:64] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %378 = stablehlo.slice %373 [0:16, 0:32, 0:32, 64:80] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %379 = stablehlo.slice %373 [0:16, 0:32, 0:32, 80:96] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %380 = stablehlo.slice %373 [0:16, 0:32, 0:32, 96:112] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %381 = stablehlo.slice %373 [0:16, 0:32, 0:32, 112:128] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %382 = stablehlo.slice %373 [0:16, 0:32, 0:32, 128:144] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %383 = stablehlo.pad %382, %cst_1, low = [0, 2, 2, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %384 = stablehlo.pad %381, %cst_1, low = [0, 2, 1, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %385 = stablehlo.add %383, %384 : tensor<16x34x34x16xf32>
    %386 = stablehlo.pad %380, %cst_1, low = [0, 2, 0, 0], high = [0, 0, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %387 = stablehlo.add %385, %386 : tensor<16x34x34x16xf32>
    %388 = stablehlo.pad %379, %cst_1, low = [0, 1, 2, 0], high = [0, 1, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %389 = stablehlo.add %387, %388 : tensor<16x34x34x16xf32>
    %390 = stablehlo.pad %378, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %391 = stablehlo.add %389, %390 : tensor<16x34x34x16xf32>
    %392 = stablehlo.pad %377, %cst_1, low = [0, 1, 0, 0], high = [0, 1, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %393 = stablehlo.add %391, %392 : tensor<16x34x34x16xf32>
    %394 = stablehlo.pad %376, %cst_1, low = [0, 0, 2, 0], high = [0, 2, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %395 = stablehlo.add %393, %394 : tensor<16x34x34x16xf32>
    %396 = stablehlo.pad %375, %cst_1, low = [0, 0, 1, 0], high = [0, 2, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %397 = stablehlo.add %395, %396 : tensor<16x34x34x16xf32>
    %398 = stablehlo.pad %374, %cst_1, low = [0, 0, 0, 0], high = [0, 2, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %399 = stablehlo.add %397, %398 : tensor<16x34x34x16xf32>
    %400 = stablehlo.pad %399, %cst_1, low = [0, -1, -1, 0], high = [0, -1, -1, 0], interior = [0, 0, 0, 0] : (tensor<16x34x34x16xf32>, tensor<f32>) -> tensor<16x32x32x16xf32>
    %401 = stablehlo.slice %400 [0:16, 0:32, 0:32, 0:16] : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %402 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %403 = stablehlo.select %60, %401, %402 : tensor<16x32x32x16xi1>, tensor<16x32x32x16xf32>
    %404 = stablehlo.reshape %403 : (tensor<16x32x32x16xf32>) -> tensor<16384x16xf32>
    %405 = stablehlo.dot_general %404, %54, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16384x16xf32>, tensor<16384x144xf32>) -> tensor<16x144xf32>
    %406 = stablehlo.transpose %405, dims = [1, 0] : (tensor<16x144xf32>) -> tensor<144x16xf32>
    %407 = stablehlo.dot_general %404, %55, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16384x16xf32>, tensor<144x16xf32>) -> tensor<16384x144xf32>
    %408 = stablehlo.reshape %406 : (tensor<144x16xf32>) -> tensor<3x3x16x16xf32>
    %409 = stablehlo.reshape %408 : (tensor<3x3x16x16xf32>) -> tensor<2304xf32>
    %410 = stablehlo.pad %409, %cst_1, low = [432], high = [74624], interior = [0] : (tensor<2304xf32>, tensor<f32>) -> tensor<77360xf32>
    %411 = stablehlo.add %372, %410 : tensor<77360xf32>
    %412 = stablehlo.reshape %407 : (tensor<16384x144xf32>) -> tensor<16x32x32x144xf32>
    %413 = stablehlo.slice %412 [0:16, 0:32, 0:32, 0:16] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %414 = stablehlo.slice %412 [0:16, 0:32, 0:32, 16:32] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %415 = stablehlo.slice %412 [0:16, 0:32, 0:32, 32:48] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %416 = stablehlo.slice %412 [0:16, 0:32, 0:32, 48:64] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %417 = stablehlo.slice %412 [0:16, 0:32, 0:32, 64:80] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %418 = stablehlo.slice %412 [0:16, 0:32, 0:32, 80:96] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %419 = stablehlo.slice %412 [0:16, 0:32, 0:32, 96:112] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %420 = stablehlo.slice %412 [0:16, 0:32, 0:32, 112:128] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %421 = stablehlo.slice %412 [0:16, 0:32, 0:32, 128:144] : (tensor<16x32x32x144xf32>) -> tensor<16x32x32x16xf32>
    %422 = stablehlo.pad %421, %cst_1, low = [0, 2, 2, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %423 = stablehlo.pad %420, %cst_1, low = [0, 2, 1, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %424 = stablehlo.add %422, %423 : tensor<16x34x34x16xf32>
    %425 = stablehlo.pad %419, %cst_1, low = [0, 2, 0, 0], high = [0, 0, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %426 = stablehlo.add %424, %425 : tensor<16x34x34x16xf32>
    %427 = stablehlo.pad %418, %cst_1, low = [0, 1, 2, 0], high = [0, 1, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %428 = stablehlo.add %426, %427 : tensor<16x34x34x16xf32>
    %429 = stablehlo.pad %417, %cst_1, low = [0, 1, 1, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %430 = stablehlo.add %428, %429 : tensor<16x34x34x16xf32>
    %431 = stablehlo.pad %416, %cst_1, low = [0, 1, 0, 0], high = [0, 1, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %432 = stablehlo.add %430, %431 : tensor<16x34x34x16xf32>
    %433 = stablehlo.pad %415, %cst_1, low = [0, 0, 2, 0], high = [0, 2, 0, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %434 = stablehlo.add %432, %433 : tensor<16x34x34x16xf32>
    %435 = stablehlo.pad %414, %cst_1, low = [0, 0, 1, 0], high = [0, 2, 1, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %436 = stablehlo.add %434, %435 : tensor<16x34x34x16xf32>
    %437 = stablehlo.pad %413, %cst_1, low = [0, 0, 0, 0], high = [0, 2, 2, 0], interior = [0, 0, 0, 0] : (tensor<16x32x32x16xf32>, tensor<f32>) -> tensor<16x34x34x16xf32>
    %438 = stablehlo.add %436, %437 : tensor<16x34x34x16xf32>
    %439 = stablehlo.pad %438, %cst_1, low = [0, -1, -1, 0], high = [0, -1, -1, 0], interior = [0, 0, 0, 0] : (tensor<16x34x34x16xf32>, tensor<f32>) -> tensor<16x32x32x16xf32>
    %440 = stablehlo.slice %439 [0:16, 0:32, 0:32, 0:16] : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %441 = stablehlo.add %364, %440 : tensor<16x32x32x16xf32>
    %442 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %443 = stablehlo.select %42, %441, %442 : tensor<16x32x32x16xi1>, tensor<16x32x32x16xf32>
    %444 = stablehlo.reshape %443 : (tensor<16x32x32x16xf32>) -> tensor<16384x16xf32>
    %445 = stablehlo.dot_general %444, %36, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16384x16xf32>, tensor<16384x27xf32>) -> tensor<16x27xf32>
    %446 = stablehlo.transpose %445, dims = [1, 0] : (tensor<16x27xf32>) -> tensor<27x16xf32>
    %447 = stablehlo.reshape %446 : (tensor<27x16xf32>) -> tensor<3x3x3x16xf32>
    %448 = stablehlo.reshape %447 : (tensor<3x3x3x16xf32>) -> tensor<432xf32>
    %449 = stablehlo.pad %448, %cst_1, low = [0], high = [76928], interior = [0] : (tensor<432xf32>, tensor<f32>) -> tensor<77360xf32>
    %450 = stablehlo.add %411, %449 : tensor<77360xf32>
    %cst_7 = stablehlo.constant dense<0.899999976> : tensor<f32>
    %451 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<77360xf32>
    %452 = stablehlo.multiply %451, %arg1 : tensor<77360xf32>
    %453 = stablehlo.add %452, %450 : tensor<77360xf32>
    %cst_8 = stablehlo.constant dense<0.00999999977> : tensor<f32>
    %454 = stablehlo.broadcast_in_dim %cst_8, dims = [] : (tensor<f32>) -> tensor<77360xf32>
    %455 = stablehlo.multiply %454, %453 : tensor<77360xf32>
    %456 = stablehlo.subtract %arg0, %455 : tensor<77360xf32>
    return %456, %453, %172 : tensor<77360xf32>, tensor<77360xf32>, tensor<f32>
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
