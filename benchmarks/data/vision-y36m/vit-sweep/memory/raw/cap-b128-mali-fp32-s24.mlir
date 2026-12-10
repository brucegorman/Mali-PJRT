module @jit_step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%arg0: tensor<106112xf32> {mhlo.sharding = "{replicated}"}, %arg1: tensor<106112xf32> {mhlo.sharding = "{replicated}"}, %arg2: tensor<128x32x32x3xui8> {mhlo.sharding = "{replicated}"}, %arg3: tensor<128xi32> {mhlo.sharding = "{replicated}"}) -> (tensor<106112xf32> {jax.result_info = "result[0][0]"}, tensor<106112xf32> {jax.result_info = "result[0][1]"}, tensor<f32> {jax.result_info = "result[1]"}) {
    %0 = stablehlo.slice %arg0 [0:3072] : (tensor<106112xf32>) -> tensor<3072xf32>
    %1 = stablehlo.reshape %0 : (tensor<3072xf32>) -> tensor<48x64xf32>
    %2 = stablehlo.slice %arg0 [3072:7168] : (tensor<106112xf32>) -> tensor<4096xf32>
    %3 = stablehlo.reshape %2 : (tensor<4096xf32>) -> tensor<64x64xf32>
    %4 = stablehlo.slice %arg0 [7168:19456] : (tensor<106112xf32>) -> tensor<12288xf32>
    %5 = stablehlo.reshape %4 : (tensor<12288xf32>) -> tensor<64x192xf32>
    %6 = stablehlo.slice %arg0 [19456:23552] : (tensor<106112xf32>) -> tensor<4096xf32>
    %7 = stablehlo.reshape %6 : (tensor<4096xf32>) -> tensor<64x64xf32>
    %8 = stablehlo.slice %arg0 [23552:31744] : (tensor<106112xf32>) -> tensor<8192xf32>
    %9 = stablehlo.reshape %8 : (tensor<8192xf32>) -> tensor<64x128xf32>
    %10 = stablehlo.slice %arg0 [31744:39936] : (tensor<106112xf32>) -> tensor<8192xf32>
    %11 = stablehlo.reshape %10 : (tensor<8192xf32>) -> tensor<128x64xf32>
    %12 = stablehlo.slice %arg0 [39936:52224] : (tensor<106112xf32>) -> tensor<12288xf32>
    %13 = stablehlo.reshape %12 : (tensor<12288xf32>) -> tensor<64x192xf32>
    %14 = stablehlo.slice %arg0 [52224:56320] : (tensor<106112xf32>) -> tensor<4096xf32>
    %15 = stablehlo.reshape %14 : (tensor<4096xf32>) -> tensor<64x64xf32>
    %16 = stablehlo.slice %arg0 [56320:64512] : (tensor<106112xf32>) -> tensor<8192xf32>
    %17 = stablehlo.reshape %16 : (tensor<8192xf32>) -> tensor<64x128xf32>
    %18 = stablehlo.slice %arg0 [64512:72704] : (tensor<106112xf32>) -> tensor<8192xf32>
    %19 = stablehlo.reshape %18 : (tensor<8192xf32>) -> tensor<128x64xf32>
    %20 = stablehlo.slice %arg0 [72704:84992] : (tensor<106112xf32>) -> tensor<12288xf32>
    %21 = stablehlo.reshape %20 : (tensor<12288xf32>) -> tensor<64x192xf32>
    %22 = stablehlo.slice %arg0 [84992:89088] : (tensor<106112xf32>) -> tensor<4096xf32>
    %23 = stablehlo.reshape %22 : (tensor<4096xf32>) -> tensor<64x64xf32>
    %24 = stablehlo.slice %arg0 [89088:97280] : (tensor<106112xf32>) -> tensor<8192xf32>
    %25 = stablehlo.reshape %24 : (tensor<8192xf32>) -> tensor<64x128xf32>
    %26 = stablehlo.slice %arg0 [97280:105472] : (tensor<106112xf32>) -> tensor<8192xf32>
    %27 = stablehlo.reshape %26 : (tensor<8192xf32>) -> tensor<128x64xf32>
    %28 = stablehlo.slice %arg0 [105472:106112] : (tensor<106112xf32>) -> tensor<640xf32>
    %29 = stablehlo.reshape %28 : (tensor<640xf32>) -> tensor<64x10xf32>
    %30 = stablehlo.convert %arg2 : (tensor<128x32x32x3xui8>) -> tensor<128x32x32x3xf32>
    %cst = stablehlo.constant dense<0.00784313772> : tensor<f32>
    %31 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<128x32x32x3xf32>
    %32 = stablehlo.multiply %30, %31 : tensor<128x32x32x3xf32>
    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %33 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<128x32x32x3xf32>
    %34 = stablehlo.subtract %32, %33 : tensor<128x32x32x3xf32>
    %35 = stablehlo.reshape %34 : (tensor<128x32x32x3xf32>) -> tensor<128x8x4x8x4x3xf32>
    %36 = stablehlo.transpose %35, dims = [0, 1, 3, 2, 4, 5] : (tensor<128x8x4x8x4x3xf32>) -> tensor<128x8x8x4x4x3xf32>
    %37 = stablehlo.reshape %36 : (tensor<128x8x8x4x4x3xf32>) -> tensor<128x64x48xf32>
    %38 = stablehlo.dot_general %37, %1, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x48xf32>, tensor<48x64xf32>) -> tensor<128x64x64xf32>
    %39 = stablehlo.broadcast_in_dim %3, dims = [1, 2] : (tensor<64x64xf32>) -> tensor<1x64x64xf32>
    %40 = stablehlo.broadcast_in_dim %39, dims = [0, 1, 2] : (tensor<1x64x64xf32>) -> tensor<128x64x64xf32>
    %41 = stablehlo.add %38, %40 : tensor<128x64x64xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %42 = stablehlo.reduce(%41 init: %cst_1) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %43 = stablehlo.broadcast_in_dim %42, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %cst_2 = stablehlo.constant dense<6.400000e+01> : tensor<f32>
    %44 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %45 = stablehlo.divide %43, %44 : tensor<128x64x1xf32>
    %46 = stablehlo.broadcast_in_dim %45, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %47 = stablehlo.subtract %41, %46 : tensor<128x64x64xf32>
    %48 = stablehlo.multiply %47, %47 : tensor<128x64x64xf32>
    %cst_3 = stablehlo.constant dense<2.000000e+00> : tensor<f32>
    %49 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128x64x64xf32>
    %50 = stablehlo.multiply %49, %47 : tensor<128x64x64xf32>
    %cst_4 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %51 = stablehlo.reduce(%48 init: %cst_4) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %52 = stablehlo.broadcast_in_dim %51, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %53 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %54 = stablehlo.divide %52, %53 : tensor<128x64x1xf32>
    %cst_5 = stablehlo.constant dense<9.99999974E-6> : tensor<f32>
    %55 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %56 = stablehlo.add %54, %55 : tensor<128x64x1xf32>
    %57 = stablehlo.rsqrt %56 : tensor<128x64x1xf32>
    %58 = stablehlo.divide %57, %56 : tensor<128x64x1xf32>
    %cst_6 = stablehlo.constant dense<-5.000000e-01> : tensor<f32>
    %59 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %60 = stablehlo.multiply %59, %58 : tensor<128x64x1xf32>
    %61 = stablehlo.broadcast_in_dim %57, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %62 = stablehlo.multiply %47, %61 : tensor<128x64x64xf32>
    %63 = stablehlo.dot_general %62, %5, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x192xf32>) -> tensor<128x64x192xf32>
    %64 = stablehlo.reshape %63 : (tensor<128x64x192xf32>) -> tensor<128x64x3x4x16xf32>
    %65 = stablehlo.transpose %64, dims = [2, 0, 3, 1, 4] : (tensor<128x64x3x4x16xf32>) -> tensor<3x128x4x64x16xf32>
    %66 = stablehlo.slice %65 [0:1, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %67 = stablehlo.reshape %66 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %68 = stablehlo.slice %65 [1:2, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %69 = stablehlo.reshape %68 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %70 = stablehlo.slice %65 [2:3, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %71 = stablehlo.reshape %70 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %72 = stablehlo.transpose %69, dims = [0, 1, 3, 2] : (tensor<128x4x64x16xf32>) -> tensor<128x4x16x64xf32>
    %73 = stablehlo.dot_general %67, %72, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x16x64xf32>) -> tensor<128x4x64x64xf32>
    %cst_7 = stablehlo.constant dense<4.000000e+00> : tensor<f32>
    %74 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<128x4x64x64xf32>
    %75 = stablehlo.divide %73, %74 : tensor<128x4x64x64xf32>
    %cst_8 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %76 = stablehlo.reduce(%75 init: %cst_8) applies stablehlo.maximum across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %cst_9 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %77 = stablehlo.broadcast_in_dim %cst_9, dims = [] : (tensor<f32>) -> tensor<128x4x64xf32>
    %78 = stablehlo.maximum %77, %76 : tensor<128x4x64xf32>
    %79 = stablehlo.broadcast_in_dim %78, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %80 = stablehlo.broadcast_in_dim %79, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %81 = stablehlo.subtract %75, %80 : tensor<128x4x64x64xf32>
    %82 = stablehlo.exponential %81 : tensor<128x4x64x64xf32>
    %cst_10 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %83 = stablehlo.reduce(%82 init: %cst_10) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %84 = stablehlo.broadcast_in_dim %83, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %85 = stablehlo.broadcast_in_dim %84, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %86 = stablehlo.divide %82, %85 : tensor<128x4x64x64xf32>
    %87 = stablehlo.multiply %84, %84 : tensor<128x4x64x1xf32>
    %cst_11 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %88 = stablehlo.broadcast_in_dim %cst_11, dims = [] : (tensor<f32>) -> tensor<128x4x64x1xf32>
    %89 = stablehlo.divide %88, %87 : tensor<128x4x64x1xf32>
    %90 = stablehlo.dot_general %86, %71, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %91 = stablehlo.transpose %90, dims = [0, 2, 1, 3] : (tensor<128x4x64x16xf32>) -> tensor<128x64x4x16xf32>
    %92 = stablehlo.reshape %91 : (tensor<128x64x4x16xf32>) -> tensor<128x64x64xf32>
    %93 = stablehlo.dot_general %92, %7, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x64xf32>) -> tensor<128x64x64xf32>
    %94 = stablehlo.add %41, %93 : tensor<128x64x64xf32>
    %cst_12 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %95 = stablehlo.reduce(%94 init: %cst_12) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %96 = stablehlo.broadcast_in_dim %95, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %97 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %98 = stablehlo.divide %96, %97 : tensor<128x64x1xf32>
    %99 = stablehlo.broadcast_in_dim %98, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %100 = stablehlo.subtract %94, %99 : tensor<128x64x64xf32>
    %101 = stablehlo.multiply %100, %100 : tensor<128x64x64xf32>
    %102 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128x64x64xf32>
    %103 = stablehlo.multiply %102, %100 : tensor<128x64x64xf32>
    %cst_13 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %104 = stablehlo.reduce(%101 init: %cst_13) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %105 = stablehlo.broadcast_in_dim %104, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %106 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %107 = stablehlo.divide %105, %106 : tensor<128x64x1xf32>
    %108 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %109 = stablehlo.add %107, %108 : tensor<128x64x1xf32>
    %110 = stablehlo.rsqrt %109 : tensor<128x64x1xf32>
    %111 = stablehlo.divide %110, %109 : tensor<128x64x1xf32>
    %112 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %113 = stablehlo.multiply %112, %111 : tensor<128x64x1xf32>
    %114 = stablehlo.broadcast_in_dim %110, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %115 = stablehlo.multiply %100, %114 : tensor<128x64x64xf32>
    %116 = stablehlo.dot_general %115, %9, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x128xf32>) -> tensor<128x64x128xf32>
    %117 = stablehlo.multiply %116, %116 : tensor<128x64x128xf32>
    %118 = stablehlo.multiply %117, %116 : tensor<128x64x128xf32>
    %119 = stablehlo.multiply %116, %116 : tensor<128x64x128xf32>
    %cst_14 = stablehlo.constant dense<3.000000e+00> : tensor<f32>
    %120 = stablehlo.broadcast_in_dim %cst_14, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %121 = stablehlo.multiply %120, %119 : tensor<128x64x128xf32>
    %cst_15 = stablehlo.constant dense<4.471500e-02> : tensor<f32>
    %122 = stablehlo.broadcast_in_dim %cst_15, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %123 = stablehlo.multiply %122, %118 : tensor<128x64x128xf32>
    %124 = stablehlo.add %116, %123 : tensor<128x64x128xf32>
    %cst_16 = stablehlo.constant dense<0.797884583> : tensor<f32>
    %125 = stablehlo.broadcast_in_dim %cst_16, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %126 = stablehlo.multiply %125, %124 : tensor<128x64x128xf32>
    %127 = stablehlo.tanh %126 : tensor<128x64x128xf32>
    %128 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %129 = stablehlo.subtract %128, %127 : tensor<128x64x128xf32>
    %130 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %131 = stablehlo.add %130, %127 : tensor<128x64x128xf32>
    %cst_17 = stablehlo.constant dense<5.000000e-01> : tensor<f32>
    %132 = stablehlo.broadcast_in_dim %cst_17, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %133 = stablehlo.multiply %132, %131 : tensor<128x64x128xf32>
    %134 = stablehlo.multiply %116, %133 : tensor<128x64x128xf32>
    %135 = stablehlo.dot_general %134, %11, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %136 = stablehlo.add %94, %135 : tensor<128x64x64xf32>
    %cst_18 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %137 = stablehlo.reduce(%136 init: %cst_18) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %138 = stablehlo.broadcast_in_dim %137, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %139 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %140 = stablehlo.divide %138, %139 : tensor<128x64x1xf32>
    %141 = stablehlo.broadcast_in_dim %140, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %142 = stablehlo.subtract %136, %141 : tensor<128x64x64xf32>
    %143 = stablehlo.multiply %142, %142 : tensor<128x64x64xf32>
    %144 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128x64x64xf32>
    %145 = stablehlo.multiply %144, %142 : tensor<128x64x64xf32>
    %cst_19 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %146 = stablehlo.reduce(%143 init: %cst_19) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %147 = stablehlo.broadcast_in_dim %146, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %148 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %149 = stablehlo.divide %147, %148 : tensor<128x64x1xf32>
    %150 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %151 = stablehlo.add %149, %150 : tensor<128x64x1xf32>
    %152 = stablehlo.rsqrt %151 : tensor<128x64x1xf32>
    %153 = stablehlo.divide %152, %151 : tensor<128x64x1xf32>
    %154 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %155 = stablehlo.multiply %154, %153 : tensor<128x64x1xf32>
    %156 = stablehlo.broadcast_in_dim %152, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %157 = stablehlo.multiply %142, %156 : tensor<128x64x64xf32>
    %158 = stablehlo.dot_general %157, %13, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x192xf32>) -> tensor<128x64x192xf32>
    %159 = stablehlo.reshape %158 : (tensor<128x64x192xf32>) -> tensor<128x64x3x4x16xf32>
    %160 = stablehlo.transpose %159, dims = [2, 0, 3, 1, 4] : (tensor<128x64x3x4x16xf32>) -> tensor<3x128x4x64x16xf32>
    %161 = stablehlo.slice %160 [0:1, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %162 = stablehlo.reshape %161 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %163 = stablehlo.slice %160 [1:2, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %164 = stablehlo.reshape %163 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %165 = stablehlo.slice %160 [2:3, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %166 = stablehlo.reshape %165 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %167 = stablehlo.transpose %164, dims = [0, 1, 3, 2] : (tensor<128x4x64x16xf32>) -> tensor<128x4x16x64xf32>
    %168 = stablehlo.dot_general %162, %167, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x16x64xf32>) -> tensor<128x4x64x64xf32>
    %169 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<128x4x64x64xf32>
    %170 = stablehlo.divide %168, %169 : tensor<128x4x64x64xf32>
    %cst_20 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %171 = stablehlo.reduce(%170 init: %cst_20) applies stablehlo.maximum across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %172 = stablehlo.broadcast_in_dim %cst_9, dims = [] : (tensor<f32>) -> tensor<128x4x64xf32>
    %173 = stablehlo.maximum %172, %171 : tensor<128x4x64xf32>
    %174 = stablehlo.broadcast_in_dim %173, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %175 = stablehlo.broadcast_in_dim %174, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %176 = stablehlo.subtract %170, %175 : tensor<128x4x64x64xf32>
    %177 = stablehlo.exponential %176 : tensor<128x4x64x64xf32>
    %cst_21 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %178 = stablehlo.reduce(%177 init: %cst_21) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %179 = stablehlo.broadcast_in_dim %178, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %180 = stablehlo.broadcast_in_dim %179, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %181 = stablehlo.divide %177, %180 : tensor<128x4x64x64xf32>
    %182 = stablehlo.multiply %179, %179 : tensor<128x4x64x1xf32>
    %cst_22 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %183 = stablehlo.broadcast_in_dim %cst_22, dims = [] : (tensor<f32>) -> tensor<128x4x64x1xf32>
    %184 = stablehlo.divide %183, %182 : tensor<128x4x64x1xf32>
    %185 = stablehlo.dot_general %181, %166, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %186 = stablehlo.transpose %185, dims = [0, 2, 1, 3] : (tensor<128x4x64x16xf32>) -> tensor<128x64x4x16xf32>
    %187 = stablehlo.reshape %186 : (tensor<128x64x4x16xf32>) -> tensor<128x64x64xf32>
    %188 = stablehlo.dot_general %187, %15, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x64xf32>) -> tensor<128x64x64xf32>
    %189 = stablehlo.add %136, %188 : tensor<128x64x64xf32>
    %cst_23 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %190 = stablehlo.reduce(%189 init: %cst_23) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %191 = stablehlo.broadcast_in_dim %190, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %192 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %193 = stablehlo.divide %191, %192 : tensor<128x64x1xf32>
    %194 = stablehlo.broadcast_in_dim %193, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %195 = stablehlo.subtract %189, %194 : tensor<128x64x64xf32>
    %196 = stablehlo.multiply %195, %195 : tensor<128x64x64xf32>
    %197 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128x64x64xf32>
    %198 = stablehlo.multiply %197, %195 : tensor<128x64x64xf32>
    %cst_24 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %199 = stablehlo.reduce(%196 init: %cst_24) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %200 = stablehlo.broadcast_in_dim %199, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %201 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %202 = stablehlo.divide %200, %201 : tensor<128x64x1xf32>
    %203 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %204 = stablehlo.add %202, %203 : tensor<128x64x1xf32>
    %205 = stablehlo.rsqrt %204 : tensor<128x64x1xf32>
    %206 = stablehlo.divide %205, %204 : tensor<128x64x1xf32>
    %207 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %208 = stablehlo.multiply %207, %206 : tensor<128x64x1xf32>
    %209 = stablehlo.broadcast_in_dim %205, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %210 = stablehlo.multiply %195, %209 : tensor<128x64x64xf32>
    %211 = stablehlo.dot_general %210, %17, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x128xf32>) -> tensor<128x64x128xf32>
    %212 = stablehlo.multiply %211, %211 : tensor<128x64x128xf32>
    %213 = stablehlo.multiply %212, %211 : tensor<128x64x128xf32>
    %214 = stablehlo.multiply %211, %211 : tensor<128x64x128xf32>
    %215 = stablehlo.broadcast_in_dim %cst_14, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %216 = stablehlo.multiply %215, %214 : tensor<128x64x128xf32>
    %217 = stablehlo.broadcast_in_dim %cst_15, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %218 = stablehlo.multiply %217, %213 : tensor<128x64x128xf32>
    %219 = stablehlo.add %211, %218 : tensor<128x64x128xf32>
    %220 = stablehlo.broadcast_in_dim %cst_16, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %221 = stablehlo.multiply %220, %219 : tensor<128x64x128xf32>
    %222 = stablehlo.tanh %221 : tensor<128x64x128xf32>
    %223 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %224 = stablehlo.subtract %223, %222 : tensor<128x64x128xf32>
    %225 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %226 = stablehlo.add %225, %222 : tensor<128x64x128xf32>
    %227 = stablehlo.broadcast_in_dim %cst_17, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %228 = stablehlo.multiply %227, %226 : tensor<128x64x128xf32>
    %229 = stablehlo.multiply %211, %228 : tensor<128x64x128xf32>
    %230 = stablehlo.dot_general %229, %19, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %231 = stablehlo.add %189, %230 : tensor<128x64x64xf32>
    %cst_25 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %232 = stablehlo.reduce(%231 init: %cst_25) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %233 = stablehlo.broadcast_in_dim %232, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %234 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %235 = stablehlo.divide %233, %234 : tensor<128x64x1xf32>
    %236 = stablehlo.broadcast_in_dim %235, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %237 = stablehlo.subtract %231, %236 : tensor<128x64x64xf32>
    %238 = stablehlo.multiply %237, %237 : tensor<128x64x64xf32>
    %239 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128x64x64xf32>
    %240 = stablehlo.multiply %239, %237 : tensor<128x64x64xf32>
    %cst_26 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %241 = stablehlo.reduce(%238 init: %cst_26) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %242 = stablehlo.broadcast_in_dim %241, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %243 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %244 = stablehlo.divide %242, %243 : tensor<128x64x1xf32>
    %245 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %246 = stablehlo.add %244, %245 : tensor<128x64x1xf32>
    %247 = stablehlo.rsqrt %246 : tensor<128x64x1xf32>
    %248 = stablehlo.divide %247, %246 : tensor<128x64x1xf32>
    %249 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %250 = stablehlo.multiply %249, %248 : tensor<128x64x1xf32>
    %251 = stablehlo.broadcast_in_dim %247, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %252 = stablehlo.multiply %237, %251 : tensor<128x64x64xf32>
    %253 = stablehlo.dot_general %252, %21, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x192xf32>) -> tensor<128x64x192xf32>
    %254 = stablehlo.reshape %253 : (tensor<128x64x192xf32>) -> tensor<128x64x3x4x16xf32>
    %255 = stablehlo.transpose %254, dims = [2, 0, 3, 1, 4] : (tensor<128x64x3x4x16xf32>) -> tensor<3x128x4x64x16xf32>
    %256 = stablehlo.slice %255 [0:1, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %257 = stablehlo.reshape %256 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %258 = stablehlo.slice %255 [1:2, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %259 = stablehlo.reshape %258 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %260 = stablehlo.slice %255 [2:3, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %261 = stablehlo.reshape %260 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %262 = stablehlo.transpose %259, dims = [0, 1, 3, 2] : (tensor<128x4x64x16xf32>) -> tensor<128x4x16x64xf32>
    %263 = stablehlo.dot_general %257, %262, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x16x64xf32>) -> tensor<128x4x64x64xf32>
    %264 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<128x4x64x64xf32>
    %265 = stablehlo.divide %263, %264 : tensor<128x4x64x64xf32>
    %cst_27 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %266 = stablehlo.reduce(%265 init: %cst_27) applies stablehlo.maximum across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %267 = stablehlo.broadcast_in_dim %cst_9, dims = [] : (tensor<f32>) -> tensor<128x4x64xf32>
    %268 = stablehlo.maximum %267, %266 : tensor<128x4x64xf32>
    %269 = stablehlo.broadcast_in_dim %268, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %270 = stablehlo.broadcast_in_dim %269, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %271 = stablehlo.subtract %265, %270 : tensor<128x4x64x64xf32>
    %272 = stablehlo.exponential %271 : tensor<128x4x64x64xf32>
    %cst_28 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %273 = stablehlo.reduce(%272 init: %cst_28) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %274 = stablehlo.broadcast_in_dim %273, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %275 = stablehlo.broadcast_in_dim %274, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %276 = stablehlo.divide %272, %275 : tensor<128x4x64x64xf32>
    %277 = stablehlo.multiply %274, %274 : tensor<128x4x64x1xf32>
    %cst_29 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %278 = stablehlo.broadcast_in_dim %cst_29, dims = [] : (tensor<f32>) -> tensor<128x4x64x1xf32>
    %279 = stablehlo.divide %278, %277 : tensor<128x4x64x1xf32>
    %280 = stablehlo.dot_general %276, %261, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %281 = stablehlo.transpose %280, dims = [0, 2, 1, 3] : (tensor<128x4x64x16xf32>) -> tensor<128x64x4x16xf32>
    %282 = stablehlo.reshape %281 : (tensor<128x64x4x16xf32>) -> tensor<128x64x64xf32>
    %283 = stablehlo.dot_general %282, %23, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x64xf32>) -> tensor<128x64x64xf32>
    %284 = stablehlo.add %231, %283 : tensor<128x64x64xf32>
    %cst_30 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %285 = stablehlo.reduce(%284 init: %cst_30) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %286 = stablehlo.broadcast_in_dim %285, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %287 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %288 = stablehlo.divide %286, %287 : tensor<128x64x1xf32>
    %289 = stablehlo.broadcast_in_dim %288, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %290 = stablehlo.subtract %284, %289 : tensor<128x64x64xf32>
    %291 = stablehlo.multiply %290, %290 : tensor<128x64x64xf32>
    %292 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128x64x64xf32>
    %293 = stablehlo.multiply %292, %290 : tensor<128x64x64xf32>
    %cst_31 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %294 = stablehlo.reduce(%291 init: %cst_31) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %295 = stablehlo.broadcast_in_dim %294, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %296 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %297 = stablehlo.divide %295, %296 : tensor<128x64x1xf32>
    %298 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %299 = stablehlo.add %297, %298 : tensor<128x64x1xf32>
    %300 = stablehlo.rsqrt %299 : tensor<128x64x1xf32>
    %301 = stablehlo.divide %300, %299 : tensor<128x64x1xf32>
    %302 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %303 = stablehlo.multiply %302, %301 : tensor<128x64x1xf32>
    %304 = stablehlo.broadcast_in_dim %300, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %305 = stablehlo.multiply %290, %304 : tensor<128x64x64xf32>
    %306 = stablehlo.dot_general %305, %25, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x128xf32>) -> tensor<128x64x128xf32>
    %307 = stablehlo.multiply %306, %306 : tensor<128x64x128xf32>
    %308 = stablehlo.multiply %307, %306 : tensor<128x64x128xf32>
    %309 = stablehlo.multiply %306, %306 : tensor<128x64x128xf32>
    %310 = stablehlo.broadcast_in_dim %cst_14, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %311 = stablehlo.multiply %310, %309 : tensor<128x64x128xf32>
    %312 = stablehlo.broadcast_in_dim %cst_15, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %313 = stablehlo.multiply %312, %308 : tensor<128x64x128xf32>
    %314 = stablehlo.add %306, %313 : tensor<128x64x128xf32>
    %315 = stablehlo.broadcast_in_dim %cst_16, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %316 = stablehlo.multiply %315, %314 : tensor<128x64x128xf32>
    %317 = stablehlo.tanh %316 : tensor<128x64x128xf32>
    %318 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %319 = stablehlo.subtract %318, %317 : tensor<128x64x128xf32>
    %320 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %321 = stablehlo.add %320, %317 : tensor<128x64x128xf32>
    %322 = stablehlo.broadcast_in_dim %cst_17, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %323 = stablehlo.multiply %322, %321 : tensor<128x64x128xf32>
    %324 = stablehlo.multiply %306, %323 : tensor<128x64x128xf32>
    %325 = stablehlo.dot_general %324, %27, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %326 = stablehlo.add %284, %325 : tensor<128x64x64xf32>
    %cst_32 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %327 = stablehlo.reduce(%326 init: %cst_32) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %328 = stablehlo.broadcast_in_dim %327, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %329 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %330 = stablehlo.divide %328, %329 : tensor<128x64x1xf32>
    %331 = stablehlo.broadcast_in_dim %330, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %332 = stablehlo.subtract %326, %331 : tensor<128x64x64xf32>
    %333 = stablehlo.multiply %332, %332 : tensor<128x64x64xf32>
    %334 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128x64x64xf32>
    %335 = stablehlo.multiply %334, %332 : tensor<128x64x64xf32>
    %cst_33 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %336 = stablehlo.reduce(%333 init: %cst_33) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %337 = stablehlo.broadcast_in_dim %336, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %338 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %339 = stablehlo.divide %337, %338 : tensor<128x64x1xf32>
    %340 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %341 = stablehlo.add %339, %340 : tensor<128x64x1xf32>
    %342 = stablehlo.rsqrt %341 : tensor<128x64x1xf32>
    %343 = stablehlo.divide %342, %341 : tensor<128x64x1xf32>
    %344 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %345 = stablehlo.multiply %344, %343 : tensor<128x64x1xf32>
    %346 = stablehlo.broadcast_in_dim %342, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %347 = stablehlo.multiply %332, %346 : tensor<128x64x64xf32>
    %cst_34 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %348 = stablehlo.reduce(%347 init: %cst_34) applies stablehlo.add across dimensions = [1] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %349 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64xf32>
    %350 = stablehlo.divide %348, %349 : tensor<128x64xf32>
    %351 = stablehlo.dot_general %350, %29, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64xf32>, tensor<64x10xf32>) -> tensor<128x10xf32>
    %352:3 = call @log_softmax(%351) : (tensor<128x10xf32>) -> (tensor<128x10xf32>, tensor<128x10xf32>, tensor<128x1xf32>)
    %353 = call @_one_hot(%arg3) : (tensor<128xi32>) -> tensor<128x10xf32>
    %354 = stablehlo.multiply %352#0, %353 : tensor<128x10xf32>
    %cst_35 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %355 = stablehlo.reduce(%354 init: %cst_35) applies stablehlo.add across dimensions = [1] : (tensor<128x10xf32>, tensor<f32>) -> tensor<128xf32>
    %356 = stablehlo.negate %355 : tensor<128xf32>
    %cst_36 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %357 = stablehlo.reduce(%356 init: %cst_36) applies stablehlo.add across dimensions = [0] : (tensor<128xf32>, tensor<f32>) -> tensor<f32>
    %cst_37 = stablehlo.constant dense<1.280000e+02> : tensor<f32>
    %358 = stablehlo.divide %357, %cst_37 : tensor<f32>
    %359 = stablehlo.divide %cst_0, %cst_37 : tensor<f32>
    %360 = stablehlo.broadcast_in_dim %359, dims = [] : (tensor<f32>) -> tensor<128xf32>
    %361 = stablehlo.negate %360 : tensor<128xf32>
    %362 = stablehlo.broadcast_in_dim %361, dims = [0] : (tensor<128xf32>) -> tensor<128x10xf32>
    %363 = stablehlo.multiply %362, %353 : tensor<128x10xf32>
    %364 = call @log_softmax_0(%352#1, %352#2, %363) : (tensor<128x10xf32>, tensor<128x1xf32>, tensor<128x10xf32>) -> tensor<128x10xf32>
    %365 = stablehlo.dot_general %364, %350, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x10xf32>, tensor<128x64xf32>) -> tensor<10x64xf32>
    %366 = stablehlo.transpose %365, dims = [1, 0] : (tensor<10x64xf32>) -> tensor<64x10xf32>
    %367 = stablehlo.dot_general %364, %29, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x10xf32>, tensor<64x10xf32>) -> tensor<128x64xf32>
    %368 = stablehlo.reshape %366 : (tensor<64x10xf32>) -> tensor<640xf32>
    %cst_38 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %369 = stablehlo.pad %368, %cst_38, low = [105472], high = [0], interior = [0] : (tensor<640xf32>, tensor<f32>) -> tensor<106112xf32>
    %370 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64xf32>
    %371 = stablehlo.divide %367, %370 : tensor<128x64xf32>
    %372 = stablehlo.broadcast_in_dim %371, dims = [0, 2] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %373 = stablehlo.multiply %332, %372 : tensor<128x64x64xf32>
    %cst_39 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %374 = stablehlo.reduce(%373 init: %cst_39) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %375 = stablehlo.reshape %374 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %376 = stablehlo.broadcast_in_dim %342, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %377 = stablehlo.multiply %372, %376 : tensor<128x64x64xf32>
    %378 = stablehlo.multiply %375, %345 : tensor<128x64x1xf32>
    %379 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %380 = stablehlo.divide %378, %379 : tensor<128x64x1xf32>
    %cst_40 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %381 = stablehlo.reduce(%380 init: %cst_40) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %382 = stablehlo.broadcast_in_dim %381, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %383 = stablehlo.multiply %382, %335 : tensor<128x64x64xf32>
    %384 = stablehlo.add %377, %383 : tensor<128x64x64xf32>
    %385 = stablehlo.negate %384 : tensor<128x64x64xf32>
    %cst_41 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %386 = stablehlo.reduce(%385 init: %cst_41) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %387 = stablehlo.reshape %386 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %388 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %389 = stablehlo.divide %387, %388 : tensor<128x64x1xf32>
    %cst_42 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %390 = stablehlo.reduce(%389 init: %cst_42) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %391 = stablehlo.broadcast_in_dim %390, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %392 = stablehlo.add %384, %391 : tensor<128x64x64xf32>
    %393 = stablehlo.dot_general %392, %324, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64x128xf32>) -> tensor<64x128xf32>
    %394 = stablehlo.transpose %393, dims = [1, 0] : (tensor<64x128xf32>) -> tensor<128x64xf32>
    %395 = stablehlo.dot_general %392, %27, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64xf32>) -> tensor<128x64x128xf32>
    %396 = stablehlo.reshape %394 : (tensor<128x64xf32>) -> tensor<8192xf32>
    %397 = stablehlo.pad %396, %cst_38, low = [97280], high = [640], interior = [0] : (tensor<8192xf32>, tensor<f32>) -> tensor<106112xf32>
    %398 = stablehlo.add %369, %397 : tensor<106112xf32>
    %399 = stablehlo.multiply %306, %395 : tensor<128x64x128xf32>
    %400 = stablehlo.multiply %395, %323 : tensor<128x64x128xf32>
    %401 = stablehlo.broadcast_in_dim %cst_17, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %402 = stablehlo.multiply %401, %399 : tensor<128x64x128xf32>
    %403 = stablehlo.multiply %402, %319 : tensor<128x64x128xf32>
    %404 = stablehlo.multiply %403, %317 : tensor<128x64x128xf32>
    %405 = stablehlo.add %403, %404 : tensor<128x64x128xf32>
    %406 = stablehlo.broadcast_in_dim %cst_16, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %407 = stablehlo.multiply %406, %405 : tensor<128x64x128xf32>
    %408 = stablehlo.add %400, %407 : tensor<128x64x128xf32>
    %409 = stablehlo.broadcast_in_dim %cst_15, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %410 = stablehlo.multiply %409, %407 : tensor<128x64x128xf32>
    %411 = stablehlo.multiply %410, %311 : tensor<128x64x128xf32>
    %412 = stablehlo.add %408, %411 : tensor<128x64x128xf32>
    %413 = stablehlo.dot_general %412, %305, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<128x64x64xf32>) -> tensor<128x64xf32>
    %414 = stablehlo.transpose %413, dims = [1, 0] : (tensor<128x64xf32>) -> tensor<64x128xf32>
    %415 = stablehlo.dot_general %412, %25, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<64x128xf32>) -> tensor<128x64x64xf32>
    %416 = stablehlo.reshape %414 : (tensor<64x128xf32>) -> tensor<8192xf32>
    %417 = stablehlo.pad %416, %cst_38, low = [89088], high = [8832], interior = [0] : (tensor<8192xf32>, tensor<f32>) -> tensor<106112xf32>
    %418 = stablehlo.add %398, %417 : tensor<106112xf32>
    %419 = stablehlo.multiply %290, %415 : tensor<128x64x64xf32>
    %cst_43 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %420 = stablehlo.reduce(%419 init: %cst_43) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %421 = stablehlo.reshape %420 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %422 = stablehlo.broadcast_in_dim %300, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %423 = stablehlo.multiply %415, %422 : tensor<128x64x64xf32>
    %424 = stablehlo.multiply %421, %303 : tensor<128x64x1xf32>
    %425 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %426 = stablehlo.divide %424, %425 : tensor<128x64x1xf32>
    %cst_44 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %427 = stablehlo.reduce(%426 init: %cst_44) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %428 = stablehlo.broadcast_in_dim %427, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %429 = stablehlo.multiply %428, %293 : tensor<128x64x64xf32>
    %430 = stablehlo.add %423, %429 : tensor<128x64x64xf32>
    %431 = stablehlo.negate %430 : tensor<128x64x64xf32>
    %cst_45 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %432 = stablehlo.reduce(%431 init: %cst_45) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %433 = stablehlo.reshape %432 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %434 = stablehlo.add %392, %430 : tensor<128x64x64xf32>
    %435 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %436 = stablehlo.divide %433, %435 : tensor<128x64x1xf32>
    %cst_46 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %437 = stablehlo.reduce(%436 init: %cst_46) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %438 = stablehlo.broadcast_in_dim %437, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %439 = stablehlo.add %434, %438 : tensor<128x64x64xf32>
    %440 = stablehlo.dot_general %439, %282, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64x64xf32>) -> tensor<64x64xf32>
    %441 = stablehlo.transpose %440, dims = [1, 0] : (tensor<64x64xf32>) -> tensor<64x64xf32>
    %442 = stablehlo.dot_general %439, %23, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x64xf32>) -> tensor<128x64x64xf32>
    %443 = stablehlo.reshape %441 : (tensor<64x64xf32>) -> tensor<4096xf32>
    %444 = stablehlo.pad %443, %cst_38, low = [84992], high = [17024], interior = [0] : (tensor<4096xf32>, tensor<f32>) -> tensor<106112xf32>
    %445 = stablehlo.add %418, %444 : tensor<106112xf32>
    %446 = stablehlo.reshape %442 : (tensor<128x64x64xf32>) -> tensor<128x64x4x16xf32>
    %447 = stablehlo.transpose %446, dims = [0, 2, 1, 3] : (tensor<128x64x4x16xf32>) -> tensor<128x4x64x16xf32>
    %448 = stablehlo.dot_general %447, %276, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x64x64xf32>) -> tensor<128x4x16x64xf32>
    %449 = stablehlo.transpose %448, dims = [0, 1, 3, 2] : (tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %450 = stablehlo.dot_general %447, %261, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x64xf32>
    %451 = stablehlo.broadcast_in_dim %449, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %452 = stablehlo.pad %451, %cst_38, low = [2, 0, 0, 0, 0], high = [0, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %453 = stablehlo.broadcast_in_dim %279, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %454 = stablehlo.multiply %450, %453 : tensor<128x4x64x64xf32>
    %455 = stablehlo.multiply %454, %272 : tensor<128x4x64x64xf32>
    %cst_47 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %456 = stablehlo.reduce(%455 init: %cst_47) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %457 = stablehlo.reshape %456 : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %458 = stablehlo.negate %457 : tensor<128x4x64x1xf32>
    %459 = stablehlo.broadcast_in_dim %274, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %460 = stablehlo.divide %450, %459 : tensor<128x4x64x64xf32>
    %cst_48 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %461 = stablehlo.reduce(%458 init: %cst_48) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x1xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %462 = stablehlo.broadcast_in_dim %461, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x64xf32>
    %463 = stablehlo.add %460, %462 : tensor<128x4x64x64xf32>
    %464 = stablehlo.multiply %463, %272 : tensor<128x4x64x64xf32>
    %465 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<128x4x64x64xf32>
    %466 = stablehlo.divide %464, %465 : tensor<128x4x64x64xf32>
    %467 = stablehlo.dot_general %466, %257, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %468 = stablehlo.transpose %467, dims = [0, 1, 3, 2] : (tensor<128x4x64x16xf32>) -> tensor<128x4x16x64xf32>
    %469 = stablehlo.dot_general %466, %262, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %470 = stablehlo.transpose %468, dims = [0, 1, 3, 2] : (tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %471 = stablehlo.broadcast_in_dim %470, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %472 = stablehlo.pad %471, %cst_38, low = [1, 0, 0, 0, 0], high = [1, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %473 = stablehlo.add %452, %472 : tensor<3x128x4x64x16xf32>
    %474 = stablehlo.broadcast_in_dim %469, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %475 = stablehlo.pad %474, %cst_38, low = [0, 0, 0, 0, 0], high = [2, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %476 = stablehlo.add %473, %475 : tensor<3x128x4x64x16xf32>
    %477 = stablehlo.transpose %476, dims = [1, 3, 0, 2, 4] : (tensor<3x128x4x64x16xf32>) -> tensor<128x64x3x4x16xf32>
    %478 = stablehlo.reshape %477 : (tensor<128x64x3x4x16xf32>) -> tensor<128x64x192xf32>
    %479 = stablehlo.dot_general %478, %252, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x192xf32>, tensor<128x64x64xf32>) -> tensor<192x64xf32>
    %480 = stablehlo.transpose %479, dims = [1, 0] : (tensor<192x64xf32>) -> tensor<64x192xf32>
    %481 = stablehlo.dot_general %478, %21, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x192xf32>, tensor<64x192xf32>) -> tensor<128x64x64xf32>
    %482 = stablehlo.reshape %480 : (tensor<64x192xf32>) -> tensor<12288xf32>
    %483 = stablehlo.pad %482, %cst_38, low = [72704], high = [21120], interior = [0] : (tensor<12288xf32>, tensor<f32>) -> tensor<106112xf32>
    %484 = stablehlo.add %445, %483 : tensor<106112xf32>
    %485 = stablehlo.multiply %237, %481 : tensor<128x64x64xf32>
    %cst_49 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %486 = stablehlo.reduce(%485 init: %cst_49) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %487 = stablehlo.reshape %486 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %488 = stablehlo.broadcast_in_dim %247, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %489 = stablehlo.multiply %481, %488 : tensor<128x64x64xf32>
    %490 = stablehlo.multiply %487, %250 : tensor<128x64x1xf32>
    %491 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %492 = stablehlo.divide %490, %491 : tensor<128x64x1xf32>
    %cst_50 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %493 = stablehlo.reduce(%492 init: %cst_50) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %494 = stablehlo.broadcast_in_dim %493, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %495 = stablehlo.multiply %494, %240 : tensor<128x64x64xf32>
    %496 = stablehlo.add %489, %495 : tensor<128x64x64xf32>
    %497 = stablehlo.negate %496 : tensor<128x64x64xf32>
    %cst_51 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %498 = stablehlo.reduce(%497 init: %cst_51) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %499 = stablehlo.reshape %498 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %500 = stablehlo.add %439, %496 : tensor<128x64x64xf32>
    %501 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %502 = stablehlo.divide %499, %501 : tensor<128x64x1xf32>
    %cst_52 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %503 = stablehlo.reduce(%502 init: %cst_52) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %504 = stablehlo.broadcast_in_dim %503, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %505 = stablehlo.add %500, %504 : tensor<128x64x64xf32>
    %506 = stablehlo.dot_general %505, %229, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64x128xf32>) -> tensor<64x128xf32>
    %507 = stablehlo.transpose %506, dims = [1, 0] : (tensor<64x128xf32>) -> tensor<128x64xf32>
    %508 = stablehlo.dot_general %505, %19, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64xf32>) -> tensor<128x64x128xf32>
    %509 = stablehlo.reshape %507 : (tensor<128x64xf32>) -> tensor<8192xf32>
    %510 = stablehlo.pad %509, %cst_38, low = [64512], high = [33408], interior = [0] : (tensor<8192xf32>, tensor<f32>) -> tensor<106112xf32>
    %511 = stablehlo.add %484, %510 : tensor<106112xf32>
    %512 = stablehlo.multiply %211, %508 : tensor<128x64x128xf32>
    %513 = stablehlo.multiply %508, %228 : tensor<128x64x128xf32>
    %514 = stablehlo.broadcast_in_dim %cst_17, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %515 = stablehlo.multiply %514, %512 : tensor<128x64x128xf32>
    %516 = stablehlo.multiply %515, %224 : tensor<128x64x128xf32>
    %517 = stablehlo.multiply %516, %222 : tensor<128x64x128xf32>
    %518 = stablehlo.add %516, %517 : tensor<128x64x128xf32>
    %519 = stablehlo.broadcast_in_dim %cst_16, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %520 = stablehlo.multiply %519, %518 : tensor<128x64x128xf32>
    %521 = stablehlo.add %513, %520 : tensor<128x64x128xf32>
    %522 = stablehlo.broadcast_in_dim %cst_15, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %523 = stablehlo.multiply %522, %520 : tensor<128x64x128xf32>
    %524 = stablehlo.multiply %523, %216 : tensor<128x64x128xf32>
    %525 = stablehlo.add %521, %524 : tensor<128x64x128xf32>
    %526 = stablehlo.dot_general %525, %210, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<128x64x64xf32>) -> tensor<128x64xf32>
    %527 = stablehlo.transpose %526, dims = [1, 0] : (tensor<128x64xf32>) -> tensor<64x128xf32>
    %528 = stablehlo.dot_general %525, %17, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<64x128xf32>) -> tensor<128x64x64xf32>
    %529 = stablehlo.reshape %527 : (tensor<64x128xf32>) -> tensor<8192xf32>
    %530 = stablehlo.pad %529, %cst_38, low = [56320], high = [41600], interior = [0] : (tensor<8192xf32>, tensor<f32>) -> tensor<106112xf32>
    %531 = stablehlo.add %511, %530 : tensor<106112xf32>
    %532 = stablehlo.multiply %195, %528 : tensor<128x64x64xf32>
    %cst_53 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %533 = stablehlo.reduce(%532 init: %cst_53) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %534 = stablehlo.reshape %533 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %535 = stablehlo.broadcast_in_dim %205, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %536 = stablehlo.multiply %528, %535 : tensor<128x64x64xf32>
    %537 = stablehlo.multiply %534, %208 : tensor<128x64x1xf32>
    %538 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %539 = stablehlo.divide %537, %538 : tensor<128x64x1xf32>
    %cst_54 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %540 = stablehlo.reduce(%539 init: %cst_54) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %541 = stablehlo.broadcast_in_dim %540, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %542 = stablehlo.multiply %541, %198 : tensor<128x64x64xf32>
    %543 = stablehlo.add %536, %542 : tensor<128x64x64xf32>
    %544 = stablehlo.negate %543 : tensor<128x64x64xf32>
    %cst_55 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %545 = stablehlo.reduce(%544 init: %cst_55) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %546 = stablehlo.reshape %545 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %547 = stablehlo.add %505, %543 : tensor<128x64x64xf32>
    %548 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %549 = stablehlo.divide %546, %548 : tensor<128x64x1xf32>
    %cst_56 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %550 = stablehlo.reduce(%549 init: %cst_56) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %551 = stablehlo.broadcast_in_dim %550, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %552 = stablehlo.add %547, %551 : tensor<128x64x64xf32>
    %553 = stablehlo.dot_general %552, %187, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64x64xf32>) -> tensor<64x64xf32>
    %554 = stablehlo.transpose %553, dims = [1, 0] : (tensor<64x64xf32>) -> tensor<64x64xf32>
    %555 = stablehlo.dot_general %552, %15, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x64xf32>) -> tensor<128x64x64xf32>
    %556 = stablehlo.reshape %554 : (tensor<64x64xf32>) -> tensor<4096xf32>
    %557 = stablehlo.pad %556, %cst_38, low = [52224], high = [49792], interior = [0] : (tensor<4096xf32>, tensor<f32>) -> tensor<106112xf32>
    %558 = stablehlo.add %531, %557 : tensor<106112xf32>
    %559 = stablehlo.reshape %555 : (tensor<128x64x64xf32>) -> tensor<128x64x4x16xf32>
    %560 = stablehlo.transpose %559, dims = [0, 2, 1, 3] : (tensor<128x64x4x16xf32>) -> tensor<128x4x64x16xf32>
    %561 = stablehlo.dot_general %560, %181, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x64x64xf32>) -> tensor<128x4x16x64xf32>
    %562 = stablehlo.transpose %561, dims = [0, 1, 3, 2] : (tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %563 = stablehlo.dot_general %560, %166, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x64xf32>
    %564 = stablehlo.broadcast_in_dim %562, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %565 = stablehlo.pad %564, %cst_38, low = [2, 0, 0, 0, 0], high = [0, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %566 = stablehlo.broadcast_in_dim %184, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %567 = stablehlo.multiply %563, %566 : tensor<128x4x64x64xf32>
    %568 = stablehlo.multiply %567, %177 : tensor<128x4x64x64xf32>
    %cst_57 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %569 = stablehlo.reduce(%568 init: %cst_57) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %570 = stablehlo.reshape %569 : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %571 = stablehlo.negate %570 : tensor<128x4x64x1xf32>
    %572 = stablehlo.broadcast_in_dim %179, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %573 = stablehlo.divide %563, %572 : tensor<128x4x64x64xf32>
    %cst_58 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %574 = stablehlo.reduce(%571 init: %cst_58) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x1xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %575 = stablehlo.broadcast_in_dim %574, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x64xf32>
    %576 = stablehlo.add %573, %575 : tensor<128x4x64x64xf32>
    %577 = stablehlo.multiply %576, %177 : tensor<128x4x64x64xf32>
    %578 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<128x4x64x64xf32>
    %579 = stablehlo.divide %577, %578 : tensor<128x4x64x64xf32>
    %580 = stablehlo.dot_general %579, %162, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %581 = stablehlo.transpose %580, dims = [0, 1, 3, 2] : (tensor<128x4x64x16xf32>) -> tensor<128x4x16x64xf32>
    %582 = stablehlo.dot_general %579, %167, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %583 = stablehlo.transpose %581, dims = [0, 1, 3, 2] : (tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %584 = stablehlo.broadcast_in_dim %583, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %585 = stablehlo.pad %584, %cst_38, low = [1, 0, 0, 0, 0], high = [1, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %586 = stablehlo.add %565, %585 : tensor<3x128x4x64x16xf32>
    %587 = stablehlo.broadcast_in_dim %582, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %588 = stablehlo.pad %587, %cst_38, low = [0, 0, 0, 0, 0], high = [2, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %589 = stablehlo.add %586, %588 : tensor<3x128x4x64x16xf32>
    %590 = stablehlo.transpose %589, dims = [1, 3, 0, 2, 4] : (tensor<3x128x4x64x16xf32>) -> tensor<128x64x3x4x16xf32>
    %591 = stablehlo.reshape %590 : (tensor<128x64x3x4x16xf32>) -> tensor<128x64x192xf32>
    %592 = stablehlo.dot_general %591, %157, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x192xf32>, tensor<128x64x64xf32>) -> tensor<192x64xf32>
    %593 = stablehlo.transpose %592, dims = [1, 0] : (tensor<192x64xf32>) -> tensor<64x192xf32>
    %594 = stablehlo.dot_general %591, %13, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x192xf32>, tensor<64x192xf32>) -> tensor<128x64x64xf32>
    %595 = stablehlo.reshape %593 : (tensor<64x192xf32>) -> tensor<12288xf32>
    %596 = stablehlo.pad %595, %cst_38, low = [39936], high = [53888], interior = [0] : (tensor<12288xf32>, tensor<f32>) -> tensor<106112xf32>
    %597 = stablehlo.add %558, %596 : tensor<106112xf32>
    %598 = stablehlo.multiply %142, %594 : tensor<128x64x64xf32>
    %cst_59 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %599 = stablehlo.reduce(%598 init: %cst_59) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %600 = stablehlo.reshape %599 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %601 = stablehlo.broadcast_in_dim %152, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %602 = stablehlo.multiply %594, %601 : tensor<128x64x64xf32>
    %603 = stablehlo.multiply %600, %155 : tensor<128x64x1xf32>
    %604 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %605 = stablehlo.divide %603, %604 : tensor<128x64x1xf32>
    %cst_60 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %606 = stablehlo.reduce(%605 init: %cst_60) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %607 = stablehlo.broadcast_in_dim %606, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %608 = stablehlo.multiply %607, %145 : tensor<128x64x64xf32>
    %609 = stablehlo.add %602, %608 : tensor<128x64x64xf32>
    %610 = stablehlo.negate %609 : tensor<128x64x64xf32>
    %cst_61 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %611 = stablehlo.reduce(%610 init: %cst_61) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %612 = stablehlo.reshape %611 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %613 = stablehlo.add %552, %609 : tensor<128x64x64xf32>
    %614 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %615 = stablehlo.divide %612, %614 : tensor<128x64x1xf32>
    %cst_62 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %616 = stablehlo.reduce(%615 init: %cst_62) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %617 = stablehlo.broadcast_in_dim %616, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %618 = stablehlo.add %613, %617 : tensor<128x64x64xf32>
    %619 = stablehlo.dot_general %618, %134, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64x128xf32>) -> tensor<64x128xf32>
    %620 = stablehlo.transpose %619, dims = [1, 0] : (tensor<64x128xf32>) -> tensor<128x64xf32>
    %621 = stablehlo.dot_general %618, %11, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64xf32>) -> tensor<128x64x128xf32>
    %622 = stablehlo.reshape %620 : (tensor<128x64xf32>) -> tensor<8192xf32>
    %623 = stablehlo.pad %622, %cst_38, low = [31744], high = [66176], interior = [0] : (tensor<8192xf32>, tensor<f32>) -> tensor<106112xf32>
    %624 = stablehlo.add %597, %623 : tensor<106112xf32>
    %625 = stablehlo.multiply %116, %621 : tensor<128x64x128xf32>
    %626 = stablehlo.multiply %621, %133 : tensor<128x64x128xf32>
    %627 = stablehlo.broadcast_in_dim %cst_17, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %628 = stablehlo.multiply %627, %625 : tensor<128x64x128xf32>
    %629 = stablehlo.multiply %628, %129 : tensor<128x64x128xf32>
    %630 = stablehlo.multiply %629, %127 : tensor<128x64x128xf32>
    %631 = stablehlo.add %629, %630 : tensor<128x64x128xf32>
    %632 = stablehlo.broadcast_in_dim %cst_16, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %633 = stablehlo.multiply %632, %631 : tensor<128x64x128xf32>
    %634 = stablehlo.add %626, %633 : tensor<128x64x128xf32>
    %635 = stablehlo.broadcast_in_dim %cst_15, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %636 = stablehlo.multiply %635, %633 : tensor<128x64x128xf32>
    %637 = stablehlo.multiply %636, %121 : tensor<128x64x128xf32>
    %638 = stablehlo.add %634, %637 : tensor<128x64x128xf32>
    %639 = stablehlo.dot_general %638, %115, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<128x64x64xf32>) -> tensor<128x64xf32>
    %640 = stablehlo.transpose %639, dims = [1, 0] : (tensor<128x64xf32>) -> tensor<64x128xf32>
    %641 = stablehlo.dot_general %638, %9, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<64x128xf32>) -> tensor<128x64x64xf32>
    %642 = stablehlo.reshape %640 : (tensor<64x128xf32>) -> tensor<8192xf32>
    %643 = stablehlo.pad %642, %cst_38, low = [23552], high = [74368], interior = [0] : (tensor<8192xf32>, tensor<f32>) -> tensor<106112xf32>
    %644 = stablehlo.add %624, %643 : tensor<106112xf32>
    %645 = stablehlo.multiply %100, %641 : tensor<128x64x64xf32>
    %cst_63 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %646 = stablehlo.reduce(%645 init: %cst_63) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %647 = stablehlo.reshape %646 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %648 = stablehlo.broadcast_in_dim %110, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %649 = stablehlo.multiply %641, %648 : tensor<128x64x64xf32>
    %650 = stablehlo.multiply %647, %113 : tensor<128x64x1xf32>
    %651 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %652 = stablehlo.divide %650, %651 : tensor<128x64x1xf32>
    %cst_64 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %653 = stablehlo.reduce(%652 init: %cst_64) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %654 = stablehlo.broadcast_in_dim %653, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %655 = stablehlo.multiply %654, %103 : tensor<128x64x64xf32>
    %656 = stablehlo.add %649, %655 : tensor<128x64x64xf32>
    %657 = stablehlo.negate %656 : tensor<128x64x64xf32>
    %cst_65 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %658 = stablehlo.reduce(%657 init: %cst_65) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %659 = stablehlo.reshape %658 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %660 = stablehlo.add %618, %656 : tensor<128x64x64xf32>
    %661 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %662 = stablehlo.divide %659, %661 : tensor<128x64x1xf32>
    %cst_66 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %663 = stablehlo.reduce(%662 init: %cst_66) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %664 = stablehlo.broadcast_in_dim %663, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %665 = stablehlo.add %660, %664 : tensor<128x64x64xf32>
    %666 = stablehlo.dot_general %665, %92, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64x64xf32>) -> tensor<64x64xf32>
    %667 = stablehlo.transpose %666, dims = [1, 0] : (tensor<64x64xf32>) -> tensor<64x64xf32>
    %668 = stablehlo.dot_general %665, %7, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x64xf32>) -> tensor<128x64x64xf32>
    %669 = stablehlo.reshape %667 : (tensor<64x64xf32>) -> tensor<4096xf32>
    %670 = stablehlo.pad %669, %cst_38, low = [19456], high = [82560], interior = [0] : (tensor<4096xf32>, tensor<f32>) -> tensor<106112xf32>
    %671 = stablehlo.add %644, %670 : tensor<106112xf32>
    %672 = stablehlo.reshape %668 : (tensor<128x64x64xf32>) -> tensor<128x64x4x16xf32>
    %673 = stablehlo.transpose %672, dims = [0, 2, 1, 3] : (tensor<128x64x4x16xf32>) -> tensor<128x4x64x16xf32>
    %674 = stablehlo.dot_general %673, %86, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x64x64xf32>) -> tensor<128x4x16x64xf32>
    %675 = stablehlo.transpose %674, dims = [0, 1, 3, 2] : (tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %676 = stablehlo.dot_general %673, %71, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x64xf32>
    %677 = stablehlo.broadcast_in_dim %675, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %678 = stablehlo.pad %677, %cst_38, low = [2, 0, 0, 0, 0], high = [0, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %679 = stablehlo.broadcast_in_dim %89, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %680 = stablehlo.multiply %676, %679 : tensor<128x4x64x64xf32>
    %681 = stablehlo.multiply %680, %82 : tensor<128x4x64x64xf32>
    %cst_67 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %682 = stablehlo.reduce(%681 init: %cst_67) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %683 = stablehlo.reshape %682 : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %684 = stablehlo.negate %683 : tensor<128x4x64x1xf32>
    %685 = stablehlo.broadcast_in_dim %84, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %686 = stablehlo.divide %676, %685 : tensor<128x4x64x64xf32>
    %cst_68 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %687 = stablehlo.reduce(%684 init: %cst_68) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x1xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %688 = stablehlo.broadcast_in_dim %687, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x64xf32>
    %689 = stablehlo.add %686, %688 : tensor<128x4x64x64xf32>
    %690 = stablehlo.multiply %689, %82 : tensor<128x4x64x64xf32>
    %691 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<128x4x64x64xf32>
    %692 = stablehlo.divide %690, %691 : tensor<128x4x64x64xf32>
    %693 = stablehlo.dot_general %692, %67, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %694 = stablehlo.transpose %693, dims = [0, 1, 3, 2] : (tensor<128x4x64x16xf32>) -> tensor<128x4x16x64xf32>
    %695 = stablehlo.dot_general %692, %72, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %696 = stablehlo.transpose %694, dims = [0, 1, 3, 2] : (tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %697 = stablehlo.broadcast_in_dim %696, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %698 = stablehlo.pad %697, %cst_38, low = [1, 0, 0, 0, 0], high = [1, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %699 = stablehlo.add %678, %698 : tensor<3x128x4x64x16xf32>
    %700 = stablehlo.broadcast_in_dim %695, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %701 = stablehlo.pad %700, %cst_38, low = [0, 0, 0, 0, 0], high = [2, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %702 = stablehlo.add %699, %701 : tensor<3x128x4x64x16xf32>
    %703 = stablehlo.transpose %702, dims = [1, 3, 0, 2, 4] : (tensor<3x128x4x64x16xf32>) -> tensor<128x64x3x4x16xf32>
    %704 = stablehlo.reshape %703 : (tensor<128x64x3x4x16xf32>) -> tensor<128x64x192xf32>
    %705 = stablehlo.dot_general %704, %62, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x192xf32>, tensor<128x64x64xf32>) -> tensor<192x64xf32>
    %706 = stablehlo.transpose %705, dims = [1, 0] : (tensor<192x64xf32>) -> tensor<64x192xf32>
    %707 = stablehlo.dot_general %704, %5, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x192xf32>, tensor<64x192xf32>) -> tensor<128x64x64xf32>
    %708 = stablehlo.reshape %706 : (tensor<64x192xf32>) -> tensor<12288xf32>
    %709 = stablehlo.pad %708, %cst_38, low = [7168], high = [86656], interior = [0] : (tensor<12288xf32>, tensor<f32>) -> tensor<106112xf32>
    %710 = stablehlo.add %671, %709 : tensor<106112xf32>
    %711 = stablehlo.multiply %47, %707 : tensor<128x64x64xf32>
    %cst_69 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %712 = stablehlo.reduce(%711 init: %cst_69) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %713 = stablehlo.reshape %712 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %714 = stablehlo.broadcast_in_dim %57, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %715 = stablehlo.multiply %707, %714 : tensor<128x64x64xf32>
    %716 = stablehlo.multiply %713, %60 : tensor<128x64x1xf32>
    %717 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %718 = stablehlo.divide %716, %717 : tensor<128x64x1xf32>
    %cst_70 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %719 = stablehlo.reduce(%718 init: %cst_70) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %720 = stablehlo.broadcast_in_dim %719, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %721 = stablehlo.multiply %720, %50 : tensor<128x64x64xf32>
    %722 = stablehlo.add %715, %721 : tensor<128x64x64xf32>
    %723 = stablehlo.negate %722 : tensor<128x64x64xf32>
    %cst_71 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %724 = stablehlo.reduce(%723 init: %cst_71) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %725 = stablehlo.reshape %724 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %726 = stablehlo.add %665, %722 : tensor<128x64x64xf32>
    %727 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %728 = stablehlo.divide %725, %727 : tensor<128x64x1xf32>
    %cst_72 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %729 = stablehlo.reduce(%728 init: %cst_72) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %730 = stablehlo.broadcast_in_dim %729, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %731 = stablehlo.add %726, %730 : tensor<128x64x64xf32>
    %cst_73 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %732 = stablehlo.reduce(%731 init: %cst_73) applies stablehlo.add across dimensions = [0] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<64x64xf32>
    %733 = stablehlo.reshape %732 : (tensor<64x64xf32>) -> tensor<1x64x64xf32>
    %cst_74 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %734 = stablehlo.reduce(%733 init: %cst_74) applies stablehlo.add across dimensions = [0] : (tensor<1x64x64xf32>, tensor<f32>) -> tensor<64x64xf32>
    %735 = stablehlo.reshape %734 : (tensor<64x64xf32>) -> tensor<4096xf32>
    %736 = stablehlo.pad %735, %cst_38, low = [3072], high = [98944], interior = [0] : (tensor<4096xf32>, tensor<f32>) -> tensor<106112xf32>
    %737 = stablehlo.add %710, %736 : tensor<106112xf32>
    %738 = stablehlo.dot_general %731, %37, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64x48xf32>) -> tensor<64x48xf32>
    %739 = stablehlo.transpose %738, dims = [1, 0] : (tensor<64x48xf32>) -> tensor<48x64xf32>
    %740 = stablehlo.reshape %739 : (tensor<48x64xf32>) -> tensor<3072xf32>
    %741 = stablehlo.pad %740, %cst_38, low = [0], high = [103040], interior = [0] : (tensor<3072xf32>, tensor<f32>) -> tensor<106112xf32>
    %742 = stablehlo.add %737, %741 : tensor<106112xf32>
    %cst_75 = stablehlo.constant dense<0.899999976> : tensor<f32>
    %743 = stablehlo.broadcast_in_dim %cst_75, dims = [] : (tensor<f32>) -> tensor<106112xf32>
    %744 = stablehlo.multiply %743, %arg1 : tensor<106112xf32>
    %745 = stablehlo.add %744, %742 : tensor<106112xf32>
    %cst_76 = stablehlo.constant dense<0.00999999977> : tensor<f32>
    %746 = stablehlo.broadcast_in_dim %cst_76, dims = [] : (tensor<f32>) -> tensor<106112xf32>
    %747 = stablehlo.multiply %746, %745 : tensor<106112xf32>
    %748 = stablehlo.subtract %arg0, %747 : tensor<106112xf32>
    return %748, %745, %358 : tensor<106112xf32>, tensor<106112xf32>, tensor<f32>
  }
  func.func private @log_softmax(%arg0: tensor<128x10xf32>) -> (tensor<128x10xf32>, tensor<128x10xf32>, tensor<128x1xf32>) {
    %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %0 = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.maximum across dimensions = [1] : (tensor<128x10xf32>, tensor<f32>) -> tensor<128xf32>
    %cst_0 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %1 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<128xf32>
    %2 = stablehlo.maximum %1, %0 : tensor<128xf32>
    %3 = stablehlo.broadcast_in_dim %2, dims = [0] : (tensor<128xf32>) -> tensor<128x1xf32>
    %4 = stablehlo.broadcast_in_dim %3, dims = [0, 1] : (tensor<128x1xf32>) -> tensor<128x10xf32>
    %5 = stablehlo.subtract %arg0, %4 : tensor<128x10xf32>
    %6 = stablehlo.exponential %5 : tensor<128x10xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %7 = stablehlo.reduce(%6 init: %cst_1) applies stablehlo.add across dimensions = [1] : (tensor<128x10xf32>, tensor<f32>) -> tensor<128xf32>
    %8 = stablehlo.broadcast_in_dim %7, dims = [0] : (tensor<128xf32>) -> tensor<128x1xf32>
    %9 = stablehlo.log %8 : tensor<128x1xf32>
    %10 = stablehlo.broadcast_in_dim %9, dims = [0, 1] : (tensor<128x1xf32>) -> tensor<128x10xf32>
    %11 = stablehlo.subtract %5, %10 : tensor<128x10xf32>
    return %11, %6, %8 : tensor<128x10xf32>, tensor<128x10xf32>, tensor<128x1xf32>
  }
  func.func private @_one_hot(%arg0: tensor<128xi32>) -> tensor<128x10xf32> {
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
    %1 = stablehlo.iota dim = 1 : tensor<1x10xi32>
    %2 = stablehlo.broadcast_in_dim %0, dims = [0, 1] : (tensor<128x1xi32>) -> tensor<128x10xi32>
    %3 = stablehlo.broadcast_in_dim %1, dims = [0, 1] : (tensor<1x10xi32>) -> tensor<128x10xi32>
    %4 = stablehlo.compare  EQ, %2, %3,  SIGNED : (tensor<128x10xi32>, tensor<128x10xi32>) -> tensor<128x10xi1>
    %5 = stablehlo.convert %4 : (tensor<128x10xi1>) -> tensor<128x10xf32>
    return %5 : tensor<128x10xf32>
  }
  func.func private @log_softmax_0(%arg0: tensor<128x10xf32>, %arg1: tensor<128x1xf32>, %arg2: tensor<128x10xf32>) -> tensor<128x10xf32> {
    %0 = stablehlo.negate %arg2 : tensor<128x10xf32>
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %1 = stablehlo.reduce(%0 init: %cst) applies stablehlo.add across dimensions = [1] : (tensor<128x10xf32>, tensor<f32>) -> tensor<128xf32>
    %2 = stablehlo.reshape %1 : (tensor<128xf32>) -> tensor<128x1xf32>
    %3 = stablehlo.divide %2, %arg1 : tensor<128x1xf32>
    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %4 = stablehlo.reduce(%3 init: %cst_0) applies stablehlo.add across dimensions = [1] : (tensor<128x1xf32>, tensor<f32>) -> tensor<128xf32>
    %5 = stablehlo.broadcast_in_dim %4, dims = [0] : (tensor<128xf32>) -> tensor<128x10xf32>
    %6 = stablehlo.multiply %5, %arg0 : tensor<128x10xf32>
    %7 = stablehlo.add %arg2, %6 : tensor<128x10xf32>
    return %7 : tensor<128x10xf32>
  }
}
