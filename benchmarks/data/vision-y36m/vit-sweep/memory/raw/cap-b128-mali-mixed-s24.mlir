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
    %38 = stablehlo.convert %37 : (tensor<128x64x48xf32>) -> tensor<128x64x48xf16>
    %39 = stablehlo.convert %1 : (tensor<48x64xf32>) -> tensor<48x64xf16>
    %40 = stablehlo.dot_general %38, %39, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x48xf16>, tensor<48x64xf16>) -> tensor<128x64x64xf32>
    %41 = stablehlo.broadcast_in_dim %3, dims = [1, 2] : (tensor<64x64xf32>) -> tensor<1x64x64xf32>
    %42 = stablehlo.broadcast_in_dim %41, dims = [0, 1, 2] : (tensor<1x64x64xf32>) -> tensor<128x64x64xf32>
    %43 = stablehlo.add %40, %42 : tensor<128x64x64xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %44 = stablehlo.reduce(%43 init: %cst_1) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %45 = stablehlo.broadcast_in_dim %44, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %cst_2 = stablehlo.constant dense<6.400000e+01> : tensor<f32>
    %46 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %47 = stablehlo.divide %45, %46 : tensor<128x64x1xf32>
    %48 = stablehlo.broadcast_in_dim %47, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %49 = stablehlo.subtract %43, %48 : tensor<128x64x64xf32>
    %50 = stablehlo.multiply %49, %49 : tensor<128x64x64xf32>
    %cst_3 = stablehlo.constant dense<2.000000e+00> : tensor<f32>
    %51 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128x64x64xf32>
    %52 = stablehlo.multiply %51, %49 : tensor<128x64x64xf32>
    %cst_4 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %53 = stablehlo.reduce(%50 init: %cst_4) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %54 = stablehlo.broadcast_in_dim %53, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %55 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %56 = stablehlo.divide %54, %55 : tensor<128x64x1xf32>
    %cst_5 = stablehlo.constant dense<9.99999974E-6> : tensor<f32>
    %57 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %58 = stablehlo.add %56, %57 : tensor<128x64x1xf32>
    %59 = stablehlo.rsqrt %58 : tensor<128x64x1xf32>
    %60 = stablehlo.divide %59, %58 : tensor<128x64x1xf32>
    %cst_6 = stablehlo.constant dense<-5.000000e-01> : tensor<f32>
    %61 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %62 = stablehlo.multiply %61, %60 : tensor<128x64x1xf32>
    %63 = stablehlo.broadcast_in_dim %59, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %64 = stablehlo.multiply %49, %63 : tensor<128x64x64xf32>
    %65 = stablehlo.convert %64 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %66 = stablehlo.convert %5 : (tensor<64x192xf32>) -> tensor<64x192xf16>
    %67 = stablehlo.dot_general %65, %66, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf16>, tensor<64x192xf16>) -> tensor<128x64x192xf32>
    %68 = stablehlo.reshape %67 : (tensor<128x64x192xf32>) -> tensor<128x64x3x4x16xf32>
    %69 = stablehlo.transpose %68, dims = [2, 0, 3, 1, 4] : (tensor<128x64x3x4x16xf32>) -> tensor<3x128x4x64x16xf32>
    %70 = stablehlo.slice %69 [0:1, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %71 = stablehlo.reshape %70 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %72 = stablehlo.slice %69 [1:2, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %73 = stablehlo.reshape %72 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %74 = stablehlo.slice %69 [2:3, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %75 = stablehlo.reshape %74 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %76 = stablehlo.transpose %73, dims = [0, 1, 3, 2] : (tensor<128x4x64x16xf32>) -> tensor<128x4x16x64xf32>
    %77 = stablehlo.convert %71 : (tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf16>
    %78 = stablehlo.convert %76 : (tensor<128x4x16x64xf32>) -> tensor<128x4x16x64xf16>
    %79 = stablehlo.dot_general %77, %78, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf16>, tensor<128x4x16x64xf16>) -> tensor<128x4x64x64xf32>
    %cst_7 = stablehlo.constant dense<4.000000e+00> : tensor<f32>
    %80 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<128x4x64x64xf32>
    %81 = stablehlo.divide %79, %80 : tensor<128x4x64x64xf32>
    %cst_8 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %82 = stablehlo.reduce(%81 init: %cst_8) applies stablehlo.maximum across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %cst_9 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %83 = stablehlo.broadcast_in_dim %cst_9, dims = [] : (tensor<f32>) -> tensor<128x4x64xf32>
    %84 = stablehlo.maximum %83, %82 : tensor<128x4x64xf32>
    %85 = stablehlo.broadcast_in_dim %84, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %86 = stablehlo.broadcast_in_dim %85, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %87 = stablehlo.subtract %81, %86 : tensor<128x4x64x64xf32>
    %88 = stablehlo.exponential %87 : tensor<128x4x64x64xf32>
    %cst_10 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %89 = stablehlo.reduce(%88 init: %cst_10) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %90 = stablehlo.broadcast_in_dim %89, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %91 = stablehlo.broadcast_in_dim %90, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %92 = stablehlo.divide %88, %91 : tensor<128x4x64x64xf32>
    %93 = stablehlo.multiply %90, %90 : tensor<128x4x64x1xf32>
    %cst_11 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %94 = stablehlo.broadcast_in_dim %cst_11, dims = [] : (tensor<f32>) -> tensor<128x4x64x1xf32>
    %95 = stablehlo.divide %94, %93 : tensor<128x4x64x1xf32>
    %96 = stablehlo.convert %92 : (tensor<128x4x64x64xf32>) -> tensor<128x4x64x64xf16>
    %97 = stablehlo.convert %75 : (tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf16>
    %98 = stablehlo.dot_general %96, %97, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf16>, tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %99 = stablehlo.transpose %98, dims = [0, 2, 1, 3] : (tensor<128x4x64x16xf32>) -> tensor<128x64x4x16xf32>
    %100 = stablehlo.reshape %99 : (tensor<128x64x4x16xf32>) -> tensor<128x64x64xf32>
    %101 = stablehlo.convert %100 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %102 = stablehlo.convert %7 : (tensor<64x64xf32>) -> tensor<64x64xf16>
    %103 = stablehlo.dot_general %101, %102, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf16>, tensor<64x64xf16>) -> tensor<128x64x64xf32>
    %104 = stablehlo.add %43, %103 : tensor<128x64x64xf32>
    %cst_12 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %105 = stablehlo.reduce(%104 init: %cst_12) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %106 = stablehlo.broadcast_in_dim %105, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %107 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %108 = stablehlo.divide %106, %107 : tensor<128x64x1xf32>
    %109 = stablehlo.broadcast_in_dim %108, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %110 = stablehlo.subtract %104, %109 : tensor<128x64x64xf32>
    %111 = stablehlo.multiply %110, %110 : tensor<128x64x64xf32>
    %112 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128x64x64xf32>
    %113 = stablehlo.multiply %112, %110 : tensor<128x64x64xf32>
    %cst_13 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %114 = stablehlo.reduce(%111 init: %cst_13) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %115 = stablehlo.broadcast_in_dim %114, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %116 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %117 = stablehlo.divide %115, %116 : tensor<128x64x1xf32>
    %118 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %119 = stablehlo.add %117, %118 : tensor<128x64x1xf32>
    %120 = stablehlo.rsqrt %119 : tensor<128x64x1xf32>
    %121 = stablehlo.divide %120, %119 : tensor<128x64x1xf32>
    %122 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %123 = stablehlo.multiply %122, %121 : tensor<128x64x1xf32>
    %124 = stablehlo.broadcast_in_dim %120, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %125 = stablehlo.multiply %110, %124 : tensor<128x64x64xf32>
    %126 = stablehlo.convert %125 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %127 = stablehlo.convert %9 : (tensor<64x128xf32>) -> tensor<64x128xf16>
    %128 = stablehlo.dot_general %126, %127, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf16>, tensor<64x128xf16>) -> tensor<128x64x128xf32>
    %129 = stablehlo.multiply %128, %128 : tensor<128x64x128xf32>
    %130 = stablehlo.multiply %129, %128 : tensor<128x64x128xf32>
    %131 = stablehlo.multiply %128, %128 : tensor<128x64x128xf32>
    %cst_14 = stablehlo.constant dense<3.000000e+00> : tensor<f32>
    %132 = stablehlo.broadcast_in_dim %cst_14, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %133 = stablehlo.multiply %132, %131 : tensor<128x64x128xf32>
    %cst_15 = stablehlo.constant dense<4.471500e-02> : tensor<f32>
    %134 = stablehlo.broadcast_in_dim %cst_15, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %135 = stablehlo.multiply %134, %130 : tensor<128x64x128xf32>
    %136 = stablehlo.add %128, %135 : tensor<128x64x128xf32>
    %cst_16 = stablehlo.constant dense<0.797884583> : tensor<f32>
    %137 = stablehlo.broadcast_in_dim %cst_16, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %138 = stablehlo.multiply %137, %136 : tensor<128x64x128xf32>
    %139 = stablehlo.tanh %138 : tensor<128x64x128xf32>
    %140 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %141 = stablehlo.subtract %140, %139 : tensor<128x64x128xf32>
    %142 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %143 = stablehlo.add %142, %139 : tensor<128x64x128xf32>
    %cst_17 = stablehlo.constant dense<5.000000e-01> : tensor<f32>
    %144 = stablehlo.broadcast_in_dim %cst_17, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %145 = stablehlo.multiply %144, %143 : tensor<128x64x128xf32>
    %146 = stablehlo.multiply %128, %145 : tensor<128x64x128xf32>
    %147 = stablehlo.convert %146 : (tensor<128x64x128xf32>) -> tensor<128x64x128xf16>
    %148 = stablehlo.convert %11 : (tensor<128x64xf32>) -> tensor<128x64xf16>
    %149 = stablehlo.dot_general %147, %148, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf16>, tensor<128x64xf16>) -> tensor<128x64x64xf32>
    %150 = stablehlo.add %104, %149 : tensor<128x64x64xf32>
    %cst_18 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %151 = stablehlo.reduce(%150 init: %cst_18) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %152 = stablehlo.broadcast_in_dim %151, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %153 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %154 = stablehlo.divide %152, %153 : tensor<128x64x1xf32>
    %155 = stablehlo.broadcast_in_dim %154, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %156 = stablehlo.subtract %150, %155 : tensor<128x64x64xf32>
    %157 = stablehlo.multiply %156, %156 : tensor<128x64x64xf32>
    %158 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128x64x64xf32>
    %159 = stablehlo.multiply %158, %156 : tensor<128x64x64xf32>
    %cst_19 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %160 = stablehlo.reduce(%157 init: %cst_19) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %161 = stablehlo.broadcast_in_dim %160, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %162 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %163 = stablehlo.divide %161, %162 : tensor<128x64x1xf32>
    %164 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %165 = stablehlo.add %163, %164 : tensor<128x64x1xf32>
    %166 = stablehlo.rsqrt %165 : tensor<128x64x1xf32>
    %167 = stablehlo.divide %166, %165 : tensor<128x64x1xf32>
    %168 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %169 = stablehlo.multiply %168, %167 : tensor<128x64x1xf32>
    %170 = stablehlo.broadcast_in_dim %166, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %171 = stablehlo.multiply %156, %170 : tensor<128x64x64xf32>
    %172 = stablehlo.convert %171 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %173 = stablehlo.convert %13 : (tensor<64x192xf32>) -> tensor<64x192xf16>
    %174 = stablehlo.dot_general %172, %173, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf16>, tensor<64x192xf16>) -> tensor<128x64x192xf32>
    %175 = stablehlo.reshape %174 : (tensor<128x64x192xf32>) -> tensor<128x64x3x4x16xf32>
    %176 = stablehlo.transpose %175, dims = [2, 0, 3, 1, 4] : (tensor<128x64x3x4x16xf32>) -> tensor<3x128x4x64x16xf32>
    %177 = stablehlo.slice %176 [0:1, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %178 = stablehlo.reshape %177 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %179 = stablehlo.slice %176 [1:2, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %180 = stablehlo.reshape %179 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %181 = stablehlo.slice %176 [2:3, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %182 = stablehlo.reshape %181 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %183 = stablehlo.transpose %180, dims = [0, 1, 3, 2] : (tensor<128x4x64x16xf32>) -> tensor<128x4x16x64xf32>
    %184 = stablehlo.convert %178 : (tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf16>
    %185 = stablehlo.convert %183 : (tensor<128x4x16x64xf32>) -> tensor<128x4x16x64xf16>
    %186 = stablehlo.dot_general %184, %185, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf16>, tensor<128x4x16x64xf16>) -> tensor<128x4x64x64xf32>
    %187 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<128x4x64x64xf32>
    %188 = stablehlo.divide %186, %187 : tensor<128x4x64x64xf32>
    %cst_20 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %189 = stablehlo.reduce(%188 init: %cst_20) applies stablehlo.maximum across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %190 = stablehlo.broadcast_in_dim %cst_9, dims = [] : (tensor<f32>) -> tensor<128x4x64xf32>
    %191 = stablehlo.maximum %190, %189 : tensor<128x4x64xf32>
    %192 = stablehlo.broadcast_in_dim %191, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %193 = stablehlo.broadcast_in_dim %192, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %194 = stablehlo.subtract %188, %193 : tensor<128x4x64x64xf32>
    %195 = stablehlo.exponential %194 : tensor<128x4x64x64xf32>
    %cst_21 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %196 = stablehlo.reduce(%195 init: %cst_21) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %197 = stablehlo.broadcast_in_dim %196, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %198 = stablehlo.broadcast_in_dim %197, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %199 = stablehlo.divide %195, %198 : tensor<128x4x64x64xf32>
    %200 = stablehlo.multiply %197, %197 : tensor<128x4x64x1xf32>
    %cst_22 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %201 = stablehlo.broadcast_in_dim %cst_22, dims = [] : (tensor<f32>) -> tensor<128x4x64x1xf32>
    %202 = stablehlo.divide %201, %200 : tensor<128x4x64x1xf32>
    %203 = stablehlo.convert %199 : (tensor<128x4x64x64xf32>) -> tensor<128x4x64x64xf16>
    %204 = stablehlo.convert %182 : (tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf16>
    %205 = stablehlo.dot_general %203, %204, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf16>, tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %206 = stablehlo.transpose %205, dims = [0, 2, 1, 3] : (tensor<128x4x64x16xf32>) -> tensor<128x64x4x16xf32>
    %207 = stablehlo.reshape %206 : (tensor<128x64x4x16xf32>) -> tensor<128x64x64xf32>
    %208 = stablehlo.convert %207 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %209 = stablehlo.convert %15 : (tensor<64x64xf32>) -> tensor<64x64xf16>
    %210 = stablehlo.dot_general %208, %209, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf16>, tensor<64x64xf16>) -> tensor<128x64x64xf32>
    %211 = stablehlo.add %150, %210 : tensor<128x64x64xf32>
    %cst_23 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %212 = stablehlo.reduce(%211 init: %cst_23) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %213 = stablehlo.broadcast_in_dim %212, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %214 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %215 = stablehlo.divide %213, %214 : tensor<128x64x1xf32>
    %216 = stablehlo.broadcast_in_dim %215, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %217 = stablehlo.subtract %211, %216 : tensor<128x64x64xf32>
    %218 = stablehlo.multiply %217, %217 : tensor<128x64x64xf32>
    %219 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128x64x64xf32>
    %220 = stablehlo.multiply %219, %217 : tensor<128x64x64xf32>
    %cst_24 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %221 = stablehlo.reduce(%218 init: %cst_24) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %222 = stablehlo.broadcast_in_dim %221, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %223 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %224 = stablehlo.divide %222, %223 : tensor<128x64x1xf32>
    %225 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %226 = stablehlo.add %224, %225 : tensor<128x64x1xf32>
    %227 = stablehlo.rsqrt %226 : tensor<128x64x1xf32>
    %228 = stablehlo.divide %227, %226 : tensor<128x64x1xf32>
    %229 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %230 = stablehlo.multiply %229, %228 : tensor<128x64x1xf32>
    %231 = stablehlo.broadcast_in_dim %227, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %232 = stablehlo.multiply %217, %231 : tensor<128x64x64xf32>
    %233 = stablehlo.convert %232 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %234 = stablehlo.convert %17 : (tensor<64x128xf32>) -> tensor<64x128xf16>
    %235 = stablehlo.dot_general %233, %234, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf16>, tensor<64x128xf16>) -> tensor<128x64x128xf32>
    %236 = stablehlo.multiply %235, %235 : tensor<128x64x128xf32>
    %237 = stablehlo.multiply %236, %235 : tensor<128x64x128xf32>
    %238 = stablehlo.multiply %235, %235 : tensor<128x64x128xf32>
    %239 = stablehlo.broadcast_in_dim %cst_14, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %240 = stablehlo.multiply %239, %238 : tensor<128x64x128xf32>
    %241 = stablehlo.broadcast_in_dim %cst_15, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %242 = stablehlo.multiply %241, %237 : tensor<128x64x128xf32>
    %243 = stablehlo.add %235, %242 : tensor<128x64x128xf32>
    %244 = stablehlo.broadcast_in_dim %cst_16, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %245 = stablehlo.multiply %244, %243 : tensor<128x64x128xf32>
    %246 = stablehlo.tanh %245 : tensor<128x64x128xf32>
    %247 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %248 = stablehlo.subtract %247, %246 : tensor<128x64x128xf32>
    %249 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %250 = stablehlo.add %249, %246 : tensor<128x64x128xf32>
    %251 = stablehlo.broadcast_in_dim %cst_17, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %252 = stablehlo.multiply %251, %250 : tensor<128x64x128xf32>
    %253 = stablehlo.multiply %235, %252 : tensor<128x64x128xf32>
    %254 = stablehlo.convert %253 : (tensor<128x64x128xf32>) -> tensor<128x64x128xf16>
    %255 = stablehlo.convert %19 : (tensor<128x64xf32>) -> tensor<128x64xf16>
    %256 = stablehlo.dot_general %254, %255, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf16>, tensor<128x64xf16>) -> tensor<128x64x64xf32>
    %257 = stablehlo.add %211, %256 : tensor<128x64x64xf32>
    %cst_25 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %258 = stablehlo.reduce(%257 init: %cst_25) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %259 = stablehlo.broadcast_in_dim %258, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %260 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %261 = stablehlo.divide %259, %260 : tensor<128x64x1xf32>
    %262 = stablehlo.broadcast_in_dim %261, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %263 = stablehlo.subtract %257, %262 : tensor<128x64x64xf32>
    %264 = stablehlo.multiply %263, %263 : tensor<128x64x64xf32>
    %265 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128x64x64xf32>
    %266 = stablehlo.multiply %265, %263 : tensor<128x64x64xf32>
    %cst_26 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %267 = stablehlo.reduce(%264 init: %cst_26) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %268 = stablehlo.broadcast_in_dim %267, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %269 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %270 = stablehlo.divide %268, %269 : tensor<128x64x1xf32>
    %271 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %272 = stablehlo.add %270, %271 : tensor<128x64x1xf32>
    %273 = stablehlo.rsqrt %272 : tensor<128x64x1xf32>
    %274 = stablehlo.divide %273, %272 : tensor<128x64x1xf32>
    %275 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %276 = stablehlo.multiply %275, %274 : tensor<128x64x1xf32>
    %277 = stablehlo.broadcast_in_dim %273, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %278 = stablehlo.multiply %263, %277 : tensor<128x64x64xf32>
    %279 = stablehlo.convert %278 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %280 = stablehlo.convert %21 : (tensor<64x192xf32>) -> tensor<64x192xf16>
    %281 = stablehlo.dot_general %279, %280, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf16>, tensor<64x192xf16>) -> tensor<128x64x192xf32>
    %282 = stablehlo.reshape %281 : (tensor<128x64x192xf32>) -> tensor<128x64x3x4x16xf32>
    %283 = stablehlo.transpose %282, dims = [2, 0, 3, 1, 4] : (tensor<128x64x3x4x16xf32>) -> tensor<3x128x4x64x16xf32>
    %284 = stablehlo.slice %283 [0:1, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %285 = stablehlo.reshape %284 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %286 = stablehlo.slice %283 [1:2, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %287 = stablehlo.reshape %286 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %288 = stablehlo.slice %283 [2:3, 0:128, 0:4, 0:64, 0:16] : (tensor<3x128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %289 = stablehlo.reshape %288 : (tensor<1x128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %290 = stablehlo.transpose %287, dims = [0, 1, 3, 2] : (tensor<128x4x64x16xf32>) -> tensor<128x4x16x64xf32>
    %291 = stablehlo.convert %285 : (tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf16>
    %292 = stablehlo.convert %290 : (tensor<128x4x16x64xf32>) -> tensor<128x4x16x64xf16>
    %293 = stablehlo.dot_general %291, %292, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf16>, tensor<128x4x16x64xf16>) -> tensor<128x4x64x64xf32>
    %294 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<128x4x64x64xf32>
    %295 = stablehlo.divide %293, %294 : tensor<128x4x64x64xf32>
    %cst_27 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %296 = stablehlo.reduce(%295 init: %cst_27) applies stablehlo.maximum across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %297 = stablehlo.broadcast_in_dim %cst_9, dims = [] : (tensor<f32>) -> tensor<128x4x64xf32>
    %298 = stablehlo.maximum %297, %296 : tensor<128x4x64xf32>
    %299 = stablehlo.broadcast_in_dim %298, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %300 = stablehlo.broadcast_in_dim %299, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %301 = stablehlo.subtract %295, %300 : tensor<128x4x64x64xf32>
    %302 = stablehlo.exponential %301 : tensor<128x4x64x64xf32>
    %cst_28 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %303 = stablehlo.reduce(%302 init: %cst_28) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %304 = stablehlo.broadcast_in_dim %303, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %305 = stablehlo.broadcast_in_dim %304, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %306 = stablehlo.divide %302, %305 : tensor<128x4x64x64xf32>
    %307 = stablehlo.multiply %304, %304 : tensor<128x4x64x1xf32>
    %cst_29 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %308 = stablehlo.broadcast_in_dim %cst_29, dims = [] : (tensor<f32>) -> tensor<128x4x64x1xf32>
    %309 = stablehlo.divide %308, %307 : tensor<128x4x64x1xf32>
    %310 = stablehlo.convert %306 : (tensor<128x4x64x64xf32>) -> tensor<128x4x64x64xf16>
    %311 = stablehlo.convert %289 : (tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf16>
    %312 = stablehlo.dot_general %310, %311, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf16>, tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %313 = stablehlo.transpose %312, dims = [0, 2, 1, 3] : (tensor<128x4x64x16xf32>) -> tensor<128x64x4x16xf32>
    %314 = stablehlo.reshape %313 : (tensor<128x64x4x16xf32>) -> tensor<128x64x64xf32>
    %315 = stablehlo.convert %314 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %316 = stablehlo.convert %23 : (tensor<64x64xf32>) -> tensor<64x64xf16>
    %317 = stablehlo.dot_general %315, %316, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf16>, tensor<64x64xf16>) -> tensor<128x64x64xf32>
    %318 = stablehlo.add %257, %317 : tensor<128x64x64xf32>
    %cst_30 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %319 = stablehlo.reduce(%318 init: %cst_30) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %320 = stablehlo.broadcast_in_dim %319, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %321 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %322 = stablehlo.divide %320, %321 : tensor<128x64x1xf32>
    %323 = stablehlo.broadcast_in_dim %322, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %324 = stablehlo.subtract %318, %323 : tensor<128x64x64xf32>
    %325 = stablehlo.multiply %324, %324 : tensor<128x64x64xf32>
    %326 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128x64x64xf32>
    %327 = stablehlo.multiply %326, %324 : tensor<128x64x64xf32>
    %cst_31 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %328 = stablehlo.reduce(%325 init: %cst_31) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %329 = stablehlo.broadcast_in_dim %328, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %330 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %331 = stablehlo.divide %329, %330 : tensor<128x64x1xf32>
    %332 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %333 = stablehlo.add %331, %332 : tensor<128x64x1xf32>
    %334 = stablehlo.rsqrt %333 : tensor<128x64x1xf32>
    %335 = stablehlo.divide %334, %333 : tensor<128x64x1xf32>
    %336 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %337 = stablehlo.multiply %336, %335 : tensor<128x64x1xf32>
    %338 = stablehlo.broadcast_in_dim %334, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %339 = stablehlo.multiply %324, %338 : tensor<128x64x64xf32>
    %340 = stablehlo.convert %339 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %341 = stablehlo.convert %25 : (tensor<64x128xf32>) -> tensor<64x128xf16>
    %342 = stablehlo.dot_general %340, %341, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf16>, tensor<64x128xf16>) -> tensor<128x64x128xf32>
    %343 = stablehlo.multiply %342, %342 : tensor<128x64x128xf32>
    %344 = stablehlo.multiply %343, %342 : tensor<128x64x128xf32>
    %345 = stablehlo.multiply %342, %342 : tensor<128x64x128xf32>
    %346 = stablehlo.broadcast_in_dim %cst_14, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %347 = stablehlo.multiply %346, %345 : tensor<128x64x128xf32>
    %348 = stablehlo.broadcast_in_dim %cst_15, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %349 = stablehlo.multiply %348, %344 : tensor<128x64x128xf32>
    %350 = stablehlo.add %342, %349 : tensor<128x64x128xf32>
    %351 = stablehlo.broadcast_in_dim %cst_16, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %352 = stablehlo.multiply %351, %350 : tensor<128x64x128xf32>
    %353 = stablehlo.tanh %352 : tensor<128x64x128xf32>
    %354 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %355 = stablehlo.subtract %354, %353 : tensor<128x64x128xf32>
    %356 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %357 = stablehlo.add %356, %353 : tensor<128x64x128xf32>
    %358 = stablehlo.broadcast_in_dim %cst_17, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %359 = stablehlo.multiply %358, %357 : tensor<128x64x128xf32>
    %360 = stablehlo.multiply %342, %359 : tensor<128x64x128xf32>
    %361 = stablehlo.convert %360 : (tensor<128x64x128xf32>) -> tensor<128x64x128xf16>
    %362 = stablehlo.convert %27 : (tensor<128x64xf32>) -> tensor<128x64xf16>
    %363 = stablehlo.dot_general %361, %362, contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf16>, tensor<128x64xf16>) -> tensor<128x64x64xf32>
    %364 = stablehlo.add %318, %363 : tensor<128x64x64xf32>
    %cst_32 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %365 = stablehlo.reduce(%364 init: %cst_32) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %366 = stablehlo.broadcast_in_dim %365, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %367 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %368 = stablehlo.divide %366, %367 : tensor<128x64x1xf32>
    %369 = stablehlo.broadcast_in_dim %368, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %370 = stablehlo.subtract %364, %369 : tensor<128x64x64xf32>
    %371 = stablehlo.multiply %370, %370 : tensor<128x64x64xf32>
    %372 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<128x64x64xf32>
    %373 = stablehlo.multiply %372, %370 : tensor<128x64x64xf32>
    %cst_33 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %374 = stablehlo.reduce(%371 init: %cst_33) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %375 = stablehlo.broadcast_in_dim %374, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %376 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %377 = stablehlo.divide %375, %376 : tensor<128x64x1xf32>
    %378 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %379 = stablehlo.add %377, %378 : tensor<128x64x1xf32>
    %380 = stablehlo.rsqrt %379 : tensor<128x64x1xf32>
    %381 = stablehlo.divide %380, %379 : tensor<128x64x1xf32>
    %382 = stablehlo.broadcast_in_dim %cst_6, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %383 = stablehlo.multiply %382, %381 : tensor<128x64x1xf32>
    %384 = stablehlo.broadcast_in_dim %380, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %385 = stablehlo.multiply %370, %384 : tensor<128x64x64xf32>
    %cst_34 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %386 = stablehlo.reduce(%385 init: %cst_34) applies stablehlo.add across dimensions = [1] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %387 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64xf32>
    %388 = stablehlo.divide %386, %387 : tensor<128x64xf32>
    %389 = stablehlo.convert %388 : (tensor<128x64xf32>) -> tensor<128x64xf16>
    %390 = stablehlo.convert %29 : (tensor<64x10xf32>) -> tensor<64x10xf16>
    %391 = stablehlo.dot_general %389, %390, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x64xf16>, tensor<64x10xf16>) -> tensor<128x10xf32>
    %392:3 = call @log_softmax(%391) : (tensor<128x10xf32>) -> (tensor<128x10xf32>, tensor<128x10xf32>, tensor<128x1xf32>)
    %393 = call @_one_hot(%arg3) : (tensor<128xi32>) -> tensor<128x10xf32>
    %394 = stablehlo.multiply %392#0, %393 : tensor<128x10xf32>
    %cst_35 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %395 = stablehlo.reduce(%394 init: %cst_35) applies stablehlo.add across dimensions = [1] : (tensor<128x10xf32>, tensor<f32>) -> tensor<128xf32>
    %396 = stablehlo.negate %395 : tensor<128xf32>
    %cst_36 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %397 = stablehlo.reduce(%396 init: %cst_36) applies stablehlo.add across dimensions = [0] : (tensor<128xf32>, tensor<f32>) -> tensor<f32>
    %cst_37 = stablehlo.constant dense<1.280000e+02> : tensor<f32>
    %398 = stablehlo.divide %397, %cst_37 : tensor<f32>
    %399 = stablehlo.divide %cst_0, %cst_37 : tensor<f32>
    %400 = stablehlo.broadcast_in_dim %399, dims = [] : (tensor<f32>) -> tensor<128xf32>
    %401 = stablehlo.negate %400 : tensor<128xf32>
    %402 = stablehlo.broadcast_in_dim %401, dims = [0] : (tensor<128xf32>) -> tensor<128x10xf32>
    %403 = stablehlo.multiply %402, %393 : tensor<128x10xf32>
    %404 = call @log_softmax_0(%392#1, %392#2, %403) : (tensor<128x10xf32>, tensor<128x1xf32>, tensor<128x10xf32>) -> tensor<128x10xf32>
    %405 = stablehlo.convert %404 : tensor<128x10xf32>
    %406 = stablehlo.convert %389 : (tensor<128x64xf16>) -> tensor<128x64xf32>
    %407 = stablehlo.dot_general %405, %406, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<128x10xf32>, tensor<128x64xf32>) -> tensor<10x64xf32>
    %408 = stablehlo.transpose %407, dims = [1, 0] : (tensor<10x64xf32>) -> tensor<64x10xf32>
    %409 = stablehlo.convert %408 : (tensor<64x10xf32>) -> tensor<64x10xf16>
    %410 = stablehlo.convert %404 : tensor<128x10xf32>
    %411 = stablehlo.convert %390 : (tensor<64x10xf16>) -> tensor<64x10xf32>
    %412 = stablehlo.dot_general %410, %411, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x10xf32>, tensor<64x10xf32>) -> tensor<128x64xf32>
    %413 = stablehlo.convert %412 : (tensor<128x64xf32>) -> tensor<128x64xf16>
    %414 = stablehlo.convert %409 : (tensor<64x10xf16>) -> tensor<64x10xf32>
    %415 = stablehlo.reshape %414 : (tensor<64x10xf32>) -> tensor<640xf32>
    %cst_38 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %416 = stablehlo.pad %415, %cst_38, low = [105472], high = [0], interior = [0] : (tensor<640xf32>, tensor<f32>) -> tensor<106112xf32>
    %417 = stablehlo.convert %413 : (tensor<128x64xf16>) -> tensor<128x64xf32>
    %418 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64xf32>
    %419 = stablehlo.divide %417, %418 : tensor<128x64xf32>
    %420 = stablehlo.broadcast_in_dim %419, dims = [0, 2] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %421 = stablehlo.multiply %370, %420 : tensor<128x64x64xf32>
    %cst_39 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %422 = stablehlo.reduce(%421 init: %cst_39) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %423 = stablehlo.reshape %422 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %424 = stablehlo.broadcast_in_dim %380, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %425 = stablehlo.multiply %420, %424 : tensor<128x64x64xf32>
    %426 = stablehlo.multiply %423, %383 : tensor<128x64x1xf32>
    %427 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %428 = stablehlo.divide %426, %427 : tensor<128x64x1xf32>
    %cst_40 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %429 = stablehlo.reduce(%428 init: %cst_40) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %430 = stablehlo.broadcast_in_dim %429, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %431 = stablehlo.multiply %430, %373 : tensor<128x64x64xf32>
    %432 = stablehlo.add %425, %431 : tensor<128x64x64xf32>
    %433 = stablehlo.negate %432 : tensor<128x64x64xf32>
    %cst_41 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %434 = stablehlo.reduce(%433 init: %cst_41) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %435 = stablehlo.reshape %434 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %436 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %437 = stablehlo.divide %435, %436 : tensor<128x64x1xf32>
    %cst_42 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %438 = stablehlo.reduce(%437 init: %cst_42) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %439 = stablehlo.broadcast_in_dim %438, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %440 = stablehlo.add %432, %439 : tensor<128x64x64xf32>
    %441 = stablehlo.convert %440 : tensor<128x64x64xf32>
    %442 = stablehlo.convert %361 : (tensor<128x64x128xf16>) -> tensor<128x64x128xf32>
    %443 = stablehlo.dot_general %441, %442, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64x128xf32>) -> tensor<64x128xf32>
    %444 = stablehlo.transpose %443, dims = [1, 0] : (tensor<64x128xf32>) -> tensor<128x64xf32>
    %445 = stablehlo.convert %444 : (tensor<128x64xf32>) -> tensor<128x64xf16>
    %446 = stablehlo.convert %440 : tensor<128x64x64xf32>
    %447 = stablehlo.convert %362 : (tensor<128x64xf16>) -> tensor<128x64xf32>
    %448 = stablehlo.dot_general %446, %447, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64xf32>) -> tensor<128x64x128xf32>
    %449 = stablehlo.convert %448 : (tensor<128x64x128xf32>) -> tensor<128x64x128xf16>
    %450 = stablehlo.convert %445 : (tensor<128x64xf16>) -> tensor<128x64xf32>
    %451 = stablehlo.reshape %450 : (tensor<128x64xf32>) -> tensor<8192xf32>
    %452 = stablehlo.pad %451, %cst_38, low = [97280], high = [640], interior = [0] : (tensor<8192xf32>, tensor<f32>) -> tensor<106112xf32>
    %453 = stablehlo.add %416, %452 : tensor<106112xf32>
    %454 = stablehlo.convert %449 : (tensor<128x64x128xf16>) -> tensor<128x64x128xf32>
    %455 = stablehlo.multiply %342, %454 : tensor<128x64x128xf32>
    %456 = stablehlo.multiply %454, %359 : tensor<128x64x128xf32>
    %457 = stablehlo.broadcast_in_dim %cst_17, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %458 = stablehlo.multiply %457, %455 : tensor<128x64x128xf32>
    %459 = stablehlo.multiply %458, %355 : tensor<128x64x128xf32>
    %460 = stablehlo.multiply %459, %353 : tensor<128x64x128xf32>
    %461 = stablehlo.add %459, %460 : tensor<128x64x128xf32>
    %462 = stablehlo.broadcast_in_dim %cst_16, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %463 = stablehlo.multiply %462, %461 : tensor<128x64x128xf32>
    %464 = stablehlo.add %456, %463 : tensor<128x64x128xf32>
    %465 = stablehlo.broadcast_in_dim %cst_15, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %466 = stablehlo.multiply %465, %463 : tensor<128x64x128xf32>
    %467 = stablehlo.multiply %466, %347 : tensor<128x64x128xf32>
    %468 = stablehlo.add %464, %467 : tensor<128x64x128xf32>
    %469 = stablehlo.convert %468 : tensor<128x64x128xf32>
    %470 = stablehlo.convert %340 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %471 = stablehlo.dot_general %469, %470, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<128x64x64xf32>) -> tensor<128x64xf32>
    %472 = stablehlo.transpose %471, dims = [1, 0] : (tensor<128x64xf32>) -> tensor<64x128xf32>
    %473 = stablehlo.convert %472 : (tensor<64x128xf32>) -> tensor<64x128xf16>
    %474 = stablehlo.convert %468 : tensor<128x64x128xf32>
    %475 = stablehlo.convert %341 : (tensor<64x128xf16>) -> tensor<64x128xf32>
    %476 = stablehlo.dot_general %474, %475, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<64x128xf32>) -> tensor<128x64x64xf32>
    %477 = stablehlo.convert %476 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %478 = stablehlo.convert %473 : (tensor<64x128xf16>) -> tensor<64x128xf32>
    %479 = stablehlo.reshape %478 : (tensor<64x128xf32>) -> tensor<8192xf32>
    %480 = stablehlo.pad %479, %cst_38, low = [89088], high = [8832], interior = [0] : (tensor<8192xf32>, tensor<f32>) -> tensor<106112xf32>
    %481 = stablehlo.add %453, %480 : tensor<106112xf32>
    %482 = stablehlo.convert %477 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %483 = stablehlo.multiply %324, %482 : tensor<128x64x64xf32>
    %cst_43 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %484 = stablehlo.reduce(%483 init: %cst_43) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %485 = stablehlo.reshape %484 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %486 = stablehlo.broadcast_in_dim %334, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %487 = stablehlo.multiply %482, %486 : tensor<128x64x64xf32>
    %488 = stablehlo.multiply %485, %337 : tensor<128x64x1xf32>
    %489 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %490 = stablehlo.divide %488, %489 : tensor<128x64x1xf32>
    %cst_44 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %491 = stablehlo.reduce(%490 init: %cst_44) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %492 = stablehlo.broadcast_in_dim %491, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %493 = stablehlo.multiply %492, %327 : tensor<128x64x64xf32>
    %494 = stablehlo.add %487, %493 : tensor<128x64x64xf32>
    %495 = stablehlo.negate %494 : tensor<128x64x64xf32>
    %cst_45 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %496 = stablehlo.reduce(%495 init: %cst_45) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %497 = stablehlo.reshape %496 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %498 = stablehlo.add %440, %494 : tensor<128x64x64xf32>
    %499 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %500 = stablehlo.divide %497, %499 : tensor<128x64x1xf32>
    %cst_46 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %501 = stablehlo.reduce(%500 init: %cst_46) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %502 = stablehlo.broadcast_in_dim %501, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %503 = stablehlo.add %498, %502 : tensor<128x64x64xf32>
    %504 = stablehlo.convert %503 : tensor<128x64x64xf32>
    %505 = stablehlo.convert %315 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %506 = stablehlo.dot_general %504, %505, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64x64xf32>) -> tensor<64x64xf32>
    %507 = stablehlo.transpose %506, dims = [1, 0] : (tensor<64x64xf32>) -> tensor<64x64xf32>
    %508 = stablehlo.convert %507 : (tensor<64x64xf32>) -> tensor<64x64xf16>
    %509 = stablehlo.convert %503 : tensor<128x64x64xf32>
    %510 = stablehlo.convert %316 : (tensor<64x64xf16>) -> tensor<64x64xf32>
    %511 = stablehlo.dot_general %509, %510, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x64xf32>) -> tensor<128x64x64xf32>
    %512 = stablehlo.convert %511 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %513 = stablehlo.convert %508 : (tensor<64x64xf16>) -> tensor<64x64xf32>
    %514 = stablehlo.reshape %513 : (tensor<64x64xf32>) -> tensor<4096xf32>
    %515 = stablehlo.pad %514, %cst_38, low = [84992], high = [17024], interior = [0] : (tensor<4096xf32>, tensor<f32>) -> tensor<106112xf32>
    %516 = stablehlo.add %481, %515 : tensor<106112xf32>
    %517 = stablehlo.convert %512 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %518 = stablehlo.reshape %517 : (tensor<128x64x64xf32>) -> tensor<128x64x4x16xf32>
    %519 = stablehlo.transpose %518, dims = [0, 2, 1, 3] : (tensor<128x64x4x16xf32>) -> tensor<128x4x64x16xf32>
    %520 = stablehlo.convert %519 : tensor<128x4x64x16xf32>
    %521 = stablehlo.convert %310 : (tensor<128x4x64x64xf16>) -> tensor<128x4x64x64xf32>
    %522 = stablehlo.dot_general %520, %521, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x64x64xf32>) -> tensor<128x4x16x64xf32>
    %523 = stablehlo.transpose %522, dims = [0, 1, 3, 2] : (tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %524 = stablehlo.convert %523 : (tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf16>
    %525 = stablehlo.convert %519 : tensor<128x4x64x16xf32>
    %526 = stablehlo.convert %311 : (tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %527 = stablehlo.dot_general %525, %526, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x64xf32>
    %528 = stablehlo.convert %527 : (tensor<128x4x64x64xf32>) -> tensor<128x4x64x64xf16>
    %529 = stablehlo.convert %524 : (tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %530 = stablehlo.broadcast_in_dim %529, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %531 = stablehlo.pad %530, %cst_38, low = [2, 0, 0, 0, 0], high = [0, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %532 = stablehlo.convert %528 : (tensor<128x4x64x64xf16>) -> tensor<128x4x64x64xf32>
    %533 = stablehlo.broadcast_in_dim %309, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %534 = stablehlo.multiply %532, %533 : tensor<128x4x64x64xf32>
    %535 = stablehlo.multiply %534, %302 : tensor<128x4x64x64xf32>
    %cst_47 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %536 = stablehlo.reduce(%535 init: %cst_47) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %537 = stablehlo.reshape %536 : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %538 = stablehlo.negate %537 : tensor<128x4x64x1xf32>
    %539 = stablehlo.broadcast_in_dim %304, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %540 = stablehlo.divide %532, %539 : tensor<128x4x64x64xf32>
    %cst_48 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %541 = stablehlo.reduce(%538 init: %cst_48) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x1xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %542 = stablehlo.broadcast_in_dim %541, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x64xf32>
    %543 = stablehlo.add %540, %542 : tensor<128x4x64x64xf32>
    %544 = stablehlo.multiply %543, %302 : tensor<128x4x64x64xf32>
    %545 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<128x4x64x64xf32>
    %546 = stablehlo.divide %544, %545 : tensor<128x4x64x64xf32>
    %547 = stablehlo.convert %546 : tensor<128x4x64x64xf32>
    %548 = stablehlo.convert %291 : (tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %549 = stablehlo.dot_general %547, %548, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %550 = stablehlo.transpose %549, dims = [0, 1, 3, 2] : (tensor<128x4x64x16xf32>) -> tensor<128x4x16x64xf32>
    %551 = stablehlo.convert %550 : (tensor<128x4x16x64xf32>) -> tensor<128x4x16x64xf16>
    %552 = stablehlo.convert %546 : tensor<128x4x64x64xf32>
    %553 = stablehlo.convert %292 : (tensor<128x4x16x64xf16>) -> tensor<128x4x16x64xf32>
    %554 = stablehlo.dot_general %552, %553, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %555 = stablehlo.convert %554 : (tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf16>
    %556 = stablehlo.convert %551 : (tensor<128x4x16x64xf16>) -> tensor<128x4x16x64xf32>
    %557 = stablehlo.transpose %556, dims = [0, 1, 3, 2] : (tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %558 = stablehlo.broadcast_in_dim %557, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %559 = stablehlo.pad %558, %cst_38, low = [1, 0, 0, 0, 0], high = [1, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %560 = stablehlo.add %531, %559 : tensor<3x128x4x64x16xf32>
    %561 = stablehlo.convert %555 : (tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %562 = stablehlo.broadcast_in_dim %561, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %563 = stablehlo.pad %562, %cst_38, low = [0, 0, 0, 0, 0], high = [2, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %564 = stablehlo.add %560, %563 : tensor<3x128x4x64x16xf32>
    %565 = stablehlo.transpose %564, dims = [1, 3, 0, 2, 4] : (tensor<3x128x4x64x16xf32>) -> tensor<128x64x3x4x16xf32>
    %566 = stablehlo.reshape %565 : (tensor<128x64x3x4x16xf32>) -> tensor<128x64x192xf32>
    %567 = stablehlo.convert %566 : tensor<128x64x192xf32>
    %568 = stablehlo.convert %279 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %569 = stablehlo.dot_general %567, %568, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x192xf32>, tensor<128x64x64xf32>) -> tensor<192x64xf32>
    %570 = stablehlo.transpose %569, dims = [1, 0] : (tensor<192x64xf32>) -> tensor<64x192xf32>
    %571 = stablehlo.convert %570 : (tensor<64x192xf32>) -> tensor<64x192xf16>
    %572 = stablehlo.convert %566 : tensor<128x64x192xf32>
    %573 = stablehlo.convert %280 : (tensor<64x192xf16>) -> tensor<64x192xf32>
    %574 = stablehlo.dot_general %572, %573, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x192xf32>, tensor<64x192xf32>) -> tensor<128x64x64xf32>
    %575 = stablehlo.convert %574 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %576 = stablehlo.convert %571 : (tensor<64x192xf16>) -> tensor<64x192xf32>
    %577 = stablehlo.reshape %576 : (tensor<64x192xf32>) -> tensor<12288xf32>
    %578 = stablehlo.pad %577, %cst_38, low = [72704], high = [21120], interior = [0] : (tensor<12288xf32>, tensor<f32>) -> tensor<106112xf32>
    %579 = stablehlo.add %516, %578 : tensor<106112xf32>
    %580 = stablehlo.convert %575 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %581 = stablehlo.multiply %263, %580 : tensor<128x64x64xf32>
    %cst_49 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %582 = stablehlo.reduce(%581 init: %cst_49) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %583 = stablehlo.reshape %582 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %584 = stablehlo.broadcast_in_dim %273, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %585 = stablehlo.multiply %580, %584 : tensor<128x64x64xf32>
    %586 = stablehlo.multiply %583, %276 : tensor<128x64x1xf32>
    %587 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %588 = stablehlo.divide %586, %587 : tensor<128x64x1xf32>
    %cst_50 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %589 = stablehlo.reduce(%588 init: %cst_50) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %590 = stablehlo.broadcast_in_dim %589, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %591 = stablehlo.multiply %590, %266 : tensor<128x64x64xf32>
    %592 = stablehlo.add %585, %591 : tensor<128x64x64xf32>
    %593 = stablehlo.negate %592 : tensor<128x64x64xf32>
    %cst_51 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %594 = stablehlo.reduce(%593 init: %cst_51) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %595 = stablehlo.reshape %594 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %596 = stablehlo.add %503, %592 : tensor<128x64x64xf32>
    %597 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %598 = stablehlo.divide %595, %597 : tensor<128x64x1xf32>
    %cst_52 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %599 = stablehlo.reduce(%598 init: %cst_52) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %600 = stablehlo.broadcast_in_dim %599, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %601 = stablehlo.add %596, %600 : tensor<128x64x64xf32>
    %602 = stablehlo.convert %601 : tensor<128x64x64xf32>
    %603 = stablehlo.convert %254 : (tensor<128x64x128xf16>) -> tensor<128x64x128xf32>
    %604 = stablehlo.dot_general %602, %603, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64x128xf32>) -> tensor<64x128xf32>
    %605 = stablehlo.transpose %604, dims = [1, 0] : (tensor<64x128xf32>) -> tensor<128x64xf32>
    %606 = stablehlo.convert %605 : (tensor<128x64xf32>) -> tensor<128x64xf16>
    %607 = stablehlo.convert %601 : tensor<128x64x64xf32>
    %608 = stablehlo.convert %255 : (tensor<128x64xf16>) -> tensor<128x64xf32>
    %609 = stablehlo.dot_general %607, %608, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64xf32>) -> tensor<128x64x128xf32>
    %610 = stablehlo.convert %609 : (tensor<128x64x128xf32>) -> tensor<128x64x128xf16>
    %611 = stablehlo.convert %606 : (tensor<128x64xf16>) -> tensor<128x64xf32>
    %612 = stablehlo.reshape %611 : (tensor<128x64xf32>) -> tensor<8192xf32>
    %613 = stablehlo.pad %612, %cst_38, low = [64512], high = [33408], interior = [0] : (tensor<8192xf32>, tensor<f32>) -> tensor<106112xf32>
    %614 = stablehlo.add %579, %613 : tensor<106112xf32>
    %615 = stablehlo.convert %610 : (tensor<128x64x128xf16>) -> tensor<128x64x128xf32>
    %616 = stablehlo.multiply %235, %615 : tensor<128x64x128xf32>
    %617 = stablehlo.multiply %615, %252 : tensor<128x64x128xf32>
    %618 = stablehlo.broadcast_in_dim %cst_17, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %619 = stablehlo.multiply %618, %616 : tensor<128x64x128xf32>
    %620 = stablehlo.multiply %619, %248 : tensor<128x64x128xf32>
    %621 = stablehlo.multiply %620, %246 : tensor<128x64x128xf32>
    %622 = stablehlo.add %620, %621 : tensor<128x64x128xf32>
    %623 = stablehlo.broadcast_in_dim %cst_16, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %624 = stablehlo.multiply %623, %622 : tensor<128x64x128xf32>
    %625 = stablehlo.add %617, %624 : tensor<128x64x128xf32>
    %626 = stablehlo.broadcast_in_dim %cst_15, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %627 = stablehlo.multiply %626, %624 : tensor<128x64x128xf32>
    %628 = stablehlo.multiply %627, %240 : tensor<128x64x128xf32>
    %629 = stablehlo.add %625, %628 : tensor<128x64x128xf32>
    %630 = stablehlo.convert %629 : tensor<128x64x128xf32>
    %631 = stablehlo.convert %233 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %632 = stablehlo.dot_general %630, %631, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<128x64x64xf32>) -> tensor<128x64xf32>
    %633 = stablehlo.transpose %632, dims = [1, 0] : (tensor<128x64xf32>) -> tensor<64x128xf32>
    %634 = stablehlo.convert %633 : (tensor<64x128xf32>) -> tensor<64x128xf16>
    %635 = stablehlo.convert %629 : tensor<128x64x128xf32>
    %636 = stablehlo.convert %234 : (tensor<64x128xf16>) -> tensor<64x128xf32>
    %637 = stablehlo.dot_general %635, %636, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<64x128xf32>) -> tensor<128x64x64xf32>
    %638 = stablehlo.convert %637 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %639 = stablehlo.convert %634 : (tensor<64x128xf16>) -> tensor<64x128xf32>
    %640 = stablehlo.reshape %639 : (tensor<64x128xf32>) -> tensor<8192xf32>
    %641 = stablehlo.pad %640, %cst_38, low = [56320], high = [41600], interior = [0] : (tensor<8192xf32>, tensor<f32>) -> tensor<106112xf32>
    %642 = stablehlo.add %614, %641 : tensor<106112xf32>
    %643 = stablehlo.convert %638 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %644 = stablehlo.multiply %217, %643 : tensor<128x64x64xf32>
    %cst_53 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %645 = stablehlo.reduce(%644 init: %cst_53) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %646 = stablehlo.reshape %645 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %647 = stablehlo.broadcast_in_dim %227, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %648 = stablehlo.multiply %643, %647 : tensor<128x64x64xf32>
    %649 = stablehlo.multiply %646, %230 : tensor<128x64x1xf32>
    %650 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %651 = stablehlo.divide %649, %650 : tensor<128x64x1xf32>
    %cst_54 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %652 = stablehlo.reduce(%651 init: %cst_54) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %653 = stablehlo.broadcast_in_dim %652, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %654 = stablehlo.multiply %653, %220 : tensor<128x64x64xf32>
    %655 = stablehlo.add %648, %654 : tensor<128x64x64xf32>
    %656 = stablehlo.negate %655 : tensor<128x64x64xf32>
    %cst_55 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %657 = stablehlo.reduce(%656 init: %cst_55) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %658 = stablehlo.reshape %657 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %659 = stablehlo.add %601, %655 : tensor<128x64x64xf32>
    %660 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %661 = stablehlo.divide %658, %660 : tensor<128x64x1xf32>
    %cst_56 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %662 = stablehlo.reduce(%661 init: %cst_56) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %663 = stablehlo.broadcast_in_dim %662, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %664 = stablehlo.add %659, %663 : tensor<128x64x64xf32>
    %665 = stablehlo.convert %664 : tensor<128x64x64xf32>
    %666 = stablehlo.convert %208 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %667 = stablehlo.dot_general %665, %666, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64x64xf32>) -> tensor<64x64xf32>
    %668 = stablehlo.transpose %667, dims = [1, 0] : (tensor<64x64xf32>) -> tensor<64x64xf32>
    %669 = stablehlo.convert %668 : (tensor<64x64xf32>) -> tensor<64x64xf16>
    %670 = stablehlo.convert %664 : tensor<128x64x64xf32>
    %671 = stablehlo.convert %209 : (tensor<64x64xf16>) -> tensor<64x64xf32>
    %672 = stablehlo.dot_general %670, %671, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x64xf32>) -> tensor<128x64x64xf32>
    %673 = stablehlo.convert %672 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %674 = stablehlo.convert %669 : (tensor<64x64xf16>) -> tensor<64x64xf32>
    %675 = stablehlo.reshape %674 : (tensor<64x64xf32>) -> tensor<4096xf32>
    %676 = stablehlo.pad %675, %cst_38, low = [52224], high = [49792], interior = [0] : (tensor<4096xf32>, tensor<f32>) -> tensor<106112xf32>
    %677 = stablehlo.add %642, %676 : tensor<106112xf32>
    %678 = stablehlo.convert %673 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %679 = stablehlo.reshape %678 : (tensor<128x64x64xf32>) -> tensor<128x64x4x16xf32>
    %680 = stablehlo.transpose %679, dims = [0, 2, 1, 3] : (tensor<128x64x4x16xf32>) -> tensor<128x4x64x16xf32>
    %681 = stablehlo.convert %680 : tensor<128x4x64x16xf32>
    %682 = stablehlo.convert %203 : (tensor<128x4x64x64xf16>) -> tensor<128x4x64x64xf32>
    %683 = stablehlo.dot_general %681, %682, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x64x64xf32>) -> tensor<128x4x16x64xf32>
    %684 = stablehlo.transpose %683, dims = [0, 1, 3, 2] : (tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %685 = stablehlo.convert %684 : (tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf16>
    %686 = stablehlo.convert %680 : tensor<128x4x64x16xf32>
    %687 = stablehlo.convert %204 : (tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %688 = stablehlo.dot_general %686, %687, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x64xf32>
    %689 = stablehlo.convert %688 : (tensor<128x4x64x64xf32>) -> tensor<128x4x64x64xf16>
    %690 = stablehlo.convert %685 : (tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %691 = stablehlo.broadcast_in_dim %690, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %692 = stablehlo.pad %691, %cst_38, low = [2, 0, 0, 0, 0], high = [0, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %693 = stablehlo.convert %689 : (tensor<128x4x64x64xf16>) -> tensor<128x4x64x64xf32>
    %694 = stablehlo.broadcast_in_dim %202, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %695 = stablehlo.multiply %693, %694 : tensor<128x4x64x64xf32>
    %696 = stablehlo.multiply %695, %195 : tensor<128x4x64x64xf32>
    %cst_57 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %697 = stablehlo.reduce(%696 init: %cst_57) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %698 = stablehlo.reshape %697 : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %699 = stablehlo.negate %698 : tensor<128x4x64x1xf32>
    %700 = stablehlo.broadcast_in_dim %197, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %701 = stablehlo.divide %693, %700 : tensor<128x4x64x64xf32>
    %cst_58 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %702 = stablehlo.reduce(%699 init: %cst_58) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x1xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %703 = stablehlo.broadcast_in_dim %702, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x64xf32>
    %704 = stablehlo.add %701, %703 : tensor<128x4x64x64xf32>
    %705 = stablehlo.multiply %704, %195 : tensor<128x4x64x64xf32>
    %706 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<128x4x64x64xf32>
    %707 = stablehlo.divide %705, %706 : tensor<128x4x64x64xf32>
    %708 = stablehlo.convert %707 : tensor<128x4x64x64xf32>
    %709 = stablehlo.convert %184 : (tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %710 = stablehlo.dot_general %708, %709, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %711 = stablehlo.transpose %710, dims = [0, 1, 3, 2] : (tensor<128x4x64x16xf32>) -> tensor<128x4x16x64xf32>
    %712 = stablehlo.convert %711 : (tensor<128x4x16x64xf32>) -> tensor<128x4x16x64xf16>
    %713 = stablehlo.convert %707 : tensor<128x4x64x64xf32>
    %714 = stablehlo.convert %185 : (tensor<128x4x16x64xf16>) -> tensor<128x4x16x64xf32>
    %715 = stablehlo.dot_general %713, %714, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %716 = stablehlo.convert %715 : (tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf16>
    %717 = stablehlo.convert %712 : (tensor<128x4x16x64xf16>) -> tensor<128x4x16x64xf32>
    %718 = stablehlo.transpose %717, dims = [0, 1, 3, 2] : (tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %719 = stablehlo.broadcast_in_dim %718, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %720 = stablehlo.pad %719, %cst_38, low = [1, 0, 0, 0, 0], high = [1, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %721 = stablehlo.add %692, %720 : tensor<3x128x4x64x16xf32>
    %722 = stablehlo.convert %716 : (tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %723 = stablehlo.broadcast_in_dim %722, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %724 = stablehlo.pad %723, %cst_38, low = [0, 0, 0, 0, 0], high = [2, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %725 = stablehlo.add %721, %724 : tensor<3x128x4x64x16xf32>
    %726 = stablehlo.transpose %725, dims = [1, 3, 0, 2, 4] : (tensor<3x128x4x64x16xf32>) -> tensor<128x64x3x4x16xf32>
    %727 = stablehlo.reshape %726 : (tensor<128x64x3x4x16xf32>) -> tensor<128x64x192xf32>
    %728 = stablehlo.convert %727 : tensor<128x64x192xf32>
    %729 = stablehlo.convert %172 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %730 = stablehlo.dot_general %728, %729, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x192xf32>, tensor<128x64x64xf32>) -> tensor<192x64xf32>
    %731 = stablehlo.transpose %730, dims = [1, 0] : (tensor<192x64xf32>) -> tensor<64x192xf32>
    %732 = stablehlo.convert %731 : (tensor<64x192xf32>) -> tensor<64x192xf16>
    %733 = stablehlo.convert %727 : tensor<128x64x192xf32>
    %734 = stablehlo.convert %173 : (tensor<64x192xf16>) -> tensor<64x192xf32>
    %735 = stablehlo.dot_general %733, %734, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x192xf32>, tensor<64x192xf32>) -> tensor<128x64x64xf32>
    %736 = stablehlo.convert %735 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %737 = stablehlo.convert %732 : (tensor<64x192xf16>) -> tensor<64x192xf32>
    %738 = stablehlo.reshape %737 : (tensor<64x192xf32>) -> tensor<12288xf32>
    %739 = stablehlo.pad %738, %cst_38, low = [39936], high = [53888], interior = [0] : (tensor<12288xf32>, tensor<f32>) -> tensor<106112xf32>
    %740 = stablehlo.add %677, %739 : tensor<106112xf32>
    %741 = stablehlo.convert %736 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %742 = stablehlo.multiply %156, %741 : tensor<128x64x64xf32>
    %cst_59 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %743 = stablehlo.reduce(%742 init: %cst_59) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %744 = stablehlo.reshape %743 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %745 = stablehlo.broadcast_in_dim %166, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %746 = stablehlo.multiply %741, %745 : tensor<128x64x64xf32>
    %747 = stablehlo.multiply %744, %169 : tensor<128x64x1xf32>
    %748 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %749 = stablehlo.divide %747, %748 : tensor<128x64x1xf32>
    %cst_60 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %750 = stablehlo.reduce(%749 init: %cst_60) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %751 = stablehlo.broadcast_in_dim %750, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %752 = stablehlo.multiply %751, %159 : tensor<128x64x64xf32>
    %753 = stablehlo.add %746, %752 : tensor<128x64x64xf32>
    %754 = stablehlo.negate %753 : tensor<128x64x64xf32>
    %cst_61 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %755 = stablehlo.reduce(%754 init: %cst_61) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %756 = stablehlo.reshape %755 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %757 = stablehlo.add %664, %753 : tensor<128x64x64xf32>
    %758 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %759 = stablehlo.divide %756, %758 : tensor<128x64x1xf32>
    %cst_62 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %760 = stablehlo.reduce(%759 init: %cst_62) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %761 = stablehlo.broadcast_in_dim %760, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %762 = stablehlo.add %757, %761 : tensor<128x64x64xf32>
    %763 = stablehlo.convert %762 : tensor<128x64x64xf32>
    %764 = stablehlo.convert %147 : (tensor<128x64x128xf16>) -> tensor<128x64x128xf32>
    %765 = stablehlo.dot_general %763, %764, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64x128xf32>) -> tensor<64x128xf32>
    %766 = stablehlo.transpose %765, dims = [1, 0] : (tensor<64x128xf32>) -> tensor<128x64xf32>
    %767 = stablehlo.convert %766 : (tensor<128x64xf32>) -> tensor<128x64xf16>
    %768 = stablehlo.convert %762 : tensor<128x64x64xf32>
    %769 = stablehlo.convert %148 : (tensor<128x64xf16>) -> tensor<128x64xf32>
    %770 = stablehlo.dot_general %768, %769, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64xf32>) -> tensor<128x64x128xf32>
    %771 = stablehlo.convert %770 : (tensor<128x64x128xf32>) -> tensor<128x64x128xf16>
    %772 = stablehlo.convert %767 : (tensor<128x64xf16>) -> tensor<128x64xf32>
    %773 = stablehlo.reshape %772 : (tensor<128x64xf32>) -> tensor<8192xf32>
    %774 = stablehlo.pad %773, %cst_38, low = [31744], high = [66176], interior = [0] : (tensor<8192xf32>, tensor<f32>) -> tensor<106112xf32>
    %775 = stablehlo.add %740, %774 : tensor<106112xf32>
    %776 = stablehlo.convert %771 : (tensor<128x64x128xf16>) -> tensor<128x64x128xf32>
    %777 = stablehlo.multiply %128, %776 : tensor<128x64x128xf32>
    %778 = stablehlo.multiply %776, %145 : tensor<128x64x128xf32>
    %779 = stablehlo.broadcast_in_dim %cst_17, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %780 = stablehlo.multiply %779, %777 : tensor<128x64x128xf32>
    %781 = stablehlo.multiply %780, %141 : tensor<128x64x128xf32>
    %782 = stablehlo.multiply %781, %139 : tensor<128x64x128xf32>
    %783 = stablehlo.add %781, %782 : tensor<128x64x128xf32>
    %784 = stablehlo.broadcast_in_dim %cst_16, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %785 = stablehlo.multiply %784, %783 : tensor<128x64x128xf32>
    %786 = stablehlo.add %778, %785 : tensor<128x64x128xf32>
    %787 = stablehlo.broadcast_in_dim %cst_15, dims = [] : (tensor<f32>) -> tensor<128x64x128xf32>
    %788 = stablehlo.multiply %787, %785 : tensor<128x64x128xf32>
    %789 = stablehlo.multiply %788, %133 : tensor<128x64x128xf32>
    %790 = stablehlo.add %786, %789 : tensor<128x64x128xf32>
    %791 = stablehlo.convert %790 : tensor<128x64x128xf32>
    %792 = stablehlo.convert %126 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %793 = stablehlo.dot_general %791, %792, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<128x64x64xf32>) -> tensor<128x64xf32>
    %794 = stablehlo.transpose %793, dims = [1, 0] : (tensor<128x64xf32>) -> tensor<64x128xf32>
    %795 = stablehlo.convert %794 : (tensor<64x128xf32>) -> tensor<64x128xf16>
    %796 = stablehlo.convert %790 : tensor<128x64x128xf32>
    %797 = stablehlo.convert %127 : (tensor<64x128xf16>) -> tensor<64x128xf32>
    %798 = stablehlo.dot_general %796, %797, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x128xf32>, tensor<64x128xf32>) -> tensor<128x64x64xf32>
    %799 = stablehlo.convert %798 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %800 = stablehlo.convert %795 : (tensor<64x128xf16>) -> tensor<64x128xf32>
    %801 = stablehlo.reshape %800 : (tensor<64x128xf32>) -> tensor<8192xf32>
    %802 = stablehlo.pad %801, %cst_38, low = [23552], high = [74368], interior = [0] : (tensor<8192xf32>, tensor<f32>) -> tensor<106112xf32>
    %803 = stablehlo.add %775, %802 : tensor<106112xf32>
    %804 = stablehlo.convert %799 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %805 = stablehlo.multiply %110, %804 : tensor<128x64x64xf32>
    %cst_63 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %806 = stablehlo.reduce(%805 init: %cst_63) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %807 = stablehlo.reshape %806 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %808 = stablehlo.broadcast_in_dim %120, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %809 = stablehlo.multiply %804, %808 : tensor<128x64x64xf32>
    %810 = stablehlo.multiply %807, %123 : tensor<128x64x1xf32>
    %811 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %812 = stablehlo.divide %810, %811 : tensor<128x64x1xf32>
    %cst_64 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %813 = stablehlo.reduce(%812 init: %cst_64) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %814 = stablehlo.broadcast_in_dim %813, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %815 = stablehlo.multiply %814, %113 : tensor<128x64x64xf32>
    %816 = stablehlo.add %809, %815 : tensor<128x64x64xf32>
    %817 = stablehlo.negate %816 : tensor<128x64x64xf32>
    %cst_65 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %818 = stablehlo.reduce(%817 init: %cst_65) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %819 = stablehlo.reshape %818 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %820 = stablehlo.add %762, %816 : tensor<128x64x64xf32>
    %821 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %822 = stablehlo.divide %819, %821 : tensor<128x64x1xf32>
    %cst_66 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %823 = stablehlo.reduce(%822 init: %cst_66) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %824 = stablehlo.broadcast_in_dim %823, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %825 = stablehlo.add %820, %824 : tensor<128x64x64xf32>
    %826 = stablehlo.convert %825 : tensor<128x64x64xf32>
    %827 = stablehlo.convert %101 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %828 = stablehlo.dot_general %826, %827, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64x64xf32>) -> tensor<64x64xf32>
    %829 = stablehlo.transpose %828, dims = [1, 0] : (tensor<64x64xf32>) -> tensor<64x64xf32>
    %830 = stablehlo.convert %829 : (tensor<64x64xf32>) -> tensor<64x64xf16>
    %831 = stablehlo.convert %825 : tensor<128x64x64xf32>
    %832 = stablehlo.convert %102 : (tensor<64x64xf16>) -> tensor<64x64xf32>
    %833 = stablehlo.dot_general %831, %832, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<64x64xf32>) -> tensor<128x64x64xf32>
    %834 = stablehlo.convert %833 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %835 = stablehlo.convert %830 : (tensor<64x64xf16>) -> tensor<64x64xf32>
    %836 = stablehlo.reshape %835 : (tensor<64x64xf32>) -> tensor<4096xf32>
    %837 = stablehlo.pad %836, %cst_38, low = [19456], high = [82560], interior = [0] : (tensor<4096xf32>, tensor<f32>) -> tensor<106112xf32>
    %838 = stablehlo.add %803, %837 : tensor<106112xf32>
    %839 = stablehlo.convert %834 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %840 = stablehlo.reshape %839 : (tensor<128x64x64xf32>) -> tensor<128x64x4x16xf32>
    %841 = stablehlo.transpose %840, dims = [0, 2, 1, 3] : (tensor<128x64x4x16xf32>) -> tensor<128x4x64x16xf32>
    %842 = stablehlo.convert %841 : tensor<128x4x64x16xf32>
    %843 = stablehlo.convert %96 : (tensor<128x4x64x64xf16>) -> tensor<128x4x64x64xf32>
    %844 = stablehlo.dot_general %842, %843, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x64x64xf32>) -> tensor<128x4x16x64xf32>
    %845 = stablehlo.transpose %844, dims = [0, 1, 3, 2] : (tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %846 = stablehlo.convert %845 : (tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf16>
    %847 = stablehlo.convert %841 : tensor<128x4x64x16xf32>
    %848 = stablehlo.convert %97 : (tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %849 = stablehlo.dot_general %847, %848, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x16xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x64xf32>
    %850 = stablehlo.convert %849 : (tensor<128x4x64x64xf32>) -> tensor<128x4x64x64xf16>
    %851 = stablehlo.convert %846 : (tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %852 = stablehlo.broadcast_in_dim %851, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %853 = stablehlo.pad %852, %cst_38, low = [2, 0, 0, 0, 0], high = [0, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %854 = stablehlo.convert %850 : (tensor<128x4x64x64xf16>) -> tensor<128x4x64x64xf32>
    %855 = stablehlo.broadcast_in_dim %95, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %856 = stablehlo.multiply %854, %855 : tensor<128x4x64x64xf32>
    %857 = stablehlo.multiply %856, %88 : tensor<128x4x64x64xf32>
    %cst_67 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %858 = stablehlo.reduce(%857 init: %cst_67) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x64xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %859 = stablehlo.reshape %858 : (tensor<128x4x64xf32>) -> tensor<128x4x64x1xf32>
    %860 = stablehlo.negate %859 : tensor<128x4x64x1xf32>
    %861 = stablehlo.broadcast_in_dim %90, dims = [0, 1, 2, 3] : (tensor<128x4x64x1xf32>) -> tensor<128x4x64x64xf32>
    %862 = stablehlo.divide %854, %861 : tensor<128x4x64x64xf32>
    %cst_68 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %863 = stablehlo.reduce(%860 init: %cst_68) applies stablehlo.add across dimensions = [3] : (tensor<128x4x64x1xf32>, tensor<f32>) -> tensor<128x4x64xf32>
    %864 = stablehlo.broadcast_in_dim %863, dims = [0, 1, 2] : (tensor<128x4x64xf32>) -> tensor<128x4x64x64xf32>
    %865 = stablehlo.add %862, %864 : tensor<128x4x64x64xf32>
    %866 = stablehlo.multiply %865, %88 : tensor<128x4x64x64xf32>
    %867 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<128x4x64x64xf32>
    %868 = stablehlo.divide %866, %867 : tensor<128x4x64x64xf32>
    %869 = stablehlo.convert %868 : tensor<128x4x64x64xf32>
    %870 = stablehlo.convert %77 : (tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %871 = stablehlo.dot_general %869, %870, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf32>
    %872 = stablehlo.transpose %871, dims = [0, 1, 3, 2] : (tensor<128x4x64x16xf32>) -> tensor<128x4x16x64xf32>
    %873 = stablehlo.convert %872 : (tensor<128x4x16x64xf32>) -> tensor<128x4x16x64xf16>
    %874 = stablehlo.convert %868 : tensor<128x4x64x64xf32>
    %875 = stablehlo.convert %78 : (tensor<128x4x16x64xf16>) -> tensor<128x4x16x64xf32>
    %876 = stablehlo.dot_general %874, %875, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<128x4x64x64xf32>, tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %877 = stablehlo.convert %876 : (tensor<128x4x64x16xf32>) -> tensor<128x4x64x16xf16>
    %878 = stablehlo.convert %873 : (tensor<128x4x16x64xf16>) -> tensor<128x4x16x64xf32>
    %879 = stablehlo.transpose %878, dims = [0, 1, 3, 2] : (tensor<128x4x16x64xf32>) -> tensor<128x4x64x16xf32>
    %880 = stablehlo.broadcast_in_dim %879, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %881 = stablehlo.pad %880, %cst_38, low = [1, 0, 0, 0, 0], high = [1, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %882 = stablehlo.add %853, %881 : tensor<3x128x4x64x16xf32>
    %883 = stablehlo.convert %877 : (tensor<128x4x64x16xf16>) -> tensor<128x4x64x16xf32>
    %884 = stablehlo.broadcast_in_dim %883, dims = [1, 2, 3, 4] : (tensor<128x4x64x16xf32>) -> tensor<1x128x4x64x16xf32>
    %885 = stablehlo.pad %884, %cst_38, low = [0, 0, 0, 0, 0], high = [2, 0, 0, 0, 0], interior = [0, 0, 0, 0, 0] : (tensor<1x128x4x64x16xf32>, tensor<f32>) -> tensor<3x128x4x64x16xf32>
    %886 = stablehlo.add %882, %885 : tensor<3x128x4x64x16xf32>
    %887 = stablehlo.transpose %886, dims = [1, 3, 0, 2, 4] : (tensor<3x128x4x64x16xf32>) -> tensor<128x64x3x4x16xf32>
    %888 = stablehlo.reshape %887 : (tensor<128x64x3x4x16xf32>) -> tensor<128x64x192xf32>
    %889 = stablehlo.convert %888 : tensor<128x64x192xf32>
    %890 = stablehlo.convert %65 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %891 = stablehlo.dot_general %889, %890, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x192xf32>, tensor<128x64x64xf32>) -> tensor<192x64xf32>
    %892 = stablehlo.transpose %891, dims = [1, 0] : (tensor<192x64xf32>) -> tensor<64x192xf32>
    %893 = stablehlo.convert %892 : (tensor<64x192xf32>) -> tensor<64x192xf16>
    %894 = stablehlo.convert %888 : tensor<128x64x192xf32>
    %895 = stablehlo.convert %66 : (tensor<64x192xf16>) -> tensor<64x192xf32>
    %896 = stablehlo.dot_general %894, %895, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x192xf32>, tensor<64x192xf32>) -> tensor<128x64x64xf32>
    %897 = stablehlo.convert %896 : (tensor<128x64x64xf32>) -> tensor<128x64x64xf16>
    %898 = stablehlo.convert %893 : (tensor<64x192xf16>) -> tensor<64x192xf32>
    %899 = stablehlo.reshape %898 : (tensor<64x192xf32>) -> tensor<12288xf32>
    %900 = stablehlo.pad %899, %cst_38, low = [7168], high = [86656], interior = [0] : (tensor<12288xf32>, tensor<f32>) -> tensor<106112xf32>
    %901 = stablehlo.add %838, %900 : tensor<106112xf32>
    %902 = stablehlo.convert %897 : (tensor<128x64x64xf16>) -> tensor<128x64x64xf32>
    %903 = stablehlo.multiply %49, %902 : tensor<128x64x64xf32>
    %cst_69 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %904 = stablehlo.reduce(%903 init: %cst_69) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %905 = stablehlo.reshape %904 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %906 = stablehlo.broadcast_in_dim %59, dims = [0, 1, 2] : (tensor<128x64x1xf32>) -> tensor<128x64x64xf32>
    %907 = stablehlo.multiply %902, %906 : tensor<128x64x64xf32>
    %908 = stablehlo.multiply %905, %62 : tensor<128x64x1xf32>
    %909 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %910 = stablehlo.divide %908, %909 : tensor<128x64x1xf32>
    %cst_70 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %911 = stablehlo.reduce(%910 init: %cst_70) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %912 = stablehlo.broadcast_in_dim %911, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %913 = stablehlo.multiply %912, %52 : tensor<128x64x64xf32>
    %914 = stablehlo.add %907, %913 : tensor<128x64x64xf32>
    %915 = stablehlo.negate %914 : tensor<128x64x64xf32>
    %cst_71 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %916 = stablehlo.reduce(%915 init: %cst_71) applies stablehlo.add across dimensions = [2] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<128x64xf32>
    %917 = stablehlo.reshape %916 : (tensor<128x64xf32>) -> tensor<128x64x1xf32>
    %918 = stablehlo.add %825, %914 : tensor<128x64x64xf32>
    %919 = stablehlo.broadcast_in_dim %cst_2, dims = [] : (tensor<f32>) -> tensor<128x64x1xf32>
    %920 = stablehlo.divide %917, %919 : tensor<128x64x1xf32>
    %cst_72 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %921 = stablehlo.reduce(%920 init: %cst_72) applies stablehlo.add across dimensions = [2] : (tensor<128x64x1xf32>, tensor<f32>) -> tensor<128x64xf32>
    %922 = stablehlo.broadcast_in_dim %921, dims = [0, 1] : (tensor<128x64xf32>) -> tensor<128x64x64xf32>
    %923 = stablehlo.add %918, %922 : tensor<128x64x64xf32>
    %cst_73 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %924 = stablehlo.reduce(%923 init: %cst_73) applies stablehlo.add across dimensions = [0] : (tensor<128x64x64xf32>, tensor<f32>) -> tensor<64x64xf32>
    %925 = stablehlo.reshape %924 : (tensor<64x64xf32>) -> tensor<1x64x64xf32>
    %cst_74 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %926 = stablehlo.reduce(%925 init: %cst_74) applies stablehlo.add across dimensions = [0] : (tensor<1x64x64xf32>, tensor<f32>) -> tensor<64x64xf32>
    %927 = stablehlo.reshape %926 : (tensor<64x64xf32>) -> tensor<4096xf32>
    %928 = stablehlo.pad %927, %cst_38, low = [3072], high = [98944], interior = [0] : (tensor<4096xf32>, tensor<f32>) -> tensor<106112xf32>
    %929 = stablehlo.add %901, %928 : tensor<106112xf32>
    %930 = stablehlo.convert %923 : tensor<128x64x64xf32>
    %931 = stablehlo.convert %38 : (tensor<128x64x48xf16>) -> tensor<128x64x48xf32>
    %932 = stablehlo.dot_general %930, %931, contracting_dims = [0, 1] x [0, 1], precision = [DEFAULT, DEFAULT] : (tensor<128x64x64xf32>, tensor<128x64x48xf32>) -> tensor<64x48xf32>
    %933 = stablehlo.transpose %932, dims = [1, 0] : (tensor<64x48xf32>) -> tensor<48x64xf32>
    %934 = stablehlo.convert %933 : (tensor<48x64xf32>) -> tensor<48x64xf16>
    %935 = stablehlo.convert %934 : (tensor<48x64xf16>) -> tensor<48x64xf32>
    %936 = stablehlo.reshape %935 : (tensor<48x64xf32>) -> tensor<3072xf32>
    %937 = stablehlo.pad %936, %cst_38, low = [0], high = [103040], interior = [0] : (tensor<3072xf32>, tensor<f32>) -> tensor<106112xf32>
    %938 = stablehlo.add %929, %937 : tensor<106112xf32>
    %cst_75 = stablehlo.constant dense<0.899999976> : tensor<f32>
    %939 = stablehlo.broadcast_in_dim %cst_75, dims = [] : (tensor<f32>) -> tensor<106112xf32>
    %940 = stablehlo.multiply %939, %arg1 : tensor<106112xf32>
    %941 = stablehlo.add %940, %938 : tensor<106112xf32>
    %cst_76 = stablehlo.constant dense<0.00999999977> : tensor<f32>
    %942 = stablehlo.broadcast_in_dim %cst_76, dims = [] : (tensor<f32>) -> tensor<106112xf32>
    %943 = stablehlo.multiply %942, %941 : tensor<106112xf32>
    %944 = stablehlo.subtract %arg0, %943 : tensor<106112xf32>
    return %944, %941, %398 : tensor<106112xf32>, tensor<106112xf32>, tensor<f32>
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
