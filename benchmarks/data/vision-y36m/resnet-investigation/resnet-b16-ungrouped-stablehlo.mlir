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
    %25 = stablehlo.convolution(%24, %1) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x32x32x3xf32>, tensor<3x3x3x16xf32>) -> tensor<16x32x32x16xf32>
    %26 = call @relu(%25) : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %27 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %28 = stablehlo.compare  GT, %25, %27,  FLOAT : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xi1>
    %29 = stablehlo.convolution(%26, %3) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x32x32x16xf32>, tensor<3x3x16x16xf32>) -> tensor<16x32x32x16xf32>
    %30 = call @relu(%29) : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %31 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %32 = stablehlo.compare  GT, %29, %31,  FLOAT : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xi1>
    %33 = stablehlo.convolution(%30, %5) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x32x32x16xf32>, tensor<3x3x16x16xf32>) -> tensor<16x32x32x16xf32>
    %34 = stablehlo.add %26, %33 : tensor<16x32x32x16xf32>
    %35 = call @relu(%34) : (tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xf32>
    %36 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %37 = stablehlo.compare  GT, %34, %36,  FLOAT : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<16x32x32x16xi1>
    %38 = stablehlo.slice %35 [0:16, 0:32:2, 0:32:2, 0:16] : (tensor<16x32x32x16xf32>) -> tensor<16x16x16x16xf32>
    %39 = stablehlo.slice %11 [0:1, 0:1, 0:16, 0:32] : (tensor<1x1x16x32xf32>) -> tensor<1x1x16x32xf32>
    %40 = stablehlo.reshape %39 : (tensor<1x1x16x32xf32>) -> tensor<16x32xf32>
    %41 = stablehlo.dot_general %38, %40, contracting_dims = [3] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x16x16x16xf32>, tensor<16x32xf32>) -> tensor<16x16x16x32xf32>
    %42 = stablehlo.convolution(%35, %7) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [2, 2], pad = [[0, 1], [0, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x32x32x16xf32>, tensor<3x3x16x32xf32>) -> tensor<16x16x16x32xf32>
    %43 = call @relu_0(%42) : (tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
    %44 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x16x16x32xf32>
    %45 = stablehlo.compare  GT, %42, %44,  FLOAT : (tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xi1>
    %46 = stablehlo.convolution(%43, %9) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x16x16x32xf32>, tensor<3x3x32x32xf32>) -> tensor<16x16x16x32xf32>
    %47 = stablehlo.add %41, %46 : tensor<16x16x16x32xf32>
    %48 = call @relu_0(%47) : (tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xf32>
    %49 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x16x16x32xf32>
    %50 = stablehlo.compare  GT, %47, %49,  FLOAT : (tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>) -> tensor<16x16x16x32xi1>
    %51 = stablehlo.slice %48 [0:16, 0:16:2, 0:16:2, 0:32] : (tensor<16x16x16x32xf32>) -> tensor<16x8x8x32xf32>
    %52 = stablehlo.slice %17 [0:1, 0:1, 0:32, 0:64] : (tensor<1x1x32x64xf32>) -> tensor<1x1x32x64xf32>
    %53 = stablehlo.reshape %52 : (tensor<1x1x32x64xf32>) -> tensor<32x64xf32>
    %54 = stablehlo.dot_general %51, %53, contracting_dims = [3] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x8x8x32xf32>, tensor<32x64xf32>) -> tensor<16x8x8x64xf32>
    %55 = stablehlo.convolution(%48, %13) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [2, 2], pad = [[0, 1], [0, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x16x16x32xf32>, tensor<3x3x32x64xf32>) -> tensor<16x8x8x64xf32>
    %56 = call @relu_1(%55) : (tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xf32>
    %57 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x8x8x64xf32>
    %58 = stablehlo.compare  GT, %55, %57,  FLOAT : (tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xi1>
    %59 = stablehlo.convolution(%56, %15) dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x8x8x64xf32>, tensor<3x3x64x64xf32>) -> tensor<16x8x8x64xf32>
    %60 = stablehlo.add %54, %59 : tensor<16x8x8x64xf32>
    %61 = call @relu_1(%60) : (tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xf32>
    %62 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x8x8x64xf32>
    %63 = stablehlo.compare  GT, %60, %62,  FLOAT : (tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>) -> tensor<16x8x8x64xi1>
    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %64 = stablehlo.reduce(%61 init: %cst_2) applies stablehlo.add across dimensions = [1, 2] : (tensor<16x8x8x64xf32>, tensor<f32>) -> tensor<16x64xf32>
    %cst_3 = stablehlo.constant dense<6.400000e+01> : tensor<f32>
    %65 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<16x64xf32>
    %66 = stablehlo.divide %64, %65 : tensor<16x64xf32>
    %67 = stablehlo.dot_general %66, %19, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x64xf32>, tensor<64x10xf32>) -> tensor<16x10xf32>
    %68:3 = call @log_softmax(%67) : (tensor<16x10xf32>) -> (tensor<16x10xf32>, tensor<16x10xf32>, tensor<16x1xf32>)
    %69 = call @_one_hot(%arg3) : (tensor<16xi32>) -> tensor<16x10xf32>
    %70 = stablehlo.multiply %68#0, %69 : tensor<16x10xf32>
    %cst_4 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %71 = stablehlo.reduce(%70 init: %cst_4) applies stablehlo.add across dimensions = [1] : (tensor<16x10xf32>, tensor<f32>) -> tensor<16xf32>
    %72 = stablehlo.negate %71 : tensor<16xf32>
    %cst_5 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %73 = stablehlo.reduce(%72 init: %cst_5) applies stablehlo.add across dimensions = [0] : (tensor<16xf32>, tensor<f32>) -> tensor<f32>
    %cst_6 = stablehlo.constant dense<1.600000e+01> : tensor<f32>
    %74 = stablehlo.divide %73, %cst_6 : tensor<f32>
    %75 = stablehlo.divide %cst_0, %cst_6 : tensor<f32>
    %76 = stablehlo.broadcast_in_dim %75, dims = [] : (tensor<f32>) -> tensor<16xf32>
    %77 = stablehlo.negate %76 : tensor<16xf32>
    %78 = stablehlo.broadcast_in_dim %77, dims = [0] : (tensor<16xf32>) -> tensor<16x10xf32>
    %79 = stablehlo.multiply %78, %69 : tensor<16x10xf32>
    %80 = call @log_softmax_2(%68#1, %68#2, %79) : (tensor<16x10xf32>, tensor<16x1xf32>, tensor<16x10xf32>) -> tensor<16x10xf32>
    %81 = stablehlo.dot_general %80, %66, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x10xf32>, tensor<16x64xf32>) -> tensor<10x64xf32>
    %82 = stablehlo.transpose %81, dims = [1, 0] : (tensor<10x64xf32>) -> tensor<64x10xf32>
    %83 = stablehlo.dot_general %80, %19, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16x10xf32>, tensor<64x10xf32>) -> tensor<16x64xf32>
    %84 = stablehlo.reshape %82 : (tensor<64x10xf32>) -> tensor<640xf32>
    %85 = stablehlo.pad %84, %cst_1, low = [76720], high = [0], interior = [0] : (tensor<640xf32>, tensor<f32>) -> tensor<77360xf32>
    %86 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<16x64xf32>
    %87 = stablehlo.divide %83, %86 : tensor<16x64xf32>
    %88 = stablehlo.broadcast_in_dim %87, dims = [0, 3] : (tensor<16x64xf32>) -> tensor<16x8x8x64xf32>
    %89 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x8x8x64xf32>
    %90 = stablehlo.select %63, %88, %89 : tensor<16x8x8x64xi1>, tensor<16x8x8x64xf32>
    %91 = stablehlo.convolution(%56, %90) dim_numbers = [f, 0, 1, b]x[i, 0, 1, o]->[0, 1, b, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x8x8x64xf32>, tensor<16x8x8x64xf32>) -> tensor<3x3x64x64xf32>
    %92 = stablehlo.reshape %91 : (tensor<3x3x64x64xf32>) -> tensor<36864xf32>
    %93 = stablehlo.pad %92, %cst_1, low = [37808], high = [2688], interior = [0] : (tensor<36864xf32>, tensor<f32>) -> tensor<77360xf32>
    %94 = stablehlo.add %85, %93 : tensor<77360xf32>
    %95 = stablehlo.reverse %15, dims = [0, 1] : tensor<3x3x64x64xf32>
    %96 = stablehlo.convolution(%90, %95) dim_numbers = [b, 0, 1, f]x[0, 1, o, i]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x8x8x64xf32>, tensor<3x3x64x64xf32>) -> tensor<16x8x8x64xf32>
    %97 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x8x8x64xf32>
    %98 = stablehlo.select %58, %96, %97 : tensor<16x8x8x64xi1>, tensor<16x8x8x64xf32>
    %99 = stablehlo.convolution(%48, %98) dim_numbers = [f, 0, 1, b]x[i, 0, 1, o]->[0, 1, b, f], window = {stride = [1, 1], pad = [[0, 1], [0, 1]], lhs_dilate = [1, 1], rhs_dilate = [2, 2], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x16x16x32xf32>, tensor<16x8x8x64xf32>) -> tensor<3x3x32x64xf32>
    %100 = stablehlo.reshape %99 : (tensor<3x3x32x64xf32>) -> tensor<18432xf32>
    %101 = stablehlo.pad %100, %cst_1, low = [19376], high = [39552], interior = [0] : (tensor<18432xf32>, tensor<f32>) -> tensor<77360xf32>
    %102 = stablehlo.add %94, %101 : tensor<77360xf32>
    %103 = stablehlo.reverse %13, dims = [0, 1] : tensor<3x3x32x64xf32>
    %104 = stablehlo.convolution(%98, %103) dim_numbers = [b, 0, 1, f]x[0, 1, o, i]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[2, 1], [2, 1]], lhs_dilate = [2, 2], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x8x8x64xf32>, tensor<3x3x32x64xf32>) -> tensor<16x16x16x32xf32>
    %105 = stablehlo.dot_general %90, %51, contracting_dims = [0, 1, 2] x [0, 1, 2], precision = [DEFAULT, DEFAULT] : (tensor<16x8x8x64xf32>, tensor<16x8x8x32xf32>) -> tensor<64x32xf32>
    %106 = stablehlo.transpose %105, dims = [1, 0] : (tensor<64x32xf32>) -> tensor<32x64xf32>
    %107 = stablehlo.dot_general %90, %53, contracting_dims = [3] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16x8x8x64xf32>, tensor<32x64xf32>) -> tensor<16x8x8x32xf32>
    %108 = stablehlo.broadcast_in_dim %106, dims = [2, 3] : (tensor<32x64xf32>) -> tensor<1x1x32x64xf32>
    %109 = stablehlo.pad %108, %cst_1, low = [0, 0, 0, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<1x1x32x64xf32>, tensor<f32>) -> tensor<1x1x32x64xf32>
    %110 = stablehlo.reshape %109 : (tensor<1x1x32x64xf32>) -> tensor<2048xf32>
    %111 = stablehlo.pad %110, %cst_1, low = [74672], high = [640], interior = [0] : (tensor<2048xf32>, tensor<f32>) -> tensor<77360xf32>
    %112 = stablehlo.add %102, %111 : tensor<77360xf32>
    %113 = stablehlo.pad %107, %cst_1, low = [0, 0, 0, 0], high = [0, 1, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x8x8x32xf32>, tensor<f32>) -> tensor<16x16x16x32xf32>
    %114 = stablehlo.add %104, %113 : tensor<16x16x16x32xf32>
    %115 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x16x16x32xf32>
    %116 = stablehlo.select %50, %114, %115 : tensor<16x16x16x32xi1>, tensor<16x16x16x32xf32>
    %117 = stablehlo.convolution(%43, %116) dim_numbers = [f, 0, 1, b]x[i, 0, 1, o]->[0, 1, b, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x16x16x32xf32>, tensor<16x16x16x32xf32>) -> tensor<3x3x32x32xf32>
    %118 = stablehlo.reshape %117 : (tensor<3x3x32x32xf32>) -> tensor<9216xf32>
    %119 = stablehlo.pad %118, %cst_1, low = [9648], high = [58496], interior = [0] : (tensor<9216xf32>, tensor<f32>) -> tensor<77360xf32>
    %120 = stablehlo.add %112, %119 : tensor<77360xf32>
    %121 = stablehlo.reverse %9, dims = [0, 1] : tensor<3x3x32x32xf32>
    %122 = stablehlo.convolution(%116, %121) dim_numbers = [b, 0, 1, f]x[0, 1, o, i]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x16x16x32xf32>, tensor<3x3x32x32xf32>) -> tensor<16x16x16x32xf32>
    %123 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x16x16x32xf32>
    %124 = stablehlo.select %45, %122, %123 : tensor<16x16x16x32xi1>, tensor<16x16x16x32xf32>
    %125 = stablehlo.convolution(%35, %124) dim_numbers = [f, 0, 1, b]x[i, 0, 1, o]->[0, 1, b, f], window = {stride = [1, 1], pad = [[0, 1], [0, 1]], lhs_dilate = [1, 1], rhs_dilate = [2, 2], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x32x32x16xf32>, tensor<16x16x16x32xf32>) -> tensor<3x3x16x32xf32>
    %126 = stablehlo.reshape %125 : (tensor<3x3x16x32xf32>) -> tensor<4608xf32>
    %127 = stablehlo.pad %126, %cst_1, low = [5040], high = [67712], interior = [0] : (tensor<4608xf32>, tensor<f32>) -> tensor<77360xf32>
    %128 = stablehlo.add %120, %127 : tensor<77360xf32>
    %129 = stablehlo.reverse %7, dims = [0, 1] : tensor<3x3x16x32xf32>
    %130 = stablehlo.convolution(%124, %129) dim_numbers = [b, 0, 1, f]x[0, 1, o, i]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[2, 1], [2, 1]], lhs_dilate = [2, 2], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x16x16x32xf32>, tensor<3x3x16x32xf32>) -> tensor<16x32x32x16xf32>
    %131 = stablehlo.dot_general %116, %38, contracting_dims = [0, 1, 2] x [0, 1, 2], precision = [DEFAULT, DEFAULT] : (tensor<16x16x16x32xf32>, tensor<16x16x16x16xf32>) -> tensor<32x16xf32>
    %132 = stablehlo.transpose %131, dims = [1, 0] : (tensor<32x16xf32>) -> tensor<16x32xf32>
    %133 = stablehlo.dot_general %116, %40, contracting_dims = [3] x [1], precision = [DEFAULT, DEFAULT] : (tensor<16x16x16x32xf32>, tensor<16x32xf32>) -> tensor<16x16x16x16xf32>
    %134 = stablehlo.broadcast_in_dim %132, dims = [2, 3] : (tensor<16x32xf32>) -> tensor<1x1x16x32xf32>
    %135 = stablehlo.pad %134, %cst_1, low = [0, 0, 0, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<1x1x16x32xf32>, tensor<f32>) -> tensor<1x1x16x32xf32>
    %136 = stablehlo.reshape %135 : (tensor<1x1x16x32xf32>) -> tensor<512xf32>
    %137 = stablehlo.pad %136, %cst_1, low = [18864], high = [57984], interior = [0] : (tensor<512xf32>, tensor<f32>) -> tensor<77360xf32>
    %138 = stablehlo.add %128, %137 : tensor<77360xf32>
    %139 = stablehlo.pad %133, %cst_1, low = [0, 0, 0, 0], high = [0, 1, 1, 0], interior = [0, 1, 1, 0] : (tensor<16x16x16x16xf32>, tensor<f32>) -> tensor<16x32x32x16xf32>
    %140 = stablehlo.add %130, %139 : tensor<16x32x32x16xf32>
    %141 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %142 = stablehlo.select %37, %140, %141 : tensor<16x32x32x16xi1>, tensor<16x32x32x16xf32>
    %143 = stablehlo.convolution(%30, %142) dim_numbers = [f, 0, 1, b]x[i, 0, 1, o]->[0, 1, b, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<3x3x16x16xf32>
    %144 = stablehlo.reshape %143 : (tensor<3x3x16x16xf32>) -> tensor<2304xf32>
    %145 = stablehlo.pad %144, %cst_1, low = [2736], high = [72320], interior = [0] : (tensor<2304xf32>, tensor<f32>) -> tensor<77360xf32>
    %146 = stablehlo.add %138, %145 : tensor<77360xf32>
    %147 = stablehlo.reverse %5, dims = [0, 1] : tensor<3x3x16x16xf32>
    %148 = stablehlo.convolution(%142, %147) dim_numbers = [b, 0, 1, f]x[0, 1, o, i]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x32x32x16xf32>, tensor<3x3x16x16xf32>) -> tensor<16x32x32x16xf32>
    %149 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %150 = stablehlo.select %32, %148, %149 : tensor<16x32x32x16xi1>, tensor<16x32x32x16xf32>
    %151 = stablehlo.convolution(%26, %150) dim_numbers = [f, 0, 1, b]x[i, 0, 1, o]->[0, 1, b, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x32x32x16xf32>, tensor<16x32x32x16xf32>) -> tensor<3x3x16x16xf32>
    %152 = stablehlo.reshape %151 : (tensor<3x3x16x16xf32>) -> tensor<2304xf32>
    %153 = stablehlo.pad %152, %cst_1, low = [432], high = [74624], interior = [0] : (tensor<2304xf32>, tensor<f32>) -> tensor<77360xf32>
    %154 = stablehlo.add %146, %153 : tensor<77360xf32>
    %155 = stablehlo.reverse %3, dims = [0, 1] : tensor<3x3x16x16xf32>
    %156 = stablehlo.convolution(%150, %155) dim_numbers = [b, 0, 1, f]x[0, 1, o, i]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x32x32x16xf32>, tensor<3x3x16x16xf32>) -> tensor<16x32x32x16xf32>
    %157 = stablehlo.add %142, %156 : tensor<16x32x32x16xf32>
    %158 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<16x32x32x16xf32>
    %159 = stablehlo.select %28, %157, %158 : tensor<16x32x32x16xi1>, tensor<16x32x32x16xf32>
    %160 = stablehlo.convolution(%24, %159) dim_numbers = [f, 0, 1, b]x[i, 0, 1, o]->[0, 1, b, f], window = {stride = [1, 1], pad = [[1, 1], [1, 1]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<16x32x32x3xf32>, tensor<16x32x32x16xf32>) -> tensor<3x3x3x16xf32>
    %161 = stablehlo.reshape %160 : (tensor<3x3x3x16xf32>) -> tensor<432xf32>
    %162 = stablehlo.pad %161, %cst_1, low = [0], high = [76928], interior = [0] : (tensor<432xf32>, tensor<f32>) -> tensor<77360xf32>
    %163 = stablehlo.add %154, %162 : tensor<77360xf32>
    %cst_7 = stablehlo.constant dense<0.899999976> : tensor<f32>
    %164 = stablehlo.broadcast_in_dim %cst_7, dims = [] : (tensor<f32>) -> tensor<77360xf32>
    %165 = stablehlo.multiply %164, %arg1 : tensor<77360xf32>
    %166 = stablehlo.add %165, %163 : tensor<77360xf32>
    %cst_8 = stablehlo.constant dense<0.00999999977> : tensor<f32>
    %167 = stablehlo.broadcast_in_dim %cst_8, dims = [] : (tensor<f32>) -> tensor<77360xf32>
    %168 = stablehlo.multiply %167, %166 : tensor<77360xf32>
    %169 = stablehlo.subtract %arg0, %168 : tensor<77360xf32>
    return %169, %166, %74 : tensor<77360xf32>, tensor<77360xf32>, tensor<f32>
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
