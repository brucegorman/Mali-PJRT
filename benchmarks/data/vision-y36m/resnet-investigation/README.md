# ResNet-8 on Mali-G57

> **Superseded ratios.** The 0.719× ratio on this page predate Campaign C. Those runs did not pin CPU threads per model, control background processes, or separate the effect of the GPU counter sampler. Use the [Campaign C final table](../campaign-c/FINAL_TABLE.md) for current ratios. The measurements here remain as recorded.

These FP32 CIFAR-10 experiments on the vivo Y36m follow up the original split-convolution result. All training and compilation ran on the phone.

| Round | Question and method | Result and files |
|---|---|---|
| 1 | How much did the split workaround cost? Import ordinary convolution explicitly through a diagnostic shim and timestamp all 78 batch-16 dispatches. | Throughput rose from 4.59 to 44.47 images/s over 24 updates. Forward convolution was slow, and training added structural-zero work in dX and long reductions in dW. [Report](REPORT.md) · [Dispatch table](dispatch16.md) |
| 2 | Does expressing 3×3 convolution as matmul improve code generation? Use explicit slices and concatenation to form im2col, then test batches 2, 8 and 16 with the original numerical tolerances. | Batch 16 reached 62.30 images/s. The generated forward kernels were faster, but stem dW alone took 145.64 ms. [Report](IM2COL.md) · [Dispatch table](dispatch16-im2col.md) |
| 3 | Did the stem patch width of 27 prevent vectorization? Compare the isolated dW shapes and compiler configurations after padding the patch width to 36. | The isolated dispatch went from 123.80 to 4.44 ms as codegen switched from `SPIRVBaseDistribute` to `SPIRVBaseVectorize`. [Stem samples](pad4/stem-dispatch-results.json) · [Codegen](pad4/codegen.json) |
| 4 | Does pad4 hold up in the full training graph? Repeat each timing three times with at least 10 seconds per sample, run 24-update numerical checks, and timestamp the batch-16 graph. | Batch 16 reached 137.22 images/s, or 0.719× the same-round native CPU baseline. All 24-update comparisons met the original tolerances. [Report and file inventory](pad4/PAD4.md) · [Formal trials](pad4/pad4-results.json) · [Dispatch table](pad4/dispatch16-im2col-pad4.md) |

At batch 8 the unchanged native CPU convolution fell from 180.89 images/s in round 2 to 170.69 in round 4, a 5.6% cross-round drift. The Mali change from 103.11 to 96.33 images/s cannot be attributed to padding from these measurements. [Round 2 trials](im2col-round2-results.json) · [Round 4 trials](pad4/pad4-results.json)

## Open questions

- dX accounts for 42.7% of the pad4 GPU time, including the col2im folding work. The effect of reading the transposed weights (`Wᵀ`) in ResNet dX remains unverified. [Pad4 dispatch table](pad4/dispatch16-im2col-pad4.md)
- dW still has long reductions, including length 16,384 at batch 16. Split-K remains to be evaluated as a way to parallelize those reductions. [Pad4 dispatch table](pad4/dispatch16-im2col-pad4.md)
- The per-dispatch profiles left 13.9 ms outside the summed intervals for the ungrouped graph and 34.1 ms with pad4, computed as median synchronized wall time minus median summed GPU intervals. Those gaps combine host work, GPU work outside the measured intervals and instrumentation. The whole-pair calibration and measured microbenchmark slopes are reported separately. [Round 1 timestamps](dispatch16.md) · [Pad4 timestamps](pad4/dispatch16-im2col-pad4.md) · [Timestamp calibration](../vit-sweep/followup/README.md#timestamp-calibration)

[Reproduction commands](REPRODUCE.md)
