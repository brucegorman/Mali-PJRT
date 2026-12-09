# Vulkan allocator accounting in the pinned IREE build

The worker reports `device_bytes_peak` from `iree_hal_allocator_query_statistics`. The counter's definition is the maximum of allocated bytes minus recorded freed bytes. On this build, the native allocator's ordinary buffer destruction frees Vulkan memory while bypassing the allocator's statistics-free hook. Its peak therefore includes allocations that have already been released. The issue explains why comparing the counter directly with a model's saved activations, Android RSS or `MemAvailable` gives a misleading result.

The source path below was checked in the local IREE `e4a3b0405` worktree that corresponds to the pinned runtime. File paths are relative to `runtime/src/iree/`.

1. `hal/drivers/vulkan/vulkan_device.cc:761` creates the native allocator. Its `queue_alloca` requests a buffer from this device allocator, and `queue_dealloca` signals a barrier. The ordinary buffer release occurs as the buffer's references expire.
2. `hal/drivers/vulkan/native_allocator.cc:519` records each native allocation. Its `record_free` call is in the allocator deallocation vtable entry at line 557.
3. `hal/buffer.c:239` calls that allocator entry only when `pooling_allocator` is set. The native wrapper allocates a zero-initialized buffer and does not set a pooling allocator. The normal path calls the buffer destructor directly. The zero-initialization contract is in `base/allocator.h:442`. The caching allocator explicitly sets `pooling_allocator` in `hal/utils/caching_allocator.c:738`.
4. `hal/drivers/vulkan/native_buffer.cc:68` invokes the native release callback during destruction. The callback at `native_allocator.cc:250` calls `vkDestroyBuffer` and `vkFreeMemory` without recording free bytes in the allocator statistics.

The 24-update campaign controls the number of allocations better than the throughput campaign. Both still report the same potentially accumulating counter. The fixed-shape step-budget controls and the sizes of compiler-planned transient allocations distinguish repeated allocation accounting from model activation storage. Physical GPU heap high-water marks require a separate measurement.
