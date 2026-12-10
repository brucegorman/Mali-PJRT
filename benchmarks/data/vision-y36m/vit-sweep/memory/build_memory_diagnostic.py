"""Build a separate diagnostic worker with native-buffer free accounting and VkMemoryRequirements ledger."""

import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[5]
NATIVE_ALLOCATOR = ROOT / "build/iree-3.11-src/runtime/src/iree/hal/drivers/vulkan/native_allocator.cc"


def once(text, target, replacement):
    count = text.count(target)
    if count != 1:
        raise ValueError((count, target))
    return text.replace(target, replacement, 1)


def patch_native_allocator(text):
    text = once(
        text,
        "#include <cstddef>",
        "#include <cstddef>\n#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n"
        "#include <mutex>\n#include <unordered_map>",
    )
    text = once(
        text,
        "using namespace iree::hal::vulkan;",
        """using namespace iree::hal::vulkan;

namespace {
struct MaliVkLedger {
  std::mutex mu;
  uint64_t live_bytes = 0;
  uint64_t peak_bytes = 0;
  uint64_t alloc_count = 0;
  uint64_t free_count = 0;
  uint64_t alloc_bytes_total = 0;
  uint64_t free_bytes_total = 0;
  uint64_t sparse_count = 0;
  std::unordered_map<uint64_t, uint64_t> sizes;
};

static MaliVkLedger& mali_vk_ledger() {
  static MaliVkLedger ledger;
  return ledger;
}

static bool mali_trace_enabled() {
  const char* val = std::getenv("MALI_AUDIT_MEMORY");
  return val && std::strcmp(val, "trace") == 0;
}
}  // namespace""",
    )
    text = once(
        text,
        "  iree_allocator_free(host_allocator, allocator);",
        """  if (std::getenv("MALI_ALLOCATOR_STATS") || std::getenv("MALI_AUDIT_MEMORY")) {
    auto& ledger = mali_vk_ledger();
    std::lock_guard<std::mutex> lock(ledger.mu);
    std::fprintf(
        stderr,
        "MALI_VK_LEDGER {\\"live_bytes\\":%llu,\\"peak_bytes\\":%llu,"
        "\\"alloc_count\\":%llu,\\"free_count\\":%llu,"
        "\\"alloc_bytes_total\\":%llu,\\"free_bytes_total\\":%llu,"
        "\\"sparse_count\\":%llu}\\n",
        static_cast<unsigned long long>(ledger.live_bytes),
        static_cast<unsigned long long>(ledger.peak_bytes),
        static_cast<unsigned long long>(ledger.alloc_count),
        static_cast<unsigned long long>(ledger.free_count),
        static_cast<unsigned long long>(ledger.alloc_bytes_total),
        static_cast<unsigned long long>(ledger.free_bytes_total),
        static_cast<unsigned long long>(ledger.sparse_count));
    std::fflush(stderr);
  }
  iree_allocator_free(host_allocator, allocator);""",
    )
    text = once(
        text,
        "static void iree_hal_vulkan_native_allocator_native_buffer_release(",
        """static void mali_audit_hal_free(void* user_data, iree_hal_buffer_t* buffer) {
  if (!user_data) return;
  auto* allocator = static_cast<iree_hal_vulkan_native_allocator_t*>(user_data);
  iree_hal_allocator_statistics_record_free(&allocator->statistics,
                                            buffer->memory_type,
                                            buffer->allocation_size);
}
static void iree_hal_vulkan_native_allocator_native_buffer_release(""",
    )
    text = once(
        text,
        "  IREE_TRACE_FREE_NAMED(IREE_HAL_VULKAN_NATIVE_ALLOCATOR_ID, (void*)handle);",
        """  {
    auto& ledger = mali_vk_ledger();
    std::lock_guard<std::mutex> lock(ledger.mu);
    const uint64_t key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(device_memory));
    auto it = ledger.sizes.find(key);
    if (it != ledger.sizes.end()) {
      ledger.live_bytes -= it->second;
      ledger.free_bytes_total += it->second;
      ledger.free_count += 1;
      ledger.sizes.erase(it);
    }
    if (mali_trace_enabled()) {
      std::fprintf(stderr, "MALI_VK_FREE %llu\\n", static_cast<unsigned long long>(key));
    }
  }
  IREE_TRACE_FREE_NAMED(IREE_HAL_VULKAN_NATIVE_ALLOCATOR_ID, (void*)handle);""",
    )
    text = once(
        text,
        "  if (use_sparse_allocation) {\n    // Use sparse",
        """  if (use_sparse_allocation) {
    auto& ledger = mali_vk_ledger();
    std::lock_guard<std::mutex> lock(ledger.mu);
    ledger.sparse_count += 1;
  }
  if (use_sparse_allocation) {\n    // Use sparse""",
    )
    tail_marker = "static iree_status_t iree_hal_vulkan_native_allocator_create_buffer("
    tail_idx = text.index(tail_marker)
    head, tail = text[:tail_idx], text[tail_idx:]
    head = once(
        head,
        "  // Wrap the device memory allocation and buffer handle in our own buffer type.",
        """  VkResult bind_result = logical_device->syms()->vkBindBufferMemory(
      *logical_device, handle, device_memory, /*memoryOffset=*/0);
  if (bind_result != VK_SUCCESS) {
    logical_device->syms()->vkFreeMemory(*logical_device, device_memory,
                                         logical_device->allocator());
    return VK_RESULT_TO_STATUS(bind_result, "vkBindBufferMemory");
  }
  {
    auto& ledger = mali_vk_ledger();
    std::lock_guard<std::mutex> lock(ledger.mu);
    const uint64_t key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(device_memory));
    const uint64_t sz = static_cast<uint64_t>(requirements.size);
    ledger.sizes[key] = sz;
    ledger.live_bytes += sz;
    ledger.alloc_bytes_total += sz;
    ledger.alloc_count += 1;
    if (ledger.live_bytes > ledger.peak_bytes) {
      ledger.peak_bytes = ledger.live_bytes;
    }
    if (mali_trace_enabled()) {
      std::fprintf(stderr, "MALI_VK_ALLOC %llu %llu %u\\n",
                   static_cast<unsigned long long>(key),
                   static_cast<unsigned long long>(sz),
                   memory_type_index);
    }
  }
  // Wrap the device memory allocation and buffer handle in our own buffer type.""",
    )
    head = once(
        head,
        "      internal_release_callback, iree_hal_buffer_release_callback_null(),",
        """      internal_release_callback,
      iree_hal_buffer_release_callback_t{mali_audit_hal_free, allocator},""",
    )
    bind_start = head.index("  // Bind the memory to the buffer.")
    bind_stop = head.index("  return status;", bind_start)
    head = head[:bind_start] + head[bind_stop:]
    return head + tail


def main():
    output = ROOT / "build/vit-memory/diag-pjrt"
    original = NATIVE_ALLOCATOR.read_bytes()
    patched = patch_native_allocator(original.decode("utf-8").replace("\r\n", "\n")).encode("utf-8")
    try:
        NATIVE_ALLOCATOR.write_bytes(patched)
        env = {
            **os.environ,
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "safe.directory",
            "GIT_CONFIG_VALUE_0": "*",
        }
        subprocess.run(
            [
                sys.executable,
                "pjrt/build.py",
                "--ndk",
                "D:/files/.gpu-android-tools/android-ndk-r30",
                "--output",
                str(output),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
    finally:
        NATIVE_ALLOCATOR.write_bytes(original)
    print(f"Built diagnostic worker at {output}", flush=True)


if __name__ == "__main__":
    main()
