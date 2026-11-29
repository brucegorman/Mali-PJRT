// Included after the pinned IREE Vulkan command-buffer structure by the profiler.
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

struct MaliTimestampProfile {
  static constexpr uint32_t kMaxEvents = 512;
  VkQueryPool pool = VK_NULL_HANDLE;
  uint32_t count = 0;
  uint64_t copy_bytes[kMaxEvents] = {};
  uint64_t mask = 0;
  double period_ns = 0;
};

static iree_status_t mali_timestamp_begin(
    iree_hal_vulkan_direct_command_buffer_t* cb) {
  if (!std::getenv("MALI_VULKAN_TIMESTAMPS")) return iree_ok_status();
  const auto physical = cb->logical_device->physical_device();
  VkPhysicalDeviceProperties props;
  cb->syms->vkGetPhysicalDeviceProperties(physical, &props);
  uint32_t family_count = 0;
  cb->syms->vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, nullptr);
  // This diagnostic is scoped to the Y36m's single Vulkan queue family.
  VkQueueFamilyProperties family = {};
  if (family_count != 1) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED, "Expected one Vulkan queue family for profiling");
  }
  cb->syms->vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, &family);
  const uint32_t bits = family.timestampValidBits;
  if (!bits || !props.limits.timestampComputeAndGraphics) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED, "Vulkan queue has no compute timestamps");
  }
  if (cb->mali_profile == nullptr) {
    auto* profile = new (std::nothrow) MaliTimestampProfile;
    if (!profile) return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
    VkQueryPoolCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = 2 * MaliTimestampProfile::kMaxEvents;
    const VkResult result = cb->syms->vkCreateQueryPool(*cb->logical_device, &info, nullptr, &profile->pool);
    if (result != VK_SUCCESS) {
      delete profile;
      return VK_RESULT_TO_STATUS(result, "mali timestamp vkCreateQueryPool");
    }
    profile->mask = bits == 64 ? UINT64_MAX : (UINT64_C(1) << bits) - 1;
    profile->period_ns = props.limits.timestampPeriod;
    cb->mali_profile = profile;
  }
  cb->mali_profile->count = 0;
  cb->syms->vkCmdResetQueryPool(cb->handle, cb->mali_profile->pool, 0,
                              2 * MaliTimestampProfile::kMaxEvents);
  return iree_ok_status();
}

static iree_status_t mali_timestamp_before(
    iree_hal_vulkan_direct_command_buffer_t* cb, uint64_t copy_bytes) {
  auto* profile = cb->mali_profile;
  if (!profile) return iree_ok_status();
  if (profile->count == MaliTimestampProfile::kMaxEvents) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "Mali timestamp pool exhausted");
  }
  profile->copy_bytes[profile->count] = copy_bytes;
  cb->syms->vkCmdWriteTimestamp(cb->handle, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                               profile->pool, 2 * profile->count);
  return iree_ok_status();
}

static void mali_timestamp_after(iree_hal_vulkan_direct_command_buffer_t* cb) {
  auto* profile = cb->mali_profile;
  if (!profile) return;
  cb->syms->vkCmdWriteTimestamp(cb->handle, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                               profile->pool, 2 * profile->count + 1);
  ++profile->count;
}

static void mali_timestamp_collect(iree_hal_vulkan_direct_command_buffer_t* cb) {
  auto* profile = cb->mali_profile;
  if (!profile) return;
  // IREE retains submitted command buffers through completion. A buffer that
  // was never submitted can report VK_NOT_READY, so collection never waits.
  if (profile->count) {
    const uint32_t queries = 2 * profile->count;
    std::vector<uint64_t> ticks(queries);
    const VkResult result = cb->syms->vkGetQueryPoolResults(
        *cb->logical_device, profile->pool, 0, queries, ticks.size() * sizeof(uint64_t),
        ticks.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (result == VK_SUCCESS) {
      uint32_t copies = 0;
      uint64_t bytes = 0;
      double compute_ns = 0, copy_ns = 0;
      for (uint32_t i = 0; i < profile->count; ++i) {
        const double ns = ((ticks[2*i+1] - ticks[2*i]) & profile->mask) * profile->period_ns;
        if (profile->copy_bytes[i]) {
          ++copies;
          bytes += profile->copy_bytes[i];
          copy_ns += ns;
        } else {
          compute_ns += ns;
        }
      }
      std::fprintf(stderr, "MALI_TIMESTAMPS %u %u %llu %.0f %.0f\n",
                   profile->count - copies, copies, (unsigned long long)bytes, compute_ns, copy_ns);
    } else {
      std::fprintf(stderr, "MALI_TIMESTAMPS_ERROR %d %u\n", result, profile->count);
    }
  }
  cb->syms->vkDestroyQueryPool(*cb->logical_device, profile->pool, nullptr);
  delete profile;
}
