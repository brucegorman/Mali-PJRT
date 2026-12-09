"""Build a separate worker with timing modes and audited Vulkan allocation counters."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "benchmarks"))
from profile_valhall import add_timestamp_hooks

VULKAN = ROOT / "build/iree-3.11-src/runtime/src/iree/hal/drivers/vulkan"

def once(text, target, replacement):
    if text.count(target) != 1:
        raise ValueError((text.count(target), target))
    return text.replace(target, replacement, 1)

def timestamp_patches(src, native, interface):
    header = (ROOT / "benchmarks/vulkan_timestamps.h").read_text()
    header = once(header, "  uint64_t copy_bytes", """  bool whole = false;
  const char* kernel_names[kMaxEvents] = {};
  uint64_t copy_bytes""")
    header = once(header, '  if (!std::getenv("MALI_VULKAN_TIMESTAMPS")) return iree_ok_status();',
                  '''  const char* mode = std::getenv("MALI_VULKAN_TIMESTAMPS");
  if (!mode) return iree_ok_status();
  const bool whole = mode[0] == 'w';''')
    header = once(header, "info.queryCount = 2 * MaliTimestampProfile::kMaxEvents;",
                  "info.queryCount = whole ? 2 : 2 * MaliTimestampProfile::kMaxEvents;")
    header = once(header, "  cb->mali_profile->count = 0;", """  cb->mali_profile->whole = whole;
  cb->mali_profile->count = 0;""")
    header = once(header, "                              2 * MaliTimestampProfile::kMaxEvents);",
                  """                              whole ? 2 : 2 * MaliTimestampProfile::kMaxEvents);
  if (whole) {
    cb->syms->vkCmdWriteTimestamp(cb->handle, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 cb->mali_profile->pool, 0);
  }""")
    header = once(header, "uint64_t copy_bytes) {", "uint64_t copy_bytes, const char* kernel = nullptr) {")
    header = once(header, "  if (!profile) return iree_ok_status();", "  if (!profile || profile->whole) return iree_ok_status();")
    header = once(header, "  profile->copy_bytes[profile->count]", "  profile->kernel_names[profile->count] = kernel;\n  profile->copy_bytes[profile->count]")
    header = once(header, "  if (!profile) return;\n  cb->syms->vkCmdWriteTimestamp", "  if (!profile || profile->whole) return;\n  cb->syms->vkCmdWriteTimestamp")
    header = once(header, '          compute_ns += ns;', '''          compute_ns += ns;
          if (!profile->whole && std::getenv("MALI_KERNEL_LABELS")) {
            std::fprintf(stderr, "RESNET_KERNEL %s %.0f\\n", profile->kernel_names[i], ns);
          }''')
    header = once(header, '      std::fprintf(stderr, "MALI_TIMESTAMPS %u %u %llu %.0f %.0f\\n",',
                  '''      if (profile->whole) std::fprintf(stderr, "MALI_WHOLE %.0f\\n", compute_ns);
      else std::fprintf(stderr, "MALI_TIMESTAMPS %u %u %llu %.0f %.0f\\n",''')
    header += '''
static void mali_timestamp_end(iree_hal_vulkan_direct_command_buffer_t* cb) {
  auto* profile = cb->mali_profile;
  if (!profile || !profile->whole) return;
  cb->syms->vkCmdWriteTimestamp(cb->handle, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profile->pool, 1);
  profile->count = 1;
}
'''
    src = add_timestamp_hooks(src, header)
    src = once(src, "mali_timestamp_before(command_buffer, 0)", "mali_timestamp_before(command_buffer, 0, pipeline->mali_name)")
    src = once(src, '  VK_RETURN_IF_ERROR(\n      command_buffer->syms->vkEndCommandBuffer',
               '  mali_timestamp_end(command_buffer);\n  VK_RETURN_IF_ERROR(\n      command_buffer->syms->vkEndCommandBuffer')
    interface = once(interface, "  VkPipeline handle;", "  VkPipeline handle;\n  char mali_name[160];")
    native = once(native, "  // Populate tracing info for each pipeline.", '''  if (iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < pipeline_count; ++i) {
      auto def = iree_hal_vulkan_PipelineDef_vec_at(pipelines_vec, i);
      const char* name = iree_hal_vulkan_PipelineDef_entry_point_get(def);
      auto& pipeline = executable->pipelines[i];
      if (name) {
        size_t length = strlen(name);
        if (length >= sizeof(pipeline.mali_name)) length = sizeof(pipeline.mali_name) - 1;
        memcpy(pipeline.mali_name, name, length);
      }
    }
  }
  // Populate tracing info for each pipeline.''')
    return src, native, interface

def whole_call_bracket(source, call):
    source = once(source, "struct MaliTimestampProfile {", '''static thread_local uint32_t audit_expected_buffers = 0;
static thread_local uint32_t audit_seen_buffers = 0;
extern "C" void audit_invoke_begin() {
  const char* mode = std::getenv("MALI_VULKAN_TIMESTAMPS");
  const char* count = std::getenv("MALI_WHOLE_COMMAND_BUFFERS");
  audit_expected_buffers = mode && mode[0] == 'w' && count ? std::strtoul(count, nullptr, 10) : 0;
  audit_seen_buffers = 0;
}
extern "C" void audit_invoke_end() {
  if (audit_expected_buffers && audit_seen_buffers != audit_expected_buffers) {
    std::fprintf(stderr, "MALI_BRACKET_COUNT_ERROR %u %u\\n", audit_expected_buffers, audit_seen_buffers);
  }
  audit_expected_buffers = 0;
}
struct MaliTimestampProfile {
  unsigned boundary_role = 0;''')
    source = once(source, "  const bool whole = mode[0] == 'w';", '''  const bool whole = mode[0] == 'w';
  unsigned boundary_role = 0;
  if (whole) {
    if (!audit_expected_buffers) return iree_ok_status();
    ++audit_seen_buffers;
    if (audit_seen_buffers == 1) boundary_role |= 1;
    if (audit_seen_buffers == audit_expected_buffers) boundary_role |= 2;
    if (!boundary_role) return iree_ok_status();
  }
  const uint32_t whole_queries = boundary_role == 3 ? 2 : 1;''')
    source = once(source, "info.queryCount = whole ? 2 :", "info.queryCount = whole ? whole_queries :")
    source = once(source, "  cb->mali_profile->whole = whole;", "  cb->mali_profile->whole = whole;\n  cb->mali_profile->boundary_role = boundary_role;")
    source = once(source, "whole ? 2 : 2 * MaliTimestampProfile::kMaxEvents);\n  if (whole) {",
                  "whole ? whole_queries : 2 * MaliTimestampProfile::kMaxEvents);\n  if (boundary_role & 1) {")
    source = once(source, "  // IREE retains submitted command buffers", '''  if (profile->whole && profile->boundary_role != 3) {
    uint64_t tick = 0;
    const VkResult result = cb->syms->vkGetQueryPoolResults(
        *cb->logical_device, profile->pool, 0, 1, sizeof(tick), &tick, sizeof(tick), VK_QUERY_RESULT_64_BIT);
    if (result == VK_SUCCESS) {
      std::fprintf(stderr, "MALI_BOUNDARY %u %llu %llu %.9g\\n", profile->boundary_role,
                   (unsigned long long)tick, (unsigned long long)profile->mask, profile->period_ns);
    } else {
      std::fprintf(stderr, "MALI_TIMESTAMPS_ERROR %d 1\\n", result);
    }
    cb->syms->vkDestroyQueryPool(*cb->logical_device, profile->pool, nullptr);
    delete profile;
    return;
  }
  // IREE retains submitted command buffers''')
    source = once(source, "  if (!profile || !profile->whole) return;\n  cb->syms->vkCmdWriteTimestamp",
                  "  if (!profile || !profile->whole || !(profile->boundary_role & 2)) return;\n  cb->syms->vkCmdWriteTimestamp")
    source = once(source, "profile->pool, 1);\n  profile->count = 1;", "profile->pool, profile->boundary_role == 3 ? 1 : 0);\n  profile->count = 1;")
    call = once(call, "IREE_API_EXPORT iree_status_t iree_runtime_call_invoke(",
                "extern void audit_invoke_begin(void);\nextern void audit_invoke_end(void);\n\nIREE_API_EXPORT iree_status_t iree_runtime_call_invoke(")
    call = once(call, "  return iree_runtime_session_call(call->session, &call->function, call->inputs,\n                                   call->outputs);",
                "  audit_invoke_begin();\n  iree_status_t status = iree_runtime_session_call(call->session, &call->function, call->inputs,\n                                   call->outputs);\n  audit_invoke_end();\n  return status;")
    return source, call

def memory_patch(text):
    text = once(text, "#include <cstddef>", "#include <cstddef>\n#include <cstdio>\n#include <cstdlib>")
    text = once(text, "static void iree_hal_vulkan_native_allocator_native_buffer_release(",
        '''static void audit_hal_free(void* user_data, iree_hal_buffer_t* buffer) {
  if (!user_data) return;
  auto* allocator = static_cast<iree_hal_vulkan_native_allocator_t*>(user_data);
  iree_hal_allocator_statistics_record_free(&allocator->statistics,
                                            buffer->memory_type,
                                            buffer->allocation_size);
}
static void iree_hal_vulkan_native_allocator_native_buffer_release(''')
    text = once(text, "  IREE_TRACE_FREE_NAMED(IREE_HAL_VULKAN_NATIVE_ALLOCATOR_ID, (void*)handle);",
        '''  if (std::getenv("MALI_AUDIT_MEMORY")) {
    std::fprintf(stderr, "MALI_VK_FREE %llu\\n", (unsigned long long)(uintptr_t)device_memory);
  }
  IREE_TRACE_FREE_NAMED(IREE_HAL_VULKAN_NATIVE_ALLOCATOR_ID, (void*)handle);''')
    text = once(text, "  if (use_sparse_allocation) {\n    // Use sparse",
        '''  if (use_sparse_allocation && std::getenv("MALI_AUDIT_MEMORY")) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED, "Audit excludes sparse Vulkan buffers");
  }
  if (use_sparse_allocation) {
    // Use sparse''')
    # Bind before constructing the wrapper so unsuccessful binds never decrement HAL stats.
    tail_index = text.index("static iree_status_t iree_hal_vulkan_native_allocator_create_buffer(")
    text, tail = text[:tail_index], text[tail_index:]
    text = once(text, "  // Wrap the device memory allocation and buffer handle in our own buffer type.",
        '''  VkResult bind_result = logical_device->syms()->vkBindBufferMemory(
      *logical_device, handle, device_memory, 0);
  if (bind_result != VK_SUCCESS) {
    logical_device->syms()->vkFreeMemory(*logical_device, device_memory, logical_device->allocator());
    return VK_RESULT_TO_STATUS(bind_result, "vkBindBufferMemory");
  }
  if (std::getenv("MALI_AUDIT_MEMORY")) {
    std::fprintf(stderr, "MALI_VK_ALLOC %llu %llu %u\\n",
                 (unsigned long long)(uintptr_t)device_memory,
                 (unsigned long long)requirements.size, memory_type_index);
  }
  // Wrap the device memory allocation and buffer handle in our own buffer type.''')
    text = once(text, "      internal_release_callback, iree_hal_buffer_release_callback_null(),",
        '''      internal_release_callback,
      iree_hal_buffer_release_callback_t{audit_hal_free, std::getenv("MALI_AUDIT_MEMORY") ? allocator : nullptr},''')
    start = text.index("  // Bind the memory to the buffer.")
    stop = text.index("  return status;", start)
    text = text[:start] + text[stop:]
    return text + tail

def queue_timing(src):
    src = once(src, "#include <cstdint>", "#include <cstdint>\n#include <cstdlib>")
    start = src.index("  iree_hal_command_buffer_t* translated_command_buffer = NULL;")
    end = src.index("static iree_status_t iree_hal_vulkan_device_queue_flush", start)
    head, function, tail = src[:start], src[start:end], src[end:]
    function = once(function, "  iree_hal_command_buffer_t* translated_command_buffer = NULL;",
                    '''  const bool audit = command_buffer && std::getenv("MALI_QUEUE_PHASES");
  const iree_time_t record_begin = audit ? iree_time_now() : 0;
  iree_hal_command_buffer_t* translated_command_buffer = NULL;''')
    function = once(function, "  if (iree_status_is_ok(status)) {\n    iree_hal_vulkan_submission_batch_t batch", '''  const iree_time_t submit_begin = audit ? iree_time_now() : 0;
  if (iree_status_is_ok(status)) {
    iree_hal_vulkan_submission_batch_t batch''')
    function = once(function, "  // HACK: we don't track async resource lifetimes so we have to block.", '''  const iree_time_t wait_begin = audit ? iree_time_now() : 0;
  // HACK: we don't track async resource lifetimes so we have to block.''')
    function = once(function, "  iree_hal_command_buffer_release(translated_command_buffer);", '''  const iree_time_t release_begin = audit ? iree_time_now() : 0;
  iree_hal_command_buffer_release(translated_command_buffer);
  if (audit) {
    std::fprintf(stderr, "MALI_QUEUE_PHASES %lld %lld %lld %lld\\n",
               (long long)(submit_begin - record_begin), (long long)(wait_begin - submit_begin),
               (long long)(release_begin - wait_begin), (long long)(iree_time_now() - release_begin));
  }''')
    return head + function + tail


def main(queue_phases=False):
    paths = [VULKAN / n for n in ("direct_command_buffer.cc", "native_executable.cc", "native_executable.h", "native_allocator.cc")]
    paths.append(VULKAN.parents[2] / "runtime/call.c")
    if queue_phases:
        paths.append(VULKAN / "vulkan_device.cc")
    original = [p.read_bytes() for p in paths]
    text = [b.decode().replace("\r\n", "\n") for b in original]
    src, native, interface = timestamp_patches(*text[:3])
    src, call = whole_call_bracket(src, text[4])
    modified = [src, native, interface, text[3] if queue_phases else memory_patch(text[3]), call]
    if queue_phases:
        modified.append(queue_timing(text[5]))
    output = "build/vit-followup/queue-pjrt" if queue_phases else "build/vit-followup/diagnostic-pjrt"
    try:
        for p, content in zip(paths, modified, strict=True):
            p.write_bytes(content.encode())
        subprocess.run([sys.executable, "pjrt/build.py", "--ndk", "D:/files/.gpu-android-tools/android-ndk-r30",
                        "--output", output], cwd=ROOT, check=True)
    finally:
        for p, content in zip(paths, original, strict=True):
            p.write_bytes(content)

if __name__ == "__main__":
    main(queue_phases="--queue-phases" in sys.argv[1:])
