from pathlib import Path
import subprocess
import sys

root = Path.cwd()
sys.path.insert(0, str(root / "benchmarks"))
from profile_valhall import add_timestamp_hooks

vulkan = root / "build/iree-3.11-src/runtime/src/iree/hal/drivers/vulkan"
source = vulkan / "direct_command_buffer.cc"
native = vulkan / "native_executable.cc"
interface = vulkan / "native_executable.h"
original = {p: p.read_bytes() for p in (source, native, interface)}
patches = {}

def replace_once(s, a, b):
    if s.count(a) != 1:
        raise RuntimeError(f"Source anchor matched {s.count(a)} times: {a}")
    return s.replace(a, b, 1)

header = (root / "benchmarks/vulkan_timestamps.h").read_text()
header = replace_once(header, "  uint64_t copy_bytes", "  const char* kernel_names[kMaxEvents] = {};\n  uint64_t copy_bytes")
header = replace_once(header, "uint64_t copy_bytes) {", "uint64_t copy_bytes, const char* kernel = nullptr) {")
header = replace_once(header, "  profile->copy_bytes[profile->count]", "  profile->kernel_names[profile->count] = kernel;\n  profile->copy_bytes[profile->count]")
header = replace_once(header, "          compute_ns += ns;", """          compute_ns += ns;
          std::fprintf(stderr, "RESNET_KERNEL %s %.0f\\n",
                       profile->kernel_names[i] ? profile->kernel_names[i] : "unknown", ns);""")
patched_cc = add_timestamp_hooks(original[source].decode().replace("\r\n", "\n"), header)
patches[source] = replace_once(patched_cc, "mali_timestamp_before(command_buffer, 0)", "mali_timestamp_before(command_buffer, 0, pipeline->mali_name)")
patches[interface] = replace_once(original[interface].decode().replace("\r\n", "\n"),
                                  "  VkPipeline handle;", "  VkPipeline handle;\n  char mali_name[160];")
patches[native] = replace_once(original[native].decode().replace("\r\n", "\n"),
                              "  // Populate tracing info for each pipeline.", """  if (iree_status_is_ok(status)) {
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
  // Populate tracing info for each pipeline.""")
for p, content in patches.items():
    p.write_bytes(content.encode())
try:
    subprocess.run([sys.executable, "pjrt/build.py", "--ndk", "D:/files/.gpu-android-tools/android-ndk-r30",
                    "--output", "build/resnet-investigation/trace-pjrt"], cwd=root, check=True)
finally:
    for p, content in original.items():
        p.write_bytes(content)
