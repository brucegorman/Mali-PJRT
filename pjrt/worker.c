#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "fence_probe.h"
#include "protocol.h"
#include "worker_buffers.h"

struct mali_vulkan {
    iree_runtime_instance_t *runtime;
    iree_hal_device_t *device;
    struct mali_device_info info;
};

static bool find_compute_queue(VkPhysicalDevice physical_device, uint32_t *family) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &count, NULL);
    VkQueueFamilyProperties *properties = calloc(count, sizeof(*properties));
    if (properties == NULL) {
        return false;
    }
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &count, properties);
    uint32_t index = 0;
    while (index < count &&
           (!properties[index].queueCount ||
            !(properties[index].queueFlags & VK_QUEUE_COMPUTE_BIT))) {
        ++index;
    }
    free(properties);
    *family = index;
    return index < count;
}

static bool open_vulkan(struct mali_vulkan *vulkan) {
    iree_allocator_t allocator = iree_allocator_system();
    iree_runtime_instance_options_t options;
    iree_runtime_instance_options_initialize(&options);
    iree_runtime_instance_options_use_all_available_drivers(&options);
    iree_status_t status = iree_runtime_instance_create(&options, allocator, &vulkan->runtime);
    iree_hal_driver_t *driver = NULL;
    iree_hal_device_info_t *devices = NULL;
    iree_host_size_t count = 0;
    if (iree_status_is_ok(status)) {
        status = iree_hal_driver_registry_try_create(
            iree_runtime_instance_driver_registry(vulkan->runtime),
            IREE_SV("vulkan"), allocator, &driver);
    }
    if (iree_status_is_ok(status)) {
        status = iree_hal_driver_query_available_devices(driver, allocator, &count, &devices);
    }
    if (iree_status_is_ok(status)) {
        for (iree_host_size_t i = 0; i < count; ++i) {
            // The pinned IREE Vulkan driver uses its VkPhysicalDevice as the HAL ID.
            // Query and open that exact handle while the owning driver is alive.
            VkPhysicalDevice physical = (VkPhysicalDevice)(uintptr_t)devices[i].device_id;
            VkPhysicalDeviceProperties properties;
            vkGetPhysicalDeviceProperties(physical, &properties);
            uint32_t family;
            if (properties.vendorID != MALI_VULKAN_VENDOR_ID ||
                properties.apiVersion < VK_API_VERSION_1_1 ||
                !find_compute_queue(physical, &family)) {
                continue;
            }
            status = iree_hal_driver_create_device_by_id(
                driver, devices[i].device_id, 0, NULL, allocator, &vulkan->device);
            if (iree_status_is_ok(status)) {
                vulkan->info = (struct mali_device_info){
                    .protocol_version = MALI_PJRT_PROTOCOL_VERSION,
                    .vendor_id = properties.vendorID,
                    .device_id = properties.deviceID,
                    .api_version = properties.apiVersion,
                    .queue_family = family,
                    .driver_version = properties.driverVersion,
                };
                memcpy(vulkan->info.pipeline_cache_uuid, properties.pipelineCacheUUID,
                       sizeof(vulkan->info.pipeline_cache_uuid));
                snprintf(vulkan->info.name, sizeof(vulkan->info.name), "%s", properties.deviceName);
            }
            break;
        }
        if (iree_status_is_ok(status) && vulkan->device == NULL) {
            status = iree_make_status(IREE_STATUS_NOT_FOUND,
                                      "No Arm Vulkan 1.1 device with a compute queue");
        }
    }
    iree_allocator_free(allocator, devices);
    iree_hal_driver_release(driver);
    bool success = iree_status_is_ok(status);
    if (!success) {
        iree_status_fprint(stderr, status);
        iree_status_free(status);
    }
    return success;
}

static void close_vulkan(struct mali_vulkan *vulkan) {
    iree_hal_device_release(vulkan->device);
    iree_runtime_instance_release(vulkan->runtime);
}

static int accept_client(int listener) {
    const uid_t worker_uid = geteuid();
    for (;;) {
        int client = accept4(listener, NULL, NULL, SOCK_CLOEXEC);
        if (client < 0) {
            if (errno == EINTR) {
                continue;
            }
            perror("accept4");
            return -1;
        }

        struct ucred peer;
        socklen_t peer_size = sizeof(peer);
        if (getsockopt(client, SOL_SOCKET, SO_PEERCRED, &peer, &peer_size) == 0 &&
            peer_size == sizeof(peer) && peer.uid == worker_uid) {
            return client;
        }

        fputs("Rejected Mali worker connection without matching peer UID\n", stderr);
        close(client);
    }
}

static int serve_client(int listener, const struct mali_vulkan *vulkan) {
    int client = accept_client(listener);
    if (client < 0) {
        return 1;
    }

    char request[sizeof(MALI_PJRT_HELLO)];
    ssize_t length = recv(client, request, sizeof(request), MSG_TRUNC);
    int result = 1;
    if (length == sizeof(MALI_PJRT_HELLO) - 1 &&
        memcmp(request, MALI_PJRT_HELLO, (size_t)length) == 0) {
        if (send_packet(client, &vulkan->info, sizeof(vulkan->info), NULL, 0)) {
            result = serve_buffers(client, vulkan->runtime, vulkan->device);
        } else {
            perror("send");
        }
    } else {
        fputs("Invalid PJRT worker handshake\n", stderr);
    }
    close(client);
    return result;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--fence-probe") == 0) {
        struct mali_vulkan vulkan = {0};
        int result = 1;
        if (open_vulkan(&vulkan)) {
            printf("Fence probe device: %s\n", vulkan.info.name);
            result = run_fence_probe(vulkan.runtime, vulkan.device, argv[2]);
        }
        close_vulkan(&vulkan);
        return result;
    }
    struct sockaddr_un address;
    socklen_t address_length;
    if (argc != 2 || !worker_address(argv[1], &address, &address_length)) {
        fprintf(stderr, "Usage: %s ABSTRACT_SOCKET_NAME | --fence-probe VMFB\n", argv[0]);
        return 2;
    }

    int listener = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (listener < 0) {
        perror("socket");
        return 1;
    }
    if (bind(listener, (const struct sockaddr *)&address, address_length) < 0) {
        perror("bind");
        close(listener);
        return 1;
    }

    int result = 1;
    if (listen(listener, 1) != 0) {
        perror("listen");
    } else {
        struct mali_vulkan vulkan = {0};
        if (open_vulkan(&vulkan)) {
            puts("READY");
            fflush(stdout);
            result = serve_client(listener, &vulkan);
            if (getenv("MALI_ALLOCATOR_STATS") != NULL) {
#if IREE_STATISTICS_ENABLE
                iree_hal_allocator_statistics_t statistics;
                iree_hal_allocator_query_statistics(iree_hal_device_allocator(vulkan.device), &statistics);
                fprintf(stderr, "MALI_ALLOCATOR_STATS {\"device_bytes_peak\":%" PRIu64
                                ",\"host_bytes_peak\":%" PRIu64 "}\n",
                        (uint64_t)statistics.device_bytes_peak, (uint64_t)statistics.host_bytes_peak);
#else
                fputs("MALI_ALLOCATOR_STATS null\n", stderr);
#endif
            }
        }
        close_vulkan(&vulkan);
    }
    close(listener);
    return result;
}
