#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <poll.h>
#include <unistd.h>
#include <hwcpipe/gpu.hpp>
#include <hwcpipe/sampler.hpp>

static double now_boot_s() {
    struct timespec ts {};
    clock_gettime(CLOCK_BOOTTIME, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

static bool emit_sample(hwcpipe::sampler<> &sampler, FILE *out, const char *kind, const char *label) {
    if (const auto err = sampler.sample_now()) {
        std::fprintf(stderr, "sample_now failed: %s\n", err.message().c_str());
        return false;
    }
    const double t = now_boot_s();
    hwcpipe::counter_sample gpu_cy{}, core_cy{}, fma_pct{};
    if (const auto err = sampler.get_counter_value(MaliGPUActiveCy, gpu_cy)) {
        std::fprintf(stderr, "MaliGPUActiveCy failed: %s\n", err.message().c_str());
        return false;
    }
    if (const auto err = sampler.get_counter_value(MaliCoreActiveCy, core_cy)) {
        std::fprintf(stderr, "MaliCoreActiveCy failed: %s\n", err.message().c_str());
        return false;
    }
    if (const auto err = sampler.get_counter_value(MaliEngFMAPipeUtil, fma_pct)) {
        std::fprintf(stderr, "MaliEngFMAPipeUtil failed: %s\n", err.message().c_str());
        return false;
    }
    std::fprintf(out, "%s,%s,%.9f,%llu,%llu,%.6f\n",
                 kind, label, t,
                 static_cast<unsigned long long>(gpu_cy.value.uint64),
                 static_cast<unsigned long long>(core_cy.value.uint64),
                 fma_pct.value.float64);
    std::fflush(out);
    return true;
}

int main(int argc, char **argv) {
    int interval_ms = 100;
    int max_seconds = 0;
    const char *out_path = nullptr;
    bool ack_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--interval-ms") && i + 1 < argc) {
            interval_ms = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--seconds") && i + 1 < argc) {
            max_seconds = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) {
            out_path = argv[++i];
        } else if (!std::strcmp(argv[i], "--ack")) {
            ack_mode = true;
        } else {
            std::fprintf(stderr, "Usage: %s [--interval-ms N] [--seconds S] [--out PATH] [--ack]\n", argv[0]);
            return 1;
        }
    }

    FILE *out = stdout;
    if (out_path != nullptr) {
        out = std::fopen(out_path, "w");
        if (out == nullptr) {
            std::perror("fopen");
            return 1;
        }
    }

    const hwcpipe::gpu gpu(0);
    if (!gpu) {
        std::fprintf(stderr, "hwcpipe::gpu(0) failed\n");
        return 1;
    }
    hwcpipe::sampler_config config(gpu);
    const hwcpipe_counter counters[] = {MaliGPUActiveCy, MaliCoreActiveCy, MaliEngFMAPipeUtil};
    for (const auto c : counters) {
        if (const auto err = config.add_counter(c)) {
            std::fprintf(stderr, "add_counter(%d) failed: %s\n", c, err.message().c_str());
            return 2;
        }
    }
    hwcpipe::sampler<> sampler(config);
    if (const auto err = sampler.start_sampling()) {
        std::fprintf(stderr, "start_sampling failed: %s\n", err.message().c_str());
        return 3;
    }

    const double t_start = now_boot_s();
    std::fprintf(out, "kind,label,boot_s,gpu_active_cycles,core_active_cycles,fma_util_pct\n");
    if (!emit_sample(sampler, out, "INIT", "start")) {
        return 4;
    }
    if (ack_mode) {
        std::puts("READY");
        std::fflush(stdout);
    }

    pollfd pfd{STDIN_FILENO, POLLIN, 0};
    char buf[4096];
    size_t buf_len = 0;
    const double deadline = max_seconds > 0 ? (t_start + max_seconds) : 0.0;

    while (true) {
        int timeout = interval_ms > 0 ? interval_ms : -1;
        if (max_seconds > 0) {
            const double rem_ms = (deadline - now_boot_s()) * 1000.0;
            if (rem_ms <= 0.0) break;
            if (timeout < 0 || rem_ms < timeout) {
                timeout = static_cast<int>(rem_ms) + 1;
            }
        }
        const int rc = poll(&pfd, 1, timeout);
        if (rc < 0) {
            if (errno == EINTR) continue;
            std::perror("poll");
            return 5;
        }
        if (rc == 0) {
            if (!emit_sample(sampler, out, "BIN", "_")) return 6;
            if (max_seconds > 0 && now_boot_s() >= deadline) break;
            continue;
        }
        if (pfd.revents & POLLIN) {
            const ssize_t n = read(STDIN_FILENO, buf + buf_len, sizeof(buf) - 1 - buf_len);
            if (n < 0) {
                if (errno == EINTR) continue;
                std::perror("read");
                return 7;
            }
            if (n == 0) {
                emit_sample(sampler, out, "MARK", "eof");
                break;
            }
            buf_len += static_cast<size_t>(n);
            buf[buf_len] = '\0';
            char *start = buf;
            char *nl = nullptr;
            bool quit = false;
            while ((nl = std::strchr(start, '\n')) != nullptr) {
                *nl = '\0';
                if (!std::strcmp(start, "QUIT")) {
                    emit_sample(sampler, out, "MARK", "quit");
                    if (ack_mode) {
                        std::puts("ACK quit");
                        std::fflush(stdout);
                    }
                    quit = true;
                    break;
                }
                const char *lbl = start;
                if (!std::strncmp(start, "MARK ", 5)) {
                    lbl = start + 5;
                }
                if (*lbl != '\0') {
                    if (!emit_sample(sampler, out, "MARK", lbl)) return 8;
                    if (ack_mode) {
                        std::printf("ACK %s\n", lbl);
                        std::fflush(stdout);
                    }
                }
                start = nl + 1;
            }
            if (quit) break;
            const size_t remaining = static_cast<size_t>(buf + buf_len - start);
            if (remaining > 0 && start != buf) {
                std::memmove(buf, start, remaining);
            }
            buf_len = remaining;
            if (buf_len >= sizeof(buf) - 1) {
                buf_len = 0;
            }
        } else if (pfd.revents & (POLLHUP | POLLERR)) {
            emit_sample(sampler, out, "MARK", "hup");
            break;
        }
    }

    if (out_path != nullptr) {
        std::fclose(out);
    }
    return sampler.stop_sampling() ? 9 : 0;
}
