#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int main(int argc, char** argv) {
    const char* loader = getenv("MALI_GLIBC_LOADER");
    const char* libraries = getenv("MALI_GLIBC_LIBRARIES");
    const char* python = getenv("RESNET_COMPILER_PYTHON");
    const char* rewrite = getenv("RESNET_REWRITE_SCRIPT");
    if (!loader || !libraries || !python || !rewrite || argc < 2) {
        fputs("Missing experimental compiler environment\n", stderr);
        return 2;
    }
    const char* args[argc + 5];
    args[0] = loader;
    args[1] = "--library-path";
    args[2] = libraries;
    args[3] = python;
    args[4] = rewrite;
    for (int i = 1; i < argc; ++i)
        args[i + 4] = argv[i];
    args[argc + 4] = NULL;
    execv(loader, (char* const*)args);
    perror("execv");
    return 2;
}
