#define _GNU_SOURCE
#include <assert.h>
#include <fcntl.h>

#include "protocol.h"

int main(void) {
    int sockets[2];
    assert(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sockets) == 0);
    int file = open("/dev/null", O_RDWR);
    assert(file >= 0);
    uint32_t sent = 17, received = 0;
    int passed = -1;
    assert(send_packet(sockets[0], &sent, sizeof(sent), NULL, 0));
    assert(receive_packet_fd(sockets[1], &received, sizeof(received), NULL, 0, &passed) == sizeof(received));
    assert(received == sent && passed == -1);
    assert(send_packet_fd(sockets[0], &sent, sizeof(sent), NULL, 0, file));
    assert(receive_packet_fd(sockets[1], &received, sizeof(received), NULL, 0, &passed) == sizeof(received));
    assert(received == sent && passed >= 0);
    int flags = fcntl(passed, F_GETFD);
    assert(flags >= 0 && (flags & FD_CLOEXEC));
    close(passed);

    struct iovec iov = {.iov_base = &sent, .iov_len = sizeof(sent)};
    union { struct cmsghdr alignment; unsigned char bytes[CMSG_SPACE(sizeof(int) * 3)]; } control = {0};
    struct msghdr message = {.msg_iov = &iov, .msg_iovlen = 1,
                            .msg_control = control.bytes, .msg_controllen = sizeof(control.bytes)};
    struct cmsghdr *rights = CMSG_FIRSTHDR(&message);
    rights->cmsg_level = SOL_SOCKET;
    rights->cmsg_type = SCM_RIGHTS;
    int fds[] = {file, file, file};
    rights->cmsg_len = CMSG_LEN(sizeof(fds));
    memcpy(CMSG_DATA(rights), fds, sizeof(fds));
    assert(sendmsg(sockets[0], &message, 0) == sizeof(sent));
    assert(receive_packet_fd(sockets[1], &received, sizeof(received), NULL, 0, &passed) == -1);
    assert(errno == EPROTO && passed == -1);
    assert(send_packet(sockets[0], &sent, sizeof(sent), NULL, 0));
    assert(receive_packet(sockets[1], &received, sizeof(received), NULL, 0) == sizeof(received));
    close(file);
    close(sockets[0]);
    close(sockets[1]);
    return 0;
}
