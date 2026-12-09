#include <linux/dma-buf.h>
#include <stdarg.h>
#include <sys/ioctl.h>

extern int __real_ioctl(int descriptor, unsigned long request, ...);

int ioctl(int descriptor, unsigned long request, ...) {
    if (request == DMA_BUF_IOCTL_SYNC) return 0;
    va_list arguments;
    va_start(arguments, request);
    void * argument = va_arg(arguments, void *);
    va_end(arguments);
    (void)descriptor;
    (void)argument;
    return 0;
}
