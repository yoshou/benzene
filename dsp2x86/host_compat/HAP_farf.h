#pragma once

#define FARF_LOW 0
#define FARF_MEDIUM 0
#define FARF_HIGH 0
#define FARF_ERROR 0
#define FARF_FATAL 0
#define FARF_RUNTIME_ERROR 0
#define FARF(x, ...) ((void)0)

extern void HAP_debug_v2(int level, const char * file, int line, const char * format, ...) __attribute__((weak));
