#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;

typedef struct {
    void * pv;
    size_t nLen;
} remote_buf;

typedef struct {
    int32_t fd;
    uint32_t offset;
} remote_dma_handle;

typedef union {
    remote_buf buf;
    remote_handle h;
    remote_handle64 h64;
    remote_dma_handle dma;
} remote_arg;

#define REMOTE_SCALARS_MAKEX(nAttr, nMethod, nIn, nOut, noIn, noOut) \
    ((((uint32_t)(nAttr) & 0x7u) << 29) | (((uint32_t)(nMethod) & 0x1fu) << 24) | \
     (((uint32_t)(nIn) & 0xffu) << 16) | (((uint32_t)(nOut) & 0xffu) << 8) | \
     (((uint32_t)(noIn) & 0x0fu) << 4) | (((uint32_t)(noOut) & 0x0fu) << 0))

#define REMOTE_SCALARS_MAKE(nMethod, nIn, nOut) REMOTE_SCALARS_MAKEX(0, nMethod, nIn, nOut, 0, 0)
#define REMOTE_SCALARS_METHOD(dwScalars) (((dwScalars) >> 24) & 0x1fu)
#define REMOTE_SCALARS_INBUFS(dwScalars) (((dwScalars) >> 16) & 0xffu)
#define REMOTE_SCALARS_OUTBUFS(dwScalars) (((dwScalars) >> 8) & 0xffu)
#define REMOTE_SCALARS_INHANDLES(dwScalars) (((dwScalars) >> 4) & 0x0fu)
#define REMOTE_SCALARS_OUTHANDLES(dwScalars) ((dwScalars) & 0x0fu)
#define REMOTE_SCALARS_LENGTH(dwScalars) \
    (REMOTE_SCALARS_INBUFS(dwScalars) + REMOTE_SCALARS_OUTBUFS(dwScalars) + REMOTE_SCALARS_INHANDLES(dwScalars) + \
     REMOTE_SCALARS_OUTHANDLES(dwScalars))

#define CDSP_DOMAIN_ID 3
#define CDSP_DOMAIN "&_dom=cdsp"
#define FASTRPC_ATTR_NOVA 0x1
#define FASTRPC_MAP_FD 0
#define FASTRPC_MAP_STATIC 1
#define FASTRPC_MAP_FD_DELAYED 7
#define FASTRPC_MAP_FD_NOMAP 16
#define FASTRPC_THREAD_PARAMS 1
#define FASTRPC_CONTROL_PD_DUMP 2
#define DSPRPC_CONTROL_UNSIGNED_MODULE 8
#define RPCMEM_HEAP_ID_SYSTEM 25
#define RPCMEM_DEFAULT_FLAGS 1

struct remote_rpc_control_unsigned_module {
    int domain;
    int enable;
};

struct remote_rpc_thread_params {
    int domain;
    int prio;
    int stack_size;
};

int remote_handle64_open(const char * name, remote_handle64 * handle);
int remote_handle64_close(remote_handle64 handle);
int remote_handle64_invoke(remote_handle64 handle, uint32_t scalars, remote_arg * arguments);
int remote_session_control(uint32_t request, void * data, uint32_t length);
void * rpcmem_alloc(int heap_id, uint32_t flags, int bytes);
void rpcmem_free(void * buffer);
int rpcmem_to_fd(void * buffer);
int fastrpc_mmap(int domain, int descriptor, void * address, int offset, size_t bytes, int flags);
int fastrpc_munmap(int domain, int descriptor, void * address, size_t bytes);

#ifdef __cplusplus
}
#endif
