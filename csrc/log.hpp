#pragma once

#include <cstdio>
#include <cstdint>
#include <string>

#ifdef DEEPEP_ENABLE_LOG

namespace deep_ep {
namespace log {

extern int g_log_rank;

enum Level {
    EP_LOG_NONE = 0,
    EP_LOG_ERROR = 1,
    EP_LOG_WARN = 2,
    EP_LOG_INFO = 3,
    EP_LOG_DEBUG = 4,
    EP_LOG_TRACE = 5
};

enum Subsystem {
    EP_INIT = 0x1,
    EP_DISPATCH = 0x2,
    EP_COMBINE = 0x4,
    EP_BUFFER = 0x8,
    EP_NVLINK = 0x10,
    EP_RDMA = 0x20,
    EP_LAYOUT = 0x40,
    EP_MEMORY = 0x80,
    EP_STREAM = 0x100,
    EP_LOW_LATENCY = 0x200,
    EP_SYNC = 0x400,
    EP_ALL = 0xFFF
};

extern int g_log_level;
extern uint32_t g_log_mask;
extern FILE* g_log_file;

void init(int rank);
void shutdown();
void set_level(Level level);
void set_mask(uint32_t mask);

void debug_log(Level level,
               uint32_t subsys,
               const char* file,
               const char* func,
               int line,
               const char* fmt, ...);

const char* level_to_string(Level level);
const char* subsys_to_string(uint32_t subsys);

}  // namespace log
}  // namespace deep_ep

#define EP_LOG_INIT(rank) deep_ep::log::init(rank)
#define EP_LOG_SHUTDOWN() deep_ep::log::shutdown()
#define EP_LOG_SET_LEVEL(level) deep_ep::log::set_level(level)
#define EP_LOG_SET_MASK(mask) deep_ep::log::set_mask(mask)

#define EP_ERROR(...) \
    deep_ep::log::debug_log(deep_ep::log::EP_LOG_ERROR, deep_ep::log::EP_ALL, \
                            __FILE__, __func__, __LINE__, __VA_ARGS__)

#define EP_WARN(...) \
    deep_ep::log::debug_log(deep_ep::log::EP_LOG_WARN, deep_ep::log::EP_ALL, \
                            __FILE__, __func__, __LINE__, __VA_ARGS__)

#define EP_INFO(subsys, ...) \
    deep_ep::log::debug_log(deep_ep::log::EP_LOG_INFO, subsys, \
                            __FILE__, __func__, __LINE__, __VA_ARGS__)

#define EP_DEBUG(subsys, ...) \
    deep_ep::log::debug_log(deep_ep::log::EP_LOG_DEBUG, subsys, \
                            __FILE__, __func__, __LINE__, __VA_ARGS__)

#define EP_TRACE(subsys, ...) \
    deep_ep::log::debug_log(deep_ep::log::EP_LOG_TRACE, subsys, \
                            __FILE__, __func__, __LINE__, __VA_ARGS__)

#define EP_TRACE_FUNC(subsys) \
    deep_ep::log::debug_log(deep_ep::log::EP_LOG_TRACE, subsys, \
                            __FILE__, __func__, __LINE__, "-> %s", __func__)
#else  /* !DEEPEP_ENABLE_LOG */

#define EP_LOG_INIT(rank)
#define EP_WARN(...)
#define EP_ERROR(...)
#define EP_INFO(s, ...)
#define EP_DEBUG(s, ...)
#define EP_TRACE(s, ...)
#define EP_TRACE_FUNC(s)

#endif  /* DEEPEP_ENABLE_LOG */
