#ifdef DEEPEP_ENABLE_LOG
#include "log.hpp"

#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <ctime>
#include <sys/types.h>
#include <unistd.h>
#include <mutex>
#include <chrono>

namespace deep_ep {
namespace log {

static std::mutex g_log_mutex;
static std::chrono::steady_clock::time_point g_start_time;
static bool g_initialized = false;

int g_log_level = EP_LOG_WARN;
uint32_t g_log_mask = EP_INIT;
FILE* g_log_file = stdout;
int g_log_rank = -1;  // 默认 -1

static const char* get_env(const char* name) {
    return std::getenv(name);
}

static Level parse_level(const char* level_str) {
    if (!level_str) return EP_LOG_WARN;
    if (strcasecmp(level_str, "ERROR") == 0) return EP_LOG_ERROR;
    if (strcasecmp(level_str, "WARN") == 0 || strcasecmp(level_str, "WARNING") == 0) return EP_LOG_WARN;
    if (strcasecmp(level_str, "INFO") == 0) return EP_LOG_INFO;
    if (strcasecmp(level_str, "DEBUG") == 0) return EP_LOG_DEBUG;
    if (strcasecmp(level_str, "TRACE") == 0) return EP_LOG_TRACE;
    if (strcasecmp(level_str, "NONE") == 0) return EP_LOG_NONE;
    return EP_LOG_WARN;
}

static uint32_t parse_subsys(const char* subsys_str) {
    if (!subsys_str) return EP_ALL;

    uint32_t mask = 0;
    char* copy = strdup(subsys_str);
    char* token = strtok(copy, ",;");

    while (token) {
        bool negate = false;
        if (token[0] == '^' || token[0] == '!') {
            negate = true;
            token++;
        }

        uint32_t m = 0;
        if (strcasecmp(token, "INIT") == 0) m = EP_INIT;
        else if (strcasecmp(token, "DISPATCH") == 0) m = EP_DISPATCH;
        else if (strcasecmp(token, "COMBINE") == 0) m = EP_COMBINE;
        else if (strcasecmp(token, "BUFFER") == 0) m = EP_BUFFER;
        else if (strcasecmp(token, "NVLINK") == 0) m = EP_NVLINK;
        else if (strcasecmp(token, "RDMA") == 0) m = EP_RDMA;
        else if (strcasecmp(token, "LAYOUT") == 0) m = EP_LAYOUT;
        else if (strcasecmp(token, "MEMORY") == 0) m = EP_MEMORY;
        else if (strcasecmp(token, "STREAM") == 0) m = EP_STREAM;
        else if (strcasecmp(token, "LOW_LATENCY") == 0) m = EP_LOW_LATENCY;
        else if (strcasecmp(token, "SYNC") == 0) m = EP_SYNC;
        else if (strcasecmp(token, "ALL") == 0) m = EP_ALL;

        if (negate) mask &= ~m;
        else mask |= m;

        token = strtok(nullptr, ",;");
    }
    free(copy);
    return mask;
}

static FILE* open_log_file(const char* path_template) {
    if (!path_template) return stdout;

    char hostname[256] = "unknown";
    char path[1024];
    char* dst = path;
    const char* src = path_template;

    gethostname(hostname, sizeof(hostname));

    while (*src && dst - path < sizeof(path) - 1) {
        if (*src == '%') {
            src++;
            switch (*src) {
                case 'h':
                    strncpy(dst, hostname, sizeof(path) - (dst - path) - 1);
                    dst += strlen(dst);
                    break;
                case 'p':
                    dst += snprintf(dst, sizeof(path) - (dst - path), "%d", getpid());
                    break;
                case '\0':
                    src--;
                    *dst++ = '%';
                    break;
                default:
                    *dst++ = '%';
                    *dst++ = *src;
                    break;
            }
        } else {
            *dst++ = *src;
        }
        src++;
    }
    *dst = '\0';

    FILE* f = fopen(path, "a");
    return f ? f : stdout;
}

void init(int rank) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    if (g_initialized) return;

    const char* level_env = get_env("DEEPEP_LOG_LEVEL");
    if (level_env) g_log_level = parse_level(level_env);

    const char* mask_env = get_env("DEEPEP_LOG_SUBSYS");
    if (mask_env) g_log_mask = parse_subsys(mask_env);

    const char* file_env = get_env("DEEPEP_LOG_FILE");
    if (file_env && g_log_level != EP_LOG_NONE) {
        g_log_file = open_log_file(file_env);
    }

    g_start_time = std::chrono::steady_clock::now();
    g_initialized = true;
    deep_ep::log::g_log_rank = rank;

}

void shutdown() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    if (g_log_file != stdout && g_log_file != stderr) {
        fclose(g_log_file);
        g_log_file = stdout;
    }
    g_initialized = false;
}

void set_level(Level level) {
    g_log_level = level;
}

void set_mask(uint32_t mask) {
    g_log_mask = mask;
}

const char* level_to_string(Level level) {
    switch (level) {
        case EP_LOG_ERROR: return "ERROR";
        case EP_LOG_WARN: return "WARN ";
        case EP_LOG_INFO: return "INFO ";
        case EP_LOG_DEBUG: return "DEBUG";
        case EP_LOG_TRACE: return "TRACE";
        default: return "??? ";
    }
}

const char* subsys_to_string(uint32_t subsys) {
    if (subsys & EP_INIT) return "INIT ";
    if (subsys & EP_DISPATCH) return "DSPT ";
    if (subsys & EP_COMBINE) return "CMBN ";
    if (subsys & EP_BUFFER) return "BUFF ";
    if (subsys & EP_NVLINK) return "NVLK ";
    if (subsys & EP_RDMA) return "RDMA ";
    if (subsys & EP_LAYOUT) return "LYOT ";
    if (subsys & EP_MEMORY) return "MEMY ";
    if (subsys & EP_STREAM) return "STRM ";
    if (subsys & EP_LOW_LATENCY) return "LLAT ";
    if (subsys & EP_SYNC) return "SYNC ";
    return "";
}

void debug_log(Level level,
               uint32_t subsys,
               const char* file,
               const char* func,
               int line,
               const char* fmt, ...) {
    if (g_log_level == EP_LOG_NONE) return;
    if (level > g_log_level) return;
    if ((subsys & g_log_mask) == 0) return;

    std::lock_guard<std::mutex> lock(g_log_mutex);

    if (!g_initialized) init(g_log_rank);

    char timestamp[32] = "";
    auto now = std::chrono::steady_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - g_start_time).count();
    int secs = ms / 1000;
    int millis = ms % 1000;
    int mins = secs / 60;
    secs = secs % 60;
    int hours = mins / 60;
    mins = mins % 60;
    snprintf(timestamp, sizeof(timestamp), "%02d:%02d:%02d.%03d", hours, mins, secs, millis);

    const char* file_name = file;
    const char* slash = strrchr(file, '/');
    if (slash) file_name = slash + 1;

    char message[2048];
    va_list args;
    va_start(args, fmt);
    vsnprintf(message, sizeof(message), fmt, args);
    va_end(args);

    char buffer[4096];
    int len = snprintf(buffer, sizeof(buffer),
                    "[%s] [%d] [%d] [%s] DEEPEP %s %s %s:%d %s\n",
                    timestamp,
                    g_log_rank >= 0 ? g_log_rank : -1,
                    getpid(),
                    level_to_string(level),
                    subsys_to_string(subsys),
                    func,
                    file_name,
                    line,
                    message);


    fwrite(buffer, 1, len, g_log_file);
    fflush(g_log_file);
}

}  // namespace log
}  // namespace deep_ep

#endif
