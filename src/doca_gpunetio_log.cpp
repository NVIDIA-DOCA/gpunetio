/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <syslog.h>
#include <time.h>
#include <stdarg.h>
#include <pthread.h>

#include "doca_gpunetio_log.hpp"

static const char *doca_gpu_log_level_strings[] = {"EMERG",   "ALERT",  "CRIT", "ERR",
                                                   "WARNING", "NOTICE", "INFO", "DEBUG"};
static const int doca_gpu_log_num_levels =
    (int)(sizeof(doca_gpu_log_level_strings) / sizeof(doca_gpu_log_level_strings[0]));

static int priv_log_level_from_env(void) {
    const char *debug_env = getenv("DOCA_GPUNETIO_LOG");
    if (debug_env == NULL) {
        return 0;
    }

    /* Accept only a whole decimal number in 0-7. On overflow strtol() returns LONG_MIN or
     * LONG_MAX, which the range check rejects before narrowing to int. */
    char *end = NULL;
    long env_log_level = strtol(debug_env, &end, 10);
    if (end == debug_env || *end != '\0' || env_log_level < 0 ||
        env_log_level >= doca_gpu_log_num_levels) {
        return 0;
    }
    return (int)env_log_level;
}

/* Cancellation cleanup handler for the stderr lock held in doca_gpu_log_print(). */
static void priv_log_unlock_stderr(void *) { funlockfile(stderr); }

void doca_gpu_log_print(int log_level, const char *file, int line, const char *func,
                        const char *fmt, ...) {
    /* Initialized once: C++ guarantees thread-safe initialization of local statics. */
    static const int cur_log_level = priv_log_level_from_env();

    /* log_level indexes doca_gpu_log_level_strings, so drop values outside of it. */
    if (log_level < 0 || log_level >= doca_gpu_log_num_levels || log_level > cur_log_level) {
        return;
    }

    /* ctime() returns a shared static buffer; ctime_r() needs at least 26 bytes. Unlike ctime(),
     * ctime_r() need not apply TZ changes, so call tzset() first as ctime() does. */
    char timestamp[26];
    time_t now = time(NULL);
    tzset();
    if (ctime_r(&now, timestamp) == NULL) {
        timestamp[0] = '\0';
    } else {
        timestamp[strcspn(timestamp, "\n")] = '\0';
    }

    va_list args;
    va_start(args, fmt);
    /* Hold the stderr lock across the three writes so concurrent records don't interleave. The
     * writes are cancellation points and stdio's own cleanup releases only its inner lock level,
     * so release ours from a cleanup handler if the thread is canceled in one of them. */
    flockfile(stderr);
    pthread_cleanup_push(priv_log_unlock_stderr, NULL);
    fprintf(stderr, "%s [%s] [%s]: %d: %s(): ", timestamp, doca_gpu_log_level_strings[log_level],
            file, line, func);
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
    pthread_cleanup_pop(1); /* funlockfile(stderr) */
    va_end(args);
}
