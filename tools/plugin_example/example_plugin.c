// SPDX-FileCopyrightText: Copyright 2026 Lichii-Dusk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Minimal Lichii plugin (src/core/plugin/lichii_plugin.h): logs every module with its build id
// and the first socket events, and changes nothing. Build it with the CMakeLists.txt beside it,
// then start Lichii with EDEN_NX2_PLUGIN=<path to the built library>.

#include <stdio.h>
#include <string.h>

#include "core/plugin/lichii_plugin.h"

static const LichiiHost* g_host;
static int g_socket_events;

static void Log(const char* text) {
    g_host->log(LICHII_LOG_INFO, text);
}

static void OnModuleLoad(const LichiiModule* module) {
    char hex[2 * 20 + 1];
    for (int i = 0; i < 20; ++i) {
        snprintf(hex + 2 * i, 3, "%02X", module->build_id[i]);
    }
    char line[256];
    snprintf(line, sizeof(line), "example plugin: program %016llX module %s build %s at %#llx",
             (unsigned long long)module->program_id, module->name, hex,
             (unsigned long long)module->base);
    Log(line);
}

static int32_t OnSocket(LichiiSocketEvent* event) {
    if (g_socket_events < 8) {
        ++g_socket_events;
        char line[160];
        snprintf(line, sizeof(line), "example plugin: socket op %u %s %u.%u.%u.%u:%u", event->op,
                 event->is_stream ? "tcp" : "udp", event->ip[0], event->ip[1], event->ip[2],
                 event->ip[3], event->port);
        Log(line);
    }
    return LICHII_SOCKET_CONTINUE;
}

static void Shutdown(void) {
    Log("example plugin: shutdown");
}

static const LichiiPlugin g_plugin = {
    .struct_size = sizeof(LichiiPlugin),
    .abi_major = LICHII_PLUGIN_ABI_MAJOR,
    .abi_minor = LICHII_PLUGIN_ABI_MINOR,
    .name = "example",
    .version = "1",
    .shutdown = Shutdown,
    .on_module_load = OnModuleLoad,
    .on_instruction = NULL,
    .on_socket = OnSocket,
};

LICHII_PLUGIN_EXPORT const LichiiPlugin* lichii_plugin_init(const LichiiHost* host) {
    if (host == NULL || host->struct_size < sizeof(LichiiHost) || host->abi_major != LICHII_PLUGIN_ABI_MAJOR) {
        return NULL;
    }
    g_host = host;
    return &g_plugin;
}
