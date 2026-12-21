// SPDX-FileCopyrightText: Copyright 2026 Lichii-Dusk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Lichii plugin ABI (C). A plugin is one DLL / shared object named by the environment variable
// EDEN_NX2_PLUGIN. Unset: nothing is loaded and every hook below costs one null-pointer branch.
//
// Exactly four things, nothing game- or server-specific:
//   1. the loader (EDEN_NX2_PLUGIN, versioned handshake, refusals logged in lichii_log.txt)
//   2. on_module_load    - every NSO module the loader maps, with its build id
//   3. on_instruction    - a guest instruction hook: the plugin registers an A64 address (with the
//                          word it expects there); the JIT executes a BRK instead and the plugin is
//                          called with access to the CPU state
//   4. on_socket         - the guest's socket addresses (connect / bind / sendto / receive /
//                          names / the console's own address), with an optional connect prologue
//
// Versioning: LICHII_PLUGIN_ABI_MAJOR changes on any incompatible change; the loader refuses a
// plugin built for another major (one log line, the emulator runs as if no plugin were set).
// MINOR grows by appending fields at the end of a struct; every struct starts with struct_size,
// so both sides read only what the other side has.
//
// Threads: on_module_load runs on the loader thread; on_instruction on the guest CPU thread that
// hit the hook (several at once with multicore); on_socket on the service thread doing the call.
// The plugin synchronises its own state.

#ifndef LICHII_PLUGIN_H
#define LICHII_PLUGIN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LICHII_PLUGIN_ABI_MAJOR 1u
#define LICHII_PLUGIN_ABI_MINOR 0u

#if defined(_WIN32)
#define LICHII_PLUGIN_EXPORT __declspec(dllexport)
#else
#define LICHII_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

/// Name of the one symbol a plugin exports (see LichiiPluginInitFn).
#define LICHII_PLUGIN_INIT_SYMBOL "lichii_plugin_init"

enum LichiiLogLevel {
    LICHII_LOG_DEBUG = 0,
    LICHII_LOG_INFO = 1,
    LICHII_LOG_WARNING = 2,
    LICHII_LOG_ERROR = 3,
};

// ---- the guest CPU, valid only during on_instruction ------------------------------------------

typedef struct LichiiCpu {
    uint32_t struct_size;
    void* opaque; /* pass back as the first argument of every function below */
    uint64_t (*get_x)(void* opaque, uint32_t index); /* X0..X30 */
    void (*set_x)(void* opaque, uint32_t index, uint64_t value);
    uint64_t (*get_sp)(void* opaque);
    void (*set_sp)(void* opaque, uint64_t value);
    uint64_t (*get_pc)(void* opaque);
    void (*set_pc)(void* opaque, uint64_t value);
    void (*get_v)(void* opaque, uint32_t index, uint64_t out[2]); /* V0..V31, low word first */
    void (*set_v)(void* opaque, uint32_t index, const uint64_t value[2]);
    /* Guest virtual memory of the hooked process. 0 = done, -1 = range not mapped (nothing copied). */
    int32_t (*read)(void* opaque, uint64_t address, void* out, uint64_t size);
    int32_t (*write)(void* opaque, uint64_t address, const void* data, uint64_t size);
    /* The guest's counter-timer ticks (CNTPCT_EL0) now. */
    uint64_t (*ticks)(void* opaque);
} LichiiCpu;

// ---- what the emulator gives the plugin ---------------------------------------------------------

typedef struct LichiiHost {
    uint32_t struct_size;
    uint32_t abi_major;
    uint32_t abi_minor;
    const char* emulator_version; /* build string, informational */
    /* One line into the emulator log (lichii_log.txt), class "Plugin". */
    void (*log)(uint32_t level, const char* message);
    /* Registers an instruction hook in `process` (from LichiiModule) at the A64 address `address`.
       The hook is served only while the guest word there equals `expected_word` (else the JIT gets
       the real word and a warning is logged once). `cookie` is handed back to on_instruction.
       Allowed only inside on_module_load; returns 0, or -1 (outside on_module_load, misaligned,
       not an A64 process). */
    int32_t (*hook_instruction)(uint64_t process, uint64_t address, uint32_t expected_word,
                                uint64_t cookie);
} LichiiHost;

// ---- hook 2: module load ----------------------------------------------------------------------

typedef struct LichiiModule {
    uint32_t struct_size;
    uint64_t process;     /* opaque process handle, stable for the process' life */
    uint64_t program_id;
    const char* name;     /* "rtld", "main", "sdk", "subsdk0" ... */
    uint8_t build_id[32]; /* as in the NSO header */
    uint64_t base;        /* load address */
    uint64_t size;        /* image size */
    uint32_t is_64bit;    /* instruction hooks need 1 */
} LichiiModule;

// ---- hook 3: guest instruction ------------------------------------------------------------------

enum LichiiInstructionResult {
    LICHII_INSTRUCTION_NOT_HANDLED = 0, /* the emulator treats the BRK as a normal guest breakpoint */
    LICHII_INSTRUCTION_HANDLED = 1,     /* execution resumes at the CPU's PC (see below) */
};

/* When this runs the replaced instruction has NOT been executed and PC = address + 4. Leaving PC
   there skips the original word (the plugin emulates it if it matters, e.g. writes the register a
   MOVZ would have written); set_pc goes elsewhere (e.g. to X30 to return from the function). */

// ---- hook 4: sockets --------------------------------------------------------------------------

enum LichiiSocketOp {
    LICHII_SOCKET_CONNECT = 1,     /* in/out address: where the guest connects; prologue allowed */
    LICHII_SOCKET_BIND = 2,        /* in/out address: the local address the guest binds */
    LICHII_SOCKET_SEND_TO = 3,     /* in/out address: datagram destination */
    LICHII_SOCKET_RECEIVED = 4,    /* in/out address: source of a received datagram / the peer name */
    LICHII_SOCKET_LOCAL_NAME = 5,  /* in/out address: what getsockname reports to the guest */
    LICHII_SOCKET_OWN_ADDRESS = 6, /* in/out address (port 0): the console's own IPv4 as nifm reports it; socket = 0 */
    LICHII_SOCKET_CLOSE = 7,       /* the socket is closed; address unused */
};

enum LichiiSocketResult {
    LICHII_SOCKET_CONTINUE = 0, /* go on with the (possibly rewritten) address */
    LICHII_SOCKET_DROP = 1,     /* SEND_TO only: report the datagram as sent, send nothing */
    LICHII_SOCKET_REFUSE = 2,   /* CONNECT / SEND_TO: fail with NETUNREACH */
};

#define LICHII_SOCKET_PROLOGUE_MAX 256u

typedef struct LichiiSocketEvent {
    uint32_t struct_size;
    uint32_t op;        /* LichiiSocketOp */
    uint64_t socket;    /* opaque socket id, stable until LICHII_SOCKET_CLOSE */
    uint32_t is_stream; /* 1 = TCP, 0 = UDP */
    uint8_t ip[4];      /* IPv4 (IPv4-mapped IPv6 addresses are presented as IPv4) */
    uint16_t port;      /* host order */
    /* CONNECT on a stream socket only: bytes the emulator sends before the guest's first byte. */
    uint32_t prologue_size;
    uint8_t prologue[LICHII_SOCKET_PROLOGUE_MAX];
} LichiiSocketEvent;

// ---- what the plugin gives the emulator -------------------------------------------------------

typedef struct LichiiPlugin {
    uint32_t struct_size;
    uint32_t abi_major; /* must be LICHII_PLUGIN_ABI_MAJOR */
    uint32_t abi_minor;
    const char* name;    /* for the log line */
    const char* version; /* for the log line */
    void (*shutdown)(void);                                  /* may be null */
    void (*on_module_load)(const LichiiModule* module);      /* may be null */
    int32_t (*on_instruction)(const LichiiCpu* cpu, uint64_t process, uint64_t address,
                              uint64_t cookie);              /* may be null */
    int32_t (*on_socket)(LichiiSocketEvent* event);          /* may be null */
} LichiiPlugin;

/* The plugin's only export. `host` stays valid until shutdown. Returns the plugin's own
   LichiiPlugin (static storage, valid until shutdown), or null to decline loading. The emulator
   reads at most min(its own sizeof(LichiiPlugin), returned->struct_size) bytes of it; fields a
   shorter struct does not have count as null. */
typedef const LichiiPlugin* (*LichiiPluginInitFn)(const LichiiHost* host);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LICHII_PLUGIN_H */
