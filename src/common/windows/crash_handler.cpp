// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>

#include <intrin.h>
#include <windows.h>

#include <dbghelp.h>

#include "common/logging.h"
#include "common/windows/crash_handler.h"

#define LOG_CRASH(...) ::Common::Log::FmtCrashMessage(__FILE__, __LINE__, __func__, __VA_ARGS__)

// MinGW's intrin.h declares _ReturnAddress but no library defines it (undefined symbol at link);
// GCC and Clang have the builtin.
#if defined(__MINGW32__)
#define CRASH_RETURN_ADDRESS() __builtin_return_address(0)
#else
#define CRASH_RETURN_ADDRESS() _ReturnAddress()
#endif

namespace Common::Windows {
namespace {

using MiniDumpWriteDumpFn = BOOL(WINAPI*)(HANDLE, DWORD, HANDLE, MINIDUMP_TYPE,
                                          PMINIDUMP_EXCEPTION_INFORMATION,
                                          PMINIDUMP_USER_STREAM_INFORMATION,
                                          PMINIDUMP_CALLBACK_INFORMATION);
using GetThreadDescriptionFn = HRESULT(WINAPI*)(HANDLE, PWSTR*);

// Everything the handler needs is resolved at install: loading a DLL from a crashed process can
// deadlock on the loader lock.
MiniDumpWriteDumpFn write_dump{};
GetThreadDescriptionFn get_thread_description{};
LPTOP_LEVEL_EXCEPTION_FILTER previous_filter{};
wchar_t dump_path[MAX_PATH]{};
std::atomic<DWORD> reporting_thread{};

struct CodeAddress {
    char module[64];
    unsigned long long offset;
};

CodeAddress Locate(const void* address) {
    CodeAddress result{"?", reinterpret_cast<uintptr_t>(address)};
    HMODULE module{};
    char path[MAX_PATH];
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            static_cast<LPCSTR>(address), &module) ||
        GetModuleFileNameA(module, path, sizeof(path)) == 0) {
        return result;
    }
    const char* slash = std::strrchr(path, '\\');
    std::snprintf(result.module, sizeof(result.module), "%s", slash ? slash + 1 : path);
    result.offset -= reinterpret_cast<uintptr_t>(module);
    return result;
}

#if defined(_M_X64) || defined(__x86_64__)
// Copies this process's memory, or returns false where a plain read would fault.
bool ReadSafe(uintptr_t address, void* out, std::size_t size) {
    SIZE_T read{};
    return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(address), out, size,
                             &read) &&
           read == size;
}

// Whether `address` is where a call returns to: the bytes before it are a call instruction.
bool FollowsCall(uintptr_t address) {
    std::uint8_t code[7];
    if (!ReadSafe(address - sizeof(code), code, sizeof(code))) {
        return false;
    }
    if (code[2] == 0xe8) { // call rel32
        return true;
    }
    // call through a register or memory: FF /2, whose ff byte is 2, 3, 4, 6 or 7 bytes back.
    for (const std::size_t length : {2, 3, 4, 6, 7}) {
        const std::uint8_t* const at = code + sizeof(code) - length;
        if (at[0] == 0xff && (at[1] & 0x38) == 0x10) {
            return true;
        }
    }
    return false;
}

// The stack walk above ends at a driver function that has no unwind data, which hides who called
// it. This logs what is left to tell: the registers, the code at the fault, and the return
// addresses still on the stack. Those can include leftovers of earlier calls, so they are possible
// callers, nearest first. Module names and offsets only: no paths and no stack contents.
void LogFaultContext(const CONTEXT& context) {
    LOG_CRASH("Host crash: rax={:#x} rbx={:#x} rcx={:#x} rdx={:#x} rsi={:#x} rdi={:#x} rbp={:#x} "
              "rsp={:#x} r8={:#x} r9={:#x} r10={:#x} r11={:#x} r12={:#x} r13={:#x} r14={:#x} "
              "r15={:#x}",
              context.Rax, context.Rbx, context.Rcx, context.Rdx, context.Rsi, context.Rdi,
              context.Rbp, context.Rsp, context.R8, context.R9, context.R10, context.R11,
              context.R12, context.R13, context.R14, context.R15);

    std::uint8_t code[32];
    if (ReadSafe(context.Rip - 16, code, sizeof(code))) {
        char text[sizeof(code) * 3 + 3] = "";
        std::size_t used = 0;
        for (std::size_t i = 0; i < sizeof(code); ++i) {
            used += static_cast<std::size_t>(std::snprintf(
                text + used, sizeof(text) - used, i == 16 ? " |%02x" : " %02x", code[i]));
        }
        LOG_CRASH("Host crash: code from rip-16:{}", text);
    }

    constexpr std::size_t MaxSlots = 4096; // 32 KiB of stack
    constexpr int MaxCallers = 40;
    constexpr int MaxOtherCallers = 24; // The rest is kept for our own code, further up
    const void* const own_module = GetModuleHandleW(nullptr);
    const auto stack_end =
        reinterpret_cast<uintptr_t>(reinterpret_cast<const NT_TIB*>(NtCurrentTeb())->StackBase);
    char callers[2048] = "";
    std::size_t used = 0;
    int printed = 0;
    uintptr_t slot = context.Rsp & ~uintptr_t{7};
    for (std::size_t i = 0; i < MaxSlots && slot < stack_end && printed < MaxCallers;
         ++i, slot += sizeof(uintptr_t)) {
        uintptr_t value{};
        if (!ReadSafe(slot, &value, sizeof(value))) {
            break;
        }
        MEMORY_BASIC_INFORMATION memory{};
        constexpr DWORD Executable = PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE |
                                     PAGE_EXECUTE_WRITECOPY;
        if (value < 0x10000 ||
            VirtualQuery(reinterpret_cast<const void*>(value), &memory, sizeof(memory)) == 0 ||
            memory.Type != MEM_IMAGE || (memory.Protect & Executable) == 0 ||
            (printed >= MaxOtherCallers && memory.AllocationBase != own_module) ||
            !FollowsCall(value)) {
            continue;
        }
        const CodeAddress caller = Locate(reinterpret_cast<const void*>(value));
        const int written = std::snprintf(callers + used, sizeof(callers) - used, " %s+%#llx",
                                          caller.module, caller.offset);
        if (written < 0 || used + static_cast<std::size_t>(written) >= sizeof(callers)) {
            break;
        }
        used += static_cast<std::size_t>(written);
        ++printed;
    }
    LOG_CRASH("Host crash: possible callers from the raw stack:{}", callers);
}
#endif

// `fail_fast` names a failure that ends in a fail-fast (abort() or a CRT invalid-parameter
// failure), and is null for an unhandled exception.
void Report(EXCEPTION_POINTERS* pointers, const char* fail_fast) {
    // Called on the crashed thread's stack, which the dispatcher's frames sit on top of: the
    // stack from the faulting frame on is the part after the exception address.
    void* frames[40];
    const USHORT count = RtlCaptureStackBackTrace(1, 40, frames, nullptr);
    const void* fault = pointers->ExceptionRecord->ExceptionAddress;
    const USHORT first =
        fail_fast ? 0 : static_cast<USHORT>(std::find(frames, frames + count, fault) - frames);
    char stack[1024] = "";
    std::size_t used = 0;
    for (USHORT i = first < count ? first : 0; i < count && frames[i]; ++i) {
        const CodeAddress frame = Locate(frames[i]);
        const int written = std::snprintf(stack + used, sizeof(stack) - used, " %s+%#llx",
                                          frame.module, frame.offset);
        if (written < 0 || used + static_cast<std::size_t>(written) >= sizeof(stack)) {
            break;
        }
        used += static_cast<std::size_t>(written);
    }

    char thread_name[64] = "";
    PWSTR description{};
    if (get_thread_description &&
        SUCCEEDED(get_thread_description(GetCurrentThread(), &description))) {
        WideCharToMultiByte(CP_UTF8, 0, description, -1, thread_name, sizeof(thread_name) - 1,
                            nullptr, nullptr);
        LocalFree(description);
    }

    if (!fail_fast) {
        const EXCEPTION_RECORD& record = *pointers->ExceptionRecord;
        const CodeAddress at = Locate(fault);
        LOG_CRASH("Host crash: unhandled exception {:#010x} at {}+{:#x} on thread {} \"{}\", "
                  "info {:#x} {:#x}; stack:{}",
                  record.ExceptionCode, at.module, at.offset, GetCurrentThreadId(), thread_name,
                  record.NumberParameters > 0 ? record.ExceptionInformation[0] : 0,
                  record.NumberParameters > 1 ? record.ExceptionInformation[1] : 0, stack);
#if defined(_M_X64) || defined(__x86_64__)
        LogFaultContext(*pointers->ContextRecord);
#endif
    } else {
        LOG_CRASH("Host crash: {} on thread {} \"{}\"; stack:{}", fail_fast, GetCurrentThreadId(),
                  thread_name, stack);
    }

    if (!write_dump) {
        return;
    }
    const HANDLE file = CreateFileW(dump_path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                                    FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        return;
    }
    MINIDUMP_EXCEPTION_INFORMATION information{GetCurrentThreadId(), pointers, FALSE};
    const BOOL written = write_dump(
        GetCurrentProcess(), GetCurrentProcessId(), file,
        static_cast<MINIDUMP_TYPE>(MiniDumpWithThreadInfo | MiniDumpWithUnloadedModules),
        &information, nullptr, nullptr);
    const DWORD error = written ? 0 : GetLastError();
    CloseHandle(file);
    LOG_CRASH("Host crash: minidump of process {} {} ({:#x})", GetCurrentProcessId(),
              written ? "written next to the log as eden_crash.dmp" : "failed", error);
}

// Reports a fail-fast. The dump gets the context that RtlCaptureContext captures here, as a
// 0xC0000409 exception at `address`, the C runtime's call into the handler. A debugger walks from
// here up through the C runtime frames to the failing caller.
void ReportFailFast(const char* failure, void* address) {
    CONTEXT context{};
    RtlCaptureContext(&context);
    EXCEPTION_RECORD record{};
    record.ExceptionCode = 0xC0000409; // What the fail-fast reports next.
    record.ExceptionAddress = address;
    EXCEPTION_POINTERS pointers{&record, &context};
    Report(&pointers, failure);
}

// Only the first thread to crash reports. A second one waits a while for it to end the process,
// then falls through to the previous handling, so a report stuck on a lock the second thread
// holds cannot hang the process. A crash inside the report falls through at once.
bool BeginReport() {
    DWORD expected = 0;
    const DWORD self = GetCurrentThreadId();
    if (reporting_thread.compare_exchange_strong(expected, self)) {
        return true;
    }
    if (expected != self) {
        Sleep(10000);
    }
    return false;
}

LONG WINAPI OnUnhandledException(EXCEPTION_POINTERS* pointers) {
    if (BeginReport()) {
        Report(pointers, nullptr);
    }
    return previous_filter ? previous_filter(pointers) : EXCEPTION_CONTINUE_SEARCH;
}

// std::terminate (an uncaught C++ exception, also on a noexcept thread entry) and failed fatal
// asserts end in abort(), which the C runtime turns into a fail-fast that skips the filter above.
void OnAbort(int) {
    if (BeginReport()) {
        ReportFailFast("abort()", CRASH_RETURN_ADDRESS());
    }
}

// A CRT function given an invalid parameter (a bad file descriptor or a null format string, for
// example) also fail-fasts and skips the filter.
void OnInvalidParameter(const wchar_t* expression, const wchar_t* function, const wchar_t* file,
                        unsigned int line, std::uintptr_t reserved) {
    if (BeginReport()) {
        ReportFailFast("CRT invalid-parameter failure", CRASH_RETURN_ADDRESS());
    }
    // What the C runtime does without a handler.
    _invoke_watson(expression, function, file, line, reserved);
}

} // Anonymous namespace

void InstallCrashHandler(const std::filesystem::path& dump_directory) {
    const std::wstring path = (dump_directory / "eden_crash.dmp").wstring();
    if (path.size() < MAX_PATH) {
        std::wmemcpy(dump_path, path.c_str(), path.size() + 1);
        if (const HMODULE dbghelp = LoadLibraryW(L"dbghelp.dll")) {
            write_dump = reinterpret_cast<MiniDumpWriteDumpFn>(
                reinterpret_cast<void*>(GetProcAddress(dbghelp, "MiniDumpWriteDump")));
        }
    }
    get_thread_description = reinterpret_cast<GetThreadDescriptionFn>(reinterpret_cast<void*>(
        GetProcAddress(GetModuleHandleW(L"KernelBase.dll"), "GetThreadDescription")));
    previous_filter = SetUnhandledExceptionFilter(OnUnhandledException);
    std::signal(SIGABRT, OnAbort);
    _set_invalid_parameter_handler(OnInvalidParameter);
}

} // namespace Common::Windows
