# Plugins

Lichii can load one native plugin (a Windows DLL or a Linux/macOS shared object). The emulator
interface consists of four hooks defined in the C header
[`src/core/plugin/lichii_plugin.h`](../src/core/plugin/lichii_plugin.h).

Nothing in it is game-, server- or service-specific. A plugin is opt-in per launch; a build with no
plugin set behaves exactly like a build without this code.

## Security and trust

- **Full in-process permissions:** A native plugin is loaded directly into the Lichii process and
  runs with the user's full operating-system permissions (filesystem, network, memory, and process
  access).
- **Interface, not a sandbox:** The four hooks in `lichii_plugin.h` describe the supported emulator
  interface, not a security sandbox or isolation boundary. Nothing prevents a loaded native library
  from executing arbitrary code or accessing anything the user can access.
- **Same trust level as an executable:** Treat setting `EDEN_NX2_PLUGIN` with the same trust level
  as running an executable directly. Only load plugins from sources you trust.
- **Loading safeguards:** To prevent untrusted files or search paths from silently injecting a
  plugin:
  - `EDEN_NX2_PLUGIN` is read only from the real process environment and is explicitly ignored in
    `nx2_switches.txt` (both app-adjacent and user-config copies).
  - The path must be an absolute, canonical, local regular file. Empty paths, relative paths,
    UNC/network paths (`\\server\share`, `\\?\UNC\...`), and device paths (`\\.\...`) are refused.
  - On Windows, the variable is read via the Unicode Win32 API (`GetEnvironmentVariableW`) and DLL
    dependency lookup is restricted to the plugin's own directory and `System32`
    (`LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32`).

## Loading

```
set EDEN_NX2_PLUGIN=C:\path\to\my_plugin.dll
lichii.exe
```

- The variable is read once, when the first title is loaded (`System::Load`), so its log lines go to
  `lichii_log.txt`.
- The library must export `lichii_plugin_init` (`LICHII_PLUGIN_INIT_SYMBOL`). The emulator passes a
  `LichiiHost` and gets back the plugin's `LichiiPlugin`, or null if the plugin declines.
- Every outcome is one log line of class `Plugin`:
  - `Plugin: loaded <name> <version> from <path> (ABI 1.0, emulator ABI 1.0; hooks: module instruction socket)`
  - `Plugin: refused <path>: <reason>`. Reasons include: library not found, no init symbol, init
    returned null, a struct too small, or ABI major mismatch. After a refusal the emulator runs as
    if the variable were unset.
- The plugin stays loaded until the `System` is destroyed. `Unload()` stops new callbacks from
  entering, waits for all in-flight callbacks to finish, calls the plugin's `shutdown` callback,
  clears hook state, and unloads the library.

## The four parts

| # | Part | Called | What the plugin can do |
|---|---|---|---|
| 1 | Loader | once | handshake, log through `LichiiHost::log` |
| 2 | `on_module_load` | for every NSO the loader maps (rtld, main, sdk, subsdk*) | see program id, module name, **build id**, base, size; register instruction hooks |
| 3 | `on_instruction` | when the guest reaches a registered address | read/write X0-X30, SP, PC, V0-V31, guest memory, tick counter; return HANDLED or NOT_HANDLED |
| 4 | `on_socket` | connect, bind, sendto, receive, getsockname, nifm's own-address query, close | rewrite the IPv4 address/port, drop or refuse a datagram/connect, put up to 256 bytes in front of a TCP stream |

### Instruction hooks

- Hooks are registered with `LichiiHost::hook_instruction(process, address, expected_word, cookie)`,
  and only from inside `on_module_load`. That way a plugin hooks the exact build it was written for:
  check the build id first.
- Guest memory is never modified. When dynarmic fetches code at a hooked address, `MemoryReadCode`
  returns a `BRK #0x4c50` instead of the real word, but only while the real word equals
  `expected_word`. If it doesn't (a different build, or self-modifying code), the real word is used
  and one warning is logged.
- When `on_instruction` runs, the replaced instruction has **not** executed and PC = address + 4.
  The plugin can:
  - leave PC there, emulating the replaced word itself if it matters;
  - `set_pc` elsewhere, e.g. to X30 to return from a function;
  - return NOT_HANDLED, so the BRK goes to the normal guest-breakpoint path.
- Hooks belong to the process. When a process is reloaded at the same or a lower base, its earlier
  hooks are dropped.

### Socket hook

- The emulator presents IPv4 addresses, including IPv4-mapped IPv6, in host-order ports.
- `OWN_ADDRESS` lets a plugin change the address `nifm` reports as the console's own.
- `CLOSE` tells it a socket id is no longer valid.
- A CONNECT on a stream socket may set `prologue` bytes. The emulator sends them before the guest's
  first send on that socket.

## Cost when no plugin is set

| Site | Unset cost |
|---|---|
| `Loader::AppLoader_NSO` | one `if (Plugin::Loaded())` per module |
| `DynarmicCallbacks64::MemoryReadCode` | one `if (Plugin::Loaded())` per code fetch (only when the JIT translates a block, not per executed instruction) |
| `DynarmicCallbacks64::ExceptionRaised` | one null-pointer test, only on exceptions |
| `Network::Socket` calls | one `if (Plugin::Loaded())` per call; no allocations |
| `nifm` own address | one `if` |

`Plugin::Loaded()` is a read of one global pointer.

## Versioning

- `LICHII_PLUGIN_ABI_MAJOR` changes on any incompatible change. The loader then refuses older
  plugins with a log line, and the emulator keeps working.
- `LICHII_PLUGIN_ABI_MINOR` grows when fields are appended to the end of a struct. Every struct
  starts with `struct_size`, and each side reads only `min(own size, other size)`, so an older
  plugin keeps working on a newer emulator and the other way round.
- An upstream rebase that moves dynarmic, the loader or the socket layer only has to keep the four
  call sites. Plugins are not tied to any emulator-internal type.

## Threads

- `on_module_load` runs on the loader thread.
- `on_instruction` runs on the guest CPU thread that hit the hook (several at once with multicore).
- `on_socket` runs on the service thread making the socket call.

The plugin synchronises its own state.

## Example

[`tools/plugin_example`](../tools/plugin_example) is a ~60-line C plugin that logs every module with
its build id and the first socket events, and changes nothing:

```
cmake -S tools/plugin_example -B build-plugin-example
cmake --build build-plugin-example
set EDEN_NX2_PLUGIN=%CD%\build-plugin-example\Release\example_plugin.dll
```
