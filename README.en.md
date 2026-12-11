<!--
# SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: 2018 yuzu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
-->



<p align="center">
  <img src="lichii-dusk.png" width="400" alt="Lichii Duskbloods">
</p>

<h1 align="center">Lichii for The Duskbloods (Network Test)</h1>

<h3 align="center">
   <a href="README.md">Arabic</a> &nbsp;|&nbsp; <a href="README.en.md">English</a>
</h3>

<p align="center">
  <a href="https://discord.gg/gVYjtxh6m3">
    <img src="https://img.shields.io/badge/Discord-Community%20%26%20Beta%20Testing-5865F2?logo=discord&logoColor=white&style=for-the-badge" alt="Discord">
  </a>
</p>

<br>

## Maintainers:
[Mr-Tb](https://github.com/Mr-Tb)(Founder)
<br>
[NKrN2](https://github.com/NKrN2)
<br>
[Nameless](https://github.com/Nameless-p1q8)

<br>

> **🤝 Online multiplayer is live on Discord (direct build support coming soon):** You can already play online with other players through the **[Discord server](https://discord.gg/gVYjtxh6m3)**. We've teamed up and are working closely with their team so our standalone builds work with it directly in upcoming updates — join the server for online matches, beta test builds, and updates.

**A fork of [zortos293/Lichii](https://github.com/zortos293/Lichii) (nx2), tuned to run *The Duskbloods Network Test* (`0400D1D02399A000`) on Windows** through the [playDB-CNT](https://github.com/sikoGD/playDB-CNT) launcher.

> Not affiliated with Nintendo or FromSoftware. No games, keys or firmware are included; use only files you have legally dumped yourself.



## Download (two separate files)

1. **The emulator:** **[Download v4.6 (`Lichii-Duskbloods.zip`)](https://github.com/BuildCraft-Team/lichii-dusk/releases/tag/duskbloods-v4.6)** — ([all releases](https://github.com/BuildCraft-Team/lichii-dusk/releases))
2. **The launcher (required, separate):** **[Download `Play.Duskbloods.exe`](https://github.com/sikoGD/playDB-CNT/releases/latest)** and put it next to `lichii.exe`.
3. **Support & beta testing:** **[Join the Community Discord](https://discord.gg/gVYjtxh6m3)** for support, beta test builds, and bug reports.

> **🛡️ Windows Defender warning (false positive):** Defender may block the launcher as something like `Trojan:Win32/Wacatac.B!ml`, because it is a Python program packed with PyInstaller and not digitally signed (its code is open in [playDB-CNT](https://github.com/sikoGD/playDB-CNT), and Lichii's own files are clean). To restore it: **Windows Security > Virus & threat protection > Protection history**, pick the file, then **Actions > Allow / Restore**.

> **🔄 The repo moved to `BuildCraft-Team`:** on **v4.2 or older**, download the latest version by hand once (extract it into a new folder, copy your old `user` folder into it, and pick the new `lichii.exe` in the launcher). From `v4.2.1` on, Lichii updates itself.

---

## Installation and launcher setup

**Requirements:** Windows 10/11 (64-bit), a Vulkan 1.3 GPU (NVIDIA recommended; AMD and GTX 10-series fixes included in v4.6), `prod.keys` and `title.keys`, a Switch 2 firmware dump (tested with 23.0.1), and your copy of the game.

1. **Extract** `Lichii-Duskbloods.zip` to a short path like `C:\Games\Lichii-Duskbloods\`, and keep the `user` folder next to `lichii.exe`.
2. **Keys and firmware:** copy the keys into `user\keys\` (or use **Tools > Install Decryption Keys**). Then start `lichii.exe`, install the firmware from **Tools > Install Firmware**, and close it (this creates the settings files).
3. **Set up `Play.Duskbloods.exe`:** put it next to `lichii.exe` and run it:
   - **Setup > Game:** pick the game folder (the one with `base\exefs\main`) or a `.nup` file.
   - **Setup > Emulator:** pick this build's `lichii.exe`. **Do not press Patch** (online support is built in).
   - **Online:** keep **Just me** (no Firewall change needed; friends' rooms don't start matches yet).
   - **Mods (1.5.0+):** keep **Bot Match** and **CPU player names** on, and turn off the experimental mods.
4. **Play:** press **Start game** and keep the launcher open. *(Always start the game from the launcher, and do not edit `launcher_settings.json` by hand.)*

---

## Performance, resolution, DLSS and Frame Generation

### 1) Resolution (the game draws 1108×624, then DLSS or FSR 3.1 upscales it)
- **`1x`:** weak GPUs and laptops (RTX 2060/3050).
- **`1.5x` (recommended):** RTX 3060 class and up, on 1080p and 1440p monitors.
- **`2x`:** high-end GPUs (RTX 4070 / 5070 Ti+) at 1440p *(avoid it on mid-range cards)*.

### 2) NVIDIA DLSS (optional, RTX cards; other GPUs use FSR 3.1 automatically)
Open **Emulation > Configure > Graphics**, tick **NVIDIA DLSS**, press **Download from NVIDIA** (or put the four Streamline 2.14.16 files in `user\streamline\`), then restart the emulator once. Press **F7** in game to switch modes (**Quality** recommended).

### 3) Frame Generation (optional — new in v4.6)
Enable Frame Generation in **Emulation > Configure > Graphics**:
- **Lichii Optical Flow (default):** works out of the box on all GPUs (NVIDIA / AMD / Intel, SDR & HDR) with minimal base-FPS cost, using *The Duskbloods*' real motion vectors and depth in `v4.6`.
- **FlyHigh:** higher visual quality for strong GPUs (RTX / RDNA 3+, or at `1x` resolution); click **Download** once in Graphics settings to fetch the model *(SDR only)*.
- **Lossless Scaling (LSFG):** also supported *(NVIDIA DLSS Frame Generation is not supported for this game yet)*.

> **Recommended settings are preset in the zip:** `Resolution: 1x`, `Anti-aliasing: None`, `GPU Mode: Fast`, `Async shaders: On`, `VSync: Mailbox`, `Async presentation: Off`, `Filter: Bilinear`, `Error applet: HLE`, `Docked: On`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| **Stuck at start / "checking save data" / asks to be online** | Start from `Play.Duskbloods.exe`, try once more after the first extraction, turn off **Host redirect** in Lichii's Network settings, choose **Just me**, and check the launcher log has no red lines (`Port 18443` or missing keys). Edited `launcher_settings.json` by hand? Delete it. |
| **Error `2321-4992`** | The launcher is starting an older Lichii — pick the new `lichii.exe` in the Setup tab. |
| **Error `2153-0513`** | Corrupted save — move the save folder in `user\nand\user\save\` aside and start again. |
| **Black screen after updating / loading** | Delete `user\cache\shader\` after updating, or restart the game. *(The first start stutters a little while shaders rebuild.)* |
| **Vanishing textures / flicker / wrong lighting** | Try **GPU accuracy: High** with **DMA accuracy: Unsafe**, or in `nx2_switches.txt` remove the `#` before: `EDEN_NX2_SYNC_SUBMIT=1` and `EDEN_NX2_SYNC_SUBMIT_LAG=8` (`4` entry, `8` mid-range, `12` high-end GPUs), `EDEN_NX2_SELECTIVE_READ_TRAPS=0` (lighting and shadow flicker), `EDEN_NX2_FRAMES_AHEAD=0` (flicker and broken geometry), or `EDEN_NX2_DUSK_LOADED_REBASE=0` (lighting). Close browsers if RAM is full. |
| **No DLSS / missing DLL errors** | DLSS needs an RTX card and NVIDIA's files in `user\streamline\`. For DLL errors, extract the whole zip and don't run it from inside the ZIP. |

**Reporting a problem:** close the game and send `user\log\eden_log.txt` (or the newest folder in `user\duskbloods_test\runs\` for launcher problems) in our **[Discord server](https://discord.gg/gVYjtxh6m3)** or via **[GitHub Issues](https://github.com/BuildCraft-Team/lichii-dusk/issues)**.

---

## Automatic updates (from v4.2.1 on)

When the status bar shows **"vX is available — press Stop to install"**, choose **Emulation > Stop** (not the X button), then **Install**, and start again from the launcher. Updates keep the `user` folder and `nx2_switches.txt`. To undo: **Help > Roll Back to the Previous Version**. To check by hand: **Help > Check for Updates**.

---

## Highlights of v4.6

Updated to the latest upstream [zortos293/Lichii](https://github.com/zortos293/Lichii) ([`build-457`](https://github.com/zortos293/Lichii/releases/tag/build-457)), bringing new features and fixes for The Duskbloods, including:

- Two new Frame Generation engines: **FlyHigh** and **Lichii Optical Flow** (replacing the old FSR 3), alongside **Lossless Scaling (LSFG)** *(NVIDIA DLSS Frame Generation is not supported for this game yet)*
- GPU fixes (specifically **GTX 10-series** and **AMD** cards), lower VRAM usage, and out-of-memory recovery instead of sudden crashes
- Improvements to **HDR**, audio, networking, shaders, save-file safety to protect against corruption, and lower idle CPU usage when no game is running

Along with our `v4.6` fork improvements:

- Better performance and smoother frame pacing over `v4.5`; in our paired heavy-scene testing we measured **+3% to +7.8%** higher FPS (**~+4.5%** avg), **-3% to -6.4%** lower `P99` frametimes, and **~7–10%** lower `GPUBack` CPU load, with faster shader cache boot loading and no cache rebuild needed
- Fixed steady-state texture flicker on **GPU accuracy: Low** without needing to raise accuracy settings
- Major Frame Generation upgrades tuned for *The Duskbloods*: **Lichii Optical Flow** now uses the game's real motion vectors and depth, and **FlyHigh** uses zero-copy GPU sharing with higher stability
- **Nintendo Switch 2 Pro Controller** support over **USB** and **Bluetooth LE** with rumble and motion *(for BLE: do not pair it in Windows Bluetooth settings—just press the sync button while Lichii is open)*

---

## Building from source

Default branch [`nx2`](https://github.com/BuildCraft-Team/lichii-dusk/tree/nx2) (older versions: [`dusk-v4.5`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v4.5), [`dusk-v4.2.1`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v4.2.1), [`dusk-v3r`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v3r), [`dusk-v2`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v2), [`dusk-frizti`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-frizti)). Build with MSYS2 UCRT64 + clang, like upstream Lichii.

## Credits and license

Built on [zortos293/Lichii](https://github.com/zortos293/Lichii) and [Frizti/Lichii](https://github.com/Frizti/Lichii). License: GPL-3.0-or-later ([LICENSE.txt](LICENSE.txt)). NVIDIA DLSS runs through NVIDIA Streamline (MIT license); users download NVIDIA's files themselves. FlyHigh frame generation notices are included under `licenses/flyhigh/`.
