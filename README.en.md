<!--
# SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: 2018 yuzu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
-->

# Lichii for The Duskbloods (Network Test)

<p align="center">
  <img src="lichii-dusk.png" width="400" alt="Lichii Duskbloods">
</p>

<p align="center">
  <a href="README.md">Arabic</a> | <a href="README.en.md">English</a>
</p>

### ⚠️ Launcher not included: [download it here](https://github.com/sikoGD/playDB-CNT/releases/latest)

**This is a fork of [zortos293/Lichii](https://github.com/zortos293/Lichii) (nx2, newest upstream after build 341), tuned to run *The Duskbloods Network Test* (program `0400D1D02399A000`) on Windows PCs.**
It pairs with the [playDB-CNT](https://github.com/sikoGD/playDB-CNT) launcher, which provides the local network-test servers the game needs to get in-game. The launcher is a separate download: see the two boxes below.

> Not affiliated with Nintendo, FromSoftware or the upstream projects. No games, keys or firmware are included. Use only files you have legally dumped yourself.

⚠️ The launcher is NOT in the zip: download it separately
 ➡️ [Download `Play.Duskbloods.exe` from the playDB-CNT releases](https://github.com/sikoGD/playDB-CNT/releases/latest)

Put `Play.Duskbloods.exe` in the same folder as `lichii.exe`, then follow [Launcher setup](#launcher-setup).

**This repo moved to BuildCraft-Team.** On v4.1 or v4.2? Their updater can't follow the move and says you are up to date. Download [v4.2.1](https://github.com/BuildCraft-Team/lichii-dusk/releases/tag/duskbloods-v4.2.1) by hand once: extract it into a new folder, copy your old `user` folder into it, and pick the new `lichii.exe` in the launcher's Setup tab. From v4.2.1 on, Lichii updates itself again.

## What's new in v4.2

- **Faster, smoother matches:** the game used to wait for the emulator after each of its ~24 GPU submits per frame. Now it waits only when the emulator falls more than 8 submits behind, so the GPU stays busy and the game runs a frame ahead again. On an RTX 3060 at 1.5x the game waits 6 ms instead of 13 ms per frame; faster GPUs that were held back by this wait gain the most.
- **Less overhead:** the stutter trace and per-pass GPU timing (diagnostics) are off by default.
- **Upstream fixes:** a 512 MiB cap on the game's graphics table buffer, CPU writes that raced the GPU's page tracking are no longer lost, the fog/brightness readback fix, retired textures kept until the GPU is done with them, invalid shader IDs no longer reach the driver, and a JIT rounding fix from Fritchii.
- **Updating from v4.1:** download v4.2.1 by hand once (see the note above); after that Lichii updates itself: see [Updating through the launcher](#updating-through-the-launcher).

## Tune v4.2 for your GPU: `EDEN_NX2_SYNC_SUBMIT_LAG` in `nx2_switches.txt`

**Where:** it is a line in the file **`nx2_switches.txt`**, in your Lichii folder next to `lichii.exe` (the same folder as `Play.Duskbloods.exe`).

The number is how far the game may run ahead of the emulator. **Higher = more fps on strong GPUs, but textures may blink on and off. Lower = no blinking, a little slower.**

| Your GPU | Value | Why |
|---|---|---|
| Laptops and entry cards (GTX 1650/1660, RTX 2060/3050, RX 6500–6600, Arc A380–A580) | **4** | The GPU is the limit anyway: same fps, no blinking |
| Mid-range (RTX 3060–4060 Ti, RX 6700–7700, Arc A750/A770/B580) | **8** (default) | Tested on an RTX 3060: frame ahead kept, blinking barely noticeable |
| High-end (RTX 4070 and up, RX 7800 XT and up, RX 9070) | **12**, or `EDEN_NX2_SYNC_SUBMIT=0` for maximum fps | The wait was what held these back. Textures blink? Go back to 8 |

**How to change it:** open `nx2_switches.txt` (next to `lichii.exe`) in Notepad, add the line `EDEN_NX2_SYNC_SUBMIT_LAG=4` (or 12), save, and start the game again. Delete the line to go back to 8.

## What's new in v4.1

- **Updates itself:** when a new version is out, Lichii offers it and one click installs it, checked against GitHub's SHA-256 checksum. Never during a match: it waits until you press **Stop**. Started from the launcher, it closes after installing; start the game again from `Play.Duskbloods.exe`. **Help > Roll Back to the Previous Version** undoes an update. Your `user` folder, `nx2_switches.txt` and the launcher are never touched.
- **AMD match crash fixed:** matches no longer crash with a lost GPU device (`0xbeefdeadb000`) on AMD cards (tested on an RX 9070 XT). The fix comes from upstream pull request #2125, plus two of our own GPU binding fixes.
- **Tuned switches are built into `lichii.exe`**, so they update with it. `nx2_switches.txt` is now for troubleshooting only: a line there overrides a default, and `NAME=0` turns one off.

## What's new in v4

- **Rebased on the newest zortos293/Lichii nx2** (after build 341; v3 was build 177): hundreds of upstream fixes, and fewer shader freezes (a draw whose shader is still building waits at most 8 ms, then shows a frame later).
- **Much faster lighting:** the game's lighting shader, the heaviest part of each frame, now reads its light data directly instead of searching every buffer for it. Our own fix, for every GPU. At 2x on an RTX 3060: **30.4 → 39.4 fps**.
- **Shorter GPU waits:** the texture cache writes back at most one GPU-drawn image per frame with a full GPU wait; the rest wait a frame. **39.5 → 43.3 fps** in game, better 1% lows, and less texture churn when memory runs low.
- **Online fix** for the newer upstream base: its IPv6 connections now reach the launcher's servers (error 2321-4992 otherwise).
- **The launcher is now a separate download.** Windows Defender kept flagging it by mistake, and with it our whole zip (see the warning at the top).
- **For bug reports:** when the game closes, the log ends with an `Nx2Summary run` line (average fps, 1% and 0.1% lows), and the GPU's busy share is logged once a second.

## Performance

Measured by the maintainer in actual play (hub, heaviest area and matches):

| | |
|---|---|
| CPU | Intel Core i5-12400F |
| GPU | NVIDIA GeForce RTX 3060 (12 GB) |
| RAM | 16 GB |
| v4 at **2x**, DLSS Quality | **~43 fps** in game (1% low ~22 fps) |
| Same PC and settings before v4's fixes | ~30 fps |
| v3 at 1x with FSR 3.1 (for reference) | ~47 fps match median |

At 2x the GPU is the limit (busy ~90% of each frame), so a stronger GPU helps directly.

## Resolution and upscaling (pick by monitor)

The **Resolution** setting decides quality and fps; the DLSS mode barely does, so keep DLSS on **Quality**. The game itself draws a 1108x624 picture: the resolution setting multiplies it, then FSR 3.1 or DLSS upscales it to your screen.

| Monitor | Resolution | Renders | Upscale to screen | GPU cost vs 1x | Use when |
|---|---|---|---|---|---|
| 1080p | 1x | 1108x624 | 1.73x | 1x | Weaker GPUs (RTX 3050/2060 class), laptops |
| 1080p | **1.5x (recommended)** | 1662x936 | 1.15x | ~2.25x | RTX 3060 class and up |
| 1080p | 2x | 2216x1248 | scaled down | 4x | Strong GPUs; small gain over 1.5x |
| 1440p | 1x | 1108x624 | 2.31x | 1x | Weak GPUs (soft image) |
| 1440p | **1.5x (recommended)** | 1662x936 | 1.54x | ~2.25x | RTX 3060 class |
| 1440p | 2x | 2216x1248 | 1.15x | 4x | RTX 4070 / 5070 Ti class and up |

AMD and Intel cards use FSR 3.1: same guidance, a bit softer. Avoid 2x on mid-range cards.

## What this fork changes

| Area | Fix |
|---|---|
| Online check | Works with the playDB-CNT launcher: host redirect (IPv4 and IPv6), loopback-only networking, the launcher's CA in the game's trust store, a BCAT file-name check (error 2122-0001) |
| Rendering | TAA black stripes (native stack spills), the fog volume turning white/NaN (per-layer 3D clears), white waves at the bottom of the screen (NN-upscaler arena clear), two missing Ampere shader instructions |
| Performance | Faster storage-buffer range lookups, clean buffer-sync skipping, a sleeping (not spinning) GPU front thread |
| v2: upstream build 117 | The game's neural-network (HMMA) shaders run on the GPU's matrix units, NaN-safe float math, and 100+ other upstream fixes |
| v3: upstream build 177 | FSR 3.1 in place of the game's DLSS pass, optional NVIDIA DLSS with live switching, fixes for the save freeze (2153-0002), crackling sound, Bot Match crashes, hub laser lines and flicker, and pixelated HUD above 1x |
| v4: newest upstream | Direct light-data reads in the lighting shader (+30% fps at 2x), one waited texture write-back per frame (+10%), the IPv6 online fix |

**Tested on:** an **NVIDIA RTX 3060** GPU with an **Intel Core i5-12400F** CPU. Other NVIDIA GPUs should behave the same. AMD was tested on an RX 9070 XT; Intel GPUs are untested. Use a current GPU driver.

## Download

**[Download v4.2.1 (Lichii-Duskbloods.zip)](https://github.com/BuildCraft-Team/lichii-dusk/releases/tag/duskbloods-v4.2.1)**

Older builds: [all releases](https://github.com/BuildCraft-Team/lichii-dusk/releases).

## Installation

You need:
- Windows 10/11 x64 and a Vulkan 1.3 GPU (NVIDIA recommended, see above)
- Your own `prod.keys` and `title.keys`
- Your own Switch 2 firmware dump (tested with 23.0.1)
- Your own dump of *The Duskbloods Network Test*
- The **[playDB-CNT launcher](https://github.com/sikoGD/playDB-CNT)** (`Play.Duskbloods.exe`), **a separate download** from [its releases](https://github.com/sikoGD/playDB-CNT/releases/latest). See [Launcher setup](#launcher-setup) below.

Steps:

1. **Extract** `Lichii-Duskbloods.zip` to a folder with a short path, e.g. `C:\Games\Lichii-Duskbloods\`. Keep the `user` folder next to `lichii.exe`: it makes the emulator portable and already holds the tuned settings.
2. **Keys:** copy `prod.keys` and `title.keys` into `user\keys\`. Or start `lichii.exe` and use **Tools > Install Decryption Keys**.
3. **Firmware and first start:** start `lichii.exe`, then **Tools > Install Firmware > From Folder** (or **From ZIP**) and pick your firmware dump. Close the emulator afterwards. This first start also writes the emulator's full settings, which the launcher needs.
4. **Launcher:** [download `Play.Duskbloods.exe`](https://github.com/sikoGD/playDB-CNT/releases/latest), put it next to `lichii.exe`, and set it up as described in [Launcher setup](#launcher-setup) below.
5. **Play:** press **Start game** in `Play.Duskbloods.exe`. Always start the game through the launcher: started any other way, the game has no servers and stops at an online connection message.

### Updating through the launcher

From v4.2.1 on, Lichii updates itself:
1. Start the game with **Start game** in `Play.Duskbloods.exe`, as always.
2. Lichii checks for updates by itself. During play the status bar says **"vX is available — press Stop to install"**.
3. When you are done playing, use **Emulation > Stop** (do not close the window with X, or the offer waits for next time).
4. Click **Install**. Lichii updates, then closes and tells you to start again.
5. Press **Start game** in the launcher again.

Your keys, saves, settings and `nx2_switches.txt` are kept. **Help > Roll Back to the Previous Version** undoes an update. No game running? **Help > Check for Updates** does the same.

**From v4.2 or older:** this is the last manual update (v4.1 and v4.2 can't follow the repo's move to BuildCraft-Team). Extract the new version into a new folder and copy your old `user` folder over it (keys, firmware, saves). The first minutes stutter while shaders rebuild for the new version. Then select the new `lichii.exe` in the launcher's Setup tab. From v4.2.1 on, Lichii updates itself.

## Launcher setup

Download `Play.Duskbloods.exe` from [the playDB-CNT releases](https://github.com/sikoGD/playDB-CNT/releases/latest) and put it next to `lichii.exe`. If Windows Defender blocks it, see the false-positive note at the top. You set everything in its window. It saves your choices to `launcher_settings.json` by itself when you press **Start game**, so do not edit that file by hand. No admin rights, hosts file or certificate steps are needed.

1. Run `Play.Duskbloods.exe`.
2. **Setup tab > Game:** press **Folder** and pick the unpacked `THE DUSKBLOODS NETWORK TEST VER` folder (the one with `base\exefs\main`), or **Browse** for a `.nup` file. It must say *The Duskbloods network test found*. A game folder in or next to the Lichii folder is found automatically.
3. **Setup tab > Emulator:** choose `Lichii - <folder name>` (this `lichii.exe`; it is selected automatically when the launcher sits next to it). No red *No Duskbloods online support* note may show. Do not press any **Patch** button: this build has the online support built in.
4. **Online tab:** keep **Just me** (the default). **Host a room** and **Join a room** are online tests with friends, and their matches do not start yet.
5. **Mods tab** (launcher 1.5.0 and newer): keep **Bot Match** and **CPU player names** on; untick the experimental mods for normal play.
6. Press **Start game** and keep the launcher open while you play.

*Just me* needs no firewall change: everything stays on 127.0.0.1. To host or join a room, allow the launcher and `lichii.exe` through Windows Firewall when Windows asks.

## NVIDIA DLSS (optional)

For NVIDIA RTX cards only. Without it, the emulator uses AMD FSR 3.1, which works on every GPU.

1. **Get NVIDIA's files** (not included in the zip): open **Emulation > Configure > Graphics**, tick **NVIDIA DLSS** and press **Download from NVIDIA** in its panel. Or copy `sl.interposer.dll`, `sl.common.dll`, `sl.dlss.dll` and `nvngx_dlss.dll` from the NVIDIA Streamline SDK 2.14.16 into `user\streamline\`.
2. **Turn it on:** tick **NVIDIA DLSS** and restart the emulator once. The first time, DLSS starts with the next launch.
3. **Switch live:** in game, click the upscaler button in the status bar (or press **F7**) to cycle between FSR3 and the DLSS modes: Auto, Quality, Balanced, Performance, Ultra Performance. Right-click the button to pick one. **Quality** is recommended; set sharpness with the resolution (see above).

If DLSS cannot start, the emulator falls back to FSR 3.1.

## Recommended settings (already set in the zip)

| Setting | Value | Why |
|---|---|---|
| Graphics > Resolution | **1x** | Runs on the most PCs; raise it with the table above |
| Graphics > Anti-aliasing | **None** | FSR 3.1 / DLSS already handle it |
| Graphics > Advanced > GPU Mode | **Fast** | Big CPU saving |
| Extras > Asynchronous shader compilation | **On** | Fewer shader stutters |
| Graphics > VSync | **Mailbox** | Presenting does not block rendering |
| Async presentation | **Off** | Faster in this game |
| Window adapting filter | Bilinear | Cheapest |
| NVIDIA DLSS | Off | Turn it on for an RTX card, see above |
| Error applet | HLE | The LLE applet crashes the emulator |
| Docked mode | On | |

## Known issues

- Brightness flicker or texture pop-in can appear when the PC runs low on memory (RAM plus page file). Close browsers and other heavy programs before playing.
- The first launch stutters while shaders rebuild for the new version.
- Intel GPUs are untested.
- Windows Defender may flag the launcher by mistake. It is a false positive: see the warning at the top of this guide.
- DLSS needs an RTX card and a one-time download of NVIDIA's files.

## Troubleshooting

- **Stuck at the title menu, or the game says it must be online:** check these in order.
  1. Start the game with **Start game** in `Play.Duskbloods.exe`. Started from `lichii.exe`, its game list or your own shortcut, the game has no servers.
  2. First start right after extracting? Close the game and press **Start game** again. Still stuck: start `lichii.exe` alone once, close it, then use the launcher.
  3. In `lichii.exe`, open **Emulation > Configure > Network** and turn **off** "Redirect host names to a server you run" (Host redirect). When it is on, it replaces the launcher's servers.
  4. In the launcher's **Online** tab, choose **Just me**.
  5. Look for red lines in the launcher's log: missing keys, *Port 18443 is still in use*, or *No Duskbloods online support*.
  6. Edited `launcher_settings.json` by hand? Delete it (it is next to `Play.Duskbloods.exe`) and choose the game and emulator again in the window. A broken file is ignored without a warning.
  7. Still stuck: press **Open logs** in the launcher and send the newest folder in `user\duskbloods_test\runs\` (`emulator.log`, `server.log`, `frontdoor.log`).
- **Error 2321-4992 at the title screen:** the launcher is starting an older Lichii or another emulator. Pick this build's `lichii.exe` in the Setup tab.
- **Stuck on "checking save data" or network errors:** start through `Play.Duskbloods.exe`, not `lichii.exe` directly.
- **Error 2153-0513 at boot:** a save got corrupted, e.g. by force-closing during a save. Move the game's save folder under `user\nand\user\save\` aside and start again.
- **Black screen after loading:** close and relaunch. A rare hang has been seen once.
- **Black screen on first boot after updating:** delete the shader cache in `user\cache\shader\`.
- **Textures blinking on and off:** remove the `#` before `EDEN_NX2_SYNC_SUBMIT_LAG=4` in `nx2_switches.txt` and restart (a little slower).
- **Flickering or broken geometry:** remove the `#` before `EDEN_NX2_FRAMES_AHEAD=0` in `nx2_switches.txt` and restart.
- **Lights look wrong (black, flashing or missing):** remove the `#` before `EDEN_NX2_DUSK_LOADED_REBASE=0` in `nx2_switches.txt` (the old, slower light loading) and report it.
- **No DLSS option or button:** it needs an RTX GPU and the four NVIDIA files in `user\streamline\`.
- **Missing DLL errors:** extract the whole zip. Do not run `lichii.exe` from inside the archive.
- **Reporting a problem:** close the game, then send `user\log\eden_log.txt` (check it for anything private first).

## Building from source

Branch [`dusk-v4`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v4) (v3: [`dusk-v3r`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v3r), v2: [`dusk-v2`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v2), v1: [`dusk-frizti`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-frizti)). Build with MSYS2 UCRT64 + clang, exactly as upstream Lichii.

## Credits and license

Built on [zortos293/Lichii](https://github.com/zortos293/Lichii), [Frizti/Lichii](https://github.com/Frizti/Lichii). Licensed under GPL-3.0-or-later (see [LICENSE.txt](LICENSE.txt)). NVIDIA DLSS runs through NVIDIA Streamline (MIT license); NVIDIA's files are downloaded by the user, not shipped.

**v4.2 exists thanks to two community builds that showed how much speed was left:**

- **[NKrN2](https://github.com/NKrN2)**: the Round 7 performance build. It proved the no-wait, frame-ahead setup on our own RTX 3060 (matches 31–42 → 49–59 fps) and pinned down where the texture blinking comes from.
- **[Nameless-p1q8](https://github.com/Nameless-p1q8)** (Discord: p1q8): the AMD build that found the per-submit wait was the bottleneck (RX 9070 XT ~40 → ~90 fps), and the v4.1 AMD match-crash fix.
