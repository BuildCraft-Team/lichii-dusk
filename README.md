<!--
# SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: 2018 yuzu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
-->

# Lichii for The Duskbloods (Network Test)

### ⚠️ Launcher not included: [download it here](https://github.com/sikoGD/playDB-CNT/releases/latest)

<p align="center"><b>العربية بالأسفل</b></p>

<a id="english"></a>
<details name="lang" open>
<summary><b>English: open the guide</b></summary>

**This is a fork of [zortos293/Lichii](https://github.com/zortos293/Lichii) (nx2, newest upstream after build 341), tuned to run *The Duskbloods Network Test* (program `0400D1D02399A000`) on Windows PCs.**
It pairs with the [playDB-CNT](https://github.com/sikoGD/playDB-CNT) launcher, which provides the local network-test servers the game needs to get in-game. The launcher is a separate download: see the two boxes below.

> Not affiliated with Nintendo, FromSoftware or the upstream projects. No games, keys or firmware are included. Use only files you have legally dumped yourself.
⚠️ The launcher is NOT in the zip: download it separately
 ➡️ [Download `Play.Duskbloods.exe` from the playDB-CNT releases](https://github.com/sikoGD/playDB-CNT/releases/latest)

Put `Play.Duskbloods.exe` in the same folder as `lichii.exe`, then follow [Launcher setup](#launcher-setup).

## What's new in v4.5

v4.5 is v4.2 plus **[NKrN2](https://github.com/NKrN2)'s performance rounds 1–9B**, with 18 fixes of our own on top.

- **Faster matches:** on an RTX 3060 at 1.5x with DLSS Quality, matches run at **about 56 fps** (median) instead of about 43 in v4.2. That is the speed of NKrN2's own build, but **without its flicker**. No crashes in our tests.
- **Much less RAM:** the game's memory is now taken from Windows only when it is used, so Lichii uses about 6 GB instead of reserving everything up front. Out of memory mid-match? See [Troubleshooting](#troubleshooting).
- **No added input lag:** controllers are still read every 1 ms and feel the same as in v4.2.
- **AVX-512 CPU fix** (Ryzen 7000/9000, some Intel CPUs): one CPU instruction gave wrong results. This should fix the enemies snapping back and the Guard Counter slide seen on a Ryzen 7 7800X3D (not confirmed yet).
- **Our fixes on NKrN2's code:** wrong texture scaling on some draws above 1x, rare broken geometry and missed CPU writes, wrong signs in some float math, the guest clock ignoring the CPU clock settings, an atomic memory race, a safer JIT code buffer, retries when Windows is short of memory, and a faster rescan for newly plugged Joy-Cons and GameCube adapters (at most 10 s).
- **Runs on every x86-64 CPU** (no AVX2 needed).
- **On v4.2.1, Lichii offers v4.5 by itself.** On v4.1 or v4.2, download it by hand once (this repo moved to BuildCraft-Team and their updater can't follow): see [Updating through the launcher](#updating-through-the-launcher).

### Two of NKrN2's features are off by default

They made textures flicker or fights stutter in our tests. To try one, add its line to `nx2_switches.txt` (next to `lichii.exe`) with Notepad and start the game again. Delete the line to turn it off.

| Line | What it does | Why it is off |
|---|---|---|
| `EDEN_NX2_SELECTIVE_READ_TRAPS=1` | Watches fewer memory pages for GPU reads (`EDEN_NX2_STICKY_RO=1` works only together with it) | Floor lighting, shadows and grass flicker |
| `EDEN_NX2_OPT_ASYNC_OCW=1` | Handles the game's CPU writes off the main GPU thread | Stutter in fights and when turning the camera |

## What's new in v4.2

- **Faster, smoother matches:** the game used to wait for the emulator after each of its ~24 GPU submits per frame. Now it waits only when the emulator falls more than 8 submits behind, so the GPU stays busy and the game runs a frame ahead again. On an RTX 3060 at 1.5x the game waits 6 ms instead of 13 ms per frame; faster GPUs that were held back by this wait gain the most.
- **Less overhead:** the stutter trace and per-pass GPU timing (diagnostics) are off by default.
- **Upstream fixes:** a 512 MiB cap on the game's graphics table buffer, CPU writes that raced the GPU's page tracking are no longer lost, the fog/brightness readback fix, retired textures kept until the GPU is done with them, invalid shader IDs no longer reach the driver, and a JIT rounding fix from Fritchii.

## Tune for your GPU: `EDEN_NX2_SYNC_SUBMIT_LAG` in `nx2_switches.txt`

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
| v4.5 at **1.5x**, DLSS Quality | **~56 fps** match median (v4.2: ~43 fps) |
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
| v4.2 | The game waits for the emulator only when it falls 8 GPU submits behind |
| v4.5 | NKrN2's performance rounds 1–9B plus 18 of our fixes, memory taken on demand |

**Tested on:** an **NVIDIA RTX 3060** GPU with an **Intel Core i5-12400F** CPU. Other NVIDIA GPUs should behave the same. AMD was tested on an RX 9070 XT; Intel GPUs are untested. Use a current GPU driver.

## Download

**[Download v4.5 (Lichii-Duskbloods.zip)](https://github.com/BuildCraft-Team/lichii-dusk/releases/tag/duskbloods-v4.5)**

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
- **Out of memory or a crash mid-match ("Commit limit reached" in the log):** make the Windows page file bigger, or go back to the old memory behaviour: add a Windows user environment variable `EDEN_SEC_RESERVE` with the value `0` (Start > *Edit environment variables for your account* > **New**), then restart the launcher. This one does not work from `nx2_switches.txt`.
- **No DLSS option or button:** it needs an RTX GPU and the four NVIDIA files in `user\streamline\`.
- **Missing DLL errors:** extract the whole zip. Do not run `lichii.exe` from inside the archive.
- **Reporting a problem:** close the game, then send `user\log\eden_log.txt` (check it for anything private first).

## Building from source

Branch [`dusk-v4.5`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v4.5) (v4.2: [`dusk-v4`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v4), v3: [`dusk-v3r`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v3r), v2: [`dusk-v2`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v2), v1: [`dusk-frizti`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-frizti)). Build with MSYS2 UCRT64 + clang, exactly as upstream Lichii.

## Credits and license

Built on [zortos293/Lichii](https://github.com/zortos293/Lichii), [Frizti/Lichii](https://github.com/Frizti/Lichii). Licensed under GPL-3.0-or-later (see [LICENSE.txt](LICENSE.txt)). NVIDIA DLSS runs through NVIDIA Streamline (MIT license); NVIDIA's files are downloaded by the user, not shipped.

**v4.2 and v4.5 exist thanks to two community builds that showed how much speed was left:**

- **[NKrN2](https://github.com/NKrN2)**: the performance rounds 1–9B that v4.5 is built on, and before that the Round 7 performance build behind v4.2. It proved the no-wait, frame-ahead setup on our own RTX 3060 (matches 31–42 → 49–59 fps) and pinned down where the texture blinking comes from.
- **[Nameless-p1q8](https://github.com/Nameless-p1q8)** (Discord: p1q8): the AMD build that found the per-submit wait was the bottleneck (RX 9070 XT ~40 → ~90 fps), and the v4.1 AMD match-crash fix.

</details>

<a id="arabic"></a>
<details name="lang">
<summary><b>العربية: افتح الدليل</b></summary>

<div dir="rtl">

**هذا المشروع نسخة معدّلة (fork) من [zortos293/Lichii](https://github.com/zortos293/Lichii) (nx2، أحدث نسخة بعد الإصدار 341)، ومحسّنة لتشغيل *The Duskbloods Network Test* (رقم البرنامج `0400D1D02399A000`) على أجهزة Windows.**
يعمل مع المشغّل [playDB-CNT](https://github.com/sikoGD/playDB-CNT) والذي يوفّر خوادم الشبكة المحلية التي تحتاجها اللعبة للدخول. المشغّل يُحمَّل بشكل منفصل: انظر المربّعين بالأسفل.

> المشروع غير تابع لـ Nintendo أو FromSoftware أو المشاريع الأصلية. لا يتضمن أي ألعاب أو مفاتيح أو firmware. استخدم فقط ملفات استخرجتها بنفسك بطريقة قانونية.

# ⚠️ المشغّل غير موجود في الملف المضغوط: حمّله بشكل منفصل

### ➡️ [حمّل `Play.Duskbloods.exe` من صفحة إصدارات playDB-CNT](https://github.com/sikoGD/playDB-CNT/releases/latest)

ضع `Play.Duskbloods.exe` في نفس مجلد `lichii.exe`، ثم اتبع قسم [إعداد المشغّل](#إعداد-المشغّل).

# 🛡️ قد يعتبر Windows Defender المشغّل فيروسًا: هذا إنذار كاذب

- **ما قد تراه:** يحظر Windows Defender الملف `Play.Duskbloods.exe` أو يحذفه باسم مثل `Trojan:Win32/Wacatac.B!ml`.
- **لماذا يحدث هذا:** المشغّل برنامج مكتوب بلغة Python ومحزوم في ملف exe واحد بأداة PyInstaller. عند تشغيله يفكّ نفسه ثم يعمل، والملف غير موقّع رقميًا. كثير من البرامج الضارة تُحزم بنفس الطريقة، لذلك يشتبه به التخمين الآلي في Defender. الجزء `!ml` في آخر الاسم يعني "تعلّم آلي": أي تخمين مبني على شكل الملف، وليس تطابقًا مع فيروس معروف.
- **لماذا نحن متأكدون أنه إنذار كاذب:** كل إصدارات المشغّل التي فحصناها (1.3.2 و1.4.0 و1.5.0) تحصل على نفس التخمين، وفي بعض الأيام ينجح فحص الملف نفسه دون أي تحذير. الكود المصدري للمشغّل منشور في [مستودعه](https://github.com/sikoGD/playDB-CNT). الملف `lichii.exe` وباقي محتويات ملفنا المضغوط نظيفة في الفحص، ولهذا لم نعد نضع المشغّل داخله: كان يجعل الملف المضغوط كله يبدو مصابًا.
- **كيف تحتفظ به:** افتح **Windows Security > Virus & threat protection > Protection history**، واختر سجل المشغّل، ثم **Actions > Allow** (أو **Restore**). افعل ذلك فقط للملف الذي حمّلته من صفحة إصدارات playDB-CNT الرسمية.

## الجديد في الإصدار 4.5

الإصدار 4.5 هو الإصدار 4.2 مضافًا إليه **جولات تحسين الأداء 1–9B من [NKrN2](https://github.com/NKrN2)**، ومعها 18 إصلاحًا خاصًا بنا.

- **مباريات أسرع:** على RTX 3060 بدقة 1.5x مع DLSS Quality تعمل المباريات بـ **حوالي 56 إطار/ثانية** (الوسيط) بدل حوالي 43 في الإصدار 4.2. هذه نفس سرعة نسخة NKrN2 نفسها، لكن **بدون الوميض** الذي كان فيها. لم يحدث أي انهيار في تجاربنا.
- **استهلاك أقل بكثير للرام:** ذاكرة اللعبة صارت تُحجز من Windows فقط عند استخدامها، فيستهلك Lichii حوالي 6 GB بدل حجز كل شيء من البداية. نفدت الذاكرة أثناء المباراة؟ راجع قسم [حل المشاكل](#حل-المشاكل).
- **بدون تأخير إضافي في التحكم:** ما زالت يدات التحكم تُقرأ كل 1 ميلي ثانية، والإحساس بها مثل الإصدار 4.2 تمامًا.
- **إصلاح لمعالجات AVX-512** (Ryzen 7000/9000 وبعض معالجات Intel): كانت إحدى تعليمات المعالج تعطي نتيجة خاطئة. يُتوقّع أن يصلح هذا رجوع الأعداء المفاجئ إلى الخلف وانزلاق الـ Guard Counter اللذين ظهرا على Ryzen 7 7800X3D (لم يتأكد ذلك بعد).
- **إصلاحاتنا على كود NKrN2:** خطأ في تحجيم الصور لبعض الرسومات فوق 1x، وأشكال مشوّهة نادرة، وكتابات من المعالج كانت تضيع، وخطأ في إشارة بعض العمليات العشرية، وساعة اللعبة التي كانت تتجاهل إعدادات سرعة المعالج، وتعارض في عمليات الذاكرة الذرّية، وذاكرة أكثر أمانًا لكود الـ JIT، وإعادة المحاولة عندما تقلّ ذاكرة Windows، وبحث أسرع عن يدات Joy-Con ومحوّلات GameCube الجديدة (10 ثوانٍ كحد أقصى).
- **يعمل على كل معالجات x86-64** (لا يحتاج AVX2).
- **على الإصدار 4.2.1 يعرض Lichii الإصدار 4.5 بنفسه.** على الإصدار 4.1 أو 4.2 حمّله يدويًا مرة واحدة (انتقل هذا المستودع إلى BuildCraft-Team وأداة التحديث فيهما لا تستطيع متابعة الانتقال): راجع قسم التحديث عبر المشغّل في التثبيت.

### ميزتان من NKrN2 مطفأتان افتراضيًا

سبّبتا في تجاربنا وميضًا في الصور أو تقطيعًا أثناء القتال. لتجربة إحداهما، أضف سطرها إلى الملف `nx2_switches.txt` (بجانب `lichii.exe`) بـ Notepad ثم شغّل اللعبة من جديد. احذف السطر لإطفائها.

| السطر | ماذا يفعل | لماذا هو مطفأ |
|---|---|---|
| `EDEN_NX2_SELECTIVE_READ_TRAPS=1` | يراقب صفحات ذاكرة أقل لقراءات كرت الشاشة (السطر `EDEN_NX2_STICKY_RO=1` يعمل فقط معه) | وميض في إضاءة الأرض والظلال والعشب |
| `EDEN_NX2_OPT_ASYNC_OCW=1` | يعالج كتابات اللعبة من المعالج خارج خيط كرت الشاشة الرئيسي | تقطيع أثناء القتال وعند تحريك الكاميرا |

## الجديد في الإصدار 4.2

- **مباريات أسرع وأنعم:** كانت اللعبة تنتظر المحاكي بعد كل واحد من حوالي 24 إرسالًا لكرت الشاشة في كل إطار. الآن تنتظر فقط عندما يتأخر المحاكي أكثر من 8 إرسالات، فيبقى كرت الشاشة مشغولًا وتعود اللعبة لتجهيز الإطار التالي مسبقًا. على RTX 3060 بدقة 1.5x صار الانتظار 6 ميلي ثانية بدل 13 في كل إطار، والكروت الأسرع التي كان يعطّلها هذا الانتظار تستفيد أكثر.
- **حمل أقل:** أدوات التشخيص (تتبّع التقطيع وقياس زمن كل مرحلة على كرت الشاشة) صارت مطفأة افتراضيًا.
- **إصلاحات من المشروع الأصلي:** حدّ 512 ميغابايت لذاكرة جدول الرسوميات في اللعبة، وعدم ضياع كتابات المعالج التي تتزامن مع تتبّع الصفحات، وإصلاح قراءة الضباب والسطوع، والإبقاء على الصور المحذوفة حتى ينتهي منها كرت الشاشة، ومنع معرّفات الـ shaders غير الصالحة من الوصول إلى التعريف، وإصلاح تقريب في الـ JIT من Fritchii.

## اضبط اللعبة حسب كرت شاشتك: `EDEN_NX2_SYNC_SUBMIT_LAG` في `nx2_switches.txt`

**أين:** هو سطر في الملف **`nx2_switches.txt`** داخل مجلد Lichii بجانب `lichii.exe` (نفس مجلد `Play.Duskbloods.exe`).

الرقم هو المسافة التي يُسمح للعبة أن تسبق بها المحاكي. **رقم أعلى = إطارات أكثر على الكروت القوية، لكن قد تختفي الصور وتظهر. رقم أقل = بلا وميض، وأبطأ قليلًا.**

| كرت الشاشة | القيمة | السبب |
|---|---|---|
| اللابتوبات والكروت المبتدئة (GTX 1650/1660، RTX 2060/3050، RX 6500–6600، Arc A380–A580) | **4** | كرت الشاشة هو الحدّ أصلًا: نفس الإطارات وبلا وميض |
| الفئة المتوسطة (RTX 3060–4060 Ti، RX 6700–7700، Arc A750/A770/B580) | **8** (الافتراضي) | جُرّب على RTX 3060: تبقى اللعبة متقدمة بإطار، والوميض بالكاد يُلاحظ |
| الفئة العالية (RTX 4070 وأعلى، RX 7800 XT وأعلى، RX 9070) | **12**، أو `EDEN_NX2_SYNC_SUBMIT=0` لأقصى إطارات | هذا الانتظار كان ما يحدّ من هذه الكروت. ظهر وميض؟ ارجع إلى 8 |

**طريقة التغيير:** افتح الملف `nx2_switches.txt` (بجانب `lichii.exe`) بـ Notepad، وأضف السطر `EDEN_NX2_SYNC_SUBMIT_LAG=4` (أو 12)، واحفظ، ثم شغّل اللعبة من جديد. احذف السطر للرجوع إلى 8.

## الجديد في الإصدار 4.1

- **تحديث تلقائي:** عند صدور نسخة جديدة يعرضها عليك Lichii، وضغطة واحدة تثبّتها بعد التحقق منها ببصمة SHA-256 من GitHub. لا يحدث ذلك أثناء المباراة أبدًا: ينتظر حتى تضغط **Stop**. إذا شغّلته من المشغّل، يُغلق بعد التثبيت، فشغّل اللعبة من جديد من `Play.Duskbloods.exe`. خيار **Help > Roll Back to the Previous Version** يلغي التحديث. لا يلمس التحديث مجلد `user` ولا الملف `nx2_switches.txt` ولا المشغّل.
- **إصلاح انهيار المباريات على AMD:** لم تعد المباريات تنهار بسبب فقدان كرت الشاشة (`0xbeefdeadb000`) على كروت AMD (جُرّب على RX 9070 XT). الإصلاح من طلب الدمج #2125 في المشروع الأصلي، مع إصلاحين خاصين بنا لربط بيانات كرت الشاشة.
- **الإعدادات المحسّنة صارت داخل `lichii.exe`** وتتحدّث معه. الملف `nx2_switches.txt` صار لحل المشاكل فقط: أي سطر فيه يغيّر القيمة الافتراضية، و`NAME=0` يوقف الخيار.

## الجديد في الإصدار الرابع

- **مبني على أحدث نسخة nx2 من zortos293/Lichii** (بعد الإصدار 341، والإصدار الثالث كان مبنيًا على 177): مئات الإصلاحات من المشروع الأصلي، وتجمّد أقل أثناء تجهيز الـ shaders (الرسم الذي لم يجهز الـ shader الخاص به ينتظر 8 ميلي ثانية كحد أقصى، ثم يظهر بعد إطار واحد).
- **إضاءة أسرع بكثير:** الـ shader الخاص بالإضاءة، وهو أثقل جزء في كل إطار، صار يقرأ بيانات الأضواء مباشرة بدل البحث عنها في كل ذاكرة مربوطة. هذا إصلاحنا الخاص ويفيد كل كروت الشاشة. على RTX 3060 بدقة 2x: **من 30.4 إلى 39.4 إطار/ثانية**.
- **انتظار أقل لكرت الشاشة:** ذاكرة الصور تعيد كتابة صورة واحدة على الأكثر في كل إطار مع انتظار كامل لكرت الشاشة، والباقي ينتظر الإطار التالي. **من 39.5 إلى 43.3 إطار/ثانية** داخل اللعب، وأدنى إطارات (1% low) أفضل، وتبديل أقل للصور عندما تقلّ الذاكرة.
- **إصلاح الاتصال** للنسخة الأصلية الجديدة: اتصالات IPv6 صارت تصل إلى خوادم المشغّل (وإلا يظهر الخطأ 2321-4992).
- **المشغّل صار يُحمَّل بشكل منفصل.** كان Windows Defender يصنّفه كتهديد بالخطأ، ومعه ملفنا المضغوط كله (انظر التحذير في الأعلى).
- **لتقارير المشاكل:** عند إغلاق اللعبة ينتهي السجلّ بسطر `Nx2Summary run` (متوسط الإطارات وأدنى 1% و0.1%)، ونسبة انشغال كرت الشاشة تُسجَّل كل ثانية.

## الأداء

قياسات صاحب المشروع أثناء اللعب الفعلي (الـ hub وأثقل منطقة والمباريات):

| | |
|---|---|
| المعالج | Intel Core i5-12400F |
| كرت الشاشة | NVIDIA GeForce RTX 3060 (12 GB) |
| الذاكرة | 16 GB |
| الإصدار 4.5 بدقة **1.5x** مع DLSS Quality | **حوالي 56 إطار/ثانية** وسيط المباريات (الإصدار 4.2: حوالي 43) |
| الإصدار الرابع بدقة **2x** مع DLSS Quality | **حوالي 43 إطار/ثانية** داخل اللعب (أدنى 1% حوالي 22) |
| نفس الجهاز والإعدادات قبل إصلاحات الإصدار الرابع | حوالي 30 إطار/ثانية |
| الإصدار الثالث بدقة 1x مع FSR 3.1 (للمقارنة) | حوالي 47 إطار/ثانية وسيط المباريات |

بدقة 2x يكون كرت الشاشة هو الحدّ (مشغول حوالي 90% من كل إطار)، لذلك كرت أقوى يرفع الأداء مباشرة.

## الدقة ورفع الدقة (اختر حسب شاشتك)

إعداد **Resolution** هو الذي يحدد الجودة والأداء، أما وضع DLSS فتأثيره بسيط، لذلك اترك DLSS على **Quality**. اللعبة نفسها ترسم صورة بحجم 1108x624، وإعداد الدقة يضاعفها، ثم يرفعها FSR 3.1 أو DLSS إلى حجم شاشتك.

| الشاشة | الدقة | حجم الرسم | الرفع إلى الشاشة | تكلفة كرت الشاشة مقارنة بـ 1x | متى تستخدمها |
|---|---|---|---|---|---|
| 1080p | 1x | 1108x624 | 1.73x | 1x | كروت أضعف (فئة RTX 3050/2060) واللابتوبات |
| 1080p | **1.5x (مقترح)** | 1662x936 | 1.15x | حوالي 2.25x | فئة RTX 3060 وأعلى |
| 1080p | 2x | 2216x1248 | تصغير | 4x | كروت قوية، والفرق عن 1.5x بسيط |
| 1440p | 1x | 1108x624 | 2.31x | 1x | كروت ضعيفة (صورة ناعمة) |
| 1440p | **1.5x (مقترح)** | 1662x936 | 1.54x | حوالي 2.25x | فئة RTX 3060 |
| 1440p | 2x | 2216x1248 | 1.15x | 4x | فئة RTX 4070 / 5070 Ti وأعلى |

كروت AMD وIntel تستخدم FSR 3.1: نفس الإرشادات مع صورة أنعم قليلًا. تجنّب 2x على الكروت المتوسطة.

## ما الذي تغيّر في هذه النسخة

| المجال | الإصلاح |
|---|---|
| فحص الاتصال | يعمل مع مشغّل playDB-CNT: إعادة توجيه الخوادم (IPv4 وIPv6)، شبكة محلية فقط، إضافة شهادة المشغّل إلى شهادات اللعبة الموثوقة، وإصلاح خطأ BCAT ‏(2122-0001) |
| الرسوميات | الخطوط السوداء (TAA)، الضباب الذي يتحوّل للأبيض، الموجات البيضاء أسفل الشاشة، وتعليمتان مفقودتان في shaders ‏Ampere |
| الأداء | بحث أسرع في نطاقات الذاكرة، تجاوز مزامنة البيانات غير المتغيّرة، وخيط GPU أمامي ينام بدل الانشغال بالانتظار |
| الإصدار الثاني: تحديث 117 | shaders الشبكة العصبية (HMMA) في اللعبة تعمل على وحدات المصفوفات في كرت الشاشة، حسابات أدق مع قيم NaN، وأكثر من 100 إصلاح آخر من المشروع الأصلي |
| الإصدار الثالث: تحديث 177 | FSR 3.1 بدل مرحلة DLSS الخاصة باللعبة، و NVIDIA DLSS اختياري مع التبديل المباشر، وإصلاح تجمّد الحفظ (2153-0002) وطقطقة الصوت وانهيار Bot Match وخطوط الليزر والوميض في الـ hub وتكسّر الواجهة فوق 1x |
| الإصدار الرابع: أحدث نسخة أصلية | قراءة بيانات الأضواء مباشرة في shader الإضاءة (+30% إطارات بدقة 2x)، إعادة كتابة صورة واحدة مع انتظار في كل إطار (+10%)، وإصلاح اتصال IPv6 |
| الإصدار 4.2 | اللعبة تنتظر المحاكي فقط عندما يتأخر 8 إرسالات لكرت الشاشة |
| الإصدار 4.5 | جولات أداء NKrN2 من 1 إلى 9B مع 18 إصلاحًا منّا، وحجز الذاكرة عند الحاجة |

**تمّت التجربة على:** كرت شاشة **NVIDIA RTX 3060** مع معالج **Intel Core i5-12400F**. يُفترض أن تعمل كروت NVIDIA الأخرى بنفس الطريقة. كروت AMD جُرّبت على RX 9070 XT، أما كروت Intel فلم تُجرَّب. استخدم أحدث تعريف لكرت الشاشة.

## التحميل

**[حمّل الإصدار 4.5 (Lichii-Duskbloods.zip)](https://github.com/BuildCraft-Team/lichii-dusk/releases/tag/duskbloods-v4.5)**

الإصدارات الأقدم: [كل الإصدارات](https://github.com/BuildCraft-Team/lichii-dusk/releases).

## التثبيت

تحتاج إلى:
- Windows 10/11 بنظام 64-bit وكرت شاشة يدعم Vulkan 1.3 (يُنصح بـ NVIDIA)
- ملفّي `prod.keys` و`title.keys` الخاصين بك
- نسخة firmware خاصة بك من Switch 2 (تمّت التجربة على 23.0.1)
- نسختك من *The Duskbloods Network Test*
- **[مشغّل playDB-CNT](https://github.com/sikoGD/playDB-CNT)** ‏(`Play.Duskbloods.exe`)، **يُحمَّل بشكل منفصل** من [صفحة إصداراته](https://github.com/sikoGD/playDB-CNT/releases/latest). طريقة إعداده في قسم [إعداد المشغّل](#إعداد-المشغّل) بالأسفل

الخطوات:

1. **فكّ الضغط** عن `Lichii-Duskbloods.zip` في مجلد بمسار قصير، مثل `C:\Games\Lichii-Duskbloods\`. أبقِ مجلد `user` بجانب `lichii.exe`: فهو يجعل المحاكي محمولًا ويحتوي على الإعدادات المحسّنة.
2. **المفاتيح:** انسخ `prod.keys` و`title.keys` إلى `user\keys\`، أو شغّل `lichii.exe` واختر **Tools > Install Decryption Keys**.
3. **الـ Firmware وأول تشغيل:** شغّل `lichii.exe`، ثم اختر **Tools > Install Firmware > From Folder** (أو **From ZIP**) وحدّد ملفات الـ firmware، ثم أغلق المحاكي. هذا التشغيل الأول يكتب أيضًا كل إعدادات المحاكي، والمشغّل يحتاج إليها.
4. **المشغّل:** [حمّل `Play.Duskbloods.exe`](https://github.com/sikoGD/playDB-CNT/releases/latest) وضعه بجانب `lichii.exe`، ثم جهّزه كما في قسم [إعداد المشغّل](#إعداد-المشغّل) بالأسفل.
5. **اللعب:** اضغط **Start game** في `Play.Duskbloods.exe`. شغّل اللعبة دائمًا من المشغّل، فإذا شغّلتها بأي طريقة أخرى لن تجد أي خوادم، وستتوقف عند رسالة تطلب الاتصال بالإنترنت.

### التحديث عبر المشغّل

من الإصدار 4.2.1 فصاعدًا يحدّث Lichii نفسه:
1. شغّل اللعبة بزر **Start game** في `Play.Duskbloods.exe` كالمعتاد.
2. يبحث Lichii عن التحديثات بنفسه. أثناء اللعب يظهر في شريط الحالة **"vX is available — press Stop to install"**.
3. عندما تنتهي من اللعب، اختر **Emulation > Stop** (لا تغلق النافذة بزر X، وإلا ينتظر العرض للمرة القادمة).
4. اضغط **Install**. يحدّث Lichii نفسه، ثم يُغلق ويطلب منك التشغيل من جديد.
5. اضغط **Start game** في المشغّل مرة أخرى.

المفاتيح وملفات الحفظ والإعدادات والملف `nx2_switches.txt` تبقى كما هي. خيار **Help > Roll Back to the Previous Version** يلغي التحديث. إذا لم تكن هناك لعبة تعمل، فخيار **Help > Check for Updates** يقوم بنفس الشيء.

**من الإصدار 4.2 أو الأقدم:** هذا آخر تحديث يدوي (الإصداران 4.1 و4.2 لا يستطيعان متابعة انتقال المستودع إلى BuildCraft-Team). فكّ ضغط الإصدار الجديد في مجلد جديد، ثم انسخ مجلد `user` القديم فوقه (المفاتيح والـ firmware وملفات الحفظ). في الدقائق الأولى قد يحدث تقطيع أثناء إعادة بناء الـ shaders للإصدار الجديد. بعدها اختر `lichii.exe` الجديد في تبويب Setup في المشغّل. من الإصدار 4.2.1 فصاعدًا يحدّث Lichii نفسه.

## إعداد المشغّل

حمّل المشغّل `Play.Duskbloods.exe` من [صفحة إصدارات playDB-CNT](https://github.com/sikoGD/playDB-CNT/releases/latest) وضعه بجانب `lichii.exe` (وإذا حظره Windows Defender فانظر ملاحظة الإنذار الكاذب في الأعلى)، وكل إعداداته تتم من نافذته. هو يحفظ اختياراتك بنفسه في `launcher_settings.json` عند الضغط على **Start game**، فلا تعدّل هذا الملف يدويًا. لا تحتاج إلى صلاحيات المسؤول (admin)، ولا إلى تعديل ملف hosts أو تثبيت أي شهادات.

1. شغّل `Play.Duskbloods.exe`.
2. **تبويب Setup > Game:** اضغط **Folder** واختر مجلد اللعبة `THE DUSKBLOODS NETWORK TEST VER` (الذي يحتوي على `base\exefs\main`)، أو اضغط **Browse** لاختيار ملف `.nup`. يجب أن تظهر العبارة *The Duskbloods network test found*. إذا كان مجلد اللعبة داخل مجلد Lichii أو بجانبه، يجده المشغّل تلقائيًا.
3. **تبويب Setup > Emulator:** اختر `Lichii - <اسم المجلد>` (أي `lichii.exe` هذا، ويُختار تلقائيًا إذا كان المشغّل بجانبه). يجب ألّا تظهر الملاحظة الحمراء *No Duskbloods online support*. لا تضغط أي زر **Patch**، فهذه النسخة تدعم الاتصال أصلًا.
4. **تبويب Online:** اترك **Just me** (الخيار الافتراضي). أما **Host a room** و**Join a room** فهما لتجارب اللعب مع الأصدقاء، والمباريات فيهما لا تبدأ بعد.
5. **تبويب Mods** (في المشغّل 1.5.0 وما بعده): أبقِ **Bot Match** و**CPU player names** مفعّلين، وألغِ تفعيل الإضافات التجريبية في اللعب العادي.
6. اضغط **Start game**، وأبقِ المشغّل مفتوحًا أثناء اللعب.

وضع *Just me* لا يحتاج أي تغيير في جدار الحماية (Firewall)، فكل شيء يبقى على 127.0.0.1. لاستضافة غرفة أو الانضمام إليها، اسمح للمشغّل ولـ `lichii.exe` بالمرور عبر جدار حماية Windows عندما يطلب Windows ذلك.

## NVIDIA DLSS (اختياري)

لكروت NVIDIA RTX فقط. بدونه يستخدم المحاكي AMD FSR 3.1، وهو يعمل على كل كروت الشاشة.

1. **حمّل ملفات NVIDIA** (غير موجودة في الملف المضغوط): افتح **Emulation > Configure > Graphics**، فعّل **NVIDIA DLSS** واضغط **Download from NVIDIA** في اللوحة الخاصة به. أو انسخ بنفسك الملفات `sl.interposer.dll` و`sl.common.dll` و`sl.dlss.dll` و`nvngx_dlss.dll` من NVIDIA Streamline SDK 2.14.16 إلى المجلد `user\streamline\`.
2. **فعّله:** ضع علامة على **NVIDIA DLSS** وأعد تشغيل المحاكي مرة واحدة. في المرة الأولى يبدأ DLSS مع التشغيل التالي.
3. **بدّل أثناء اللعب:** اضغط زر الـ upscaler في شريط الحالة أسفل النافذة (أو **F7**) للتنقّل بين FSR3 وأوضاع DLSS: Auto وQuality وBalanced وPerformance وUltra Performance. اضغط بالزر الأيمن لاختيار وضع معيّن. ننصح بـ **Quality**، وحدّد وضوح الصورة من إعداد الدقة (راجع الأعلى).

إذا لم يستطع DLSS العمل، يعود المحاكي تلقائيًا إلى FSR 3.1.

## الإعدادات المقترحة (مضبوطة مسبقًا في الملف المضغوط)

| الإعداد | القيمة | السبب |
|---|---|---|
| Graphics > Resolution | **1x** | يعمل على أكبر عدد من الأجهزة، وارفعه حسب الجدول أعلاه |
| Graphics > Anti-aliasing | **None** | FSR 3.1 أو DLSS يتكفّلان بذلك |
| Graphics > Advanced > GPU Mode | **Fast** | توفير كبير في استهلاك المعالج |
| Extras > Asynchronous shader compilation | **On** | تقطيع أقل |
| Graphics > VSync | **Mailbox** | العرض لا يعطّل الرسم |
| Async presentation | **Off** | أسرع في هذه اللعبة |
| Window adapting filter | Bilinear | الأخفّ |
| NVIDIA DLSS | Off | فعّله إذا كان لديك كرت RTX (راجع الأعلى) |
| Error applet | HLE | نسخة LLE تُسقط المحاكي |
| Docked mode | On | |

## مشاكل معروفة

- قد يظهر وميض في الإضاءة أو ظهور متأخر للصور عندما تقلّ ذاكرة الجهاز (الرام مع ملف الصفحات). أغلق المتصفحات والبرامج الثقيلة قبل اللعب.
- أول تشغيل فيه تقطيع أثناء إعادة بناء الـ shaders للإصدار الجديد.
- كروت Intel لم تُجرَّب.
- قد يصنّف Windows Defender المشغّل كتهديد بالخطأ. هذا إنذار كاذب: انظر التحذير في أعلى هذا الدليل.
- DLSS يحتاج كرت RTX وتحميل ملفات NVIDIA مرة واحدة.

## حل المشاكل

- **التوقف عند قائمة البداية، أو تقول اللعبة إنها تحتاج اتصالًا بالإنترنت:** تحقّق من هذه النقاط بالترتيب.
  1. شغّل اللعبة بزر **Start game** في `Play.Duskbloods.exe`. إذا شغّلتها من `lichii.exe` أو من قائمة ألعابه أو من اختصار خاص بك، فلن تجد اللعبة أي خوادم.
  2. أول تشغيل بعد فكّ الضغط مباشرة؟ أغلق اللعبة واضغط **Start game** مرة أخرى. إذا استمرت المشكلة، شغّل `lichii.exe` وحده مرة واحدة ثم أغلقه، ثم استخدم المشغّل.
  3. في `lichii.exe` افتح **Emulation > Configure > Network** وأوقف خيار "Redirect host names to a server you run" ‏(Host redirect). عندما يكون مفعّلًا، يحلّ محلّ خوادم المشغّل.
  4. في تبويب **Online** في المشغّل، اختر **Just me**.
  5. ابحث عن أسطر حمراء في سجلّ المشغّل: مفاتيح ناقصة، أو *Port 18443 is still in use*، أو *No Duskbloods online support*.
  6. عدّلت `launcher_settings.json` يدويًا؟ احذفه (هو بجانب `Play.Duskbloods.exe`) واختر اللعبة والمحاكي من جديد في النافذة، فالمشغّل يتجاهل الملف التالف دون أي تنبيه.
  7. ما زالت المشكلة قائمة؟ اضغط **Open logs** في المشغّل وأرسل أحدث مجلد داخل `user\duskbloods_test\runs\` (`emulator.log` و`server.log` و`frontdoor.log`).
- **الخطأ 2321-4992 عند شاشة البداية:** المشغّل يشغّل نسخة Lichii أقدم أو محاكيًا آخر. اختر `lichii.exe` الخاص بهذه النسخة في تبويب Setup.
- **التوقف عند "checking save data" أو أخطاء الشبكة:** شغّل اللعبة من `Play.Duskbloods.exe` وليس من `lichii.exe` مباشرة.
- **الخطأ 2153-0513 عند التشغيل:** ملف الحفظ تلف، مثلًا بسبب إغلاق اللعبة بالقوة أثناء الحفظ. انقل مجلد حفظ اللعبة داخل `user\nand\user\save\` إلى مكان آخر وأعد التشغيل.
- **شاشة سوداء بعد التحميل:** أغلق اللعبة وأعد تشغيلها (حدث تعليق نادر مرة واحدة).
- **شاشة سوداء أول تشغيل بعد التحديث:** احذف ذاكرة الـ shaders في `user\cache\shader\`.
- **صور تختفي وتظهر:** احذف علامة `#` قبل السطر `EDEN_NX2_SYNC_SUBMIT_LAG=4` في الملف `nx2_switches.txt` ثم أعد تشغيل المحاكي (أبطأ قليلًا).
- **وميض أو أشكال مشوّهة:** احذف علامة `#` قبل السطر `EDEN_NX2_FRAMES_AHEAD=0` في الملف `nx2_switches.txt` ثم أعد تشغيل المحاكي.
- **الإضاءة تبدو خاطئة (سوداء أو تومض أو مفقودة):** احذف علامة `#` قبل السطر `EDEN_NX2_DUSK_LOADED_REBASE=0` في الملف `nx2_switches.txt` (طريقة تحميل الأضواء القديمة الأبطأ)، وأخبرنا بالمشكلة.
- **نفاد الذاكرة أو انهيار أثناء المباراة (عبارة "Commit limit reached" في السجلّ):** كبّر ملف الصفحات (page file) في Windows، أو ارجع إلى طريقة حجز الذاكرة القديمة: أضف متغيّر بيئة للمستخدم في Windows باسم `EDEN_SEC_RESERVE` وقيمته `0` (من قائمة Start ابحث عن *Edit environment variables for your account* ثم **New**)، ثم أعد تشغيل المشغّل. هذا الخيار لا يعمل من الملف `nx2_switches.txt`.
- **لا يظهر خيار أو زر DLSS:** يحتاج كرت RTX والملفات الأربعة من NVIDIA داخل `user\streamline\`.
- **رسائل عن ملفات DLL مفقودة:** فكّ الضغط عن الملف كاملًا، ولا تشغّل `lichii.exe` من داخل الملف المضغوط.
- **للإبلاغ عن مشكلة:** أغلق اللعبة، ثم أرسل الملف `user\log\eden_log.txt` (تأكد أولًا أنه لا يحتوي على شيء خاص).

## البناء من الكود المصدري

الفرع [`dusk-v4.5`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v4.5) (الإصدار 4.2: [`dusk-v4`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v4)، الإصدار الثالث: [`dusk-v3r`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v3r)، الإصدار الثاني: [`dusk-v2`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v2)، الإصدار الأول: [`dusk-frizti`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-frizti)). يُبنى باستخدام MSYS2 UCRT64 + clang مثل Lichii الأصلي تمامًا.

## الشكر والترخيص

مبني على [zortos293/Lichii](https://github.com/zortos293/Lichii) و[Frizti/Lichii](https://github.com/Frizti/Lichii). الترخيص: GPL-3.0-or-later (راجع [LICENSE.txt](LICENSE.txt)). يعمل NVIDIA DLSS عبر NVIDIA Streamline (ترخيص MIT)، وملفات NVIDIA يحمّلها المستخدم بنفسه ولا تُوزَّع مع المحاكي.

**الإصداران 4.2 و4.5 موجودان بفضل نسختين من المجتمع أظهرتا كم من السرعة كان متبقيًا:**

- **[NKrN2](https://github.com/NKrN2)**: جولات تحسين الأداء 1–9B التي بُني عليها الإصدار 4.5، وقبلها نسخة الأداء Round 7 التي قام عليها الإصدار 4.2. أثبتت فائدة إلغاء الانتظار مع تقدّم اللعبة بإطار على RTX 3060 الخاص بنا (المباريات من 31–42 إلى 49–59 إطار/ثانية)، وحدّدت مصدر وميض الصور.
- **[Nameless-p1q8](https://github.com/Nameless-p1q8)** (على Discord: ‏p1q8): نسخة AMD التي اكتشفت أن الانتظار بعد كل إرسال هو عنق الزجاجة (RX 9070 XT من حوالي 40 إلى حوالي 90 إطار/ثانية)، وإصلاح انهيار مباريات AMD في الإصدار 4.1.

</div>

</details>
