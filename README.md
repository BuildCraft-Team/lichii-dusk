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
<div dir="rtl">

### القائمون على هذا المشروع:
[Mr-Tb](https://github.com/Mr-Tb)(المؤسس)
<br>
[NKrN2](https://github.com/NKrN2) 
<br>
[Nameless](https://github.com/Nameless-p1q8)

<br>

> **🤝 اللعب أونلاين مع لاعبين آخرين متاح الآن عبر Discord (والدعم المباشر في نسختنا قادم قريبًا):** يمكنك اللعب أونلاين الآن عبر **[سيرفر Discord](https://discord.gg/gVYjtxh6m3)**. تعاونّا ونعمل عن قرب مع فريقهم لتعمل نسخنا المستقلة معه مباشرة في التحديثات القادمة — انضم للسيرفر للمباريات أونلاين، النسخ التجريبية، والتحديثات.

**نسخة معدّلة من [zortos293/Lichii](https://github.com/zortos293/Lichii) (nx2) ومحسّنة لتشغيل *The Duskbloods Network Test* (`0400D1D02399A000`) على Windows** عبر مشغّل [playDB-CNT](https://github.com/sikoGD/playDB-CNT).

> غير تابع لـ Nintendo أو FromSoftware. لا يتضمن أي ألعاب أو مفاتيح أو firmware؛ استخدم فقط ملفاتك المستخرجة قانونيًا.


## التحميل (ملفّان منفصلان)

1. **المحاكي:** **[حمّل الإصدار 4.6 (`Lichii-Duskbloods.zip`)](https://github.com/BuildCraft-Team/lichii-dusk/releases/tag/duskbloods-v4.6)** — ([كل الإصدارات](https://github.com/BuildCraft-Team/lichii-dusk/releases))
2. **المشغّل (مطلوب ومنفصل):** **[حمّل `Play.Duskbloods.exe`](https://github.com/sikoGD/playDB-CNT/releases/latest)** وضعه بجانب `lichii.exe`.
3. **الدعم والاختبارات التجريبية:** **[انضم لسيرفر Discord](https://discord.gg/gVYjtxh6m3)** لمتابعة النسخ التجريبية، الإبلاغ عن المشاكل، والدعم الفني.

> **🛡️ تحذير Windows Defender (إنذار كاذب):** قد يحظر Defender المشغّل باسم مثل `Trojan:Win32/Wacatac.B!ml` لأنه ملف Python محزوم بـ PyInstaller وغير موقّع رقميًا (كوده مفتوح في [playDB-CNT](https://github.com/sikoGD/playDB-CNT)، وملفات Lichii نفسها نظيفة). لاستعادته: **Windows Security > Virus & threat protection > Protection history** ← اختر الملف ← **Actions > Allow / Restore**.

> **🔄 انتقل المستودع إلى `BuildCraft-Team`:** إذا كنت على **v4.2 أو أقدم**، حمّل آخر إصدار يدويًا مرة واحدة (فكّه في مجلد جديد، انسخ إليه مجلد `user` القديم، واختر `lichii.exe` الجديد في المشغّل). من `v4.2.1` فصاعدًا يحدّث Lichii نفسه تلقائيًا.

---

## التثبيت وإعداد المشغّل

**المتطلبات:** Windows 10/11 (64-bit)، كرت شاشة Vulkan 1.3 (يُنصح بـ NVIDIA، مع إصلاحات AMD وGTX 10-series في v4.6)، ملفّا `prod.keys` و`title.keys`، نسخة Switch 2 firmware (جُرّبت 23.0.1)، ونسختك من اللعبة.

1. **فكّ الضغط** عن `Lichii-Duskbloods.zip` في مسار قصير مثل `C:\Games\Lichii-Duskbloods\`، وأبقِ مجلد `user` بجانب `lichii.exe`.
2. **المفاتيح والـ Firmware:** انسخ المفاتيح إلى `user\keys\` (أو من **Tools > Install Decryption Keys**)، ثم شغّل `lichii.exe` وثبّت الـ firmware من **Tools > Install Firmware** وأغلقه (لإنشاء ملفات الإعدادات).
3. **إعداد `Play.Duskbloods.exe`:** ضعه بجانب `lichii.exe` وشغّله:
   - **Setup > Game:** اختر مجلد اللعبة (يحتوي على `base\exefs\main`) أو ملف `.nup`.
   - **Setup > Emulator:** اختر `lichii.exe` لهذه النسخة. **لا تضغط زر Patch** (الاتصال مدمج أصلًا).
   - **Online:** اتركه على **Just me** (لا يحتاج تعديل Firewall؛ غرف الأصدقاء لا تبدأ المباريات بعد).
   - **Mods (1.5.0+):** أبقِ **Bot Match** و**CPU player names** مفعّلين وأوقف الإضافات التجريبية.
4. **اللعب:** اضغط **Start game** وأبقِ المشغّل مفتوحًا. *(شغّل اللعبة دائمًا من المشغّل، ولا تعدّل `launcher_settings.json` يدويًا).*

---

## ضبط الأداء والدقة وDLSS وتوليد الإطارات

### 1) الدقة (اللعبة ترسم 1108×624 ثم تُرفع بـ DLSS أو FSR 3.1)
- **`1x`:** للكروت الضعيفة واللابتوبات (RTX 2060/3050).
- **`1.5x` (مقترح):** لفئة RTX 3060 وأعلى على شاشات 1080p و1440p.
- **`2x`:** لكروت الفئة العالية (RTX 4070 / 5070 Ti+) على 1440p *(تجنّبه على الكروت المتوسطة)*.

### 2) NVIDIA DLSS (اختياري لكروت RTX؛ غيرها يستخدم FSR 3.1 تلقائيًا)
افتح **Emulation > Configure > Graphics** ← فعّل **NVIDIA DLSS** ← اضغط **Download from NVIDIA** (أو ضع ملفات Streamline 2.14.16 الأربعة في `user\streamline\`) ثم أعد تشغيل المحاكي مرة واحدة. اضغط **F7** أثناء اللعب للتبديل بين الأوضاع (يُنصح بـ **Quality**).

### 3) توليد الإطارات Frame Generation (اختياري — جديد في v4.6)
من **Emulation > Configure > Graphics** يمكنك تفعيل توليد الإطارات:
- **Lichii Optical Flow (الافتراضي):** يعمل مباشرة على كل الكروت (NVIDIA / AMD / Intel ويدعم HDR) بأقل تأثير على الإطارات الأصلية، ويعتمد في `v4.6` على بيانات الحركة والعمق الحقيقية للعبة.
- **FlyHigh:** جودة بصرية أعلى للكروت القوية (RTX / RDNA 3+ أو على دقة `1x`)؛ يتطلب تحميل النموذج مرة واحدة من نفس صفحة الإعدادات *(SDR فقط)*.
- **Lossless Scaling (LSFG):** مدعوم كخيار إضافي *(NVIDIA DLSS Frame Generation غير مدعوم للعبة حاليًا)*.

> **الإعدادات المقترحة مضبوطة مسبقًا في الملف المضغوط:** `Resolution: 1x`، `Anti-aliasing: None`، `GPU Mode: Fast`، `Async shaders: On`، `VSync: Mailbox`، `Async presentation: Off`، `Filter: Bilinear`، `Error applet: HLE`، `Docked: On`.

---

## حل المشاكل الشائعة

| المشكلة | الحل |
|---|---|
| **توقف عند البداية / "checking save data" / يطلب إنترنت** | شغّل من `Play.Duskbloods.exe`، أعد المحاولة مرة بعد أول فكّ ضغط، أوقف **Host redirect** في إعدادات Network داخل Lichii، اختر **Just me**، وتأكد من عدم وجود أسطر حمراء في سجل المشغّل (`Port 18443` أو مفاتيح ناقصة). إذا عدّلت `launcher_settings.json` يدويًا فاحذفه. |
| **الخطأ `2321-4992`** | المشغّل يفتح نسخة Lichii قديمة — اختر `lichii.exe` الجديد من تبويب Setup. |
| **الخطأ `2153-0513`** | تلف ملف الحفظ — انقل مجلد الحفظ داخل `user\nand\user\save\` وأعد التشغيل. |
| **شاشة سوداء بعد التحديث / التحميل** | احذف `user\cache\shader\` بعد التحديث، أو أعد تشغيل اللعبة. *(أول تشغيل يقطّع قليلًا لإعادة بناء الـ shaders).* |
| **اختفاء صور / وميض / إضاءة خاطئة** | جرّب **GPU accuracy: High** مع **DMA accuracy: Unsafe**، أو في `nx2_switches.txt` احذف `#` قبل: `EDEN_NX2_SYNC_SUBMIT=1` و`EDEN_NX2_SYNC_SUBMIT_LAG=8` (`4` للكروت الضعيفة، `8` للمتوسطة، `12` للعالية)، أو `EDEN_NX2_SELECTIVE_READ_TRAPS=0` (لوميض الإضاءة والظلال)، أو `EDEN_NX2_FRAMES_AHEAD=0` (للوميض والتشوّه)، أو `EDEN_NX2_DUSK_LOADED_REBASE=0` (للإضاءة). أغلق المتصفحات إذا كانت الرام ممتلئة. |
| **لا يظهر DLSS / رسائل DLL مفقودة** | لـ DLSS يلزم كرت RTX وملفات NVIDIA في `user\streamline\`. لرسائل DLL فكّ الضغط كاملًا ولا تشغّل من داخل الـ ZIP. |

**للإبلاغ عن مشكلة:** أغلق اللعبة وأرسل `user\log\eden_log.txt` (أو أحدث مجلد داخل `user\duskbloods_test\runs\` لمشاكل المشغّل) في **[سيرفر Discord](https://discord.gg/gVYjtxh6m3)** أو عبر **[GitHub Issues](https://github.com/BuildCraft-Team/lichii-dusk/issues)**.

---

## التحديث التلقائي (من v4.2.1 فصاعدًا)

عندما يظهر **"vX is available — press Stop to install"** في شريط الحالة، اختر **Emulation > Stop** (وليس زر X) ثم **Install**، وأعد التشغيل من المشغّل. التحديث يحفظ مجلد `user` و`nx2_switches.txt`. للتراجع: **Help > Roll Back to the Previous Version**، وللفحص اليدوي: **Help > Check for Updates**.

---

## أبرز ما الجديد في v4.6

تم تحديث المشروع لأحدث نسخة من المشروع الأصل [zortos293/Lichii](https://github.com/zortos293/Lichii) (تحديث [`build-457`](https://github.com/zortos293/Lichii/releases/tag/build-457))، وهذا التحديث ينعكس على The Duskbloods بدعم وإصلاحات عدة مثل:

- إضافة محرّكي توليد إطارات جديدين: **FlyHigh** و **Lichii Optical Flow** (بديل FSR 3 القديم)، مع بقاء **Lossless Scaling (LSFG)** *(NVIDIA DLSS Frame Generation غير مدعوم للعبة حاليًا)*
- إصلاحات لمشاكل كروت الشاشة (تحديدًا **GTX 10-series** وكروت **AMD**)، وتقليل استهلاك الـ VRAM مع التعافي من نفاد الذاكرة بدل إغلاق اللعبة فجأة
- تحسينات على **HDR** والصوت والشبكة والشيدرز وأمان ملفات الحفظ لحمايتها من التلف، وتقليل استهلاك المعالج عندما لا تكون هناك لعبة شغّالة

بالإضافة إلى تحسينات نسختنا في `v4.6`:

- تحسين في الأداء وسلاسة أعلى مقارنة بـ `v4.5`؛ بناءً على اختباراتنا المزدوجة في المشاهد الثقيلة رصدنا تحسّنًا من **+3% إلى +7.8%** في الإطارات (بمتوسط **~+4.5%**)، وتحسّنًا من **-3% إلى -6.4%** في `P99`، وانخفاضًا بنحو **7–10%** في حمل خيط `GPUBack`، مع إقلاع أسرع لكاش الشيدرز دون الحاجة لإعادة بنائه
- إصلاح وميض الخامات على **GPU accuracy: Low** بدون الحاجة لتبديل إعدادات الدقة
- ترقية توليد الإطارات خصيصًا لـ *The Duskbloods*: **Lichii Optical Flow** صار يعتمد على بيانات الحركة والعمق الحقيقية للعبة، و**FlyHigh** صار يعمل بمشاركة مباشرة على كرت الشاشة بدون نسخ عبر المعالج مع ثبات أعلى
- دعم يد **Nintendo Switch 2 Pro Controller** عبر **USB** و **Bluetooth LE** مع الاهتزاز والحركة *(للاتصال عبر BLE: لا تقرنها من إعدادات بلوتوث Windows، فقط اضغط زر الاقتران والمحاكي مفتوح)*

---

## البناء من الكود المصدري

الفرع الرئيسي [`nx2`](https://github.com/BuildCraft-Team/lichii-dusk/tree/nx2) (الإصدارات الأقدم: [`dusk-v4.5`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v4.5)، [`dusk-v4.2.1`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v4.2.1)، [`dusk-v3r`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v3r)، [`dusk-v2`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-v2)، [`dusk-frizti`](https://github.com/BuildCraft-Team/lichii-dusk/tree/dusk-frizti)). يُبنى بـ MSYS2 UCRT64 + clang مثل Lichii الأصلي.

## الشكر والترخيص

مبني على [zortos293/Lichii](https://github.com/zortos293/Lichii) و[Frizti/Lichii](https://github.com/Frizti/Lichii). الترخيص: GPL-3.0-or-later ([LICENSE.txt](LICENSE.txt)). يعمل NVIDIA DLSS عبر NVIDIA Streamline (ترخيص MIT) ويحمّل المستخدم ملفات NVIDIA بنفسه، كما تتضمّن الحزمة إشعارات ترخيص **FlyHigh** داخل `licenses/flyhigh/`.

</div>
