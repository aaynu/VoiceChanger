# V-COMMS 2.2.0

A real-time voice changer for VALORANT, Discord and other voice chat on Windows.

## What's new since 2.1.0

**How you sound**
- The preset voices sound less robotic: the added wobble is gone, and pitch no longer jumps at the start of every word.
- Deep voices no longer swallow p, t and k, and high voices no longer say them twice. The crackle under every "s" is gone.
- A shout is turned down instead of distorted.

**AI voice** (bring your own RVC voice as an `.onnx` file)
- It runs in a process of its own. Switching voices no longer crashes the app, and after a graphics driver reset it comes back by itself while the preset voice plays.
- It is closer behind your mic, no longer warbles, and no longer goes silent when you switch models.
- New switch **Settings > AI voice conversion > Quicker AI voice**: about 80 ms less delay for a little more work on the graphics card. It is off by default.

**In a match**
- Hotkeys are made to work while you walk (Shift) too.
- Your devices, voice and settings are kept between launches, and the engine starts again by itself after a device comes back.
- You can start and stop the engine from the tray icon, and warnings show up as tray messages while you play.

There are also many smaller fixes for headsets, audio interfaces, Hear Myself and the first-run setup.

## Install

1. Download **`V-COMMS-Setup-2.2.0.exe`** below and run it. You don't need Python or administrator rights.
2. Windows may show a blue "Windows protected your PC" box, because the installer is not code-signed. Choose **More info > Run anyway** if you downloaded it from this page.
3. V-COMMS needs the free virtual audio cable **VB-CABLE**. Setup offers to install it if it is missing, and Windows asks for permission for that one step.
4. Start V-COMMS from the Start Menu and follow the first-run setup.
5. In VALORANT, set **Settings > Audio > Voice Chat > Input Device** to **CABLE Output (VB-Audio Virtual Cable)**.

Installing over an older version keeps your settings and presets.

## What you need

- 64-bit Windows 11, or Windows 10 version 1809 or later (it was tested on Windows 11 only)
- A microphone, and headphones if you want to hear yourself
- For the AI voice: a graphics card with DirectX 12 is recommended. No AI voice is included.

## Not tested yet

- Unplugging a headset while V-COMMS runs
- Signing out of Windows and back in with a Bluetooth headset
- The mute hotkey while walking in a real match

If something goes wrong, please [open an issue](https://github.com/aaynu/VoiceChanger/issues).

## Licences

This Windows build is distributed under the GPLv3, because it includes PyQt6 and PyQt6-Fluent-Widgets. The source code is in this repository under the same tag. VB-CABLE is donationware by VB-Audio Software ([www.vb-cable.com](https://www.vb-cable.com)).
