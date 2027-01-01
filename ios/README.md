# ocompute for iPhone

Sample iOS worker for [ocompute](../README.md). It joins the existing **browser ring** on your LAN, runs the shipped f32 matmul tile on Metal, and returns results in the ring’s wire format. It does not invent a second protocol.

ocompute does **not** advertise Bonjour today. Discovery is manual: host, port `7117`, and the room key printed by `oc.browser_ring()`.

The phone joins with `links: false`, the same path the ring already uses for a peer whose browser has no WebRTC. It takes whole jobs when it is the peer the coordinator hands work to. Leave other ring tabs closed if you want this phone to be that peer.

## What you need

- A Mac with Xcode 15 or newer
- An Apple ID in Xcode (a free Personal Team is enough to run on your own iPhone)
- An iPhone 16 Pro Max on iOS 17 or newer, with Developer Mode on
- The coordinator Mac and the iPhone on the same LAN

This Linux tree cannot compile the iOS app, run Metal, or talk to a device. Protocol unit tests were run with the Linux Swift toolchain. The Python checker in `scripts/check_protocol.py` exercises the live ring.

## Open in Xcode

1. Clone this repo and check out the `ios-app` branch.
2. Open `ios/OComputeNode.xcodeproj` in Xcode.  
   If you prefer to regenerate the project: `brew install xcodegen && cd ios && xcodegen generate`.
3. Select the **OComputeNode** target → **Signing & Capabilities**.
4. Set **Team** to your Apple team. The checked-in project leaves `DEVELOPMENT_TEAM` empty on purpose.
5. Leave the bundle identifier as `com.tjamescouch.ocompute`, or change it if that id is already taken in your account.

## Run on the iPhone 16 Pro Max

1. Plug the phone in, unlock it, and trust the Mac.
2. On the phone: **Settings → Privacy & Security → Developer Mode**.
3. In Xcode, pick your iPhone as the run destination and press Run.
4. The first launch asks for **Local Network** permission. Allow it. Without that, iOS blocks the coordinator.
5. On the coordinator Mac:

```python
import ocompute as oc
print(oc.browser_ring(host="0.0.0.0"))
```

6. In the app, paste that address (`http://…:7117/#room=…`), or type host, port, and room key.
7. Turn **Lend this iPhone** on. Keep the app on screen. Compute stops when you turn the switch off or leave the app.
8. Optional: tap **Run Metal vs CPU** to check the kernel with no coordinator.

Then, on the Mac, run a matmul on the ring:

```python
import numpy as np, ocompute as oc
print(oc.browser_ring(host="0.0.0.0"))
r = np.random.default_rng(0)
a, b = (oc.array(r.normal(size=(64, 64)).astype(np.float32)) for _ in "ab")
print((a @ b).on("browser-ring").verify())
```

## Tests on the Mac

```sh
cd ios/ProtocolPackage && swift test
```

In Xcode: **Product → Test** with the OComputeNode scheme. `MetalCPUTests` runs the Metal-vs-CPU check on the simulator or the phone.

From the repo root, with ocompute installed:

```sh
python3 ios/scripts/check_protocol.py
```

## Archive and TestFlight

1. In Xcode, set a unique bundle id if needed, and a version/build in the target’s General pane.
2. Select **Any iOS Device (arm64)** as the destination.
3. **Product → Archive**.
4. In the Organizer, select the archive → **Distribute App** → **App Store Connect** → **Upload**.
5. In [App Store Connect](https://appstoreconnect.apple.com), open the app → **TestFlight**, wait for processing, add yourself as an internal tester, and install from the TestFlight app.
6. For the App Store, fill in privacy answers from `PrivacyInfo.xcprivacy` (no tracking, no collected data), screenshots, and a review note that compute runs only in the foreground after the user turns the switch on.

## App Review: guideline 2.4.2

Guideline 2.4.2 requires that apps not run unrelated background processes. This sample stays inside that rule:

- There is no `UIBackgroundModes` entry. The app does not ask for background fetch, processing, audio, or VoIP.
- The worker loop starts only when the user turns **Lend this iPhone** on **and** the scene is active.
- Leaving the app, locking the phone, or turning the switch off cancels the loop. The idle timer is restored.
- The Metal kernel runs only for a job the coordinator handed this node, or for the local self-test the user tapped. It is not a miner and it does not hash for cryptocurrency.
- Local Network use is declared in `Info.plist` and happens only after the user joins a coordinator.

A reviewer can confirm this by turning the switch on, backgrounding the app, and seeing that the phone stops taking jobs.

## Layout

| Path | Role |
|---|---|
| `OComputeNode.xcodeproj` | Xcode project |
| `project.yml` | XcodeGen source for that project |
| `OComputeNode/` | SwiftUI app, Metal kernel, ring client |
| `ProtocolPackage/` | Wire frames, digests, CPU matmul, Linux-runnable tests |
| `scripts/check_protocol.py` | Live browser-ring protocol check |
