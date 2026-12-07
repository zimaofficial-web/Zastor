# Zastor on the phone launcher

Two small Kotlin files for the Android launcher (`zima-launcher`, package `com.zima.launcher`). They are **drafted
here, not yet copied into the launcher, and never compiled** (no Android toolchain in the environment where they
were written). Build and try them on your own computer before relying on them.

| File | What it does |
|---|---|
| `ZastorClient.kt` | `ask(question, allowFallback)` and `action(text)` against Zastor's local API. Talks only to `127.0.0.1`, sends the token only as a header, never follows redirects, caps the response size. |
| `ProposalIntents.kt` | Turns a proposal into an Intent for a *prefilled screen* (dialer, SMS, mail, browser). Four schemes only. |

## Reaching Zastor from the phone: USB reverse tunnel

Zastor only listens on your computer's `127.0.0.1`. Nothing is exposed to the network. With the phone plugged in
and USB debugging on:

```
adb reverse tcp:8765 tcp:8765        # phone's localhost:8765 -> your computer's localhost:8765
ZASTOR_TOKEN=<your long token> python scripts/serve.py --index data/open/index.json
```

Unplug the phone and the link is gone. (A tunnel over the network, or Zastor running on the phone, are different
designs with different risks; they need a review before they are built.)

## Wiring it into the launcher (your call, in the launcher repo)

1. Copy both files into `app/src/main/java/com/zima/launcher/`.
2. Keep the token in the app's private storage, entered by the user once. Never in code, never in Git.
3. Call `ZastorClient` from a background thread, like `askZima` does today.
4. For a proposal, show its `label` and a confirm button; only on tap, `startActivity(ProposalIntents.toIntent(p))`.
5. Show `reply.citations` and, when `reply.usedFallback` is true, say that the outside model answered.
6. Send `allowFallback = true` only when the user explicitly asks for it for that question.

## Things I noticed in the launcher's current `MainActivity.kt` (not changed)

The current `perform()` runs actions chosen by the old backend's reply directly, which does not match the rule
that sensitive actions only open a prefilled screen the user confirms:

- `alarm` and `timer` set `EXTRA_SKIP_UI = true`, so they are created with no screen and no confirmation.
- `open_url` and `search` open a browser at once, with a URL taken from the reply.
- `dial` and `sms` do open prefilled screens (good), but straight away, without a confirm step in the launcher.

Moving those to "show the proposal, then open on tap" would bring the launcher in line with Zastor's rules.
I have not touched the launcher.
