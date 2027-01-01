# Babel accessibility review (v12)

Honest status for presentations. Do NOT claim "WCAG compliant" or that it "works for everyone". See "What you can say".

## How this was checked
- Automated: axe-core against the real page script (jsdom) with every screen shown (onboarding, People, Recents, Me, call
  screen, add-person dialog, call summary, admin page). Colour contrast calculated separately with the WCAG formula.
- Behaviour tests in the page for dialogs, display settings, announcements, captions, typing, auto-answer and voice commands.
- Server tests for spoken in-call commands, pause/resume, captions and typed messages.
- NOT done: real screen readers (NVDA, VoiceOver, TalkBack), switch devices, real speech recognition in Chrome, or testing with
  disabled users. Automated tools find only a minority of real problems, so a clean result is not proof of accessibility.

## What exists now
| Need | Feature | Status |
|---|---|---|
| Screen readers | named controls, dialogs with focus handling and Escape, announcements (incoming call, connected, summary, figures) | built, untested with real readers |
| Low vision | text size (3 steps), high contrast, contrast fixes (all text passes 4.5:1) | built |
| Motion sensitivity | reduce-motion setting (also follows the system setting) | built |
| Deaf and hard of hearing | live captions, opt-in, for what you say and what you hear; nothing stored | built |
| Speech differences / no speech | type instead of speaking; typed text is translated and spoken to the other person | built |
| Little or no use of hands | auto-answer for contacts (opt-in); spoken commands during a call: "Babel hang up / pause / resume / repeat / captions on / captions off" (English, Chinese, Kiswahili words; handled on our server, never sent to a browser speech service) | built, untested with users |
| Little or no use of hands | idle voice commands (beta, opt-in): "call Wei", "answer", "decline", "people", "settings" via the browser speech service (Chrome/Edge; not for Luganda). Pauses during calls | built, beta |
| Timing | ring time 60 s (setting RING_SECONDS) | built |
| Right-to-left | Arabic switches direction | built |
| First-time setup and learning the app | spoken guide: sets language, name and consent by voice (or typing), then a short tour that can turn on voice commands, captions and auto-answer; Help button and "help" command | built (beta), uses the browser's speech service, untested with users |
| Any screen size | phone, tablet and desktop layouts (side navigation and split sign-up screen on wide screens); text scales with the setting | built, check on real devices |

## Still missing (be upfront)
- Setting up and running the server itself needs a terminal. That is a developer task and is not accessible to someone who cannot type or click; a hosted version removes it for end users.
- Switch-device access, and testing with real assistive technology and real users.
- Hands-free use still needs one tap or click per session so the browser allows audio, and the mic permission granted once.
- Idle voice commands depend on browser support and send idle speech to the browser vendor's service. They are off by default.
- Interface translations are generated and unreviewed (Luganda especially).

## Shutting down a laptop by voice
Babel is a web page. Browsers cannot control a computer's power, so Babel cannot do this and should not claim to.
Options: Windows Voice Access (built into Windows 11; check your version) can click Start > Power > Shut down by voice; or a
separate small local helper that runs "shutdown /s /t 0" after a spoken confirmation phrase (own safety risks: false triggers).

## What you can say today
- "Voice-first interpretation calls between languages, built in Uganda."
- "It has live captions, type-to-speak, auto-answer and spoken call controls, and we audited the interface; we are now
  testing with disabled users."
## What you cannot say yet
- "WCAG 2.2 AA compliant", "fully hands-free", "accessible to all".

## Next
1. Test with disabled users (paid, with consent) and fix what they find. 2. Third-party WCAG 2.2 AA audit and a public
accessibility statement. 4. Native reviewers for each interface language.

## Manual test script (before any demo)
Keyboard only: Tab through onboarding, register, add a person, call, open the summary, Escape.
Screen readers: NVDA + Chrome (Windows), VoiceOver + Safari (iPhone), TalkBack + Chrome (Android).
Also: 200% and 400% zoom, text size Extra large, high contrast, captions, type-to-speak, "Babel pause" during a call,
auto-answer with a contact, Windows Voice Access on the call screen.
