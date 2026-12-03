# Frontend for AI Apps: The AI SDK, Streaming UI, shadcn/ui, and Polishing Your Interface

## Hour 1 — The Vercel AI SDK

### Some grounding terms first

Before the problem, three words you'll need throughout.

The **frontend** is the part of an application that users see and interact with — the buttons, text, and layout in their browser. The **backend** is the server-side part they don't see: it holds the logic and talks to other services. A **server** is a computer whose job is to run software and respond to requests over the internet.

**JavaScript** is the programming language that runs in web browsers. **React** is a widely used JavaScript library (reusable code someone else wrote) for building user interfaces out of **components** — self-contained, reusable pieces of UI, like a "message bubble" or a "send button," that you combine to make a page. A **large language model** (an **LLM**) is a big AI system, like the one behind ChatGPT, that generates text one chunk at a time.

### The problem it solves

Say you want to build a chat interface where a user types a message and an AI answers. Doing this from scratch is surprisingly fiddly. You have to: send the message to a model, receive the reply (which arrives gradually, not all at once), update the screen as each piece arrives, keep track of the whole back-and-forth conversation, show a "thinking" indicator, and handle errors. That's a lot of repetitive plumbing, and every AI app needs roughly the same plumbing.

The **Vercel AI SDK** is a toolkit that provides this plumbing ready-made. An **SDK** (Software Development Kit) is a bundle of tools and pre-written code that makes building for a particular purpose easier. The AI SDK has two sides: server-side helpers for calling model providers (the companies hosting models) in a uniform way, and browser-side **React Hooks** that manage the chat UI for you. We'll focus this hour on the browser-side hooks, plus one server concept.

### What a "Hook" is (because you can't use them without knowing)

In React, a **Hook** is a special function that lets a component "hook into" React features like remembering data or reacting to changes. By strong convention, Hook names start with `use` (e.g., `useState`). You call a Hook inside a component, and it gives you back some values and functions to use. That's all you need to know for now: a Hook is a `use`-prefixed function that hands your component some capability.

### The two headline hooks: useChat and useCompletion

The AI SDK's most-used browser tools are two Hooks. Understanding *the problem each removes* is the point.

**`useChat`** manages an entire multi-turn conversation. *The problem it solves:* keeping the running list of messages, sending new ones, and updating the screen as the reply streams in is tedious state-management that's identical across apps. `useChat` does it all. You call it, and it hands you back the current list of messages, the value of the input box, functions to update the input and submit it, and status flags (like whether a reply is in progress).

```jsx
import { useChat } from "ai/react";

function Chat() {
  const { messages, input, handleInputChange, handleSubmit } = useChat();
  // `messages` is the whole conversation, kept up to date for you.
  // `input` / `handleInputChange` manage the text box.
  // `handleSubmit` sends the message and streams the reply into `messages`.
  return (/* render messages + an input box wired to these */);
}
```

**`useCompletion`** is the simpler sibling. *The problem it solves:* sometimes you don't need a back-and-forth *conversation* — you just want a single input turned into a single output (e.g., "summarize this text," "generate a title"). `useCompletion` manages exactly that one-shot input→output case without the machinery of a message history.

The rule of thumb: **`useChat` for conversations, `useCompletion` for one-off text generation.**

> **Gotcha — hooks talk to *your* server, not the model directly.** These browser hooks send requests to a route on *your own* backend, and your backend calls the model provider. They do **not** call the provider directly from the browser. This is deliberate and important for the next concept.

### Server actions and RSC (the server side, briefly)

Modern Next.js (a React-based web framework — a framework is a toolkit that structures how you build apps) introduces two server-side ideas the AI SDK works with.

A **Server Component** — the "**RSC**" in **React Server Components** — is a component that runs on the *server* rather than in the browser. *The problem it solves:* some work (like calling a model with a secret key) must never happen in the browser, and some data is better fetched on the server. RSC lets parts of your UI execute server-side and send only the result to the browser.

A **Server Action** is a function you write that runs on the server but can be called from your frontend as if it were local. *The problem it solves:* it removes the ceremony of manually building an API route just to run a bit of server code (like a model call) in response to a user action.

Why this matters for AI specifically: your model-provider **API key** (a secret password-like string that authorizes and bills your requests) must live only on the server. Server Components and Server Actions give you clean places to call the model where the key stays server-side.

> **Gotcha — never put your API key in the browser.** Anything sent to the browser is fully visible to any user who looks. An API key placed in browser-side code is instantly exposed and can be stolen and used to run up your bill. The entire client→your-server→provider arrangement exists so the key stays on the server. This is the single most important rule in AI frontend work.

> **Gotcha — provider-agnostic, but not effort-free to swap.** The AI SDK lets you call many providers through a uniform interface, which makes switching models easier than raw provider code. But different models still behave differently (in tone, format, and capability), so swapping the provider doesn't guarantee identical results — expect to re-check quality after a switch.

### Hands-on exercise (Hour 1)

1. Read the Vercel AI SDK docs' quickstart to see the current import paths and the exact shape `useChat` returns (APIs evolve; ground yourself in the live docs).
2. In a Next.js project, create one server route (or Server Action) that calls a model and returns its response. Store the provider API key as a server-side environment variable (a configuration value kept outside code) — confirm it appears nowhere in browser code.
3. Build a minimal component using `useChat`: render the `messages` list and an input box wired to `input`, `handleInputChange`, and `handleSubmit`.
4. Send two or three messages and watch the conversation accumulate in `messages` automatically — you wrote no code to manage that list.
5. **Reflection:** write two sentences on why the model call happens on your server rather than in the browser, and when you'd reach for `useCompletion` instead of `useChat`.

**Success looks like:** a working chat component where the AI SDK manages the message list and input state for you, the API key lives only on the server, and you can articulate the client→server→provider flow.

### Interview questions (Hour 1)

**1. (Conceptual) What is the Vercel AI SDK and what problem does it solve?**
It's a toolkit providing ready-made plumbing for AI apps: server-side helpers to call model providers uniformly and browser-side React Hooks to manage chat UI. It removes the repetitive, near-identical work every AI app needs — sending messages, receiving streamed replies, updating the screen as text arrives, tracking conversation history, and handling loading/errors — so you don't rebuild it each time.

**2. (Conceptual) What is a React Hook, and how do `useChat` and `useCompletion` differ?**
A Hook is a special `use`-prefixed function called inside a component that lets it hook into React features like remembering data. `useChat` manages an entire multi-turn conversation (message list, input, submit, streaming replies), while `useCompletion` manages a single input→output generation without a message history. Use `useChat` for conversations, `useCompletion` for one-off text generation.

**3. (Practical) Why do the AI SDK's browser hooks call your own server instead of the model provider directly?**
So your model-provider API key stays server-side. The hooks send requests to a route on your backend, which then calls the provider with the secret key. If the browser called the provider directly, the key would have to be in browser code — fully visible to users and easily stolen. Routing through your server keeps the secret safe.

**4. (Practical) When would you use a Server Action or React Server Component in an AI app?**
When work must run on the server — most importantly calling the model with a secret key, or fetching data best kept server-side. A Server Action lets your frontend invoke server code (like a model call) without manually building an API route; a Server Component runs UI logic on the server and sends only the result to the browser, keeping secrets and heavy logic off the client.

**5. (Gotcha) A teammate puts the OpenAI API key in a browser-side config file "to keep it simple." What's wrong and what's the fix?**
Anything in browser code is fully visible to users, so the key is instantly exposed and can be stolen and abused to run up the bill. The fix is to keep the key strictly server-side (in a server environment variable) and have the browser talk only to your own server, which calls the provider — exactly the arrangement the AI SDK is built around.

---

## Hour 2 — Streaming UI

### The problem it solves

An LLM generates its answer one **token** at a time — a token being a chunk of text, roughly ¾ of a word. A full answer can take many seconds. If you wait for the *entire* answer before showing anything, the user stares at a blank screen the whole time, which feels broken even when it's working. **Streaming** is the fix: send and display the response incrementally, piece by piece, as it's produced, instead of all at once at the end.

The effect is the familiar "typing" animation where words appear as they're generated. Crucially, the total time is *the same* — streaming doesn't make the model faster — but the *perceived* speed is dramatically better because the user sees progress immediately. Perceived performance is real performance from the user's point of view.

### Token-by-token rendering

**Rendering** means drawing something on the screen. **Token-by-token rendering** means updating the displayed text each time a new token arrives from the model, so the answer visibly grows. With the AI SDK, this is largely handled for you: when you use the chat/completion hooks from the previous hour, the incoming tokens are appended to the message and the UI re-draws automatically as they arrive. Your job is mostly to render whatever the hook currently holds and let it update.

> **Gotcha — you're rendering *partial, incomplete* text.** Mid-stream, the text on screen is unfinished — a half-written sentence, an unclosed code block, a partial word. If you post-process the model's output (say, converting **Markdown**, a plain-text formatting syntax, into styled HTML), that processing must gracefully handle *incomplete* input on every frame. Code that assumes a complete, well-formed string will glitch or crash mid-stream. Handle the partial state deliberately.

> **Gotcha — auto-scroll fights the user.** Chat UIs usually scroll to keep the newest text visible. But if the user scrolls *up* to read earlier content while a reply streams in, aggressive auto-scroll yanks them back down and is infuriating. The correct behavior: auto-scroll only when the user is already at the bottom; if they've scrolled up, leave them alone. This is a classic detail beginners miss.

### Streaming tool calls

First, definitions. A **tool** (or **function call**) is an external capability the model can invoke — a web search, a calculator, a database lookup. The model, instead of answering directly, can say "call the weather tool with city=Paris"; your code runs it and feeds the result back. **Streaming tool calls** means these tool invocations and their results also arrive incrementally and are reflected in the UI as they happen.

*Why this matters for the interface:* when the model decides to use a tool, there may be a pause while the tool runs. A good streaming UI shows *what's happening* — "searching the web…", then the result, then the model continuing its answer — rather than an unexplained freeze. The AI SDK surfaces these tool-call events so you can render intermediate states.

> **Gotcha — show tool activity or the UI looks frozen.** If the model pauses to run a slow tool and you show nothing, users think the app hung. Render a visible intermediate state ("Looking that up…") during tool execution. Silence reads as failure.

### Generative UI

This is the most advanced idea, so we build up to it. Ordinary streaming sends *text*. **Generative UI** means the AI's response drives the rendering of *actual interface components*, not just text — for example, the model's answer about the weather produces a rendered weather *card* (a small styled component with an icon and numbers), not a sentence. The AI SDK (especially with Server Components) supports streaming components from the server to the browser, so the model's structured output can become real UI.

*The problem it solves:* some information is far clearer as a widget than as prose. A flight result, a product, a chart, a form — these are better *shown* than *described*. Generative UI lets the model's response choose and populate the right component.

> **Gotcha — generative UI is powerful but raises the stakes of trust.** If the model can choose which components render and with what data, a wrong or manipulated output can produce misleading UI, not just wrong text. Constrain which components the model may emit and validate the data it puts in them. Don't let arbitrary model output render arbitrary interface.

> **Gotcha — degrade gracefully.** If a component fails to render or the data is malformed, the UI should fall back to something sensible (plain text, an error card) rather than breaking the whole page. Streamed, model-driven UI has more failure modes than static UI; plan the fallbacks.

### Hands-on exercise (Hour 2)

1. Starting from the chat component from the previous hour, confirm that replies **stream** in token-by-token (text visibly grows) rather than appearing all at once.
2. Add a visible **loading/typing indicator** that shows while a reply is in progress, using the status flag the hook provides.
3. Implement **smart auto-scroll**: keep the view pinned to the bottom *only* when the user is already at the bottom; if they scroll up, stop auto-scrolling. Test by scrolling up mid-reply.
4. Render the streaming assistant text as **Markdown**, and deliberately test a mid-stream frame with an unclosed formatting element to see how your renderer handles incomplete input; adjust so it doesn't glitch.
5. **Reflection:** write two sentences on why perceived performance improves with streaming even though total time is unchanged, and one intermediate state you'd show during a slow tool call.

**Success looks like:** a chat that streams token-by-token, shows a loading state, auto-scrolls politely (respecting a user who scrolled up), and renders partial Markdown without breaking.

### Interview questions (Hour 2)

**1. (Conceptual) What is streaming and why does it improve the user experience even though total time is unchanged?**
Streaming displays the response incrementally, piece by piece, as it's produced, rather than all at once at the end. Because the model generates text token by token over several seconds, streaming shows immediate, growing progress (the "typing" effect), which dramatically improves *perceived* performance. Total generation time is the same, but the user sees activity instead of a blank screen, which feels far faster and more responsive.

**2. (Conceptual) What is generative UI and what problem does it solve?**
Generative UI means the AI's response drives the rendering of real interface components (a weather card, a chart, a form), not just text. It solves the fact that some information is far clearer shown as a widget than described in prose — a flight result or product is better as a component. The model's structured output selects and populates the appropriate UI element.

**3. (Practical) A user scrolls up to re-read an earlier message while a new reply is streaming. What's the correct auto-scroll behavior?**
Auto-scroll should keep the view at the bottom only when the user is *already* at the bottom. If the user has scrolled up, the app must stop auto-scrolling and leave them where they are, so they can read undisturbed. Yanking them back down mid-read is a common, frustrating mistake; the behavior should be conditional on the user's current scroll position.

**4. (Practical) When would you use streaming tool-call rendering, and what should the UI show during a tool run?**
Use it whenever the model invokes tools (web search, database lookup, calculator) that take noticeable time. During the tool run, the UI should show a visible intermediate state — e.g., "Searching the web…" — then the result, then the model continuing. Showing nothing makes the pause look like a freeze or crash; visible activity keeps users informed and reassured.

**5. (Gotcha) Your Markdown renderer occasionally glitches or crashes while a reply streams in. What's the likely cause and fix?**
Mid-stream, the text is incomplete — half-written sentences, unclosed code blocks or formatting. A renderer that assumes a complete, well-formed string will break on these partial frames. The fix is to make the rendering tolerate incomplete input on every frame (gracefully handling unclosed elements), since with streaming you're re-rendering partial text many times per second, not a single finished string.

---

## Hour 3 — shadcn/ui Basics

### The problem it solves, and its unusual philosophy

To build an interface you need **UI components** — buttons, dialogs, dropdowns, inputs, cards. Building these well is hard: they must look good, be accessible (usable by people with disabilities and via keyboard), and handle edge cases. Most people reach for a **component library** — a package of pre-built components you install and use.

**shadcn/ui** is a collection of well-designed, accessible components — but it works differently from a typical library, and the difference is the whole point. This difference is often called the **"copy-paste" philosophy**.

With a normal library, you install a package and the components live inside that package's code, hidden away; you use them but don't own or edit their source. With **shadcn/ui**, you instead *copy the component's actual source code into your own project*. The component becomes *your* file, which you can read and modify freely. shadcn/ui is less a "library you depend on" and more a "collection of source code you adopt."

*Why this design exists — the problem it solves:* traditional libraries are convenient until you need a component to look or behave slightly differently, at which point you're fighting the library's hidden internals or waiting for the maintainers. By putting the source in *your* project, shadcn/ui gives you full control to customize without fighting anything. The trade-off: you now own that code (including keeping it current), which we'll flag as a gotcha.

> **Gotcha — "install" here means "copy code in," not "add a hidden dependency."** Because the component code lands in your project, updating it later isn't an automatic package upgrade — you re-fetch or manually reconcile changes. You gain control and lose free automatic updates. Understand this trade before adopting many components.

### Component install

You add components using shadcn/ui's command-line tool (a program you run in a terminal). You run a command naming the component you want, and it drops that component's source files into a designated folder in your project. First you run a one-time init that sets up configuration; then you add components as needed.

```bash
# one-time setup in your project
npx shadcn@latest init

# then add specific components — their source is copied into your project
npx shadcn@latest add button
npx shadcn@latest add dialog
```

After `add button`, you'll find an actual `button` source file in your project that you can open and edit. You import and use it like any of your own components.

> **Gotcha — it assumes a specific styling setup.** shadcn/ui is built on **Tailwind CSS** — a styling approach where you compose styles from many small utility classes (like `p-4` for padding) written directly on elements — and a set of low-level accessible component primitives underneath. Its components expect that environment to be present. If your project isn't set up for it, the `init` step configures much of this, but be aware the components carry those expectations; dropping them into an incompatible setup won't "just work."

### Theming

**Theming** is controlling the overall look — colors, corner roundness, spacing — consistently across all components at once. shadcn/ui themes via **design tokens**: named variables (for example, a "primary" color, a "background" color, a "border radius") that all components reference. Change the token in one place and every component using it updates. This is defined in your project's CSS (the language that styles web pages) as variables, and shadcn/ui provides a theming setup and supports light/dark modes.

*Why tokens instead of styling each component:* consistency and maintainability. If every button hard-coded its own blue, changing your brand color means editing dozens of files. With a single `primary` token, you change one value. Tokens are how you keep a large UI coherent.

> **Gotcha — customize the tokens, not (usually) each component.** Because you own the component code, it's tempting to hand-edit individual components' colors. Prefer changing the shared tokens so the whole UI stays consistent; reserve per-component edits for genuinely one-off needs. Scattered per-component overrides drift into an inconsistent, hard-to-maintain interface.

> **Gotcha — accessibility is built in; don't accidentally remove it.** These components come with accessibility features (keyboard support, screen-reader labels, focus handling). Because you can freely edit the source, you can also *break* those features by deleting attributes you don't understand. When customizing, change appearance, and be careful not to strip out accessibility behavior.

### Hands-on exercise (Hour 3)

1. In a project set up for it, run shadcn/ui's `init`, then `add` two components — say `button` and `input` (or `dialog`).
2. Open the copied source file for one of them. Read it. Confirm for yourself that this is *your* editable code, not a hidden dependency.
3. Use the components to build a tiny form (an input plus a button). Make the button trigger something simple.
4. Change one **theme token** (e.g., the primary color or the border radius) in your CSS variables and observe *all* relevant components update from that single change.
5. **Reflection:** write two sentences contrasting the copy-paste model with a traditional install-and-hide library — one advantage and one responsibility it puts on you.

**Success looks like:** two adopted components you can see the source of, a working mini-form, a theme change made once that propagated everywhere, and a clear understanding of what "you own the code" means.

### Interview questions (Hour 3)

**1. (Conceptual) What is shadcn/ui's "copy-paste" philosophy and how does it differ from a traditional component library?**
A traditional library keeps component source hidden inside an installed package you depend on but don't edit. shadcn/ui instead copies the component's actual source code into your own project, so the component becomes your editable file. It's less "a library you depend on" and more "source code you adopt," trading automatic updates and encapsulation for full control over the component's code.

**2. (Conceptual) What is theming via design tokens, and why use tokens instead of styling each component individually?**
Theming controls the overall look consistently across all components. Design tokens are named variables (primary color, background, border radius) that every component references; changing a token in one place updates everything using it. This beats per-component styling because it guarantees consistency and makes global changes (like a new brand color) a single edit rather than dozens of scattered ones.

**3. (Practical) When is shadcn/ui's model a good fit, and what responsibility does it place on you?**
It fits well when you want polished, accessible components *and* the freedom to customize them deeply without fighting a library's internals — common in products with a specific design vision. The responsibility: because the code lives in your project, you own it, including reconciling updates manually (there's no automatic package upgrade) and being careful not to break built-in accessibility when editing.

**4. (Practical) You want your whole app to switch from blue to green branding. What's the right way to do it with shadcn/ui, and the wrong way?**
Right way: change the shared theme token (the "primary" color variable) in one place, so every component referencing it updates consistently. Wrong way: hand-editing the color in each individual component's source, which is tedious, error-prone, and drifts into an inconsistent UI. Reserve per-component edits for genuine one-offs; use tokens for anything global.

**5. (Gotcha) A developer copies in a shadcn/ui component and its keyboard navigation stops working after they edit it. What likely happened?**
The components ship with accessibility features (keyboard handling, screen-reader labels, focus management), often via attributes and underlying primitives. Because the source is now editable, the developer probably removed or altered attributes they didn't recognize while changing appearance, stripping out the accessibility behavior. When customizing, change styling and be careful to preserve the accessibility-related code you don't fully understand.

---

## Hour 4 — Polish an Existing App

### The goal

The earlier hours gave you tools and techniques. This hour is about **polish** — the accumulated small refinements that make an interface feel trustworthy and finished rather than rough. Polish is not one feature; it's a checklist of states and details that beginners routinely skip because the app "works" without them. Working and *feeling* finished are different things, and the gap is almost entirely these details.

An **agent** or **AI app** here just means any interface where users interact with model output. We'll apply polish to one you already have.

### The states an AI interface must handle

A robust UI accounts for more than the happy path (everything working perfectly). Each of these is a distinct state you must design for:

- **Loading / pending** — a request is in flight. Show a clear indicator (a spinner, a typing animation, a disabled-and-labeled button). Never leave the user unsure whether their action registered.
- **Streaming** — a reply is arriving incrementally (from the earlier hour). Show progress and a way to tell it's still going.
- **Empty** — there's nothing yet (a fresh chat, no results). An **empty state** should guide the user on what to do next, not show a blank void. Treat it as an invitation to act.
- **Error** — something failed. Show what went wrong in plain terms and how to recover (a retry button), in the interface's own voice — not a raw technical error, and not a vague apology.
- **Success / done** — the action completed. Give clear confirmation.

> **Gotcha — the error state is the most-skipped and most-important.** Beginners build the happy path and forget failure. But models time out, networks drop, and rate limits hit. An app with no error handling simply freezes or shows a cryptic message when these happen — which is when users most need guidance. Design the error state deliberately: explain plainly, offer a retry, keep the app usable.

### Accessibility and the quality floor

**Accessibility** (often abbreviated **a11y**) means making the interface usable by everyone, including people who navigate by keyboard or use a **screen reader** (software that reads the interface aloud for blind users). A baseline "quality floor" that costs little and matters a lot:

- **Keyboard navigation** — every interactive element reachable and operable with the keyboard alone, with a **visible focus indicator** (a clear outline showing which element is selected). Test by unplugging your mouse metaphorically: tab through the whole app.
- **Responsive layout** — the interface works on small screens (phones), not just your wide monitor. Test by narrowing the window.
- **Reduced motion** — respect the user's system setting that requests fewer animations; some people get motion sickness from heavy movement.
- **Sufficient color contrast** — text must be readable against its background; low-contrast "stylish" text fails many users.

> **Gotcha — you are not your only user.** It's easy to test only on your fast machine, wide screen, mouse, and perfect eyesight, and ship something that fails on a phone, over a slow connection, via keyboard, or for low-vision users. Deliberately test the conditions that aren't yours; the failures are invisible from your default setup.

### Copy: words are part of the design

The text in your interface — button labels, placeholders, error messages, empty-state guidance — is called **copy**, and it's design material, not an afterthought. A few durable rules:

- Name things by what the user does, in plain terms: a button says exactly what happens when pressed ("Send," "Retry," "Save"), and keeps the same name through the flow.
- Errors explain what went wrong and how to fix it, without vagueness and without apologizing in a person's voice.
- Empty states tell the user what to do next.
- Keep it plain and consistent; every label does exactly one job.

> **Gotcha — placeholder text is not a label.** Using only faint placeholder text inside an input as its only label disappears the moment the user types and is hard to read. Provide a real, persistent label; placeholders are for examples, not identification.

### Micro-interactions and restraint

A **micro-interaction** is a small, functional bit of feedback — a button subtly depressing when clicked, a smooth appearance of a new message, a gentle hover change. Done well, these make an interface feel responsive and alive. But restraint matters: too much animation feels gaudy and slow, and can make an interface feel amateurish. The guidance from good design practice is to spend your boldness in one place and keep everything else quiet — a single well-orchestrated moment beats scattered effects everywhere.

> **Gotcha — polish is subtractive as often as additive.** Adding more (more animation, more color, more decoration) is not the same as more polish. Frequently the polishing move is to *remove* something — cut a distracting animation, simplify a busy layout, delete redundant text. Before adding, ask what you can take away.

### Hands-on exercise (Hour 4)

Take an existing AI app's frontend (yours) and run a polish pass:

1. **State audit.** List every request/action in the UI. For each, verify all five states exist: loading, streaming (if applicable), empty, error, success. Fill in every missing one — especially error states with a plain message and a retry.
2. **Keyboard pass.** Navigate the entire app using only the keyboard. Confirm every control is reachable and has a visible focus indicator. Fix anything you can't reach or can't see focus on.
3. **Small-screen pass.** Narrow the window to phone width. Fix anything that overflows, overlaps, or becomes unusable.
4. **Copy pass.** Rewrite three pieces of text: one button label (make it name the exact action), one error message (plain + recoverable), and one empty state (guides the next action).
5. **Subtract one thing.** Find one element — an animation, a decoration, a redundant label — and remove it. Confirm the interface is better for its absence.

**Success looks like:** every action handles all its states (with real error states), the app is fully keyboard-navigable with visible focus, it works at phone width, three pieces of copy are clearer, and you removed at least one thing to prove polish is subtractive too.

### Interview questions (Hour 4)

**1. (Conceptual) What does "polish" mean for an interface, and why is it distinct from the app "working"?**
Polish is the accumulated small refinements — handling all UI states, accessibility, clear copy, restrained micro-interactions — that make an app feel trustworthy and finished. It's distinct from "working" because an app can function on the happy path while still feeling rough: missing loading/error/empty states, unreachable-by-keyboard controls, unclear labels. Working and feeling finished differ, and the gap is almost entirely these details.

**2. (Conceptual) Name the key UI states an AI interface should handle and why each matters.**
Loading/pending (so the user knows their action registered), streaming (progress as a reply arrives), empty (guide the user on what to do next instead of a blank void), error (explain plainly what failed and how to recover), and success/done (clear confirmation). Each represents a real situation the app will enter; leaving one undesigned means the user is confused or stuck exactly when they need guidance.

**3. (Practical) Why is the error state the most important one to design deliberately, and what should it contain?**
Because failures are inevitable — models time out, networks drop, rate limits hit — and they're precisely when users most need guidance. An app without a designed error state freezes or shows a cryptic message at the worst moment. A good error state explains what went wrong in plain terms, offers a way to recover (like a retry button), keeps the app usable, and speaks in the interface's voice rather than a vague apology.

**4. (Practical) How would you check that your AI app meets a basic accessibility floor?**
Navigate the entire app with the keyboard alone, confirming every control is reachable and shows a visible focus indicator; narrow the window to phone width to confirm a responsive layout; verify text has sufficient color contrast; and respect the reduced-motion setting for users sensitive to animation. The core practice is deliberately testing the conditions that aren't your own default (mouse, wide screen, perfect vision).

**5. (Gotcha) A developer keeps adding animations and decoration to "polish" their app, but it feels worse. What principle are they missing?**
That polish is often subtractive, not additive — more animation, color, and decoration is not more polish and frequently makes an interface feel gaudy, slow, or amateurish. The principle is restraint: spend boldness in one place, keep everything else quiet, and before adding, ask what can be removed. Cutting a distracting effect or redundant element often improves the interface more than adding another.

---

## Gotchas summary table

| # | Gotcha | Why it bites | What to do |
|---|--------|--------------|------------|
| 1 | API key in browser code | Anything in the browser is visible; the key gets stolen | Keep keys server-side; browser talks only to your server |
| 2 | Assuming provider swaps are free | Different models behave differently in tone/format/capability | Re-check output quality after switching providers |
| 3 | Rendering assumes complete text mid-stream | Streamed text is partial (unclosed blocks) and breaks renderers | Make rendering tolerate incomplete input on every frame |
| 4 | Aggressive auto-scroll | Yanks a user who scrolled up back to the bottom | Auto-scroll only when the user is already at the bottom |
| 5 | Silent tool execution | A pause with no feedback looks like a freeze/crash | Show an intermediate state ("Searching…") during tool runs |
| 6 | Unconstrained generative UI | Model-chosen components can render misleading UI | Constrain allowed components; validate their data; fall back gracefully |
| 7 | Treating shadcn/ui "install" as a hidden dependency | Code lands in your project; no automatic updates | Understand you own the code and reconcile updates manually |
| 8 | Editing each component's colors | Drifts into inconsistent, unmaintainable UI | Change shared theme tokens, not individual components |
| 9 | Removing accessibility while customizing | Editable source lets you delete a11y attributes unknowingly | Change appearance; preserve accessibility code you don't understand |
| 10 | Skipping the error state | Failures are inevitable and hit at the worst moment | Design error states: plain message + recovery (retry) |
| 11 | Testing only your own setup | Phone/keyboard/slow-network/low-vision failures stay invisible | Deliberately test conditions that aren't your default |
| 12 | Placeholder used as the only label | It disappears on typing and is low-contrast | Provide a real persistent label; placeholders are examples only |
| 13 | Equating "more" with "more polished" | Excess animation/decoration feels amateurish | Polish is often subtractive — remove before adding |

## Quick reference card

**Grounding terms**
- **Frontend / backend / server** — what users see / server-side logic / the machine running it.
- **React / component / Hook** — UI library / reusable UI piece / `use`-prefixed function granting a capability.
- **Token** — a chunk of text (~¾ word); models generate one at a time.

**Vercel AI SDK**
- Ready-made plumbing: server helpers to call providers + browser Hooks for chat UI.
- **`useChat`** — full multi-turn conversation (messages, input, submit, streaming). **`useCompletion`** — one-shot input→output.
- **RSC / Server Actions** — run UI logic / callable functions on the server; where the model call and secret key live.
- **Rule:** browser → your server → provider. The API key never leaves the server.

**Streaming UI**
- **Streaming** — display the reply incrementally; same total time, far better *perceived* speed.
- Handle **partial text** on every frame; **auto-scroll only when at bottom**; show **tool-call activity**.
- **Generative UI** — model output renders real components; constrain and validate, degrade gracefully.

**shadcn/ui**
- **Copy-paste philosophy** — component source is copied into *your* project; you own and edit it (no auto-updates).
- Install via CLI (`init`, then `add <component>`); built on Tailwind CSS + accessible primitives.
- **Theme with design tokens** (named CSS variables) — change once, updates everywhere. Don't strip built-in accessibility.

**Polish**
- Handle all states: **loading · streaming · empty · error · success** (error is the most-skipped, most-important).
- Quality floor: **keyboard navigation + visible focus · responsive · reduced motion · color contrast.**
- **Copy** is design material: name actions plainly, make errors recoverable, guide empty states, real labels not just placeholders.
- **Micro-interactions** with restraint; **polish is often subtractive** — remove before adding.

**Golden rules**
1. The API key lives only on the server; the browser talks only to your server.
2. Stream, and render partial output safely; respect the user's scroll position.
3. Prefer `useChat`/`useCompletion` over hand-rolling chat state.
4. With shadcn/ui you own the code — theme via tokens and preserve accessibility.
5. Design every state, especially errors; meet the accessibility floor; test conditions that aren't yours.
6. Polish is as much removing as adding — spend boldness in one place.
